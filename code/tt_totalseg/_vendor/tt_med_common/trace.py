"""A device graph as one metal trace on command queue 0, for one batch size.

    enc = TracedEncoder(model)          # model.device opened with open_p150(trace_region_size=...) > 0
    model.encode(...)                   # compile the programs once, eagerly, before the capture
    enc.capture(cols)                   # persistent input buffer; captures model.encode_cols(input); fixes the batch
    out = enc.run_cols(cols2)           # H2D into the input buffer, execute_trace, read the output buffer
    enc.close()

Needs fast dispatch: slow dispatch refuses begin_trace_capture ("Not supported for slow dispatch"). No device buffer
may be allocated between the capture and the last replay except the readback, so eager comparisons run before
`capture`.
"""

from __future__ import annotations

import importlib

import torch

CQ = 0


class TracedEncoder:
    """`input_dtype`: the ttnn dtype name of the input buffer (the eager path's upload dtype). `select_row`: return
    only that row of each batch item. `encode_kwargs` go to `model.encode_cols` at capture."""

    def __init__(self, model, ttnn_mod=None, *, input_dtype: str = "bfloat16", select_row: int | None = None,
                 **encode_kwargs):
        self.model, self.encode_kwargs = model, encode_kwargs
        self.ttnn = ttnn_mod or importlib.import_module("ttnn")
        self.input_dtype, self.select_row = input_dtype, select_row
        self.input = self.output = self.trace_id = None
        self.batch: int | None = None
        self._closed = False

    def _host(self, cols: torch.Tensor):
        tt = self.ttnn
        return tt.from_torch(cols.float(), dtype=getattr(tt, self.input_dtype), layout=tt.TILE_LAYOUT)

    def capture(self, cols: torch.Tensor) -> None:
        if self.trace_id is not None or self._closed:
            raise RuntimeError("TracedEncoder: already captured")
        tt, dev = self.ttnn, self.model.device
        self.batch = cols.shape[0]
        self.input = tt.from_torch(cols.float(), dtype=getattr(tt, self.input_dtype), layout=tt.TILE_LAYOUT, device=dev)
        self.trace_id = tt.begin_trace_capture(dev, cq_id=CQ)
        try:
            self.output = self.model.encode_cols(self.input, **self.encode_kwargs)
        except BaseException:
            tt.end_trace_capture(dev, self.trace_id, cq_id=CQ)
            tt.release_trace(dev, self.trace_id)
            tt.deallocate(self.input)
            self.trace_id = self.input = self.batch = None
            raise
        tt.end_trace_capture(dev, self.trace_id, cq_id=CQ)

    def replay(self, blocking: bool = False) -> None:
        if self.trace_id is None:
            raise RuntimeError("TracedEncoder: not captured")
        self.ttnn.execute_trace(self.model.device, self.trace_id, cq_id=CQ, blocking=blocking)

    def run_cols(self, cols: torch.Tensor) -> torch.Tensor:
        """(B, rows, D) fp32 output for these inputs through the captured trace; (B, D) with `select_row`."""
        if self.trace_id is None:
            raise RuntimeError("TracedEncoder: not captured")
        if cols.shape[0] != self.batch:
            raise ValueError(f"batch {cols.shape[0]}: the trace was captured at batch {self.batch}")
        self.ttnn.copy_host_to_device_tensor(self._host(cols), self.input, cq_id=CQ)
        self.replay(blocking=True)
        out = self.ttnn.to_torch(self.output).float()
        out = out.reshape(self.batch, -1, out.shape[-1])
        return out if self.select_row is None else out[:, self.select_row]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.trace_id is not None:
            self.ttnn.release_trace(self.model.device, self.trace_id)
            self.trace_id = None
        for name in ("input", "output"):
            t = getattr(self, name)
            if t is not None:
                self.ttnn.deallocate(t)
                setattr(self, name, None)
