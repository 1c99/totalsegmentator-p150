"""ASGI app of totalsegmentator-p150: `POST /predict` segments one 3D NIfTI with a TotalSegmentator variant.

Served by tt-model-manager as `kind: tt-dit-server`:

    python -m uvicorn --host 0.0.0.0 --port 20000 --lifespan on tt_totalseg.server.app:app

Importing this module imports fastapi and pydantic only: no environment read, no device, no download. The lifespan
reads the environment, builds `TotalSegmentator.from_pretrained(...)` (weights, then device, then warm-up) and only
then lets uvicorn log `Application startup complete`. A startup failure raises, so uvicorn exits non-zero; there
is no CPU fallback. SIGTERM closes the model under the lock. `/predict` calls the Python API, so it returns exactly
what `model(...)` returns plus request timings.

Host tests swap the model: `app.state.ts.model_factory = Stub` before `TestClient(app)`.
"""
import base64
import binascii
import json
import logging
import math
import os
import re
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Literal, Mapping, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

from tt_totalseg import PACKAGE_REPO, UPSTREAM_RELEASES, __version__

__all__ = ["app", "create_app", "parse_mesh_shape", "PredictRequest", "config_from_env"]

MODEL_NAME = "totalsegmentator-p150"
ENV_PREFIX = "TOTALSEG"
HARDWARE = "Tenstorrent Blackhole p150 (single chip) via tt-nn"
TASK = "3D CT / MR segmentation (TotalSegmentator variants)"
MAX_BODY_MB = 512
MAX_QUEUE = 2                # /predict requests admitted at once: one on the device, one decoding or waiting
RETRY_AFTER_S = 10
log = logging.getLogger("tt_totalseg.server")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ImageSpec(_Strict):
    format: Literal["nifti"] = "nifti"
    data: str                                   # base64 of a .nii or .nii.gz file


class PredictRequest(_Strict):
    image: ImageSpec
    variant: Optional[str] = None               # a registry key such as "total/fast"; default: the served variant
    return_segmentation: bool = True            # false: counts and checksums only


_SHAPE_RE = re.compile(r"^\s*[\(\[]?\s*(\d+)\s*[xX,]\s*(\d+)\s*[\)\]]?\s*$")


def parse_mesh_shape(value: Optional[str]) -> tuple:
    """`"1x1"` / `"(1, 1)"` / `"1,1"` -> `(1, 1)`; unset -> `(1, 1)`."""
    if value is None or not value.strip():
        return (1, 1)
    m = _SHAPE_RE.match(value)
    if not m:
        raise RuntimeError(f"TT_MESH_SHAPE={value!r} is not a mesh shape; expected '1x1', '(1, 1)' or '1,1'")
    return (int(m.group(1)), int(m.group(2)))


def config_from_env(env: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    env = os.environ if env is None else env
    p = ENV_PREFIX
    return {
        "weights_dir": env.get(f"{p}_WEIGHTS_DIR") or None,
        "backend": env.get(f"{p}_BACKEND") or "tt",
        "profile": env.get(f"{p}_PROFILE") or None,
        "variant": env.get(f"{p}_VARIANT") or None,
        "mesh_shape": parse_mesh_shape(env.get("TT_MESH_SHAPE")),
        "device_id": int(env.get("TT_DEVICE_ID") or 0),
        "max_body_bytes": int(float(env.get(f"{p}_MAX_BODY_MB") or MAX_BODY_MB) * (1 << 20)),
        "max_queue": max(1, int(env.get(f"{p}_MAX_QUEUE") or MAX_QUEUE)),
    }


def default_model_factory(cfg: Dict[str, Any]):
    from tt_totalseg.api import TotalSegmentator
    return TotalSegmentator.from_pretrained(profile=cfg["profile"],
                                            backend=cfg["backend"], device_id=cfg["device_id"],
                                            weights_dir=cfg["weights_dir"], variant=cfg["variant"])


@dataclass
class ServerState:
    model_factory: Callable[[Dict[str, Any]], Any]
    ready: bool = False
    error: Optional[str] = None
    model: Any = None
    config: Dict[str, Any] = field(default_factory=dict)
    boot_ms: Optional[float] = None
    lock: Any = field(default_factory=threading.Lock)   # one chip, batch 1

    def status(self) -> str:
        return "ok" if self.ready else ("error" if self.error else "starting")


def _non_finite_path(obj: Any, path: str = "body") -> Optional[str]:
    if isinstance(obj, float):
        return None if math.isfinite(obj) else path
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            found = _non_finite_path(v, f"{path}.{k}")
            if found:
                return found
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            found = _non_finite_path(v, f"{path}[{i}]")
            if found:
                return found
    return None


async def _send_json(send, status: int, detail: str, headers=()) -> None:
    body = json.dumps({"detail": detail}).encode()
    await send({"type": "http.response.start", "status": status, "headers": [
        (b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()), *headers]})
    await send({"type": "http.response.body", "body": body})


class _BodyTooLarge(HTTPException):
    """Raised from the body stream; FastAPI re-raises an HTTPException met while reading the body, so it becomes a 413."""

    def __init__(self, limit: int):
        super().__init__(413, f"request body larger than {ENV_PREFIX}_MAX_BODY_MB ({limit} bytes)")


class BodyLimit:
    """413 for a request body above the limit, counted as it streams in: a Content-Length above it is refused before
    the body is read, and a chunked body is cut off at the limit instead of being parsed whole."""

    def __init__(self, app, max_bytes: Callable[[], int]):
        self.app, self.max_bytes = app, max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        limit = self.max_bytes()
        length = dict(scope.get("headers") or []).get(b"content-length")
        if length is not None and length.isdigit() and int(length) > limit:
            return await _send_json(send, 413, _BodyTooLarge(limit).detail)
        seen = 0

        async def counted_receive():
            nonlocal seen
            msg = await receive()
            if msg["type"] == "http.request":
                seen += len(msg.get("body", b""))
                if seen > limit:
                    raise _BodyTooLarge(limit)
            return msg

        await self.app(scope, counted_receive, send)


class Admission:
    """503 with Retry-After for a `POST /predict` that arrives while `limit()` others are admitted (reading their
    body, decoding, waiting for the device or on it), answered before its body is read. Each admitted request can
    hold a body of TOTALSEG_MAX_BODY_MB and a decoded volume of TOTALSEG_MAX_NIFTI_MB, so this bounds their sum. The
    count lives on the event loop, so it needs no lock."""

    def __init__(self, app, limit: Callable[[], int]):
        self.app, self.limit, self.admitted = app, limit, 0

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] != "/predict" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        limit = self.limit()
        if self.admitted >= limit:
            return await _send_json(send, 503, f"{limit} requests are already queued for the device "
                                    f"({ENV_PREFIX}_MAX_QUEUE); retry later",
                                    [(b"retry-after", str(RETRY_AFTER_S).encode())])
        self.admitted += 1
        try:
            await self.app(scope, receive, send)
        finally:
            self.admitted -= 1


def create_app(model_factory: Callable[[Dict[str, Any]], Any] = default_model_factory) -> FastAPI:
    state = ServerState(model_factory)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        cfg = config_from_env()
        if cfg["mesh_shape"] != (1, 1):
            raise RuntimeError(f"TT_MESH_SHAPE={cfg['mesh_shape']} is a multi-chip mesh; {MODEL_NAME} runs on "
                               "exactly one Blackhole chip (mesh_device P150, shape 1x1)")
        state.config, state.ready, state.error = cfg, False, None
        t0 = time.perf_counter()
        try:
            state.model = state.model_factory(cfg)
        except Exception as e:
            state.error = f"{type(e).__name__}: {e}"
            log.exception("startup failed")
            raise
        state.boot_ms = (time.perf_counter() - t0) * 1e3
        state.ready = True
        log.info("%s ready in %.1f s (backend %s, profile %s)", MODEL_NAME, state.boot_ms / 1e3,
                 getattr(state.model, "backend", None), getattr(state.model, "profile", None))
        try:
            yield
        finally:
            state.ready = False
            model, state.model = state.model, None
            if model is not None:
                log.info("Closing the model and the device")
                with state.lock:
                    model.close()

    app = FastAPI(title=MODEL_NAME, version=__version__, lifespan=lifespan,
                  description="TotalSegmentator on one Tenstorrent Blackhole p150. Not an OpenAI-compatible API.")
    app.state.ts = state
    app.add_middleware(BodyLimit, max_bytes=lambda: state.config.get("max_body_bytes") or config_from_env()["max_body_bytes"])
    app.add_middleware(Admission, limit=lambda: state.config.get("max_queue") or config_from_env()["max_queue"])

    def _model_view() -> Dict[str, Any]:
        m = state.model
        backend = m.backend if m else state.config.get("backend")
        profile = m.profile if m else state.config.get("profile")
        return {"backend": backend, "profile": profile if backend == "tt" else None,
                "device": getattr(m, "device_info", None) if m else None}

    # The read-only routes are async so they run on the event loop, never queued behind /predict calls that hold
    # every worker thread while they wait for the device.
    @app.get("/")
    async def root() -> dict:
        return {"model": MODEL_NAME, "routes": ["/health", "/v1/health", "/info", "/v1/models", "/predict"],
                "docs": "/docs"}

    @app.get("/health")
    async def health() -> dict:
        return {"status": state.status(), "model": MODEL_NAME, **_model_view(), "error": state.error}

    @app.get("/v1/health")
    async def v1_health() -> dict:
        return await health()

    @app.get("/v1/models")
    async def v1_models() -> dict:
        return {"object": "list", "data": [{"id": MODEL_NAME,
                                            "object": "model", "owned_by": "1c99"}]}

    @app.get("/info")
    async def info() -> dict:
        m = state.model
        minfo = dict(getattr(m, "info", {}) or {}) if m is not None else {}
        return {"model": MODEL_NAME, "task": TASK, "status": state.status(), **_model_view(),
                "precision": minfo.get("precision"), "hardware": HARDWARE,
                "weights": minfo.get("weights") or {"source": UPSTREAM_RELEASES},
                "mesh_shape": os.environ.get("TT_MESH_SHAPE", "1x1"),
                "variant": minfo.get("variant"), "variants": minfo.get("variants"),
                "warm_variants": minfo.get("warm_variants"),
                "input": {**(minfo.get("input") or {}), "max_body_bytes": state.config.get("max_body_bytes")},
                "output": minfo.get("output"), "warmup_ms": minfo.get("warmup_ms"), "boot_ms": state.boot_ms,
                "source": {"repo": PACKAGE_REPO, "license": "Apache-2.0"}}

    @app.post("/predict")
    def predict(req: PredictRequest) -> dict:
        if not state.ready:
            raise HTTPException(status_code=503, detail="model is still starting" if not state.error
                                else f"model failed to start: {state.error}")
        from tt_totalseg.api import InputError
        t0 = time.perf_counter()
        try:
            raw = base64.b64decode(req.image.data, validate=True)
        except (binascii.Error, ValueError):
            raise HTTPException(status_code=400, detail="image.data is not valid base64") from None
        if not raw:
            raise HTTPException(status_code=400, detail="image.data is empty")
        try:
            img = state.model.prepare(raw, variant=req.variant)
            t1 = time.perf_counter()
            with state.lock:
                t_locked = time.perf_counter()
                out = state.model(img, variant=req.variant)
        except InputError as e:
            raise HTTPException(status_code=400, detail=str(e)) from None
        except Exception as e:  # noqa: BLE001 -- a device or runtime failure
            log.exception("inference failed")
            raise HTTPException(status_code=500, detail=f"inference failed: {type(e).__name__}: {e}") from None
        t2 = time.perf_counter()
        body = out.to_dict(req.return_segmentation)
        bad = _non_finite_path(body)
        if bad is not None:
            raise HTTPException(status_code=500, detail=f"inference failed: non-finite value at {bad}")
        timing = dict(body.get("timing_ms") or {})
        timing.update({"decode": round((t1 - t0) * 1e3, 3), "lock_wait": round((t_locked - t1) * 1e3, 3),
                       "model_call": round((t2 - t_locked) * 1e3, 3),
                       "total": round((time.perf_counter() - t0) * 1e3, 3)})
        body["timing_ms"] = timing
        return body

    return app


app = create_app()
