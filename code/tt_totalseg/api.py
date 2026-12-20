"""Python API: every servable TotalSegmentator variant on one Tenstorrent Blackhole p150.

    from tt_totalseg import TotalSegmentator

    with TotalSegmentator.from_pretrained(device_id=0) as model:     # weights -> device -> warm-up
        out = model("ct.nii.gz")                                      # default variant: total/fast (task 297)
        out_v3 = model("ct.nii.gz", variant="total_v3/fast")
    print(out.to_dict())                                              # the JSON body of POST /predict

Two backends share one host pipeline (`host/variant_pipeline.py`: resampling, nnU-Net preprocessing, sliding
window with Gaussian blending, fold averaging, multi-part combine, resample back): `tt` runs every network tile on
the device (`tt/network.py`), `cpu_fp32` runs the upstream torch module (the reference). The registry
(`variants/registry.json`) is the only place a variant is described; nothing here branches on a task name except
`UNSERVED_TASKS`.
"""
import contextlib
import gzip
import hashlib
import io
import math
import os
import shutil
import tempfile
import threading
import time
import urllib.request
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Union

import numpy as np

from tt_totalseg import PACKAGE_REPO, UPSTREAM_RELEASES, __version__

if TYPE_CHECKING:
    import nibabel as nib

MODEL_NAME = "totalsegmentator-p150"
BACKENDS = ("tt", "cpu_fp32")
# Upstream applies task-specific post-processing to these outputs (totalsegmentator 2.18.0 nnunet.py); this package
# does not, so it refuses them instead of returning a different segmentation.
UNSERVED_TASKS = {"body": "keep-largest-blob and small-blob removal",
                  "vertebrae_pp": "vertebrae post-processing", "vertebrae_pp_refined": "vertebrae body refinement"}

ImageLike = Union[str, Path, bytes, "nib.Nifti1Image", tuple]

# Request limits, all checked from the NIfTI header before any voxel is read or resampled. Upstream nnunet.py
# splits an image above 512*512*900 voxels after resampling into three; this package does not, so that is its
# resampled voxel cap. The image as sent is read whole as float64 (8 bytes a voxel) before resampling, as upstream.
MAX_NIFTI_MB = 2048            # decompressed .nii bytes; $TOTALSEG_MAX_NIFTI_MB
MAX_VOXELS = 512 * 512 * 900   # resampled voxel count; $TOTALSEG_MAX_VOXELS
MAX_INPUT_VOXELS = 512 * 512 * 2048  # voxel count as sent, about 4.3 GB as float64; $TOTALSEG_MAX_INPUT_VOXELS
SPACING_MM = (0.05, 50.0)      # accepted header voxel spacing
DOWNLOAD_TIMEOUT_S = 60        # per socket read of an upstream release download; $TOTALSEG_DOWNLOAD_TIMEOUT_S


class InputError(ValueError):
    """A request the package refuses: unreadable image, wrong rank, unknown or unserved variant (HTTP 400)."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _env(name: str) -> Optional[str]:
    v = os.environ.get(name)
    return v.strip() if v and v.strip() else None


# ------------------------------------------------------------------------------------------------- weights

class WeightStore:
    """Resolves every model part to an extracted nnU-Net model folder and checks each checkpoint's sha256 against
    the registry before it is loaded.

    Sources, in order: an explicit local weights root (the layout `fetch_variant_weights.py` writes: v2 folders at
    the root, v1 folders under `v1/`), else the part's zip on the TotalSegmentator authors' GitHub weight releases
    (the URL the registry pins). Nothing is re-hosted. Every downloaded zip is checked against the registry's zip
    sha256 before it is unpacked.
    A zip is unpacked into a temporary directory and moved into place, so an interrupted unpack leaves no partial
    checkpoint; a cached checkpoint whose sha256 does not match is fetched once more before the store gives up.
    """

    def __init__(self, weights_dir: Optional[Path], cache_dir: Optional[Path] = None):
        self.local = weights_dir is not None
        self.root = Path(weights_dir) if weights_dir is not None else (
            Path(cache_dir) if cache_dir else Path(_env("TOTALSEG_CACHE") or Path.home() / ".cache" / "tt_totalseg")) / "weights"
        self._checked: set = set()
        self._part_locks: Dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    @property
    def description(self) -> dict:
        return {"source": "local directory" if self.local else UPSTREAM_RELEASES}

    def ensure(self, part) -> None:
        """Fetch (if needed) and sha-check one part. A part already checked in this process returns at once; the first
        ensure() of any other part takes the cache-wide file lock, so it waits for a download in progress."""
        if part.key in self._checked:
            return
        with self._guard:
            lock = self._part_locks.setdefault(part.key, threading.Lock())
        with lock, self._file_lock():
            if part.key in self._checked:
                return
            bad = self._bad_checkpoints(part)
            if bad and self.local:
                path, got = bad[0]
                if got is None:
                    raise FileNotFoundError(f"{part.key}: {self.root / path} not found under the local weights directory")
                raise RuntimeError(f"{part.key}: checkpoint {path} sha256 {got} != registry")
            if bad:
                self._fetch(part)
                bad = self._bad_checkpoints(part)
                if bad:
                    path, got = bad[0]
                    raise RuntimeError(f"{part.key}: checkpoint {path} sha256 {got} != registry after a fresh fetch")
            self._checked.add(part.key)

    def _bad_checkpoints(self, part) -> list:
        """(path, sha256 or None when missing) of every checkpoint that does not match the registry."""
        out = []
        for c in part.checkpoints:
            f = self.root / c.path
            got = _sha256_file(f) if f.is_file() else None
            if got != c.sha256:
                out.append((c.path, got))
        return out

    @contextlib.contextmanager
    def _file_lock(self):
        """Serializes fetch and unpack across processes that share the cache (a second server, a test run)."""
        if self.local:
            yield
            return
        import fcntl
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.root / ".lock", "w") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def _fetch(self, part) -> None:
        w = part.raw["weights"]
        name = w["url"].rsplit("/", 1)[-1]
        zip_path = self.root.parent / "zips" / name
        if not zip_path.is_file() or _sha256_file(zip_path) != part.zip_sha256:
            zip_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = zip_path.with_suffix(".part")
            timeout = _limit("TOTALSEG_DOWNLOAD_TIMEOUT_S", DOWNLOAD_TIMEOUT_S)
            with urllib.request.urlopen(w["url"], timeout=timeout) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            os.replace(tmp, zip_path)
        got = _sha256_file(zip_path)
        if got != part.zip_sha256:
            raise RuntimeError(f"{part.key}: {name} sha256 {got} != registry {part.zip_sha256}; refusing to unpack")
        dest = self.root / ("v1" if part.is_v1 else "")
        dest.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=".unzip-", dir=self.root))
        try:
            with zipfile.ZipFile(zip_path) as z:
                z.extractall(tmp)
            for entry in tmp.iterdir():
                target = dest / entry.name
                if target.is_dir():
                    shutil.rmtree(target)
                os.replace(entry, target)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------------------------------------- output

@dataclass
class SegmentationOutput:
    """One label map in the geometry of the input image (uint8, x/y/z as stored in the input NIfTI)."""

    variant: str
    labels: np.ndarray
    affine: np.ndarray
    class_names: Dict[int, str]
    parts: List[dict]
    network_input_shapes: Dict[str, list]
    backend: str
    profile: Optional[str]
    timing_ms: Dict[str, float] = field(default_factory=dict)

    def voxel_counts(self) -> Dict[str, int]:
        idx, n = np.unique(self.labels, return_counts=True)
        return {self.class_names.get(int(i), str(int(i))): int(c) for i, c in zip(idx, n) if i != 0}

    def nifti(self):
        import nibabel as nib
        return nib.Nifti1Image(self.labels, self.affine)

    def nifti_gz_bytes(self) -> bytes:
        return gzip.compress(self.nifti().to_bytes(), mtime=0)

    def save(self, path: Union[str, Path]) -> Path:
        path = Path(path)
        path.write_bytes(self.nifti_gz_bytes() if path.name.endswith(".gz") else self.nifti().to_bytes())
        return path

    def to_dict(self, include_segmentation: bool = True) -> dict:
        import base64
        counts = self.voxel_counts()
        out = {"model": MODEL_NAME, "variant": self.variant, "backend": self.backend, "profile": self.profile,
               "shape": list(self.labels.shape), "affine": np.round(self.affine, 6).tolist(),
               "label_image_sha256": hashlib.sha256(np.ascontiguousarray(self.labels).tobytes()).hexdigest(),
               "n_labels": len(counts), "voxel_counts": counts, "parts": self.parts,
               "network_input_shapes": self.network_input_shapes}
        if include_segmentation:
            out["segmentation"] = {"format": "nifti", "encoding": "gzip+base64",
                                   "data": base64.b64encode(self.nifti_gz_bytes()).decode("ascii")}
        out["timing_ms"] = dict(self.timing_ms)
        return out


def _limit(name: str, default: float) -> float:
    v = _env(name)
    return float(v) if v else default


def _gunzip_capped(raw: bytes) -> bytes:
    cap = int(_limit("TOTALSEG_MAX_NIFTI_MB", MAX_NIFTI_MB) * (1 << 20))
    out = gzip.GzipFile(fileobj=io.BytesIO(raw)).read(cap + 1)
    if len(out) > cap:
        raise InputError(f"the .nii.gz decompresses to more than {cap >> 20} MB (TOTALSEG_MAX_NIFTI_MB)")
    return out


def check_volume(img, variant) -> None:
    """Refuse, from the header alone, a spacing, an orientation or a size this package will not resample or segment.
    The pipeline resamples with the spacing of the affine (sform/qform), not pixdim, so the size check uses the
    affine's; both must be in range. The size follows the pipeline: the canonical reorientation, then each resample
    rounding every axis to a whole voxel count (ndimage.zoom, nnU-Net compute_new_shape). nnU-Net reads its spacing
    back from a float32 header, so a .5 tie at the network step can go either way there; it is counted rounded up."""
    import nibabel as nib
    shape = tuple(int(s) for s in img.shape[:3])
    pixdim = tuple(float(z) for z in img.header.get_zooms()[:3])
    zooms = tuple(float(z) for z in nib.affines.voxel_sizes(img.affine)[:3])
    lo, hi = SPACING_MM
    for name, zs in (("voxel spacing", pixdim), ("voxel spacing from the affine", zooms)):
        if not all(math.isfinite(z) and lo <= z <= hi for z in zs):
            raise InputError(f"{name} {zs} mm is outside {lo}-{hi} mm")
    ornt = nib.io_orientation(img.affine)
    spatial = np.asarray(img.affine, dtype=np.float64)[:3, :3]
    if np.isnan(ornt).any() or abs(np.linalg.det(spatial)) < 1e-3 * math.prod(zooms):
        raise InputError("the affine has no orientation (its spatial columns are not independent)")
    n_in, in_cap = math.prod(shape), int(_limit("TOTALSEG_MAX_INPUT_VOXELS", MAX_INPUT_VOXELS))
    if n_in > in_cap:
        raise InputError(f"the image has {n_in} voxels; the limit is {in_cap} (TOTALSEG_MAX_INPUT_VOXELS)")
    cap = int(_limit("TOTALSEG_MAX_VOXELS", MAX_VOXELS))
    can = [(0, 0.0)] * 3
    for j, (axis, _) in enumerate(ornt):
        can[int(axis)] = (shape[j], zooms[j])

    def resampled(axes, target, tie_up=False):
        out = [(math.floor(n * z / t * (1 + 1e-6) + 0.5) if tie_up else round(n * z / t), t)
               for (n, z), t in zip(axes, target)]
        if any(n == 0 for n, _ in out):
            raise InputError(f"an axis of the image would have 0 voxels after resampling to {tuple(target)} mm "
                             f"(shape {shape}, spacing {zooms} mm)")
        return out

    xyz, steps = can, []
    if variant.resample_mm_xyz:
        xyz = resampled(can, variant.resample_mm_xyz)
        steps.append(xyz)
    steps += [resampled(xyz[::-1], p.spacing_zyx, tie_up=True) for p in variant.parts]
    n_out = max(math.prod(n for n, _ in axes) for axes in steps)
    if n_out > cap:
        raise InputError(f"the image would have {n_out} voxels after resampling to the network spacing; "
                         f"the limit is {cap} (TOTALSEG_MAX_VOXELS)")


def prepare_image(image: ImageLike, variant):
    """load_image, check_volume against `variant`, then read the voxels: every refusal a request can earn before the
    device. The header checks run first, so a header that announces a huge volume is refused before any read."""
    import nibabel as nib
    img = load_image(image)
    check_volume(img, variant)
    try:
        data = np.asanyarray(img.dataobj)
    except Exception as e:  # noqa: BLE001 -- a truncated .nii fails here, not at header parse
        raise InputError(f"cannot read the image data: {type(e).__name__}: {e}") from None
    return nib.Nifti1Image(data, img.affine, img.header)


def load_image(image: ImageLike):
    """Path, NIfTI bytes (.nii or .nii.gz), a nibabel image, or (array, 4x4 affine) -> a 3D nibabel image."""
    import nibabel as nib
    try:
        if isinstance(image, (str, Path)):
            img = nib.load(str(image))
        elif isinstance(image, (bytes, bytearray)):
            raw = bytes(image)
            if raw[:2] == b"\x1f\x8b":
                raw = _gunzip_capped(raw)
            img = nib.Nifti1Image.from_bytes(raw)
        elif isinstance(image, tuple) and len(image) == 2:
            img = nib.Nifti1Image(np.asarray(image[0]), np.asarray(image[1], dtype=np.float64))
        elif hasattr(image, "affine") and hasattr(image, "get_fdata"):
            img = image
        else:
            raise InputError(f"unsupported image type {type(image).__name__}; give a NIfTI path, NIfTI bytes, a "
                             "nibabel image or (array, affine)")
    except InputError:
        raise
    except Exception as e:  # noqa: BLE001 -- nibabel raises many types for a corrupt file
        raise InputError(f"cannot read the image as NIfTI: {type(e).__name__}: {e}") from None
    if len(img.shape) != 3:
        raise InputError(f"expected a 3D image, got shape {tuple(img.shape)}")
    dt = np.dtype(img.get_data_dtype())
    if dt.names or dt.kind not in "biuf":
        raise InputError(f"voxel data type {dt} is not a scalar intensity (RGB or structured NIfTI)")
    if min(img.shape) < 1 or not np.all(np.isfinite(img.affine)):
        raise InputError("the image has an empty axis or a non-finite affine")
    return img


# ------------------------------------------------------------------------------------------------- model

class TotalSegmentator:
    MODEL_NAME = MODEL_NAME
    ENV_PREFIX = "TOTALSEG"
    DEFAULT_VARIANT = "total/fast"
    PACKAGE_REPO = PACKAGE_REPO

    def __init__(self, registry, store: WeightStore, backend: str, profile: Optional[str], device_id: int,
                 variant: str):
        self.registry, self.store, self.backend, self.profile = registry, store, backend, profile
        self.device_id, self.default_variant = device_id, variant
        self._runtimes: Dict[str, object] = {}
        self._device = None
        self.warmup_ms: Optional[float] = None

    # ---------------------------------------------------------------------------------------------- loading
    @classmethod
    def from_pretrained(cls, *, profile: Optional[str] = None, backend: Optional[str] = None, device_id: Optional[int] = None,
                        weights_dir: Optional[Union[str, Path]] = None, variant: Optional[str] = None,
                        preload: Optional[Sequence[str]] = None, warmup: Optional[bool] = None) -> "TotalSegmentator":
        """Resolve weights, open the device (tt), build every preloaded variant and warm it up.

        Defaults: profile $TOTALSEG_PROFILE then the package default; backend $TOTALSEG_BACKEND then `tt`;
        device $TT_DEVICE_ID then 0; weights `weights_dir`, then $TOTALSEG_WEIGHTS_DIR, then the upstream
        TotalSegmentator release zips (cached under $TOTALSEG_CACHE, else ~/.cache/tt_totalseg); variant
        $TOTALSEG_VARIANT then `total/fast`; preload $TOTALSEG_PRELOAD (comma list) then the variant;
        warm-up $TOTALSEG_WARMUP (1/0) then on."""
        from tt_totalseg.tt.profiles import DEFAULT_PROFILE, PROFILES
        from tt_totalseg.variants.registry import REGISTRY_JSON, Registry
        import json

        backend = backend or _env("TOTALSEG_BACKEND") or "tt"
        if backend not in BACKENDS:
            raise ValueError(f"backend {backend!r} is not one of {BACKENDS}")
        profile = profile or _env("TOTALSEG_PROFILE") or DEFAULT_PROFILE
        if profile not in PROFILES:
            raise ValueError(f"profile {profile!r} is not one of {sorted(PROFILES)}")
        device_id = int(device_id if device_id is not None else (_env("TT_DEVICE_ID") or 0))
        weights_dir = weights_dir or _env("TOTALSEG_WEIGHTS_DIR")
        variant = variant or _env("TOTALSEG_VARIANT") or cls.DEFAULT_VARIANT
        if preload is None:
            env_pre = _env("TOTALSEG_PRELOAD")
            preload = [p.strip() for p in env_pre.split(",") if p.strip()] if env_pre else [variant]
        if warmup is None:
            warmup = (_env("TOTALSEG_WARMUP") or "1") not in ("0", "false", "no")

        data = json.loads(REGISTRY_JSON.read_text())
        store = WeightStore(Path(weights_dir) if weights_dir else None)
        registry = Registry(data, store.root)
        model = cls(registry, store, backend, profile, device_id, variant)
        for name in dict.fromkeys([variant, *preload]):
            model._check_servable(name)
        print(f"Loading weights: {', '.join(dict.fromkeys([variant, *preload]))} ({store.description['source']})",
              flush=True)
        for name in dict.fromkeys([variant, *preload]):
            for part in registry.variant(name).parts:
                store.ensure(part)
        if backend == "tt":
            from tt_totalseg.tt import device_info, open_device, resolve_dispatch
            print(f"Opening device {device_id} ({resolve_dispatch()} dispatch)", flush=True)
            model._device = open_device(device_id)
        try:
            if model._device is not None:
                print(f"Device open: {device_info()}", flush=True)
            for name in dict.fromkeys([variant, *preload]):
                model._runtime(name)
            if warmup:
                model._warm_up([variant, *preload])
        except BaseException:   # KeyboardInterrupt and SystemExit too: never leave the chip held
            model.close()
            raise
        print("Warmup complete", flush=True)
        return model

    def _check_servable(self, name: str) -> None:
        reason = serve_refusal(self.registry, name)
        if reason:
            raise InputError(reason)

    def _forward_factory(self, part):
        if self.backend == "cpu_fp32":
            return None
        from tt_totalseg.tt.network import TtUNet, tile_io
        block = {"network_class_name": part.network_class_name, "arch_kwargs": part.arch_kwargs,
                 "_kw_requires_import": list(part.arch_kwargs_req_import)}
        io = tile_io()

        def factory(net):
            tt_net = TtUNet.from_block(block, net.state_dict(), self._device, self.profile)

            def forward(x):
                return tt_net.tile_forward(x.float(), io)
            forward.net, forward.tile_io = tt_net, io
            return forward
        return factory

    def _runtime(self, name: str):
        if name not in self._runtimes:
            from tt_totalseg.host.variant_pipeline import load_part
            v = self.registry.variant(name)
            rts = []
            for part in v.parts:
                self.store.ensure(part)
                rts.append(load_part(self.registry, part, self._forward_factory(part)))
            self._runtimes[name] = rts
        return self._runtimes[name]

    def _warm_up(self, names: Sequence[str]) -> None:
        """One zero tile through every network of the preloaded variants: compiles the device programs and uploads
        the weights before the first request."""
        import torch
        t0 = time.perf_counter()
        for name in dict.fromkeys(names):
            for rt in self._runtime(name):
                print(f"Warming up: {rt.part.key}", flush=True)
                x = torch.zeros(1, rt.part.num_input_channels, *rt.part.patch_size)
                for fwd in rt.forwards:
                    fwd(x)
        self.warmup_ms = (time.perf_counter() - t0) * 1e3

    # ---------------------------------------------------------------------------------------------- calling
    def prepare(self, image: ImageLike, variant: Optional[str] = None):
        """Every input check of __call__, then the variant's weights (downloaded on first use), without the device: the
        server runs this before it takes the device lock, so a download never holds the chip."""
        name = variant or self.default_variant
        self._check_servable(name)
        v = self.registry.variant(name)
        img = prepare_image(image, v)
        for part in v.parts:
            self.store.ensure(part)
        return img

    def __call__(self, image: ImageLike, variant: Optional[str] = None) -> SegmentationOutput:
        import torch
        from tt_totalseg.host.variant_pipeline import segment_variant
        name = variant or self.default_variant
        self._check_servable(name)
        t0 = time.perf_counter()
        v = self.registry.variant(name)
        img = prepare_image(image, v)
        rts = self._runtime(name)
        t1 = time.perf_counter()
        with torch.inference_mode():
            try:
                res = segment_variant(img, v, rts)
            except NotImplementedError as e:
                raise InputError(str(e)) from None
        labels = np.asanyarray(res.seg.dataobj).astype(np.uint8)
        timing = {"load": (t1 - t0) * 1e3, **{k: s * 1e3 for k, s in res.timings_s.items()},
                  "call": (time.perf_counter() - t0) * 1e3}
        parts = [{"key": p.key, "task_id": p.task_id, "checkpoint_sha256": [c.sha256 for c in p.checkpoints]}
                 for p in v.parts]
        return SegmentationOutput(name, labels, np.asarray(res.seg.affine, dtype=np.float64), dict(v.output_classes),
                                  parts, res.network_input_shapes, self.backend,
                                  self.profile if self.backend == "tt" else None,
                                  {k: round(t, 3) for k, t in timing.items()})

    # ---------------------------------------------------------------------------------------------- lifetime
    def close(self) -> None:
        self._runtimes.clear()
        if self._device is not None:
            from tt_totalseg.tt import close_device
            self._device = None
            close_device()

    def __enter__(self) -> "TotalSegmentator":
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False

    @property
    def servable_variants(self) -> List[str]:
        return [n for n in self.registry.variants if not serve_refusal(self.registry, n)]

    @property
    def info(self) -> dict:
        from tt_totalseg.tt.profiles import get_profile
        v = self.registry.variant(self.default_variant)
        return {"weights": self.store.description, "variant": self.default_variant,
                "warm_variants": list(self._runtimes), "variants": self.servable_variants,
                "precision": asdict(get_profile(self.profile)) if self.backend == "tt" else "fp32 (CPU reference)",
                "input": {"kind": "3D NIfTI (CT, or MR for *_mr variants)", "batch_size": 1,
                          "modality_of_default_variant": v.modality},
                "output": {"kind": "uint8 label map in the input geometry", "classes": len(v.output_classes)},
                "warmup_ms": self.warmup_ms, "version": __version__}

    @property
    def device_info(self) -> Optional[dict]:
        if self.backend != "tt":
            return {"backend": "cpu_fp32", "device": "cpu"}
        from tt_totalseg.tt import DEVICE_PARAMS, device_info
        opened = device_info() if self._device is not None else {}
        return {"backend": "tt", "device_id": self.device_id, "dispatch": opened.get("dispatch"),
                "grid": opened.get("grid"), "l1_small_size": DEVICE_PARAMS["l1_small_size"],
                "open": self._device is not None}


def serve_refusal(registry, name: str) -> Optional[str]:
    """Why this package does not serve a variant name, or None when it does."""
    if name not in registry.variants:
        excluded = {e["task"]: e["reason"] for e in registry.excluded}
        task = name.split("/")[0].split(":")[0]
        if task in excluded:
            return f"variant {name!r} is not available: {excluded[task]}"
        return f"unknown variant {name!r}; GET /info lists the served variants"
    v = registry.variant(name)
    if v.crop:
        return (f"variant {name!r} needs the upstream crop cascade (a first model finds the region of "
                f"{', '.join(v.crop)}), which this package does not run")
    if v.task in UNSERVED_TASKS:
        return f"variant {name!r} needs upstream task-specific post-processing ({UNSERVED_TASKS[v.task]}), which this package does not run"
    if v.license.upper().startswith("CC-BY-NC") and (_env("TOTALSEG_ALLOW_NONCOMMERCIAL") or "0") not in ("1", "true", "yes"):
        return (f"variant {name!r} has {v.license.split()[0]} weights (non-commercial use only); the server operator "
                "enables it with TOTALSEG_ALLOW_NONCOMMERCIAL=1")
    return None
