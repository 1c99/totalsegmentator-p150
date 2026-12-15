"""Hostile NIfTI inputs are refused from the header, before any voxel is read or resampled (no weights, no device)."""
import gzip
import math
import struct

import nibabel as nib
import numpy as np
import pytest

from tt_totalseg.api import InputError, prepare_image
from tt_totalseg.variants.registry import load_registry


@pytest.fixture(scope="module")
def reg():
    return load_registry()


def _nifti(shape=(4, 4, 4), zooms=(1.5, 1.5, 1.5), dtype=np.int16, gz=True) -> bytes:
    img = nib.Nifti1Image(np.zeros(shape, dtype), np.diag([*zooms, 1.0]))
    raw = img.to_bytes()
    return gzip.compress(raw, mtime=0) if gz else raw


def _with_header_zooms(zooms) -> bytes:
    """A 4^3 image whose header pixdim says `zooms` (nibabel itself maps a 0 pixdim to 1)."""
    raw = bytearray(nib.Nifti1Image(np.zeros((4, 4, 4), np.int16), np.eye(4)).to_bytes())
    struct.pack_into("<3f", raw, 80, *zooms)
    return bytes(raw)


def test_ordinary_small_ct_is_accepted(reg):
    img = prepare_image(_nifti((40, 30, 20)), reg.variant("total/fast"))
    assert img.shape == (40, 30, 20)


@pytest.mark.parametrize("variant", ["total/fast", "total/default"])
def test_header_spacing_that_resamples_to_a_huge_volume_is_refused(reg, variant):
    # 64^3 voxels at 40 mm (a 300-byte .nii.gz): 853^3 at 3 mm, 1707^3 at 1.5 mm after resampling
    raw = _nifti((64, 64, 64), (40.0, 40.0, 40.0))
    assert len(raw) < 2000
    with pytest.raises(InputError, match="voxels after resampling"):
        prepare_image(raw, reg.variant(variant))


@pytest.mark.parametrize("zooms", [(1.0, 1.0, float("nan")), (1.0, 1.0, 1e-6), (1.0, 500.0, 1.0)])
def test_implausible_voxel_spacing_is_refused(reg, zooms):
    with pytest.raises(InputError, match="voxel spacing"):
        prepare_image(_with_header_zooms(zooms), reg.variant("total/fast"))


def test_header_shape_above_the_voxel_cap_is_refused_without_reading_data(reg):
    hdr = nib.Nifti1Header()
    hdr.set_data_dtype(np.int16)
    hdr.set_data_shape((4000, 4000, 4000))
    hdr.set_zooms((0.1, 0.1, 0.1))
    hdr["vox_offset"] = 352
    raw = hdr.binaryblock + b"\0" * 64          # 128 GB of int16 announced, 64 bytes sent
    with pytest.raises(InputError, match="voxels"):
        prepare_image(raw, reg.variant("total/fast"))


def test_gzip_bomb_is_refused_at_the_decompressed_cap(reg, monkeypatch):
    monkeypatch.setenv("TOTALSEG_MAX_NIFTI_MB", "1")
    bomb = gzip.compress(b"\0" * (4 << 20), mtime=0)
    assert len(bomb) < 10_000
    with pytest.raises(InputError, match="decompress"):
        prepare_image(bomb, reg.variant("total/fast"))


def test_resampled_voxel_cap_is_configurable(reg, monkeypatch):
    monkeypatch.setenv("TOTALSEG_MAX_VOXELS", "2000")
    prepare_image(_nifti((10, 10, 10), (3.0, 3.0, 3.0)), reg.variant("total/fast"))
    with pytest.raises(InputError, match="voxels after resampling"):
        prepare_image(_nifti((10, 10, 10), (6.0, 6.0, 6.0)), reg.variant("total/fast"))


def test_truncated_raw_nii_is_a_400(reg):
    raw = _nifti((40, 30, 20), gz=False)
    with pytest.raises(InputError, match="cannot read"):
        prepare_image(raw[:len(raw) // 2], reg.variant("total/fast"))


def test_rgb_nifti_is_a_400(reg):
    rgb = np.zeros((8, 8, 8), dtype=[("R", "u1"), ("G", "u1"), ("B", "u1")])
    raw = nib.Nifti1Image(rgb, np.eye(4)).to_bytes()
    with pytest.raises(InputError, match="RGB|structured|data type"):
        prepare_image(raw, reg.variant("total/fast"))


def test_input_above_the_resampled_cap_runs_when_it_resamples_under_it(reg, monkeypatch):
    # a 512 x 512 x 1000 whole-body CT at 0.8 x 0.8 x 1 mm on total/fast, scaled down: more voxels as sent than
    # TOTALSEG_MAX_VOXELS, far fewer at the 3 mm network spacing
    monkeypatch.setenv("TOTALSEG_MAX_VOXELS", "2000")
    img = prepare_image(_nifti((20, 20, 20), (1.0, 1.0, 1.0)), reg.variant("total/fast"))
    assert img.shape == (20, 20, 20)


def test_input_voxel_cap_is_configurable(reg, monkeypatch):
    monkeypatch.setenv("TOTALSEG_MAX_INPUT_VOXELS", "7999")
    with pytest.raises(InputError, match="TOTALSEG_MAX_INPUT_VOXELS"):
        prepare_image(_nifti((20, 20, 20), (1.0, 1.0, 1.0)), reg.variant("total/fast"))


def _pixdim_disagrees_with_sform(shape=(16, 16, 16), sform_mm=200.0) -> bytes:
    """pixdim says 1 mm, the sform says `sform_mm`: the pipeline resamples from the affine, so the sform spacing is
    the one that is used."""
    aff = np.diag([sform_mm, sform_mm, sform_mm, 1.0])
    img = nib.Nifti1Image(np.zeros(shape, np.int16), aff)
    img.header.set_qform(None, code=0)
    img.set_sform(aff, code=1)
    img.header["pixdim"][1:4] = 1.0
    return gzip.compress(img.to_bytes(), mtime=0)


def test_spacing_is_read_from_the_affine_the_pipeline_resamples_with(reg):
    # 95 bytes: 16^3 voxels, pixdim 1 mm, sform 200 mm -> 1067^3 = 1.2 G voxels at 3 mm
    raw = _pixdim_disagrees_with_sform()
    assert len(raw) < 200
    hdr = nib.Nifti1Image.from_bytes(gzip.decompress(raw))
    assert hdr.header.get_zooms()[:3] == (1.0, 1.0, 1.0)
    assert tuple(nib.affines.voxel_sizes(hdr.affine)) == (200.0, 200.0, 200.0)
    with pytest.raises(InputError, match="voxel spacing|voxels after resampling"):
        prepare_image(raw, reg.variant("total/fast"))


def test_affine_spacing_inside_the_range_but_huge_after_resampling_is_refused(reg):
    # pixdim 1 mm, sform 40 mm (inside the spacing range): 64^3 -> 853^3 = 620 M voxels at 3 mm
    raw = _pixdim_disagrees_with_sform((64, 64, 64), 40.0)
    with pytest.raises(InputError, match="voxels after resampling"):
        prepare_image(raw, reg.variant("total/fast"))


def _resampled_shape(img, variant):
    from totalsegmentator.alignment import as_closest_canonical
    from totalsegmentator.resampling import change_spacing
    can = as_closest_canonical(nib.Nifti1Image(np.asanyarray(img.dataobj), img.affine))
    return change_spacing(can, list(variant.resample_mm_xyz), order=0, nr_cpus=1).shape


def test_resampled_voxel_cap_counts_the_rounded_shape_the_pipeline_makes(reg, monkeypatch):
    # 1.53 mm on a 3 mm network: zoom 0.51 rounds that axis up to 1 voxel, so the 50 mm axes alone set the count
    v = reg.variant("total/fast")
    src = (np.zeros((1, 100, 100), np.int16), np.diag([1.53, 50.0, 50.0, 1.0]))
    made = math.prod(_resampled_shape(nib.Nifti1Image(*src), v))
    assert made == 1667 * 1667
    monkeypatch.setenv("TOTALSEG_MAX_VOXELS", str(made))
    prepare_image(src, v)
    monkeypatch.setenv("TOTALSEG_MAX_VOXELS", str(made - 1))
    with pytest.raises(InputError, match="voxels after resampling"):
        prepare_image(src, v)


def test_resampled_voxel_cap_follows_the_axes_through_the_canonical_reorientation(reg, monkeypatch):
    # axes swapped in the affine: the 1.53 mm axis is the second array axis, canonical x
    v = reg.variant("total/fast")
    aff = np.array([[0, 50.0, 0, 0], [1.53, 0, 0, 0], [0, 0, 50.0, 0], [0, 0, 0, 1]])
    src = (np.zeros((100, 1, 100), np.int16), aff)
    made = math.prod(_resampled_shape(nib.Nifti1Image(*src), v))
    monkeypatch.setenv("TOTALSEG_MAX_VOXELS", str(made - 1))
    with pytest.raises(InputError, match="voxels after resampling"):
        prepare_image(src, v)
    monkeypatch.setenv("TOTALSEG_MAX_VOXELS", str(made))
    prepare_image(src, v)


@pytest.mark.parametrize("spatial", [
    [[1.0, 0, 0], [0, 1, 1], [0, 0, 0]],     # two columns point the same way: io_orientation has no answer
    [[2.0, -1, -1], [-1, 2, -1], [-1, -1, 2]],  # det 0, yet io_orientation returns the identity orientation
])
def test_rank_deficient_affine_is_a_400_before_the_device(reg, spatial):
    aff = np.eye(4)
    aff[:3, :3] = spatial
    with pytest.raises(InputError, match="affine"):
        prepare_image((np.zeros((4, 4, 4), np.int16), aff), reg.variant("total/fast"))


@pytest.mark.parametrize("variant", ["total/fast", "total/fastest"])
def test_axis_that_resamples_to_zero_voxels_is_a_400(reg, variant):
    # one 1 mm slice: ndimage.zoom makes that axis 0 voxels at 3 mm or 6 mm, which nnU-Net cannot read
    with pytest.raises(InputError, match="0 voxels"):
        prepare_image((np.zeros((128, 128, 1), np.int16), np.eye(4)), reg.variant(variant))


def _largest_resampled_voxels(img, variant):
    """The largest image the host pipeline makes for `img` (the resample, then each network input), as it runs."""
    from nnunetv2.preprocessing.resampling.default_resampling import compute_new_shape
    from tt_totalseg.host.pipeline import _nifti_roundtrip, _read_like_nnunet
    from totalsegmentator.alignment import as_closest_canonical
    from totalsegmentator.resampling import change_spacing
    rsp = change_spacing(as_closest_canonical(img), list(variant.resample_mm_xyz), order=0, nr_cpus=1)
    data, props = _read_like_nnunet(_nifti_roundtrip(rsp))
    shapes = [rsp.shape] + [compute_new_shape(data.shape[1:], props["spacing"], p.spacing_zyx) for p in variant.parts]
    return max(math.prod(int(n) for n in s) for s in shapes)


def test_network_step_rounding_counts_the_float32_spacing_the_pipeline_reads(reg, monkeypatch):
    # rotated affine: the resampled header reads 1.5000001 mm, so 69 x 1.5000001 / 3 = 34.5000003 rounds up to 35,
    # where the exact 1.5 mm target gives a .5 tie that rounds down to 34
    v = reg.variant("body_mr/default")
    aff = np.eye(4)
    aff[:3, :3] = [[3.7884421179938705, -0.6551746249034313, -2.211705351355061],
                   [-3.223391536300922, -1.1387789386611498, -1.0283978222964996],
                   [-1.5156767417241297, 0.7842300513373242, -3.3410744718327345]]
    src = (np.zeros((30, 3, 25), np.float32), aff)
    made = _largest_resampled_voxels(nib.Nifti1Image(*src), v)
    assert made == 35 * 4 * 158
    monkeypatch.setenv("TOTALSEG_MAX_VOXELS", str(made - 1))
    with pytest.raises(InputError, match="voxels after resampling"):
        prepare_image(src, v)
    monkeypatch.setenv("TOTALSEG_MAX_VOXELS", str(made))
    prepare_image(src, v)
