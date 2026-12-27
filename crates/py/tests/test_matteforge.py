"""Tests of the Python binding. Run after `maturin develop`: pytest crates/py/tests

Engine tests need a model and skip themselves without one:
MATTEFORGE_MODEL (default: models/BiRefNet_lite-512.onnx, the fast export).
"""

import os
import sys
import sysconfig
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

import matteforge as mf

ROOT = Path(__file__).resolve().parents[3]
MODEL = Path(os.environ.get("MATTEFORGE_MODEL", ROOT / "models" / "BiRefNet_lite-512.onnx"))


def image(h=120, w=160, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def alpha(h=120, w=160):
    y, x = np.mgrid[0:h, 0:w]
    return ((x * 5 + y * 3) % 256).astype(np.uint8)


def test_contiguous_input_is_borrowed_and_others_are_copied():
    img = image()
    assert mf._native._input_address(img) == img.ctypes.data
    assert mf._native._input_address(img[:, ::2]) != img.ctypes.data
    # Fortran order is contiguous too, but not row-major: it must be copied, not borrowed
    f = np.asfortranarray(img)
    assert mf._native._input_address(f) != f.ctypes.data


def test_output_uses_rust_memory():
    out = mf.compose(image(), alpha())
    assert not out.flags.owndata and type(out.base).__name__ == "PySliceContainer"
    assert out.flags.c_contiguous and out.dtype == np.uint8


def test_any_layout_gives_the_same_result():
    img, a = image(), alpha()
    want = mf.compose(img, a)
    fortran = np.asfortranarray(img)
    rgba = np.dstack([img, np.full(img.shape[:2], 7, np.uint8)])
    flipped = np.ascontiguousarray(img[::-1])[::-1]  # negative strides
    for variant in (fortran, rgba, flipped):
        assert np.array_equal(mf.compose(variant, a), want)
    assert np.array_equal(mf.compose(img, np.asfortranarray(a)), want)


def test_compose_matches_numpy_formula():
    img, a = image(), alpha()
    rgba = mf.compose(img, a)
    assert np.array_equal(rgba[..., :3], img) and np.array_equal(rgba[..., 3], a)
    over = mf.compose(img, a, "#1e90ff").astype(np.int32)
    af = a[..., None].astype(np.float64) / 255
    want = img * af + np.array([0x1E, 0x90, 0xFF]) * (1 - af)
    assert np.abs(over - want).max() <= 1


def test_resize_shape_and_constant_image():
    flat = np.full((300, 401, 3), (10, 200, 30), np.uint8)
    out = mf.resize(flat, 64, 50)
    assert out.shape == (50, 64, 3)
    assert (out == (10, 200, 30)).all()


def test_upscale_alpha_snaps_extremes():
    m = np.array([[0, 8, 9, 128, 246, 247, 255]], np.uint8)
    out = mf.upscale_alpha(m, 7, 1)
    assert out[0, 0] == 0 and out[0, 1] == 0 and out[0, 5] == 255 and out[0, 6] == 255
    assert 0 < out[0, 2] < out[0, 3] < out[0, 4] < 255
    assert mf.upscale_alpha(m, 70, 10).shape == (10, 70)


def test_decontaminate_keeps_solid_subject():
    img = image()
    a = np.full(img.shape[:2], 255, np.uint8)
    out = mf.decontaminate(img, a)
    assert np.abs(out.astype(int) - img).max() <= 1


def test_postprocess_equals_the_separate_steps():
    img = image()
    small = alpha(32, 32)
    a = mf.upscale_alpha(small, img.shape[1], img.shape[0])
    no_dec = mf.postprocess(img, small, decontaminate=False)
    assert np.array_equal(no_dec, mf.compose(img, a))
    dec = mf.postprocess(img, small, "white")
    assert np.array_equal(dec, mf.compose(mf.decontaminate(img, a), a, "white"))


def _srgb_to_linear(v):
    v = np.asarray(v, np.float64) / 255
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(v):
    return np.rint(np.where(v <= 0.0031308, v * 12.92, 1.055 * np.clip(v, 0, 1) ** (1 / 2.4) - 0.055) * 255)


def test_linear_compose_matches_the_formula():
    img, a = image(), alpha()
    out = mf.compose(img, a, "#1e90ff", linear=True).astype(np.int32)
    af = a[..., None].astype(np.float64) / 255
    want = _linear_to_srgb(_srgb_to_linear(img) * af + _srgb_to_linear([0x1E, 0x90, 0xFF]) * (1 - af))
    assert np.abs(out - want).max() <= 1


def test_linear_resize_averages_light():
    # black / white one-pixel stripes hold half the light: sRGB 188 in linear light, 128 without
    stripes = np.zeros((8, 64, 3), np.uint8)
    stripes[:, 1::2] = 255
    assert abs(int(mf.resize(stripes, 8, 1, linear=True)[0, 4, 0]) - 188) <= 2
    assert abs(int(mf.resize(stripes, 8, 1)[0, 4, 0]) - 128) <= 2
    flat = np.full((90, 120, 3), (200, 30, 90), np.uint8)
    assert (mf.resize(flat, 30, 20, linear=True) == (200, 30, 90)).all()


def test_linear_decontaminate_and_postprocess_run():
    img, small = image(), alpha(32, 32)
    a = mf.upscale_alpha(small, img.shape[1], img.shape[0])
    lin = mf.postprocess(img, small, "white", linear=True)
    assert np.array_equal(lin, mf.compose(mf.decontaminate(img, a, linear=True), a, "white", linear=True))


def test_decode_png_and_reject_garbage():
    from io import BytesIO

    from PIL import Image

    img = image()
    buf = BytesIO()
    Image.fromarray(img).save(buf, "PNG")
    assert np.array_equal(mf.decode(buf.getvalue()), img)
    with pytest.raises(ValueError):
        mf.decode(b"definitely not an image")
    with pytest.raises(ValueError):
        mf.decode(buf.getvalue(), max_megapixels=0)


RAW_DIR = Path(os.environ.get("MATTEFORGE_RAW_DIR", ROOT.parent / "data" / "raw"))
RAW_FILES = sorted(p for p in RAW_DIR.glob("*") if p.suffix.lower() in (".nef", ".cr2", ".arw", ".dng")) if RAW_DIR.is_dir() else []


@pytest.mark.skipif(not (mf.supports_raw() and RAW_FILES), reason="cần ảnh RAW mẫu trong ../data/raw")
def test_decode_raw_sample():
    img = mf.decode(RAW_FILES[0].read_bytes())
    assert img.ndim == 3 and img.shape[2] == 3 and img.shape[0] * img.shape[1] > 4_000_000
    assert 10 < img.mean() < 245


@pytest.mark.parametrize(
    "call",
    [
        lambda: mf.compose(image(), alpha(), "not-a-color"),
        lambda: mf.compose(image(), alpha()[:10]),
        lambda: mf.resize(np.zeros((0, 4, 3), np.uint8), 2, 2),
        lambda: mf.resize(image(), 0, 5),
        lambda: mf.resize(np.zeros((4, 4, 2), np.uint8), 2, 2),
    ],
)
def test_bad_input_raises_value_error(call):
    with pytest.raises(ValueError):
        call()


def test_wrong_dtype_raises_type_error():
    with pytest.raises(TypeError):
        mf.resize(image().astype(np.float32), 8, 8)


def test_threads_give_the_same_results():
    imgs = [image(seed=s) for s in range(16)]
    small = alpha(24, 24)
    want = [mf.postprocess(i, small) for i in imgs]
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(lambda i: mf.postprocess(i, small), imgs))
    assert all(np.array_equal(g, w) for g, w in zip(got, want))


@pytest.mark.skipif(not sysconfig.get_config_var("Py_GIL_DISABLED"), reason="needs free-threaded CPython")
def test_import_keeps_the_gil_disabled():
    assert not sys._is_gil_enabled()


needs_model = pytest.mark.skipif(not MODEL.is_file(), reason=f"no model at {MODEL}")


@pytest.fixture(scope="module")
def engine():
    return mf.Engine(MODEL, input_size=512)


@needs_model
def test_engine_alpha_and_cutout_agree(engine):
    img = image(240, 320)
    a = engine.alpha(img)
    assert a.shape == (240, 320)
    rgba = engine.remove(img)
    assert rgba.shape == (240, 320, 4) and np.array_equal(rgba[..., 3], a)
    assert engine.remove(img, "white").shape == (240, 320, 3)
    assert engine.device in ("cpu", "cuda", "directml") and engine.input_size == 512


@needs_model
def test_engine_shared_by_threads(engine):
    imgs = [image(200, 260, seed=s) for s in range(6)]
    want = [engine.alpha(i) for i in imgs]
    with ThreadPoolExecutor(3) as pool:
        got = list(pool.map(engine.alpha, imgs))
    assert all(np.array_equal(g, w) for g, w in zip(got, want))


def test_missing_model_raises_runtime_error():
    with pytest.raises(RuntimeError):
        mf.Engine(ROOT / "models" / "does-not-exist.onnx")
