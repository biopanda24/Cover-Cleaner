"""Long-edge limit on saving: sizes, no enlarging, and antialiasing quality."""
import os

import numpy as np

from covercleaner.imageio import downscale, fit_long_edge, load_image, save_image


def _response(f_out: float, factor: float = 2.7) -> float:
    """Amplitude kept (1 = all) of a pattern at f_out cycles per output pixel."""
    x = np.arange(int(1000 * factor))
    sig = (0.5 + 0.4 * np.cos(2 * np.pi * f_out / factor * x)).astype(np.float32)
    out = downscale(np.repeat(sig[None, :, None], 8, 0).repeat(3, 2), 1000, 8)[4, 20:-20, 0]
    return float((out.max() - out.min()) / 2 / 0.4)


def test_long_edge_sizes():
    img = np.random.rand(300, 200, 3).astype(np.float32)
    assert fit_long_edge(img, 150).shape == (150, 100, 3)
    assert fit_long_edge(img.transpose(1, 0, 2), 150).shape == (100, 150, 3)
    assert fit_long_edge(img, 300) is img and fit_long_edge(img, 1000) is img   # never enlarged
    assert fit_long_edge(img, 0) is img                                         # off


def test_detail_kept_and_aliasing_filtered():
    assert _response(0.2) > 0.9          # real detail below the new resolution limit stays
    assert _response(0.6) < 0.25         # finer patterns (halftone, moire) do not fold back
    assert _response(0.8) < 0.05


def test_flat_colour_unchanged():
    img = np.full((90, 60, 3), 0.25, np.float32)
    assert np.allclose(downscale(img, 20, 30), 0.25, atol=1e-5)


def test_save_image_reports_the_saved_size(tmp_path):
    img = np.random.rand(400, 300, 3).astype(np.float32)
    path = os.path.join(tmp_path, "x.png")
    assert save_image(path, img, long_edge=200) == (150, 200)
    assert load_image(path).shape == (200, 150, 3)
