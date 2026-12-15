"""Synthetic tests of the image-geometry standardisation (no real data)."""
import numpy as np
from PIL import Image

from attrleak.geometry import border_fill, foreground_box, largest_component, standardise, to_square


def _print(h=300, w=420, box=(100, 60, 260, 300), bg=230, seed=0):
    """Grey image with a uniform background and a striped 'ridge' patch inside box = (y0, x0, y1, x1)."""
    rng = np.random.default_rng(seed)
    g = np.full((h, w), bg, np.uint8)
    y0, x0, y1, x1 = box
    yy, xx = np.mgrid[y0:y1, x0:x1]
    g[y0:y1, x0:x1] = (128 + 100 * np.sin(2 * np.pi * (xx + yy) / 9.0) + rng.normal(0, 5, yy.shape)).clip(0, 255)
    return g


def test_border_fill_is_background():
    assert border_fill(_print(bg=230)) == 230


def test_largest_component_picks_biggest_region():
    m = np.zeros((10, 10), bool)
    m[1:3, 1:3] = True          # 4 blocks
    m[5:9, 4:9] = True          # 20 blocks
    k = largest_component(m)
    assert k.sum() == 20 and k[6, 6] and not k[1, 1]


def test_foreground_box_covers_the_print_with_margin():
    g = _print()
    (x0, y0, x1, y1), ok = foreground_box(g)
    assert ok
    assert x0 <= 60 and y0 <= 100 and x1 >= 300 and y1 >= 260          # contains the patch
    assert x0 >= 60 - 2 * 16 and y0 >= 100 - 2 * 16                   # at most about one block of margin
    assert x1 <= 300 + 3 * 16 and y1 <= 300                           # a margin block may reach the edge strip


def test_foreground_box_falls_back_on_a_blank_image():
    g = np.full((200, 200), 255, np.uint8)
    (x0, y0, x1, y1), ok = foreground_box(g)
    assert not ok and (x0, y0, x1, y1) == (0, 0, 200, 200)


def test_to_square_keeps_content_and_aspect():
    g = np.arange(6 * 4, dtype=np.uint8).reshape(6, 4)
    s = to_square(g, 7)
    assert s.shape == (6, 6)
    assert (s[:, 1:5] == g).all() and (s[:, 0] == 7).all() and (s[:, 5] == 7).all()


def test_standardise_variants():
    img = Image.fromarray(_print(), "L")
    pad, info = standardise(img, "pad")
    assert pad.mode == "RGB" and pad.size == (420, 420) and info == {"h": 300, "w": 420}
    crop, info = standardise(img, "crop")
    assert crop.mode == "RGB" and crop.size[0] == crop.size[1] and info["found"] and 0 < info["kept"] < 1
    assert crop.size[0] < 420
