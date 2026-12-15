"""Image-geometry standardisation for the image-format control (numpy and PIL only).

Two variants of an encoder's input image, both converted to 8-bit grey first (which removes the colour mode):
  pad   the whole image, padded to a square with its own background level (no stretching);
  crop  the bounding box of the fingerprint foreground, padded to a square in the same way.
The encoders then resize the square to their input size, so neither variant distorts the aspect ratio, and 'crop'
also removes the image size and most of the background frame. Resolution is not normalised: the corpus records it
only for the NIST sources.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

BLOCK = 16      # block size (pixels) of the foreground mask
REL = 0.25      # a block is foreground if its grey-level standard deviation exceeds REL x the 95th percentile
MIN_FG = 0.05   # fall back to the whole image if the largest foreground region covers less than this share


def border_fill(g: np.ndarray) -> int:
    """Background level of an image: median of its outermost pixel ring."""
    ring = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])
    return int(np.median(ring))


def largest_component(m: np.ndarray) -> np.ndarray:
    """Largest 4-connected component of a boolean block mask."""
    lab = np.zeros(m.shape, np.int32)
    best, best_n, cur = 0, 0, 0
    for i, j in zip(*np.nonzero(m)):
        if lab[i, j]:
            continue
        cur += 1
        lab[i, j] = cur
        stack, n = [(i, j)], 0
        while stack:
            a, b = stack.pop()
            n += 1
            for x, y in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                if 0 <= x < m.shape[0] and 0 <= y < m.shape[1] and m[x, y] and not lab[x, y]:
                    lab[x, y] = cur
                    stack.append((x, y))
        if n > best_n:
            best, best_n = cur, n
    return lab == best


def foreground_box(g: np.ndarray) -> tuple[tuple[int, int, int, int], bool]:
    """(x0, y0, x1, y1) of the fingerprint foreground with one block of margin, and whether one was found."""
    h, w = g.shape
    hb, wb = h // BLOCK, w // BLOCK
    if hb < 3 or wb < 3:
        return (0, 0, w, h), False
    s = g[:hb * BLOCK, :wb * BLOCK].astype(np.float32).reshape(hb, BLOCK, wb, BLOCK).std(axis=(1, 3))
    m = s > REL * np.percentile(s, 95)
    if not m.any():
        return (0, 0, w, h), False
    k = largest_component(m)
    if k.sum() < MIN_FG * k.size:
        return (0, 0, w, h), False
    r, c = np.nonzero(k)
    y0, y1 = max(0, r.min() - 1), r.max() + 2
    x0, x1 = max(0, c.min() - 1), c.max() + 2
    return (x0 * BLOCK, y0 * BLOCK, w if x1 >= wb else x1 * BLOCK, h if y1 >= hb else y1 * BLOCK), True


def to_square(g: np.ndarray, fill: int) -> np.ndarray:
    """Centre a grey image on a square canvas of its larger side, filled with `fill`."""
    h, w = g.shape
    s = max(h, w)
    out = np.full((s, s), fill, np.uint8)
    y, x = (s - h) // 2, (s - w) // 2
    out[y:y + h, x:x + w] = g
    return out


def standardise(img: Image.Image, variant: str) -> tuple[Image.Image, dict]:
    """Grey, optionally cropped to the foreground, padded to a square; returned as RGB for the encoders."""
    g = np.asarray(img.convert("L"))
    info = {"h": int(g.shape[0]), "w": int(g.shape[1])}
    fill = border_fill(g)
    if variant == "crop":
        (x0, y0, x1, y1), ok = foreground_box(g)
        info.update({"found": ok, "kept": (x1 - x0) * (y1 - y0) / float(g.shape[0] * g.shape[1])})
        g = g[y0:y1, x0:x1]
    elif variant != "pad":
        raise ValueError(variant)
    return Image.fromarray(to_square(g, fill), "L").convert("RGB"), info
