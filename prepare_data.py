"""Resize the Histopathology images once into a uint8 array (N, H, W, 3) for fast training.

Each image is resized (bicubic, antialiased) so its short side equals --size and then
center-cropped to size x size.

    python prepare_data.py --src /path/to/data/Histopathology --size 64
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def load(args):
    path, size = args
    try:
        im = Image.open(path).convert("RGB")
    except Exception as e:  # corrupt file
        print(f"[skip] {path}: {e}")
        return None
    w, h = im.size
    s = size / min(w, h)
    im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = im.size
    l, t = (w - size) // 2, (h - size) // 2
    return np.asarray(im.crop((l, t, l + size, t + size)), dtype=np.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="folder with the Histopathology images")
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--out", default=None, help="default: data/histo_<size>.npy")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    out = a.out or f"data/histo_{a.size}.npy"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    files = sorted(os.path.join(r, f) for r, _, fs in os.walk(a.src) for f in fs if f.lower().endswith(EXTS))
    print(f"{len(files)} images in {a.src}")
    with ProcessPoolExecutor(a.workers) as ex:
        imgs = [x for x in ex.map(load, [(f, a.size) for f in files], chunksize=32) if x is not None]
    arr = np.stack(imgs)
    np.save(out, arr)
    print(f"saved {arr.shape} -> {out}  (mean pixel {arr.mean():.1f})")


if __name__ == "__main__":
    main()
