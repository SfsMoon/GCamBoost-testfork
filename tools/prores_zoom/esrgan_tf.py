"""Real-ESRGAN compact (SRVGGNetCompact, realesr-general-x4v3) as plain TF ops.

Weights: https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth
(BSD-3-Clause). Loaded with pth_load (no torch needed).

Network: conv3x3(3->64)+PReLU, N x [conv3x3(64->64)+PReLU], conv3x3(64->48),
pixel-shuffle x4, plus nearest-upsampled input. Input/output RGB in [0,1].

Usage (CPU check): esrgan_tf.py WEIGHTS.pth IMAGE OUT_PREFIX [--in 256]
"""
import sys

import numpy as np
import tensorflow as tf

from pth_load import load


def build(weights, wdn=None, strength=1.0):
    """Returns f(x[N,H,W,3] in [0,1]) -> [N,4H,4W,3].

    wdn/strength: optional second checkpoint (realesr-general-wdn-x4v3) blended
    in weight space like the upstream `-dn` option (strength 1 = no denoise blend).
    """
    sd = load(weights)
    if wdn is not None:
        sd2 = load(wdn)
        sd = {k: strength * v + (1 - strength) * sd2[k] for k, v in sd.items()}
    n = max(int(k.split(".")[1]) for k in sd)  # index of last conv
    layers = []
    for i in range(0, n + 1, 2):
        w = sd[f"body.{i}.weight"].transpose(2, 3, 1, 0)  # OIHW -> HWIO
        b = sd[f"body.{i}.bias"]
        a = sd.get(f"body.{i + 1}.weight")
        layers.append((w, b, a))
    # torch PixelShuffle channel c*16+k  ->  tf depth_to_space channel k*3+c
    w, b, _ = layers[-1]
    perm = np.array([c * 16 + k for k in range(16) for c in range(3)])
    layers[-1] = (w[..., perm], b[perm], None)
    layers = [(tf.constant(w), tf.constant(b), None if a is None else tf.constant(a)) for w, b, a in layers]

    def body(x):
        """All the convolutions: [N,H,W,3] -> [N,H,W,48], before the pixel shuffle"""
        h = x
        for w, b, a in layers:
            h = tf.nn.conv2d(tf.pad(h, [[0, 0], [1, 1], [1, 1], [0, 0]]), w, 1, "VALID") + b
            if a is not None:
                h = tf.maximum(h, 0.0) + a * tf.minimum(h, 0.0)  # PReLU
        return h

    def tail(x, h):
        """Pixel shuffle + the nearest-neighbour skip"""
        h = tf.nn.depth_to_space(h, 4)
        s = tf.shape(x)
        base = tf.image.resize(x, (s[1] * 4, s[2] * 4), method="nearest")
        return h + base

    def f(x):
        return tail(x, body(x))

    f.body, f.tail = body, tail
    return f


if __name__ == "__main__":
    from PIL import Image
    a = sys.argv[1:]
    insz = int(a[a.index("--in") + 1]) if "--in" in a else 256
    f = build(a[0])
    im = Image.open(a[1]).convert("RGB")
    s = min(im.size)
    im = im.crop(((im.width - s) // 2, (im.height - s) // 2, (im.width + s) // 2, (im.height + s) // 2))
    small = im.resize((insz, insz), Image.BICUBIC)
    x = np.asarray(small, np.float32)[None] / 255.0
    y = np.clip(f(tf.constant(x)).numpy()[0], 0, 1)
    Image.fromarray((y * 255 + 0.5).astype(np.uint8)).save(a[2] + "_esr.png")
    small.resize((insz * 4, insz * 4), Image.BICUBIC).save(a[2] + "_bic.png")
