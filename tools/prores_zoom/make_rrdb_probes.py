#!/usr/bin/env python3
"""Pieces of an ESRGAN RRDBNet x4 with random weights, to find which part makes the on-device Edge TPU
compiler fail. Full 4xNomos8kSC decoders die in its tensor sharding pass with
CHECK(first_cut_size <= Size()) after 10-70 s, far below its memory limit.

Usage: python make_rrdb_probes.py OUT_DIR
Then on the phone: bash tpu_offline_probe.sh OUT_DIR/*.tflite
"""
import os
import sys

import numpy as np
import tensorflow as tf

from make_stub_pipeline import convert

rng = np.random.default_rng(0)


def cw(ci, co):
    return (tf.constant(rng.normal(0, 0.02, (3, 3, ci, co)).astype(np.float32)),
            tf.constant(np.zeros(co, np.float32)))


def conv(h, wb):
    return tf.nn.conv2d(h, wb[0], 1, "SAME") + wb[1]


def lrelu(x):
    return tf.maximum(x, 0.2 * x)


def rdb_w():
    return [cw(64 + 32 * j, 32 if j < 4 else 64) for j in range(5)]


def rdb(x, convs):
    feats = [x]
    for j, wb in enumerate(convs):
        h = conv(tf.concat(feats, -1), wb)
        if j < 4:
            feats.append(lrelu(h))
    return x + 0.2 * h


def rrdb(x, ws):
    y = x
    for c in ws:
        y = rdb(y, c)
    return x + 0.2 * y


def body(n):
    first, ws, cb = cw(3, 64), [[rdb_w() for _ in range(3)] for _ in range(n)], cw(64, 64)

    def f(x):
        fea = conv(x, first)
        t = fea
        for w in ws:
            t = rrdb(t, w)
        return {"output_0": fea + conv(t, cb)}
    return f


def tail():
    up1, up2, hr, last = cw(64, 64), cw(64, 64), cw(64, 64), cw(64, 3)

    def f(x):
        s = x.shape
        fea = lrelu(conv(tf.image.resize(x, (s[1] * 2, s[2] * 2), method="nearest"), up1))
        fea = lrelu(conv(tf.image.resize(fea, (s[1] * 4, s[2] * 4), method="nearest"), up2))
        return {"output_0": conv(lrelu(conv(fea, hr)), last)}
    return f


def one(op):
    w = cw(64, 64)
    return lambda x: {"output_0": op(x, w)}


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    rw = [rdb_w() for _ in range(3)]
    probes = {
        # one dense block / one RRDB at 256^2 (64 -> 192 channels through the concats)
        "p1_rdb_256": (lambda x: {"output_0": rdb(x, rw[0])}, (1, 256, 256, 64)),
        "p2_rrdb_256": (lambda x: {"output_0": rrdb(x, rw)}, (1, 256, 256, 64)),
        # the same RRDB on a smaller map
        "p3_rrdb_128": (lambda x: {"output_0": rrdb(x, rw)}, (1, 128, 128, 64)),
        # bodies (conv_first .. conv_body), 256^2
        "p4_body4_256": (body(4), (1, 256, 256, 3)),
        "p5_body23_256": (body(23), (1, 256, 256, 3)),
        # the x4 tail: 256^2x64 -> 1024^2x3
        "p6_tail_256": (tail(), (1, 256, 256, 64)),
        # single big convs
        "p7_conv_512": (one(conv), (1, 512, 512, 64)),
        "p8_conv_1024": (one(conv), (1, 1024, 1024, 64)),
    }
    for name, (fn, shape) in probes.items():
        buf = convert(fn, [("x", shape)])
        open(os.path.join(out, name + ".tflite"), "wb").write(buf)
        print(name, shape, len(buf), flush=True)


if __name__ == "__main__":
    main()
