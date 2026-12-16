#!/usr/bin/env python3
"""Probe the bf16 weight section of the centaur VAE (buenos_b0 DGC0 package).

Reads the raw DGC0 package (dgc_dump.py / the f7 section table gives the offsets),
treats the parameter section as little-endian bf16, cuts it into 64-value rows
and marks where 3x3 conv kernels sit: in a 3x3 layer the 9 taps of one
(32 out x 2 in) chunk are 9 consecutive rows, so neighbouring rows correlate
(~0.2) except at kernel-row wraps and chunk ends.

Usage: centaur_vae_probe.py PACKAGE PARAM_OFFSET PARAM_SIZE [--map]
  decoder (a4f62875...): 884800 19886144
  encoder (3721f30e...): 434240 10430976
  --map: print the run map instead: F = fp32 rows (32 values, the low half-words
  only use their top 3 bits: fp16 values stored as fp32; GroupNorm scale/shift and
  per-group conv biases), Z = all-zero rows, w = bf16 weight rows

Only reads the file; writes nothing. Do not commit extracted weights:
they are Google's.
"""
import sys

import numpy as np


def load_bf16(path, off, size):
    d = open(path, "rb").read()
    u = np.frombuffer(d[off:off + size], dtype="<u2").astype(np.uint32)
    f = (u << 16).view(np.float32).astype(np.float64)
    f[~np.isfinite(f) | (np.abs(f) > 8)] = 0  # interleaved non-weight words
    return f


def row_corr(R):
    a = R - R.mean(1, keepdims=True)
    num = (a[:-1] * a[1:]).sum(1)
    den = np.sqrt((a[:-1] ** 2).sum(1) * (a[1:] ** 2).sum(1)) + 1e-30
    return num / den


def segments(c1, win=90, thr=0.05, min_len=30):
    s = np.convolve(c1, np.ones(win) / win, "same")
    is3 = s > thr
    edges = np.flatnonzero(np.diff(is3.astype(int))) + 1
    for g in np.split(np.arange(len(s)), edges):
        if len(g) >= min_len:
            yield g[0], g[-1], bool(is3[g[0]]), float(c1[g].mean())


def run_map(path, off, size):
    d = open(path, "rb").read()
    u = np.frombuffer(d[off:off + size], dtype="<u2")
    U = u[: len(u) // 64 * 64].reshape(-1, 64)
    zero = (U == 0).all(1)
    f32 = ((U[:, 0::2] & 0x1FFF) == 0).all(1) & ~zero
    lab = np.where(zero, "Z", np.where(f32, "F", "w"))
    start = 0
    for i in range(1, len(lab) + 1):
        if i == len(lab) or lab[i] != lab[start]:
            yield str(lab[start]), start, i - start
            start = i


def main():
    path, off, size = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    if "--map" in sys.argv:
        for t, s, n in run_map(path, off, size):
            print(t, s, n)
        return
    f = load_bf16(path, off, size)
    R = f[: len(f) // 64 * 64].reshape(-1, 64)
    c1 = row_corr(R)
    print("values", len(f), "rows", len(R))
    for a, b, is3, m in segments(c1):
        print("%7d-%7d len %6d  %s  mean neighbour corr %.3f" % (a, b, b - a + 1, "3x3" if is3 else "---", m))


if __name__ == "__main__":
    main()
