#!/usr/bin/env python3
"""Find byte runs shared by two TPU builds of the same network.

Example: python3 pair_diff.py siamese_fe_..._rio_a0.tflite siamese_fe_..._buenos_b0.tflite
Long shared runs (tens of KB) turned out to be the weights: the compiler
stores them the same way for rio_a0 (G3/G4) and buenos_b0 (G5).
"""
import collections
import sys

try:
    import tflite
except ImportError:  # pragma: no cover
    sys.exit("pip install tflite numpy")


def custom_options(path):
    data = open(path, "rb").read()
    return tflite.Model.GetRootAs(data, 0).Subgraphs(0).Operators(0).CustomOptionsAsNumpy().tobytes()


def shared_runs(a, b, k=16):
    index = {}
    for i in range(len(b) - k + 1):
        s = b[i:i + k]
        if len(set(s)) > 3:
            index.setdefault(s, i)
    runs, i = [], 0
    while i < len(a) - k:
        j = index.get(a[i:i + k])
        if j is None:
            i += 1
            continue
        n = k
        while i + n < len(a) and j + n < len(b) and a[i + n] == b[j + n]:
            n += 1
        runs.append((i, j, n))
        i += n
    return runs


def main():
    a, b = custom_options(sys.argv[1]), custom_options(sys.argv[2])
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    runs = shared_runs(a, b, k)
    total = sum(r[2] for r in runs)
    print(f"A={len(a)} B={len(b)}: {len(runs)} shared runs, {total} bytes ({100 * total / len(a):.1f}% of A)")
    for i, j, n in sorted(runs, key=lambda r: -r[2])[:20]:
        print(f"  A@{i:#x}  B@{j:#x}  len={n}")
    hist = collections.Counter(min(r[2] // 16 * 16, 512) for r in runs)
    print("  run-length histogram:", hist.most_common(10))


if __name__ == "__main__":
    main()
