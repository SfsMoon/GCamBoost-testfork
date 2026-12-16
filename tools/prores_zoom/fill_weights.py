#!/usr/bin/env python3
"""Fill the zeroed weight buffers of test models from a manifest (no numpy needed).

Test models are shipped with zeroed weights (so they compress to almost nothing) plus
manifest.json: {file: [[offset, length, seed], ...]}. Each range gets
random.Random(seed).randbytes(length), which is the same on every platform, so the
phone and the PC end up with byte-identical models.

Usage: python fill_weights.py manifest.json   (run in the folder with the .tflite files)
"""
import json
import random
import sys


def main():
    man = json.load(open(sys.argv[1]))
    for name, ranges in man.items():
        data = bytearray(open(name, "rb").read())
        for off, n, seed in ranges:
            data[off:off + n] = random.Random(seed).randbytes(n)
        open(name, "wb").write(data)
        print(f"filled {name}: {len(ranges)} buffers")


if __name__ == "__main__":
    main()
