#!/usr/bin/env python3
"""Fetch the Pixel 10 Pro (G5) on-device TPU compiler straight from Google's factory image.

Downloads only vendor.img (577 MB compressed) out of the 11.4 GB blazer factory zip
with HTTP range requests, inflates it as a stream (nothing big is written to disk),
copies out /vendor/lib64/libedgetpu_tflite_compiler.so and checks its sha256.

The block map below was read from the same image with debugfs.

Resumes by itself if the connection drops.

Termux:  pkg install python && python fetch_p10_compiler.py [out.so]
"""
import hashlib
import sys
import time
import urllib.request
import zlib

URL = "https://dl.google.com/dl/android/aosp/blazer-cp4a.261205.008.b3-factory-46938c30.zip"
START, LENGTH = 2962538730, 577171041  # deflate stream of image-*/vendor.img
FILE_SIZE = 78952904
SHA256 = "fc53225f99aebd8932c9cf0fb16e50ee450874e1978f62d90459d12fb4f61e91"
BS = 4096
EXTENTS = "0,187858,5267;5267,183176,1;5268,193125,3483;8751,196641,9930;18684,206571,1;18685,206573,8;18695,206581,4;18700,206585,53;18755,206638,2;18758,206640,4;18764,206644,25;18790,206669,2;18794,206671,4;18804,206675,1;18806,206676,1;18808,206677,3;18812,206680,2;18815,206682,5;18822,206687,2;18825,206689,5;18830,184106,1;18832,206694,1;18834,206695,1;18838,206696,1;18840,206697,40;18885,206737,2;18888,206739,8;18898,206747,2;18901,206749,23;18925,206772,16;18942,206788,2;18950,206790,1;18952,206791,3;18956,206794,2;18959,206796,1;18962,206797,4;18968,206801,4;18973,206805,4;18981,206809,2;18986,206811,1;18991,206812,1;18994,206813,1;19012,206814,2;19016,206816,3;19020,206819,2;19024,206821,4;19029,206825,1;19031,206826,2;19034,206828,3;19046,206831,1;19048,206832,2;19057,206834,34;19092,206868,16;19109,206884,62;19173,206946,2;19187,206948,3;19190,184357,1;19191,184362,1;19192,206951,1;19193,184362,1;19194,206952,3;19197,184357,1;19198,184362,1;19199,184356,2;19201,206955,1;19202,184357,1;19203,184362,1;19204,184356,1;19205,206956,1;19206,184357,1;19207,184362,1;19208,206957,1;19209,184357,1;19210,184362,1;19211,184356,1;19212,206958,2;19214,184362,1;19215,206960,1;19216,184357,1;19217,184362,1;19218,184356,2;19220,184362,1;19221,206961,11;19232,184356,2;19234,206972,42"  # logical block, physical block, count


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "libedgetpu_tflite_compiler_p10.so"
    want = {}  # physical block -> [logical blocks]
    for e in EXTENTS.split(";"):
        lb, pb, n = map(int, e.split(","))
        for k in range(n):
            want.setdefault(pb + k, []).append(lb + k)
    last = max(want)
    buf = bytearray(-(-FILE_SIZE // BS) * BS)  # holes stay zero

    dec = zlib.decompressobj(-15)
    pend = b""  # inflated bytes not yet consumed (always starts on a block boundary)
    blk = 0  # index of the first block in pend
    got = 0  # compressed bytes consumed so far
    fails = 0
    while blk <= last and got < LENGTH:
        req = urllib.request.Request(URL, headers={"Range": f"bytes={START + got}-{START + LENGTH - 1}"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                while blk <= last:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    got += len(chunk)
                    pend += dec.decompress(chunk)
                    full = len(pend) // BS
                    for k in range(full):
                        for lb in want.get(blk + k, ()):
                            buf[lb * BS:(lb + 1) * BS] = pend[k * BS:(k + 1) * BS]
                    pend = pend[full * BS:]
                    blk += full
                    fails = 0
                    print(f"\r{got / 2**20:7.1f} MB downloaded, image at {blk * BS / 2**20:7.1f} MB", end="", flush=True)
        except OSError as e:  # dropped connection: resume from the same byte
            fails += 1
            if fails > 20:
                raise
            print(f"\n  connection lost ({e}); resuming from {got / 2**20:.1f} MB (try {fails})")
            time.sleep(min(30, 2 * fails))
    print()
    body = bytes(buf[:FILE_SIZE])
    h = hashlib.sha256(body).hexdigest()
    if h != SHA256:
        sys.exit(f"sha256 mismatch: {h}")
    open(out, "wb").write(body)
    print(f"OK: {out} ({FILE_SIZE} bytes, sha256 matches)")


if __name__ == "__main__":
    main()
