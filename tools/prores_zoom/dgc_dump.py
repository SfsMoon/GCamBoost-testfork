#!/usr/bin/env python3
"""Dump the structure of an `edgetpu-custom-op` payload (DarwiNN DGC0 package).

Pixel GCam ships TPU models as a TFLite graph with a single custom op whose
custom_options hold a flatbuffer wrapper -> DGC0 package, which contains:
  DWS0  workload: chip name (e.g. buenos_b0 = Tensor G5), schedule, program
  DGD0  data: parameter (weight) blobs
No schema is public, so this walks the flatbuffers generically and guesses
field types. Field meanings are our own reverse-engineering notes.

Usage: python3 dgc_dump.py model.tflite|package.bin [max_depth]
A raw DGC0 package (what the on-device compiler outputs) is accepted too.
"""
import struct
import sys

tflite = None
try:
    import tflite
except ImportError:  # pragma: no cover
    pass


def u32(b, o): return struct.unpack_from("<I", b, o)[0]
def i32(b, o): return struct.unpack_from("<i", b, o)[0]
def u16(b, o): return struct.unpack_from("<H", b, o)[0]


def is_table(b, t):
    try:
        vt = t - i32(b, t)
        if not 0 <= vt < len(b) - 4:
            return False
        vl, tl = u16(b, vt), u16(b, vt + 2)
        return 4 <= vl < 200 and vl % 2 == 0 and 4 <= tl < 4096
    except struct.error:
        return False


def fields(b, t):
    vt = t - i32(b, t)
    n = (u16(b, vt) - 4) // 2
    return [(i, t + u16(b, vt + 4 + 2 * i)) for i in range(n) if u16(b, vt + 4 + 2 * i)]


def vec(b, p):
    """(start, length) of the byte vector referenced at p, or None."""
    try:
        tgt = p + u32(b, p)
        n = u32(b, tgt)
        if tgt + 4 + n <= len(b):
            return tgt + 4, n
    except struct.error:
        pass
    return None


def walk(b, t, depth, maxd, seen, out):
    ind = "  " * depth
    for i, p in fields(b, t):
        tgt = p + u32(b, p)
        if depth < maxd and tgt < len(b) and is_table(b, tgt) and tgt not in seen:
            seen.add(tgt)
            out.append(f"{ind}f{i}: table")
            walk(b, tgt, depth + 1, maxd, seen, out)
            continue
        v = vec(b, p)
        if v:
            s, n = v
            raw = b[s:s + n]
            if 0 < n < 300 and all(32 <= c < 127 for c in raw):
                out.append(f"{ind}f{i}: '{raw.decode()}'")
                continue
            if n >= 8 and raw[4:8] in (b"DGC0", b"DWS0", b"DGD0", b"DWN1"):
                out.append(f"{ind}f{i}: nested {raw[4:8].decode()} ({n} bytes)")
                walk(raw, u32(raw, 0), depth + 1, maxd, set(), out)
                continue
            if 0 < n < 100000 and s + 4 * n <= len(b) and is_table(b, s + u32(b, s)):
                out.append(f"{ind}f{i}: [table] x{n}")
                for k in range(min(n, 4)):
                    tk = s + 4 * k + u32(b, s + 4 * k)
                    if tk not in seen and depth + 1 < maxd:
                        seen.add(tk)
                        out.append(f"{ind}  [{k}]")
                        walk(b, tk, depth + 2, maxd, seen, out)
                continue
            out.append(f"{ind}f{i}: vector/{n} bytes  (or int {i32(b, p)})")
            continue
        out.append(f"{ind}f{i}: int {i32(b, p)}")


def main():
    path = sys.argv[1]
    maxd = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    data = open(path, "rb").read()
    if data[4:8] == b"DGC0":
        out = [f"raw DGC0 package: {len(data)} bytes"]
        walk(data, u32(data, 0), 0, maxd, set(), out)
        print("\n".join(line[:200] for line in out))
        return
    if tflite is None:
        sys.exit("pip install tflite numpy")
    sg = tflite.Model.GetRootAs(data, 0).Subgraphs(0)
    op = sg.Operators(0)
    co = op.CustomOptionsAsNumpy().tobytes()
    out = [f"custom_options: {len(co)} bytes"]
    walk(co, u32(co, 0), 0, maxd, set(), out)
    print("\n".join(line[:200] for line in out))


if __name__ == "__main__":
    main()
