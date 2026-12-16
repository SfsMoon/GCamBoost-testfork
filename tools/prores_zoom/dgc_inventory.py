#!/usr/bin/env python3
"""List every TPU-compiled model in a GCam build: chip, internal name, size.

Groups models by internal network name so you can find the same network
compiled for several chips (e.g. rio_a0 = Tensor G3, buenos_b0 = Tensor G5).
Those pairs are what we compare to learn how weights are packed.

Usage: python3 dgc_inventory.py ~/prz_report/apk [more paths] [--tsv out.tsv]
"""
import argparse
import collections
import io
import os
import re
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dgc_dump import fields, u32, vec  # noqa: E402

try:
    import tflite
except ImportError:  # pragma: no cover
    sys.exit("pip install tflite numpy")


def nested(b, t, idx):
    """Bytes of the nested flatbuffer stored as byte vector field idx of table t."""
    for i, p in fields(b, t):
        if i == idx:
            v = vec(b, p)
            if v:
                return b[v[0]:v[0] + v[1]]
    return None


def string_field(b, t, idx):
    raw = nested(b, t, idx)
    if raw and all(32 <= c < 127 for c in raw):
        return raw.decode()
    return None


def describe(data, base=0):
    """Return dict for a TFLite whose first op is edgetpu-custom-op, else None."""
    try:
        m = tflite.Model.GetRootAs(data, base)
        oc = m.OperatorCodes(0)
        if not (oc.CustomCode() or b"").startswith(b"edgetpu-custom-op"):
            return None
        sg = m.Subgraphs(0)
        co = sg.Operators(0).CustomOptionsAsNumpy().tobytes()
        wrapper = u32(co, 0)
        # wrapper.f0 = [entry]; entry.f0 = version, entry.f1 = DGC0 bytes
        (_, p0), = [f for f in fields(co, wrapper) if f[0] == 0]
        vs, _ = vec(co, p0)
        entry = vs + u32(co, vs)
        version = None
        for i, p in fields(co, entry):
            if i == 0:
                version = struct_i32(co, p)
        dgc = nested(co, entry, 1)
        if not dgc or dgc[4:8] != b"DGC0":
            return {"format": "?", "size": len(co)}
        dws = nested(dgc, u32(dgc, 0), 0)
        chip = name = compiler = None
        if dws and dws[4:8] == b"DWS0":
            root = u32(dws, 0)
            for i, p in fields(dws, root):
                if i == 2:  # table with chip string
                    t = p + u32(dws, p)
                    chip = string_field(dws, t, 0)
            name = string_field(dws, root, 4)
            compiler = string_field(dws, root, 18)

        def io_sig(n, get):
            out = []
            for k in range(n):
                t = sg.Tensors(get(k))
                out.append("x".join(str(d) for d in t.ShapeAsNumpy().tolist()) if t.ShapeLength() else "scalar")
            return ",".join(out)

        return {"format": "DGC0", "wrapper_version": version, "chip": chip,
                "name": name, "compiler": compiler, "size": len(co),
                "in": io_sig(sg.InputsLength(), sg.Inputs),
                "out": io_sig(sg.OutputsLength(), sg.Outputs)}
    except Exception:
        return None


def struct_i32(b, p):
    import struct
    return struct.unpack_from("<i", b, p)[0]


def scan_bytes(path, data, rows):
    for m in re.finditer(b"TFL3", data):
        base = m.start() - 4
        if base < 0:
            continue
        info = describe(data, base)
        if info:
            info["path"] = path + (f"@0x{base:x}" if base else "")
            rows.append(info)


def walk(path, data, rows, depth=0):
    if data[:4] == b"PK\x03\x04" and depth < 4:
        zf = zipfile.ZipFile(io.BytesIO(data))
        for zi in zf.infolist():
            if not zi.is_dir():
                walk(f"{path}!/{zi.filename}", zf.read(zi), rows, depth + 1)
    else:
        scan_bytes(path, data, rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--tsv")
    args = ap.parse_args()
    rows = []
    for p in args.inputs:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                for f in sorted(files):
                    fp = os.path.join(root, f)
                    walk(fp, open(fp, "rb").read(), rows)
        else:
            walk(p, open(p, "rb").read(), rows)

    groups = collections.defaultdict(list)
    for r in rows:
        groups[r.get("name") or "?"].append(r)

    chips = collections.Counter(r.get("chip") for r in rows)
    print("chips:", dict(chips))
    print()
    # Networks compiled for more than one chip first: those are the pairs we want.
    for name, rs in sorted(groups.items(), key=lambda kv: (-len({r.get('chip') for r in kv[1]}), kv[0])):
        cs = sorted({r.get("chip") or "?" for r in rs})
        print(f"## {name}  [{', '.join(cs)}]")
        for r in sorted(rs, key=lambda r: (r.get("chip") or "", r["size"])):
            short = re.sub(r".*/apk/", "", r["path"])
            print(f"   {r.get('chip')!s:10} v{r.get('wrapper_version')} {r['size'] / 1e6:8.2f}MB  "
                  f"in {r.get('in')} -> out {r.get('out')}  {short}")
    if args.tsv:
        with open(args.tsv, "w") as fh:
            keys = ["chip", "wrapper_version", "compiler", "name", "size", "in", "out", "path"]
            fh.write("\t".join(keys) + "\n")
            for r in rows:
                fh.write("\t".join(str(r.get(k, "")) for k in keys) + "\n")
        print(f"\nTSV: {args.tsv}")


if __name__ == "__main__":
    main()
