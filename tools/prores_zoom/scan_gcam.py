#!/usr/bin/env python3
"""Find and classify the ML models inside a Pixel Camera (GCam) build.

Goal: locate the Pro Res Zoom (100x, codename "centaur" / "boba_jelly") model
and tell whether it is still a plain LiteRT graph (recompilable for Tensor G3)
or already AOT-compiled NPU bytecode for Tensor G5 (not recompilable as is).

Input can be an .apk, .apks, .xapk, .zip, a directory (e.g. pulled
/data/data/... or /product/... files) or a single model file. Zip files are
walked recursively, so split APKs inside an .xapk are covered too.

Usage:
    pip install tflite numpy
    python3 scan_gcam.py GoogleCamera.apk [more inputs...] [--json out.json]
"""

import argparse
import collections
import io
import json
import os
import re
import sys
import zipfile

try:
    import tflite
except ImportError:  # pragma: no cover
    sys.exit("pip install tflite numpy")

# Builtin op code -> name, built from the tflite package itself.
BUILTIN_NAMES = {
    v: k for k, v in vars(tflite.BuiltinOperator).items() if isinstance(v, int)
}
TENSOR_TYPES = {
    v: k for k, v in vars(tflite.TensorType).items() if isinstance(v, int)
}

# Strings that point at the 100x feature or at NPU-compiled payloads.
KEYWORDS = [
    rb"centaur", rb"boba_?jelly", rb"pro_?res_?zoom", rb"prores", rb"super_?res",
    rb"diffusion", rb"darwinn", rb"edgetpu", rb"DISPATCH_OP", rb"dispatch_op",
    rb"LiteRtDispatch", rb"GoogleTensor", rb"Tensor_?G[3-6]", rb"\.dgc\b",
    rb"litertlm", rb"aicore", rb"aiplugin", rb"tpu_?model",
]
KEYWORD_RE = re.compile(b"|".join(KEYWORDS), re.IGNORECASE)

# Custom op names that mean "this part runs as precompiled accelerator code".
NPU_CUSTOM_OPS = re.compile(
    r"dispatch|darwinn|edgetpu|tpu|npu|google_tensor|delegate", re.IGNORECASE
)

MODEL_EXT = (".tflite", ".lite", ".tfl", ".bin", ".dgc", ".litertlm", ".pb",
             ".binarypb", ".task", ".model", ".data")
MIN_BLOB = 256 * 1024  # ignore tiny files when hunting for unknown blobs


def human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f}{unit}" if unit != "B" else f"{n}B"
        n /= 1024


def analyze_tflite(data, base=0):
    """Parse a TFLite flatbuffer starting at `base`. Returns a dict or None."""
    try:
        model = tflite.Model.GetRootAs(data, base)
        n_sub = model.SubgraphsLength()
        if n_sub == 0 or n_sub > 10000:
            return None
    except Exception:
        return None

    info = {"version": model.Version(), "subgraphs": [], "ops": {},
            "custom_ops": {}, "npu_custom_ops": {}, "dtypes": {},
            "buffer_bytes": 0, "external_buffer_bytes": 0,
            "custom_options_bytes": 0, "metadata": []}
    try:
        desc = model.Description()
        info["description"] = desc.decode(errors="replace") if desc else ""
        for i in range(model.MetadataLength()):
            name = model.Metadata(i).Name()
            info["metadata"].append(name.decode(errors="replace") if name else "")

        opcodes = []
        for i in range(model.OperatorCodesLength()):
            oc = model.OperatorCodes(i)
            code = max(oc.BuiltinCode(), oc.DeprecatedBuiltinCode())
            if code == tflite.BuiltinOperator.CUSTOM:
                name = (oc.CustomCode() or b"?").decode(errors="replace")
                opcodes.append(("custom", name))
            else:
                opcodes.append(("builtin", BUILTIN_NAMES.get(code, str(code))))

        ops = collections.Counter()
        custom = collections.Counter()
        npu = collections.Counter()
        dtypes = collections.Counter()
        for s in range(n_sub):
            sg = model.Subgraphs(s)
            for t in range(sg.TensorsLength()):
                dtypes[TENSOR_TYPES.get(sg.Tensors(t).Type(), "?")] += 1
            for o in range(sg.OperatorsLength()):
                op = sg.Operators(o)
                kind, name = opcodes[op.OpcodeIndex()]
                if kind == "custom":
                    custom[name] += 1
                    if NPU_CUSTOM_OPS.search(name):
                        npu[name] += 1
                    info["custom_options_bytes"] += op.CustomOptionsLength()
                    info["custom_options_bytes"] += op.LargeCustomOptionsSize()
                else:
                    ops[name] += 1

            def shapes(idx_fn, n):
                out = []
                for k in range(n):
                    t = sg.Tensors(idx_fn(k))
                    out.append({
                        "name": (t.Name() or b"").decode(errors="replace"),
                        "shape": t.ShapeAsNumpy().tolist() if t.ShapeLength() else [],
                        "dtype": TENSOR_TYPES.get(t.Type(), "?"),
                    })
                return out

            info["subgraphs"].append({
                "name": (sg.Name() or b"").decode(errors="replace"),
                "ops": sg.OperatorsLength(),
                "tensors": sg.TensorsLength(),
                "inputs": shapes(sg.Inputs, sg.InputsLength()),
                "outputs": shapes(sg.Outputs, sg.OutputsLength()),
            })

        for b in range(model.BuffersLength()):
            buf = model.Buffers(b)
            info["buffer_bytes"] += buf.DataLength()
            if buf.Offset() > 1:
                info["external_buffer_bytes"] += buf.Size()
    except Exception as e:  # malformed or false-positive TFL3 hit
        if not info["subgraphs"]:
            return None
        info["parse_error"] = repr(e)

    info["ops"] = dict(ops.most_common())
    info["custom_ops"] = dict(custom.most_common())
    info["npu_custom_ops"] = dict(npu.most_common())
    info["dtypes"] = dict(dtypes.most_common())
    info["verdict"] = verdict(info)
    return info


def verdict(info):
    n_builtin = sum(info["ops"].values())
    n_npu = sum(info["npu_custom_ops"].values())
    if n_npu and n_builtin <= 2 * n_npu + 4:
        return ("NPU_COMPILED: graph is (almost) only accelerator dispatch ops. "
                "The weights/program live in an opaque blob; NOT recompilable "
                "for another Tensor without the source graph.")
    if n_npu:
        return ("MIXED: part runs as precompiled NPU code, the rest is plain "
                "LiteRT ops. The plain part is recompilable; check what the "
                "dispatch ops cover.")
    if info["custom_ops"]:
        return ("PLAIN+CUSTOM: plain LiteRT graph with app-specific custom ops "
                "(need their CPU kernels). Recompilable if the compiler accepts it.")
    return ("PLAIN: ordinary LiteRT graph. Good candidate for AOT compile to "
            "Tensor_G3 or for the GPU delegate.")


def find_tfl3(data):
    """Offsets of embedded TFLite flatbuffers (file id 'TFL3' at +4)."""
    hits = []
    for m in re.finditer(b"TFL3", data):
        base = m.start() - 4
        if base >= 0:
            hits.append(base)
    return hits


def scan_blob(path, data, report):
    entry = {"path": path, "size": len(data)}
    lower = path.lower()

    kw = collections.Counter(
        m.group(0).decode(errors="replace").lower()
        for m in KEYWORD_RE.finditer(data)
    )
    if KEYWORD_RE.search(path.encode()):
        entry["name_hit"] = True
    if kw:
        entry["keywords"] = dict(kw.most_common(12))

    models = []
    for base in find_tfl3(data):
        info = analyze_tflite(data, base)
        if info:
            info["offset"] = base
            models.append(info)
    if models:
        entry["tflite"] = models

    # Small config/manifest files (e.g. MDD manifests for "centaur"): keep
    # their printable strings, they hold file names, URLs, sizes and hashes.
    if len(data) <= 64 * 1024 and (kw or entry.get("name_hit")) and not models:
        strings = [s.decode() for s in re.findall(rb"[\x20-\x7e]{4,}", data)]
        entry["strings"] = strings[:200]

    interesting = (models or entry.get("name_hit")
                   or (kw and lower.endswith(MODEL_EXT + (".so",)))
                   or (lower.endswith(MODEL_EXT) and len(data) >= MIN_BLOB))
    if interesting:
        report.append(entry)


def walk_zip(zbytes, prefix, report, depth=0):
    try:
        zf = zipfile.ZipFile(io.BytesIO(zbytes))
    except zipfile.BadZipFile:
        return
    for zi in zf.infolist():
        if zi.is_dir():
            continue
        name = f"{prefix}!/{zi.filename}"
        data = zf.read(zi)
        if depth < 4 and zi.filename.lower().endswith((".apk", ".zip", ".apks", ".xapk", ".jar")):
            walk_zip(data, name, report, depth + 1)
        else:
            scan_blob(name, data, report)


def scan_path(path, report):
    if os.path.isdir(path):
        for root, _, files in os.walk(path):
            for f in files:
                scan_path(os.path.join(root, f), report)
        return
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:4] == b"PK\x03\x04":
        walk_zip(data, path, report)
    else:
        scan_blob(path, data, report)


def print_report(report):
    if not report:
        print("Nothing interesting found.")
        return
    # Models first, biggest first.
    report.sort(key=lambda e: (not e.get("tflite"), -e["size"]))
    for e in report:
        print("=" * 78)
        print(f"{e['path']}  [{human(e['size'])}]")
        if e.get("keywords"):
            print("  keywords:", ", ".join(f"{k}x{v}" for k, v in e["keywords"].items()))
        for st in e.get("strings", []):
            print("  |", st)
        for m in e.get("tflite", []):
            print(f"  -- TFLite @0x{m['offset']:x}  schema v{m['version']}  "
                  f"buffers {human(m['buffer_bytes'])}"
                  + (f" + external {human(m['external_buffer_bytes'])}" if m['external_buffer_bytes'] else "")
                  + (f"  custom_options {human(m['custom_options_bytes'])}" if m['custom_options_bytes'] else ""))
            if m.get("description"):
                print(f"     description: {m['description'][:100]}")
            if m["metadata"]:
                print(f"     metadata: {m['metadata']}")
            for sg in m["subgraphs"][:6]:
                ins = "; ".join(f"{t['name']}{t['shape']}:{t['dtype']}" for t in sg["inputs"][:4])
                outs = "; ".join(f"{t['name']}{t['shape']}:{t['dtype']}" for t in sg["outputs"][:4])
                print(f"     subgraph '{sg['name']}': {sg['ops']} ops, {sg['tensors']} tensors")
                print(f"        in : {ins}")
                print(f"        out: {outs}")
            if len(m["subgraphs"]) > 6:
                print(f"     ... {len(m['subgraphs']) - 6} more subgraphs")
            top = list(m["ops"].items())[:12]
            print("     builtin ops:", ", ".join(f"{k}x{v}" for k, v in top) or "-")
            if m["custom_ops"]:
                print("     custom ops :", ", ".join(f"{k}x{v}" for k, v in m["custom_ops"].items()))
            print("     dtypes     :", ", ".join(f"{k}x{v}" for k, v in m["dtypes"].items()))
            print("     VERDICT    :", m["verdict"])
            if m.get("parse_error"):
                print("     (partial parse:", m["parse_error"], ")")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--json", help="also write the full report as JSON")
    args = ap.parse_args()

    report = []
    for p in args.inputs:
        scan_path(p, report)
    print_report(report)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(report, fh, indent=1)
        print(f"\nJSON report: {args.json}")


if __name__ == "__main__":
    main()
