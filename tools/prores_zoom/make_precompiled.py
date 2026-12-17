#!/usr/bin/env python3
"""Build a Pro Res Zoom (centaur) decoder that is already compiled for the Tensor G3 TPU, so GCam runs it with
no on-device compile: the net is cut into pieces the compiler can take, each piece is compiled (odc_emu.sh),
and the pieces are chained as edgetpu-custom-op-2 nodes (dgc_pack.assemble). The encoder stays plain TFLite
(small, compiled on the phone in seconds).

  make_precompiled.py WEIGHTS OUT_DIR [--arch rrdb|compact] [--wide] [--presharpen A] [--per-piece N] [-j 4]

Pieces (rrdb): 0 = unpack + conv_first + N RRDBs -> fea, t; then N RRDBs each; last = conv_body + x4
upsampler + finish. The on-device compiler takes at most 2 RRDBs per piece at 256^2 and 1 at 341^2 (more
fails in its sharding pass). compact: one piece.
Writes OUT_DIR/{encoder,decoder}.tflite (decoder precompiled) and OUT_DIR/plain_decoder.tflite.
"""
import argparse
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import tensorflow as tf

import dgc_pack
import esrgan_tf
import rrdb_tf
from make_esr_pipeline import layout
from make_stub_pipeline import convert, patch

LAT = "serving_default_latents:0"
OUT = "StatefulPartitionedCall:0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("out")
    ap.add_argument("--arch", choices=("rrdb", "compact"), default="rrdb")
    ap.add_argument("--wide", action="store_true")
    ap.add_argument("--presharpen", type=float, default=0.0)
    ap.add_argument("--per-piece", type=int, default=0, help="RRDBs per piece (default 1 wide, 2 otherwise)")
    ap.add_argument("-j", type=int, default=4, help="parallel compiles")
    ap.add_argument("--verify", action="store_true", help="run the plain pieces on CPU against the whole net")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    enc, unpack, finish = layout(a.wide, a.presharpen)
    S = 341 if a.wide else 256
    lat = (1, 128, 128, 8)
    sr = rrdb_tf.build(a.weights) if a.arch == "rrdb" else esrgan_tf.build(a.weights)

    def whole(latents):
        x, lo, hi = unpack(latents)
        return finish(sr(x), lo, hi)

    template = patch(convert(whole, [("latents", lat)]))
    open(os.path.join(a.out, "plain_decoder.tflite"), "wb").write(template)
    open(os.path.join(a.out, "encoder.tflite"), "wb").write(patch(convert(enc, [("image_inputs", (1, 1024, 1024, 3))])))

    pieces = []  # (tflite bytes)
    if a.arch == "compact":
        pieces.append(template)
    else:
        k = a.per_piece or (1 if a.wide else 2)
        n = sr.n
        groups = [list(range(i, min(i + k, n))) for i in range(0, n, k)]
        fshape = (1, S, S, 64)

        def first(latents):
            x, _, _ = unpack(latents)
            fea = sr.head(x)
            t = fea
            for i in groups[0]:
                t = sr.block(t, i)
            return {"fea": fea, "t": t}
        pieces.append(dgc_pack.rename_io(convert(first, [("latents", lat)]),
                                         {"latents": LAT, "fea": "fea", "t": "t%d" % groups[0][-1]}))
        for g in groups[1:]:
            def mid(t, g=g):
                for i in g:
                    t = sr.block(t, i)
                return {"t_out": t}
            pieces.append(dgc_pack.rename_io(convert(mid, [("t", fshape)]),
                                             {"t": "t%d" % (g[0] - 1), "t_out": "t%d" % g[-1]}))

        def last(latents, fea, t):
            _, lo, hi = unpack(latents)
            return finish(sr.end(fea, t), lo, hi)
        pieces.append(dgc_pack.rename_io(convert(last, [("latents", lat), ("fea", fshape), ("t", fshape)]),
                                         {"latents": LAT, "fea": "fea", "t": "t%d" % (n - 1), "output_0": OUT}))
    pdir = os.path.join(a.out, "pieces")
    os.makedirs(pdir, exist_ok=True)
    paths = []
    for i, p in enumerate(pieces):
        paths.append(os.path.join(pdir, "%02d.tflite" % i))
        open(paths[-1], "wb").write(p)
        print("piece", i, dgc_pack.io_tensors(p), flush=True)

    if a.verify:
        verify(template, pieces)

    here = os.path.dirname(os.path.abspath(__file__))

    def comp(p):
        cd = p[:-7] + "_odc/cache"
        if os.path.isdir(cd) and os.listdir(cd):        # compiled by an earlier run
            print("cached", os.path.basename(p), flush=True)
            return 0
        r = subprocess.run([os.path.join(here, "odc_emu.sh"), p, p[:-7] + "_odc"], capture_output=True, text=True)
        print(r.stdout.strip(), flush=True)
        return r.returncode
    with ThreadPoolExecutor(a.j) as ex:
        if any(list(ex.map(comp, paths))):
            raise SystemExit("compile failed")
    dgcs = []
    for p in paths:
        cd = p[:-7] + "_odc/cache"
        dgcs.append(dgc_pack.cache_body(os.path.join(cd, os.listdir(cd)[0])))
    out = dgc_pack.assemble(template, list(zip(pieces, dgcs)))
    open(os.path.join(a.out, "decoder.tflite"), "wb").write(out)
    print("decoder.tflite", len(out), "B,", len(pieces), "pieces")


def verify(template, pieces):
    """Run the plain pieces in order on CPU (tensors by name) and compare with the whole decoder."""
    rng = np.random.default_rng(0)
    z = rng.uniform(0, 1, (1, 128, 128, 8)).astype(np.float32)
    def run(buf, feeds):
        it = tf.lite.Interpreter(model_content=buf)
        it.allocate_tensors()
        for d in it.get_input_details():
            it.set_tensor(d["index"], feeds[d["name"]])
        it.invoke()
        return {d["name"]: it.get_tensor(d["index"]) for d in it.get_output_details()}
    ref = run(template, {LAT: z})[OUT]
    vals = {LAT: z}
    for p in pieces:
        vals.update(run(p, vals))
    print("verify: max |pieces - whole| = %.2e" % float(np.abs(vals[OUT] - ref).max()))


if __name__ == "__main__":
    main()
