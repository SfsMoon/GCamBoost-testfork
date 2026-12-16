#!/usr/bin/env python3
"""Check how the on-device compiler packed a TFLite model's int8 weights for rio_a0.

Takes the source TFLite model and the raw DGC0 package that tpu_compile wrote.
For every CONV_2D / DEPTHWISE_CONV_2D / FULLY_CONNECTED int8 weight tensor it
finds the tensor in the package and checks it against one of two layouts
(see FINDINGS.md, "rio_a0 weight packing"):

  A  groups of 8 output channels, 16-byte input chunks (input bytes % 16 == 0)
       chunk(o, ib) at p0 + (o//8)*G + ib*128 + (o%8)*16,
       G = 8*I_bytes + 384 (int8) or + 128 (fp16)
  B  groups of Gc output channels (32; 16 for depthwise), 4-byte input chunks,
       I padded to a multiple of 4
       chunk(o, i4) at p0 + (o//Gc)*Gs + i4*Gc*4 + (o%Gc)*4

int8 weights are stored as uint8 = int8 ^ 0x80; float32 weights as fp16.
Chunk sizes are in bytes (16 B = 8 fp16 values, 4 B = 2 fp16 values).

Usage: python3 rio_layout.py model.tflite package.bin
"""
import sys

import numpy as np
import tflite


def chunk(buf, off, n):
    return bytes(buf[off:off + n])


def main():
    src = open(sys.argv[1], "rb").read()
    pkg = memoryview(open(sys.argv[2], "rb").read())
    raw = pkg.obj
    m = tflite.Model.GetRootAs(src, 0)
    sg = m.Subgraphs(0)
    opn = {v: k for k, v in vars(tflite.BuiltinOperator).items() if not k.startswith("_")}
    tot = done = 0
    for oi in range(sg.OperatorsLength()):
        op = sg.Operators(oi)
        ins = list(op.InputsAsNumpy())
        code = opn.get(m.OperatorCodes(op.OpcodeIndex()).BuiltinCode(), "?")
        if len(ins) < 2 or ins[1] < 0 or code not in ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED"):
            continue
        t = sg.Tensors(ins[1])
        d = m.Buffers(t.Buffer()).DataAsNumpy()
        if not hasattr(d, "tobytes") or t.Type() not in (0, 9):  # float32 / int8
            continue
        shp = tuple(int(x) for x in t.ShapeAsNumpy())
        if t.Type() == 9:
            w = np.frombuffer(d.tobytes(), np.uint8) ^ 0x80
        else:
            w = np.frombuffer(d.tobytes(), np.float32).astype(np.float16)
        f = w.reshape(-1, shp[3]).T if code == "DEPTHWISE_CONV_2D" else w.reshape(shp[0], -1)
        es = f.itemsize
        f = np.ascontiguousarray(f).view(np.uint8)  # rows of bytes
        n_out, n_in = f.shape
        tot += f.size
        verdict = "not found"

        p0 = raw.find(f[0, :16].tobytes()) if n_in >= 16 else -1
        if p0 >= 0 and n_in % 16 == 0 and n_out % 8 == 0:
            # header per 8-channel group: 384 B for int8, 128 B for fp16
            g_stride = raw.find(f[8, :16].tobytes(), p0) - p0 if n_out > 8 else 0
            if all(chunk(pkg, p0 + g * g_stride + ib * 128 + r * 16, 16) == f[g * 8 + r, ib * 16:ib * 16 + 16].tobytes()
                   for g in range(n_out // 8) for r in range(8) for ib in range(n_in // 16)):
                done += f.size
                print(f"{oi:4} {code:18} {n_out}x{n_in // es:<6} A  @{p0}  group stride {g_stride}")
                continue

        p0 = raw.find(f[0, :4].tobytes())
        if p0 >= 0:
            gc = 16 if code == "DEPTHWISE_CONV_2D" else 32
            n_in_p = (n_in + 3) // 4 * 4  # bytes
            fp = np.zeros((n_out, n_in_p), np.uint8)
            fp[:, :n_in] = f
            g_stride = raw.find(f[gc, :4].tobytes(), p0) - p0 if n_out > gc else 0
            good = sum(chunk(pkg, p0 + (o // gc) * g_stride + i4 * gc * 4 + (o % gc) * 4, 4) == fp[o, i4 * 4:i4 * 4 + 4].tobytes()
                       for o in range(n_out) for i4 in range(n_in_p // 4))
            n = n_out * n_in_p // 4
            if good == n:
                done += f.size
            verdict = f"B  @{p0}  group stride {g_stride}  {good}/{n} chunks"
        print(f"{oi:4} {code:18} {n_out}x{n_in // es:<6} {verdict}")
    if not tot:
        sys.exit("no int8/float32 weight tensors found")
    print(f"decoded exactly: {done}/{tot} weight bytes ({100 * done / tot:.2f}%)")


if __name__ == "__main__":
    main()
