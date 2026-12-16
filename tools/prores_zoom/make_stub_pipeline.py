#!/usr/bin/env python3
"""Build stub (plain float, CPU) replacements for the five TPU models of the
Pro Res Zoom (centaur) pipeline, with the exact tensor names, shapes,
signature keys and output order of the p25 originals.

The encoder packs a 256x256 YUV420 version of its 1024x1024 input into latent
channels 0..5 (Y as space_to_depth(2) in 0..3, U and V at 128x128 in 4 and 5).
The decoder unpacks it, upsamples 4x and draws a magenta 48x48 marker in the
top-left corner, so a saved photo shows whether our decoder output reached it.

UNet variants, to learn how the native scheduler combines its output:
  unet_zero    output = 0
  unet_lo      output = sample[..., 0:8]
  unet_hi      output = sample[..., 8:16]

Scheduler-calibration UNets: the output is chosen so that, if the guess about
the prediction type and noise schedule is right, the denoised latent equals
sample[..., 8:16] (assumed to be the encoder latent); the photo then shows the
clean stub round trip with the magenta marker.
  unet_v_sl    v-prediction, SD "scaled_linear" betas (0.00085..0.012)
  unet_v_lin   v-prediction, linear betas (0.0001..0.02)
  unet_eps_sl  epsilon-prediction, scaled_linear
  unet_v_cos   v-prediction, cosine (squaredcos_cap_v2) schedule
  unet_v_slz   v-prediction, scaled_linear rescaled to zero terminal SNR
  unet_v_auto  v-prediction, schedule-free: estimates a, b in
               x_t = a*z + b*noise from the latent itself (a = <x_t,z>/<z,z>,
               b = std(x_t - a*z)) and returns v = (a*x_t - z)/b

Usage: python make_stub_pipeline.py OUT_DIR [--k 1.0]
"""
import argparse
import os
import tempfile

import numpy as np
import tensorflow as tf
from tensorflow.lite.python import schema_py_generated as S
import flatbuffers

LUMA = (0.299, 0.587, 0.114)
AUX_VALUE = 0.5  # aux model (F_6762…) output; its meaning is unknown


def luma(x):
    return x[..., 0:1] * LUMA[0] + x[..., 1:2] * LUMA[1] + x[..., 2:3] * LUMA[2]


def convert(fn, specs, rep=None, fp16=False):
    """specs: list of (arg name, shape). Returns tflite bytes.
    rep: representative-data generator; if given, the model is fully
    integer-quantized with uint8 input and outputs (as the original seg).
    fp16: store the weights as float16 (half the file size; the TPU computes in fp16 anyway)."""
    class M(tf.Module):
        pass
    m = M()
    sig = [tf.TensorSpec(s, tf.float32, name=n) for n, s in specs]
    m.f = tf.function(fn, input_signature=sig)
    d = tempfile.mkdtemp()
    tf.saved_model.save(m, d, signatures={"serving_default": m.f.get_concrete_function()})
    c = tf.lite.TFLiteConverter.from_saved_model(d, signature_keys=["serving_default"])
    if rep is None:
        c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
        if fp16:
            c.optimizations = [tf.lite.Optimize.DEFAULT]
            c.target_spec.supported_types = [tf.float16]
    else:
        c.optimizations = [tf.lite.Optimize.DEFAULT]
        c.representative_dataset = rep
        c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        c.inference_input_type = tf.uint8
        c.inference_output_type = tf.uint8
    return c.convert()


SEG_OUT = {"class_mask": 0, "mid_person_probability_mask": 1, "person_probability_mask": 2,
           "skin_probability_mask": 3, "small_person_probability_mask": 4, "winner_class_probability_mask": 5}


# I/O quantization of the original seg model (tensor name -> (scale, zero point))
SEG_QUANT = {"serving_default_image:0": (0.018658448, 114)}
SEG_QUANT.update({"StatefulPartitionedCall:%d" % i: (1.0, 0) for i in range(6)})


def patch(buf, out_order=None, quant=None):
    """Name the I/O tensors as the originals do (serving_default_<key>:0 and
    StatefulPartitionedCall:<n>), name the subgraph 'main' and, if out_order
    (list of tensor names) is given, reorder the subgraph outputs."""
    m = S.ModelT.InitFromObj(S.Model.GetRootAsModel(buf, 0))
    sg = m.subgraphs[0]
    sg.name = b"main"
    sd = m.signatureDefs[0]
    for t in sd.inputs:
        sg.tensors[t.tensorIndex].name = b"serving_default_" + t.name + b":0"
    for t in sd.outputs:
        sg.tensors[t.tensorIndex].name = b"StatefulPartitionedCall:%d" % SEG_OUT.get(t.name.decode(), 0)
    if quant:
        for i in list(sg.inputs) + list(sg.outputs):
            t = sg.tensors[i]
            if t.name.decode() in quant:
                sc, zp = quant[t.name.decode()]
                t.quantization.scale, t.quantization.zeroPoint = [sc], [zp]
    if out_order:
        by_name = {sg.tensors[i].name.decode(): i for i in sg.outputs}
        sg.outputs = [by_name[n] for n in out_order]
    b = flatbuffers.Builder(len(buf) + 1024)
    b.Finish(m.Pack(b), file_identifier=b"TFL3")
    return bytes(b.Output())


def describe(buf):
    m = S.Model.GetRootAsModel(buf, 0)
    sg = m.Subgraphs(0)
    t = lambda i: (sg.Tensors(i).Name().decode(), list(sg.Tensors(i).ShapeAsNumpy()) if sg.Tensors(i).ShapeLength() else [])
    return [t(sg.Inputs(i)) for i in range(sg.InputsLength())], [t(sg.Outputs(i)) for i in range(sg.OutputsLength())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--k", type=float, default=1.0, help="latent scale")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    K = a.k
    models = {}

    # person / skin segmentation (F_089e…, 31d53482): all-zero masks.
    # The original has uint8 input and outputs (quantized I/O), and GCam's
    # picko segmenter aborts (unordered_map::at) on a float model, so this
    # one is fully integer-quantized; outputs are < 0.5 and so read as 0.
    def seg(image):
        z = tf.nn.avg_pool2d(image[..., 0:1], 8, 8, "VALID") * 0.01  # 80x80
        # distinct scale per output so the converter does not merge identical tensors
        r = lambda n, k: tf.image.resize(z, (n, n), method="nearest") * float(k)
        return {"class_mask": r(160, 1), "mid_person_probability_mask": r(320, 2),
                "person_probability_mask": r(640, 3), "skin_probability_mask": r(640, 4),
                "small_person_probability_mask": r(80, 5), "winner_class_probability_mask": r(160, 6)}
    def seg_rep():
        for _ in range(8):
            yield {"image": tf.random.uniform((1, 640, 640, 3), -2.13, 2.63)}
    models["seg"] = patch(convert(seg, [("image", (1, 640, 640, 3))], rep=seg_rep),
                          quant=SEG_QUANT, out_order=["StatefulPartitionedCall:3", "StatefulPartitionedCall:1", "StatefulPartitionedCall:4",
                           "StatefulPartitionedCall:5", "StatefulPartitionedCall:0", "StatefulPartitionedCall:2"])

    # F_6762… (df87d79c): [1,256,384,2] -> [1,128,192,1], zeros
    def aux(source):
        # tiny input-dependent term: a constant output gets folded into a
        # read-only buffer, and GCam cannot bind its own buffer to it
        return {"output": tf.nn.avg_pool2d(source[..., 0:1], 2, 2, "VALID") * 1e-20 + AUX_VALUE}
    models["aux"] = patch(convert(aux, [("source", (1, 256, 384, 2))]))

    # encoder: 1024^2 RGB -> latent 128^2 x 8
    def enc(image_inputs):
        y = luma(tf.nn.avg_pool2d(image_inputs, 4, 4, "VALID"))          # 256^2
        c = tf.nn.avg_pool2d(image_inputs, 8, 8, "VALID")                 # 128^2
        yc = luma(c)
        u = c[..., 2:3] - yc
        v = c[..., 0:1] - yc
        lat = tf.concat([tf.nn.space_to_depth(y, 2), u, v, yc * 0.0, yc * 0.0], -1)
        return {"output_0": lat * K}
    models["encoder"] = patch(convert(enc, [("image_inputs", (1, 1024, 1024, 3))]))

    # decoder: latent -> 1024^2 RGB, plus a magenta marker top-left
    def dec(latents):
        lat = latents / K
        y = tf.nn.depth_to_space(lat[..., 0:4], 2)                       # 256^2
        uv = tf.image.resize(lat[..., 4:6], (256, 256), method="bilinear")
        r = y + uv[..., 1:2]
        b = y + uv[..., 0:1]
        g = (y - LUMA[0] * r - LUMA[2] * b) / LUMA[1]
        img = tf.image.resize(tf.concat([r, g, b], -1), (1024, 1024), method="bilinear")
        mx = tf.reduce_max(img)
        mn = tf.reduce_min(img)
        mark = tf.pad(tf.ones((1, 48, 48, 1)), [[0, 0], [0, 976], [0, 976], [0, 0]])
        magenta = tf.concat([mark * mx, mark * mn, mark * mx], -1)
        img = img * (1.0 - mark) + magenta
        return {"output_0": img}
    models["decoder"] = patch(convert(dec, [("latents", (1, 128, 128, 8))]))

    unet_specs = [("encoder_hidden_states", (1, 77, 1024)), ("sample", (1, 128, 128, 16)), ("timesteps", ())]
    # every input must feed an op: an unused input is dropped from the compiled
    # DarwiNN executable and GCam's inference engine then aborts with
    # "unordered_map::at: key not found" when it binds a buffer to it.
    # (0.0 * x gets folded away by the converter, so use a tiny factor.)
    keep = lambda e, t: 1e-20 * (tf.reduce_mean(e) + t)
    for name, f in {
        "unet_zero": lambda s: s[..., 0:8] * 1e-20,
        "unet_lo": lambda s: s[..., 0:8],
        "unet_hi": lambda s: s[..., 8:16],
    }.items():
        def make(f):
            def u(encoder_hidden_states, sample, timesteps):
                return {"output_0": f(sample) + keep(encoder_hidden_states, timesteps)}
            return u
        models[name] = patch(convert(make(f), unet_specs))

    # log(alpha_bar(t)) as a polynomial in t/1000, so the graph needs only
    # elementwise ops on the scalar timestep (no GATHER on the TPU)
    def ab_poly(betas, deg=7):
        t = np.arange(1000)
        lab = np.cumsum(np.log1p(-betas))
        c = np.polyfit(t / 1000.0, lab, deg)
        assert np.abs(np.polyval(c, t / 1000.0) - lab).max() < 1e-3
        return [float(x) for x in c]
    sched = {"sl": ab_poly(np.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000) ** 2),
             "lin": ab_poly(np.linspace(0.0001, 0.02, 1000))}

    def cos_betas(s=0.008):
        f = lambda t: np.cos((t / 1000 + s) / (1 + s) * np.pi / 2) ** 2
        t = np.arange(1000)
        return np.minimum(1 - f(t + 1) / f(t), 0.999)

    def zsnr(b):
        a = np.sqrt(np.cumprod(1 - b))
        a = (a - a[-1]) * a[0] / (a[0] - a[-1])
        ab = a ** 2
        return 1 - np.concatenate([ab[:1], ab[1:] / ab[:-1]])

    # sqrt(alpha_bar) fitted directly (alpha_bar reaches 0 for these, so log
    # does not work); sqrt(1 - alpha_bar) is derived from it in the graph
    def sa_poly(betas, deg=9):
        t = np.arange(1000) / 1000.0
        y = np.sqrt(np.cumprod(1 - betas))
        c = np.polyfit(t, y, deg)
        assert np.abs(np.polyval(c, t) - y).max() < 5e-3, np.abs(np.polyval(c, t) - y).max()
        return [float(x) for x in c]

    def poly(coef, x):
        r = tf.zeros_like(x)
        for c in coef:
            r = r * x + c
        return r

    def make_cal2(cs):
        def u(encoder_hidden_states, sample, timesteps):
            x = timesteps / 1000.0
            sa = tf.clip_by_value(poly(cs, x), 0.0, 1.0)
            s1 = tf.sqrt(tf.maximum(1.0 - sa * sa, 1e-6))
            xt, x0 = sample[..., 0:8], sample[..., 8:16]
            return {"output_0": (sa * xt - x0) / s1 + 1e-20 * tf.reduce_mean(encoder_hidden_states)}
        return u

    def make_auto():
        def u(encoder_hidden_states, sample, timesteps):
            xt, z = sample[..., 0:8], sample[..., 8:16]
            a = tf.reduce_mean(xt * z) / tf.maximum(tf.reduce_mean(z * z), 1e-12)
            r = xt - a * z
            b = tf.sqrt(tf.maximum(tf.reduce_mean(r * r), 1e-12))
            return {"output_0": (a * xt - z) / b + 1e-20 * (tf.reduce_mean(encoder_hidden_states) + timesteps)}
        return u

    def make_cal(coef, pred):
        def u(encoder_hidden_states, sample, timesteps):
            x = timesteps / 1000.0
            lab = tf.zeros_like(x)
            for c in coef:
                lab = lab * x + c
            ab = tf.exp(lab)
            sa, s1 = tf.sqrt(ab), tf.sqrt(tf.maximum(1.0 - ab, 1e-6))
            xt, x0 = sample[..., 0:8], sample[..., 8:16]
            if pred == "v":
                out = (sa * xt - x0) / s1
            else:
                out = (xt - sa * x0) / s1
            return {"output_0": out + 1e-20 * tf.reduce_mean(encoder_hidden_states)}
        return u
    for name, coef, pred in [("unet_v_sl", sched["sl"], "v"), ("unet_v_lin", sched["lin"], "v"),
                             ("unet_eps_sl", sched["sl"], "eps")]:
        models[name] = patch(convert(make_cal(coef, pred), unet_specs))
    models["unet_v_cos"] = patch(convert(make_cal2(sa_poly(cos_betas())), unet_specs))
    models["unet_v_slz"] = patch(convert(make_cal2(sa_poly(zsnr(np.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000) ** 2))), unet_specs))
    models["unet_v_auto"] = patch(convert(make_auto(), unet_specs))

    for n, buf in models.items():
        m = S.Model.GetRootAsModel(buf, 0)
        sg = m.Subgraphs(0)
        for i in range(sg.OutputsLength()):
            assert m.Buffers(sg.Tensors(sg.Outputs(i)).Buffer()).DataLength() == 0, f"{n}: constant output"
        used = {sg.Operators(j).Inputs(k) for j in range(sg.OperatorsLength())
                for k in range(sg.Operators(j).InputsLength())}
        for i in range(sg.InputsLength()):
            assert sg.Inputs(i) in used, f"{n}: input {sg.Tensors(sg.Inputs(i)).Name()} is not used by any op"
        p = os.path.join(a.out, n + ".tflite")
        open(p, "wb").write(buf)
        print(n, len(buf), *describe(buf))


if __name__ == "__main__":
    main()
