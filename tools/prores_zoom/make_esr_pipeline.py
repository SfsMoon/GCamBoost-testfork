#!/usr/bin/env python3
"""Build Pro Res Zoom (centaur) encoder/decoder models around a x4 ESRGAN upscaler:
  --arch compact  Real-ESRGAN compact (realesr-general-x4v3, BSD-3-Clause, github.com/xinntao/Real-ESRGAN)
  --arch rrdb     ESRGAN RRDBNet x4, e.g. RealESRGAN_x4plus (BSD-3) or 4xNomos8kSC (CC-BY-4.0,
                  github.com/Phhofm/models), see rrdb_tf.py

The latent [1,128,128,8] is used as a plain 256^2 YCbCr 4:2:0 picture, so the
encoder is almost free and all the work is the x4 upscaler in the decoder:

encoder: image_inputs [1,1024,1024,3] -> latent [1,128,128,8]
  normalise to [0,1] by the per-image min/max, average down to 256^2, YCbCr
  ch 0..3  luma 256^2 packed 2x2 (space_to_depth)
  ch 4, 5  Cb, Cr at 128^2
  ch 6, 7  the per-image min and max
decoder: latent -> [1,1024,1024,3]
  unpack to 256^2 RGB, Real-ESRGAN x4 -> 1024^2, map back to [min, max]

Use with the schedule-free UNet stub (unet_v_auto from make_stub_pipeline.py),
which makes the denoised latent equal the encoder latent.

Why 256^2: at 100x on a 48 MP 5x tele the real detail in the frame is ~400 px
across, and the latent cannot carry more than 128^2 x 8 values anyway.

Usage: python make_esr_pipeline.py WEIGHTS_PTH OUT_DIR [--arch compact|rrdb] [--phase-tail] [--fp16] [--wide] [--presharpen A]
         [--wdn WDN_PTH --dn 0.5] [--check IMAGE]
"""
import argparse
import os

import numpy as np
import tensorflow as tf

import esrgan_tf
import rrdb_tf
from make_stub_pipeline import convert, patch


def rgb2ycc(x):
    r, g, b = x[..., 0:1], x[..., 1:2], x[..., 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return y, 0.564 * (b - y), 0.713 * (r - y)


def ycc2rgb(y, cb, cr):
    return tf.concat([y + 1.403 * cr, y - 0.344 * cb - 0.714 * cr, y + 1.773 * cb], -1)



L, C = 341, 85                      # wide layout: 341^2 + 2 * 85^2 + 341 = 128 * 128 * 8
NL, NC = L * L, 2 * C * C
NF = 128 * 128 * 8 - NL - NC


def layout(wide, presharpen=0.0):
    """The latent layout. Returns enc(image_inputs) -> {"output_0": latent},
    unpack(latents) -> (x [1,S,S,3] in [0,1], lo, hi) with S = 341 (wide) or 256, and
    finish(sr_out [1,4S,4S,3], lo, hi) -> {"output_0": [1,1024,1024,3]}."""

    def enc_wide(image_inputs):
        lo = tf.reduce_min(image_inputs)
        hi = tf.reduce_max(image_inputs)
        x = (image_inputs - lo) / tf.maximum(hi - lo, 1e-6)
        y, cb, cr = rgb2ycc(x)
        y = tf.nn.avg_pool2d(y, 3, 3, "VALID")                        # 341^2
        c = tf.nn.avg_pool2d(tf.concat([cb, cr], -1), 12, 12, "VALID")  # 85^2
        f = tf.concat([tf.ones((1, NF // 2)) * lo, tf.ones((1, NF - NF // 2)) * hi], -1)
        flat = tf.concat([tf.reshape(y, (1, NL)), tf.reshape(c, (1, NC)), f], -1)
        return {"output_0": tf.reshape(flat, (1, 128, 128, 8))}

    def unpack_wide(latents):
        flat = tf.reshape(latents, (1, 128 * 128 * 8))
        lo = tf.reduce_mean(flat[:, NL + NC:NL + NC + NF // 2])
        hi = tf.reduce_mean(flat[:, NL + NC + NF // 2:])
        y = tf.reshape(flat[:, :NL], (1, L, L, 1))
        c = tf.reshape(flat[:, NL:NL + NC], (1, C, C, 2))
        c = tf.image.resize(c, (L, L), method="bilinear")
        return ycc2rgb(y, c[..., 0:1], c[..., 1:2]), lo, hi

    def enc_base(image_inputs):
        lo = tf.reduce_min(image_inputs)
        hi = tf.reduce_max(image_inputs)
        x = (image_inputs - lo) / tf.maximum(hi - lo, 1e-6)
        x = tf.nn.avg_pool2d(x, 4, 4, "VALID")                       # 256^2
        y, cb, cr = rgb2ycc(x)
        c = tf.nn.avg_pool2d(tf.concat([cb, cr], -1), 2, 2, "VALID")  # 128^2
        one = tf.ones_like(c[..., 0:1])
        return {"output_0": tf.concat([tf.nn.space_to_depth(y, 2), c, one * lo, one * hi], -1)}

    def unpack_base(latents):
        lo = tf.reduce_mean(latents[..., 6:7])
        hi = tf.reduce_mean(latents[..., 7:8])
        y = tf.nn.depth_to_space(latents[..., 0:4], 2)
        c = tf.image.resize(latents[..., 4:6], (256, 256), method="bilinear")
        return ycc2rgb(y, c[..., 0:1], c[..., 1:2]), lo, hi

    def unpack(latents):
        x, lo, hi = (unpack_wide if wide else unpack_base)(latents)
        x = tf.clip_by_value(x, 0.0, 1.0)
        if presharpen:
            blur = tf.nn.avg_pool2d(x, 3, 1, "SAME")
            x = tf.clip_by_value(x + presharpen * (x - blur), 0.0, 1.0)
        return x, lo, hi

    def finish(out, lo, hi):
        out = tf.clip_by_value(out, 0.0, 1.0)
        if wide:                                                      # 1364^2 -> 1024^2
            out = tf.nn.avg_pool2d(tf.image.resize(out, (2048, 2048), method="bilinear"), 2, 2, "VALID")
        return {"output_0": out * (hi - lo) + lo}

    return (enc_wide if wide else enc_base), unpack, finish

def layout_big(presharpen=0.0):
    """Like layout(), for a 256^2x8 latent and a 2048^2 output: luma 512^2 (space_to_depth in channels 0-3),
    Cb/Cr 256^2 (4-5), min and max (6-7). Same latent as make_biglatent_probe.py --size 256."""

    def enc(image_inputs):
        lo = tf.reduce_min(image_inputs)
        hi = tf.reduce_max(image_inputs)
        x = tf.nn.avg_pool2d((image_inputs - lo) / tf.maximum(hi - lo, 1e-6), 2, 2, "VALID")
        y, cb, cr = rgb2ycc(x)
        c = tf.nn.avg_pool2d(tf.concat([cb, cr], -1), 2, 2, "VALID")
        one = tf.ones_like(c[..., 0:1])
        return {"output_0": tf.concat([tf.nn.space_to_depth(y, 2), c, one * lo, one * hi], -1)}

    def unpack(latents):
        lo = tf.reduce_mean(latents[..., 6:7])
        hi = tf.reduce_mean(latents[..., 7:8])
        y = tf.nn.depth_to_space(latents[..., 0:4], 2)
        c = tf.image.resize(latents[..., 4:6], (512, 512), method="bilinear")
        x = tf.clip_by_value(ycc2rgb(y, c[..., 0:1], c[..., 1:2]), 0.0, 1.0)
        if presharpen:
            x = tf.clip_by_value(x + presharpen * (x - tf.nn.avg_pool2d(x, 3, 1, "SAME")), 0.0, 1.0)
        return x, lo, hi

    def finish(out, lo, hi):
        return {"output_0": tf.clip_by_value(out, 0.0, 1.0) * (hi - lo) + lo}

    return enc, unpack, finish


def layout_full(presharpen=0.0):
    """Lossless luma: 512^2x8 latent = luma 1024^2 (space_to_depth, 0-3), Cb/Cr 512^2 (4-5), min and max (6-7),
    i.e. the latent of make_biglatent_probe.py --size 512. Returns unpack(latents) -> (x 512^2 for the upscaler,
    ref 1024^2, lo, hi) and finish(sr_out 2048^2, ref, lo, hi, w): back-projection, which adds w times what the
    upscaled picture, reduced to 1024^2, misses against the real one. The net keeps only the detail above 1024^2;
    everything the camera really resolved comes from the camera. presharpen: unsharp mask on the 1024^2 picture
    (5x5 box blur twice, about 3 px wide), for shots that are softer than their pixel count."""

    def unpack(latents):
        lo = tf.reduce_mean(latents[..., 6:7])
        hi = tf.reduce_mean(latents[..., 7:8])
        y = tf.nn.depth_to_space(latents[..., 0:4], 2)
        c = tf.image.resize(latents[..., 4:6], (1024, 1024), method="bilinear")
        ref = tf.clip_by_value(ycc2rgb(y, c[..., 0:1], c[..., 1:2]), 0.0, 1.0)
        if presharpen:
            blur = tf.nn.avg_pool2d(tf.nn.avg_pool2d(ref, 5, 1, "SAME"), 5, 1, "SAME")
            ref = tf.clip_by_value(ref + presharpen * (ref - blur), 0.0, 1.0)
        return tf.nn.avg_pool2d(ref, 2, 2, "VALID"), ref, lo, hi

    def finish(out, ref, lo, hi, w):
        d = ref - tf.nn.avg_pool2d(out, 2, 2, "VALID")
        out = tf.clip_by_value(out + w * tf.image.resize(d, (2048, 2048), method="bilinear"), 0.0, 1.0)
        return {"output_0": out * (hi - lo) + lo}

    return unpack, finish


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("out")
    ap.add_argument("--wdn", help="realesr-general-wdn-x4v3.pth for the denoise blend")
    ap.add_argument("--dn", type=float, default=1.0, help="1 = x4v3 only, lower = more denoise (needs --wdn)")
    ap.add_argument("--check", help="RGB image to test the round trip on CPU")
    ap.add_argument("--arch", choices=("compact", "rrdb"), default="compact")
    ap.add_argument("--phase-tail", action="store_true",
                    help="rrdb: run the last x2 stage on the space_to_depth form (no 1024^2 x 64 tensors)")
    ap.add_argument("--cut-every", type=int, default=0,
                    help="rrdb: split the decoder into Edge TPU partitions of N RRDBs (the on-device compiler "
                         "fails on bigger pieces: 2 at 256^2, 1 at 341^2)")
    ap.add_argument("--fp16", action="store_true", help="store the decoder weights as float16")
    ap.add_argument("--presharpen", type=float, default=0.0,
                    help="unsharp mask (3x3 box) of this amount on the 256^2 picture before the upscaler; "
                         "for models trained on mild degradations (e.g. 4xLSDIRCompactC), which keep the "
                         "optical blur of a 100x crop")
    ap.add_argument("--wide", action="store_true",
                    help="pack the latent flat: luma 341^2 + Cb/Cr 85^2 + min/max (1.8x the luma samples "
                         "of the 256^2 4:2:0 layout); the upscaler output 1364^2 is resized to 1024^2")
    a = ap.parse_args()
    if a.arch == "rrdb":
        sr = rrdb_tf.build(a.weights, phase_tail=a.phase_tail, cut_every=a.cut_every)
    else:
        sr = esrgan_tf.build(a.weights, a.wdn, a.dn) if a.wdn else esrgan_tf.build(a.weights)
    os.makedirs(a.out, exist_ok=True)

    enc, unpack, finish = layout(a.wide, a.presharpen)

    def dec(latents):
        x, lo, hi = unpack(latents)
        return finish(sr(x), lo, hi)
    models = {"encoder": patch(convert(enc, [("image_inputs", (1, 1024, 1024, 3))])),
              "decoder": patch(convert(dec, [("latents", (1, 128, 128, 8))], fp16=a.fp16))}
    for n, buf in models.items():
        open(os.path.join(a.out, n + ".tflite"), "wb").write(buf)
        print(n, len(buf))

    if a.check:
        from PIL import Image
        img = Image.open(a.check).convert("RGB")
        s = min(img.size)
        img = img.crop((0, 0, s, s)).resize((1024, 1024), Image.LANCZOS)
        x = np.asarray(img, np.float32)[None] / 255.0 * 2.0 - 1.0     # try a [-1,1] range
        ie = tf.lite.Interpreter(model_path=os.path.join(a.out, "encoder.tflite")); ie.allocate_tensors()
        ie.set_tensor(ie.get_input_details()[0]["index"], x); ie.invoke()
        z = ie.get_tensor(ie.get_output_details()[0]["index"])
        idd = tf.lite.Interpreter(model_path=os.path.join(a.out, "decoder.tflite")); idd.allocate_tensors()
        idd.set_tensor(idd.get_input_details()[0]["index"], z); idd.invoke()
        y = idd.get_tensor(idd.get_output_details()[0]["index"])
        mse = float(np.mean(((y - x) / 2.0) ** 2))
        zf = z.reshape(-1)
        lohi = (zf[NL + NC], zf[-1]) if a.wide else (z[0, 0, 0, 6], z[0, 0, 0, 7])
        print("lo/hi", float(lohi[0]), float(lohi[1]), "round trip PSNR %.2f dB" % (10 * np.log10(1.0 / mse)))
        Image.fromarray(np.uint8(np.clip((y[0] + 1) / 2 * 255, 0, 255))).save(os.path.join(a.out, "check_roundtrip.png"))


if __name__ == "__main__":
    main()
