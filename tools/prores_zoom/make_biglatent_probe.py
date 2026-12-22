#!/usr/bin/env python3
"""Probe: does GCam's centaur pipeline accept a bigger latent than 128x128x8?

Builds encoder / unet_v_auto / decoder with a latent of [1,S,S,8] (S = 256 by
default, 4x the values of the original), plus the seg and aux stubs, so the
folder can be installed with install_stub.sh DIR unet_v_auto.

Layout (the 256^2 base layout of make_esr_pipeline.py scaled to S):
  ch 0..3  luma at 2S x 2S as space_to_depth(2)
  ch 4, 5  Cb, Cr at S x S
  ch 6, 7  min / max of the input
The decoder rebuilds the 2S^2 picture, resizes it bilinearly to the output size and
draws a green 48x48 marker in the top-left corner, so the photo shows that the
big-latent path reached the output. No upscaler: this only tests the shapes,
and at S = 256 the photo keeps 512^2 of real luma.

--in and --out change the encoder input and decoder output sizes, to test
whether GCam follows the model's shapes there too.

Usage: python make_biglatent_probe.py OUT [--size 256] [--in 1024] [--out 1024] [--color 0,1,0]
"""
import argparse
import os

import tensorflow as tf

from make_esr_pipeline import rgb2ycc, ycc2rgb
import make_stub_pipeline as msp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--size", type=int, default=256, help="latent height/width")
    ap.add_argument("--in", dest="inp", type=int, default=1024, help="encoder input size")
    ap.add_argument("--out", dest="outp", type=int, default=1024, help="decoder output size")
    ap.add_argument("--color", default="0,1,0", help="marker RGB in [0,1]")
    ap.add_argument("--roll", action="store_true",
                    help="instead of the marker, roll the picture by a quarter down and right, so the part of the "
                         "square that GCam cuts off (right in portrait, bottom in landscape) lands in the photo")
    a = ap.parse_args()
    S, N, M = a.size, a.inp, a.outp
    color = [float(v) for v in a.color.split(",")]
    assert N % (2 * S) == 0, "2 * size must divide the input size"
    os.makedirs(a.out, exist_ok=True)

    def enc(image_inputs):
        lo = tf.reduce_min(image_inputs)
        hi = tf.reduce_max(image_inputs)
        x = (image_inputs - lo) / tf.maximum(hi - lo, 1e-6)
        k = N // (2 * S)
        if k > 1:
            x = tf.nn.avg_pool2d(x, k, k, "VALID")
        y, cb, cr = rgb2ycc(x)
        c = tf.nn.avg_pool2d(tf.concat([cb, cr], -1), 2, 2, "VALID")
        one = tf.ones_like(c[..., 0:1])
        return {"output_0": tf.concat([tf.nn.space_to_depth(y, 2), c, one * lo, one * hi], -1)}

    def dec(latents):
        lo = tf.reduce_mean(latents[..., 6:7])
        hi = tf.reduce_mean(latents[..., 7:8])
        y = tf.nn.depth_to_space(latents[..., 0:4], 2)
        c = tf.image.resize(latents[..., 4:6], (2 * S, 2 * S), method="bilinear")
        x = tf.clip_by_value(ycc2rgb(y, c[..., 0:1], c[..., 1:2]), 0.0, 1.0)
        if M != 2 * S:
            x = tf.image.resize(x, (M, M), method="bilinear")
        if a.roll:
            q = M - M // 4
            x = tf.concat([x[:, :, q:], x[:, :, :q]], 2)
            x = tf.concat([x[:, q:], x[:, :q]], 1)
            return {"output_0": x * (hi - lo) + lo}
        # marker: replace the corner by slicing and concatenation (a PAD-built mask crashes the
        # on-device compiler with a null dereference; a constant mask works but is a big file)
        block = tf.ones((1, 48, 48, 3)) * tf.constant(color) + 1e-20 * lo
        top = tf.concat([block, x[:, :48, 48:]], 2)
        x = tf.concat([top, x[:, 48:]], 1)
        return {"output_0": x * (hi - lo) + lo}

    lat = (1, S, S, 8)
    models = {
        "encoder": msp.patch(msp.convert(enc, [("image_inputs", (1, N, N, 3))])),
        "decoder": msp.patch(msp.convert(dec, [("latents", lat)])),
    }

    def unet(encoder_hidden_states, sample, timesteps):
        xt, z = sample[..., 0:8], sample[..., 8:16]
        k = tf.reduce_mean(xt * z) / tf.maximum(tf.reduce_mean(z * z), 1e-12)
        r = xt - k * z
        b = tf.sqrt(tf.maximum(tf.reduce_mean(r * r), 1e-12))
        return {"output_0": (k * xt - z) / b + 1e-20 * (tf.reduce_mean(encoder_hidden_states) + timesteps)}
    models["unet_v_auto"] = msp.patch(msp.convert(
        unet, [("encoder_hidden_states", (1, 77, 1024)), ("sample", (1, S, S, 16)), ("timesteps", ())]))

    for n, buf in models.items():
        open(os.path.join(a.out, n + ".tflite"), "wb").write(buf)
        print(n, len(buf), *msp.describe(buf))


if __name__ == "__main__":
    main()
