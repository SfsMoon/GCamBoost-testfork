#!/usr/bin/env python3
"""Build Pro Res Zoom (centaur) encoder/decoder models from TAESD
(Tiny AutoEncoder for Stable Diffusion, MIT licence, github.com/madebyollin/taesd).

encoder: image_inputs [1,1024,1024,3] -> latent [1,128,128,8]
  ch 0..3  TAESD latent of the image normalised to [0,1]
  ch 4, 5  the per-image min and max used for that normalisation
  ch 6, 7  zero
decoder: latent [1,128,128,8] -> [1,1024,1024,3], TAESD decode, then the
  [0,1] output is mapped back to [min, max]. So whatever value range GCam
  feeds the encoder, the decoder returns the same range.

Use with the schedule-free v-prediction UNet stub (unet_v_auto from
make_stub_pipeline.py), which makes the denoised latent equal the encoder
latent.

--scale 2 / 4 runs TAESD at 512^2 / 256^2 inside (4x / 16x less compute and
activation memory): the encoder averages the input down first and spreads
the smaller latent over 128^2 (nearest), the decoder averages it back and
upsamples its output bilinearly to 1024^2.

Usage: python make_taesd_pipeline.py TAESD_SAFETENSORS OUT_DIR [--scale N] [--check IMAGE]
  TAESD_SAFETENSORS: diffusion_pytorch_model.safetensors from
  huggingface.co/madebyollin/taesd
"""
import argparse
import os

import numpy as np
import tensorflow as tf
from safetensors.numpy import load_file

from make_stub_pipeline import convert, patch

ENC_LAYERS = ["c", "b", "s", "b", "b", "b", "s", "b", "b", "b", "s", "b", "b", "b", "c"]
DEC_LAYERS = ["c", "r", "b", "b", "b", "u", "c", "b", "b", "b", "u", "c", "b", "b", "b", "u", "c", "b", "c"]


def conv(x, w, b=None, stride=1):
    # PyTorch padding=1 on both sides (TF "SAME" pads asymmetrically for stride 2)
    x = tf.pad(x, [[0, 0], [1, 1], [1, 1], [0, 0]])
    y = tf.nn.conv2d(x, tf.constant(w.transpose(2, 3, 1, 0)), stride, "VALID")
    return y if b is None else y + tf.constant(b)


def block(x, W, p):
    h = tf.nn.relu(conv(x, W[p + ".conv.0.weight"], W[p + ".conv.0.bias"]))
    h = tf.nn.relu(conv(h, W[p + ".conv.2.weight"], W[p + ".conv.2.bias"]))
    h = conv(h, W[p + ".conv.4.weight"], W[p + ".conv.4.bias"])
    return tf.nn.relu(h + x)


def run(x, W, prefix, layers):
    for i, kind in enumerate(layers):
        p = "%s.layers.%d" % (prefix, i)
        if kind == "c":
            x = conv(x, W[p + ".weight"], W.get(p + ".bias"))
        elif kind == "s":
            x = conv(x, W[p + ".weight"], W.get(p + ".bias"), stride=2)
        elif kind == "b":
            x = block(x, W, p)
        elif kind == "r":
            x = tf.nn.relu(x)
        elif kind == "u":
            n = x.shape[1] * 2
            x = tf.image.resize(x, (n, n), method="nearest")
    return x


def taesd_encode(x01, W):
    return run(x01, W, "encoder", ENC_LAYERS)


def taesd_decode(lat, W):
    lat = tf.tanh(lat / 3.0) * 3.0
    return run(lat, W, "decoder", DEC_LAYERS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("out")
    ap.add_argument("--scale", type=int, default=1, choices=(1, 2, 4))
    ap.add_argument("--check", help="RGB image to test the round trip on CPU")
    a = ap.parse_args()
    W = load_file(a.weights)
    f = a.scale
    os.makedirs(a.out, exist_ok=True)

    def enc(image_inputs):
        lo = tf.reduce_min(image_inputs)
        hi = tf.reduce_max(image_inputs)
        x01 = (image_inputs - lo) / tf.maximum(hi - lo, 1e-6)
        if f > 1:
            x01 = tf.nn.avg_pool2d(x01, f, f, "VALID")
        lat = taesd_encode(x01, W)                                     # (128/f)^2 x 4
        if f > 1:
            lat = tf.image.resize(lat, (128, 128), method="nearest")
        one = tf.ones_like(lat[..., 0:1])
        return {"output_0": tf.concat([lat, one * lo, one * hi, one * 0.0, one * 0.0], -1)}

    def dec(latents):
        lo = tf.reduce_mean(latents[..., 4:5])
        hi = tf.reduce_mean(latents[..., 5:6])
        lat = latents[..., 0:4]
        if f > 1:
            lat = tf.nn.avg_pool2d(lat, f, f, "VALID")
        y = tf.clip_by_value(taesd_decode(lat, W), 0.0, 1.0)
        if f > 1:
            y = tf.image.resize(y, (1024, 1024), method="bilinear")
        return {"output_0": y * (hi - lo) + lo}

    models = {"encoder": patch(convert(enc, [("image_inputs", (1, 1024, 1024, 3))])),
              "decoder": patch(convert(dec, [("latents", (1, 128, 128, 8))]))}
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
        print("latent range", float(z[..., :4].min()), float(z[..., :4].max()), "lo/hi", float(z[0, 0, 0, 4]), float(z[0, 0, 0, 5]))
        print("round trip PSNR %.2f dB" % (10 * np.log10(1.0 / mse)))
        Image.fromarray(np.uint8(np.clip((y[0] + 1) / 2 * 255, 0, 255))).save(os.path.join(a.out, "check_roundtrip.png"))


if __name__ == "__main__":
    main()
