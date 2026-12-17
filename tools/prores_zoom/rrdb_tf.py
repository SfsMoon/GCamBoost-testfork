"""Real-ESRGAN RRDBNet (RealESRGAN_x4plus / RealESRGAN_x2plus) as plain TF ops.

Weights (BSD-3-Clause, github.com/xinntao/Real-ESRGAN):
  https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
  https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth
Loaded with pth_load (no torch needed).

Network (ESRGAN): conv_first, N x RRDB (3 dense blocks of 5 convs, growth 32, LeakyReLU 0.2,
residual scale 0.2), conv_body, 2 x [nearest x2 + conv + LeakyReLU], conv_hr + LeakyReLU, conv_last.
The x2 model starts with pixel-unshuffle x2 (12 input channels) and is then the same x4 net.
Input/output RGB in [0,1]. Only conv2d, add, mul, maximum and nearest resize: all TPU friendly.

Community ESRGAN-architecture models with old-style keys (model.0 ..., e.g. 4xNomos8kSC, CC-BY-4.0,
github.com/Phhofm/models) load too.

Usage (CPU check): rrdb_tf.py WEIGHTS.pth IMAGE OUT_PREFIX [--in 256] [--blocks N]
"""
import sys

import numpy as np
import tensorflow as tf

from pth_load import load


def _lrelu(x):
    return tf.maximum(x, 0.2 * x)


_OLD = {"model.0": "conv_first", "model.3": "conv_up1", "model.6": "conv_up2", "model.8": "conv_hr",
        "model.10": "conv_last"}


def _rename(sd):
    """Old-style ESRGAN keys (model.1.sub.I.RDBr.convj.0.*), used by most community models -> new style."""
    if "conv_first.weight" in sd:
        return sd
    nb = max(int(k.split(".")[3]) for k in sd if k.startswith("model.1.sub."))  # last one is conv_body
    out = {}
    for k, v in sd.items():
        p = k.split(".")
        if p[0] == "model" and p[1] == "1":
            i = int(p[3])
            if i == nb:
                out["conv_body." + p[-1]] = v
            else:
                out[f"body.{i}.{p[4].lower()}.{p[5]}.{p[-1]}"] = v
        else:
            out[_OLD[".".join(p[:2])] + "." + p[-1]] = v
    return out


def _phase_up_conv(w, b):
    """conv3x3(nearest_up2(x)) as a 3x3 conv on the low-res x with 4 output phases (space_to_depth order)."""
    kh, kw, ci, co = w.shape
    k = np.zeros((3, 3, ci, 4 * co), np.float32)
    for a in range(2):
        for bb in range(2):
            ph = (a * 2 + bb) * co
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    k[(a + dy) // 2 + 1, (bb + dx) // 2 + 1, :, ph:ph + co] += w[dy + 1, dx + 1]
    return k, np.tile(b, 4)


def _phase_conv(w, b):
    """A 3x3 conv on a hi-res map, done on its space_to_depth(2) form (phases in, phases out)."""
    kh, kw, ci, co = w.shape
    k = np.zeros((3, 3, 4 * ci, 4 * co), np.float32)
    for a in range(2):
        for bb in range(2):
            po = (a * 2 + bb) * co
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    a2, b2 = (a + dy) % 2, (bb + dx) % 2
                    pi = (a2 * 2 + b2) * ci
                    k[(a + dy) // 2 + 1, (bb + dx) // 2 + 1, pi:pi + ci, po:po + co] += w[dy + 1, dx + 1]
    return k, np.tile(b, 4)


def _cut(t):
    """Identity on t, plus a 1-pixel side branch through ops the Edge TPU delegate does not take (SIN, CUMSUM).
    The delegate then has to end its partition here: every partition is compiled on its own, and the
    on-device compiler fails on more than ~2 RRDBs in one piece (CHECK in its sharding pass)."""
    z = tf.math.sin(tf.math.cumsum(t[:, :1, :1, :2], axis=3))[..., 1:2]
    return t + 1e-12 * z  # not 0: the converter would fold the branch away


def build(weights, blocks=None, dtype=tf.float32, phase_tail=False, cut_every=0):
    """Returns f(x[N,H,W,3] in [0,1]) -> [N,4H,4W,3] (x4plus) or [N,2H,2W,3] (x2plus).

    blocks: use only the first N RRDBs (a quality/speed knob; the net is still sensible because every
    RRDB is a residual refinement).
    phase_tail: run the last x2 stage (conv_up2, conv_hr, conv_last) on the space_to_depth form of the
    output instead, so no tensor is larger than 2H x 2W spatially (same result, ~4x the MACs there).
    cut_every: force a delegate partition boundary after every N RRDBs and before the upsampler (see _cut).
    The returned f also has f.head(x) -> fea, f.block(t, i) -> t, f.end(fea, t) -> out and f.n (number of
    RRDBs), to build the net in separately compiled pieces (make_precompiled.py)."""
    sd = _rename(load(weights))
    n_all = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("body."))
    n = n_all if blocks is None else min(blocks, n_all)
    unshuffle = sd["conv_first.weight"].shape[1] == 12

    def cw(name, perm_in=None):
        w = sd[name + ".weight"].transpose(2, 3, 1, 0)  # OIHW -> HWIO
        if perm_in is not None:
            w = w[:, :, perm_in, :]
        return tf.constant(w, dtype), tf.constant(sd[name + ".bias"], dtype)

    # tf space_to_depth channel k*3+c is torch pixel_unshuffle channel c*4+k
    perm = np.array([c * 4 + k for k in range(4) for c in range(3)]) if unshuffle else None
    first = cw("conv_first", perm)
    body = [[[cw(f"body.{i}.rdb{r}.conv{j}") for j in range(1, 6)] for r in range(1, 4)] for i in range(n)]
    conv_body = cw("conv_body")
    up1, up2, hr, last = cw("conv_up1"), cw("conv_up2"), cw("conv_hr"), cw("conv_last")
    if phase_tail:
        def raw(name):
            return sd[name + ".weight"].transpose(2, 3, 1, 0), sd[name + ".bias"]
        up2, hr, last = [tuple(tf.constant(t, dtype) for t in fn(*raw(n)))
                         for fn, n in ((_phase_up_conv, "conv_up2"), (_phase_conv, "conv_hr"), (_phase_conv, "conv_last"))]

    def conv(h, wb):
        return tf.nn.conv2d(h, wb[0], 1, "SAME") + wb[1]

    def rdb(x, convs):
        feats = [x]
        for j, wb in enumerate(convs):
            h = conv(tf.concat(feats, -1), wb)
            if j < 4:
                feats.append(_lrelu(h))
        return x + 0.2 * h

    def head(x):
        """x [N,H,W,3] -> fea (conv_first output)"""
        x = tf.cast(x, dtype)
        return conv(tf.nn.space_to_depth(x, 2) if unshuffle else x, first)

    def block(t, i):
        """RRDB number i"""
        y = t
        for c in body[i]:
            y = rdb(y, c)
        return t + 0.2 * y

    def end(fea, t):
        """conv_body + residual + the x4 upsampler"""
        fea = fea + conv(t, conv_body)
        s = tf.shape(fea)
        fea = _lrelu(conv(tf.image.resize(fea, (s[1] * 2, s[2] * 2), method="nearest"), up1))
        if phase_tail:
            fea = _lrelu(conv(fea, up2))
            out = tf.nn.depth_to_space(conv(_lrelu(conv(fea, hr)), last), 2)
        else:
            fea = _lrelu(conv(tf.image.resize(fea, (s[1] * 4, s[2] * 4), method="nearest"), up2))
            out = conv(_lrelu(conv(fea, hr)), last)
        return tf.cast(out, tf.float32)

    def f(x):
        fea = head(x)
        t = fea
        for i in range(n):
            t = block(t, i)
            if cut_every and ((i + 1) % cut_every == 0 or i + 1 == n):
                t = _cut(t)
        return end(fea, t)

    f.head, f.block, f.end, f.n = head, block, end, n
    return f


if __name__ == "__main__":
    from PIL import Image
    a = sys.argv[1:]
    insz = int(a[a.index("--in") + 1]) if "--in" in a else 256
    nb = int(a[a.index("--blocks") + 1]) if "--blocks" in a else None
    f = build(a[0], nb)
    im = Image.open(a[1]).convert("RGB")
    s = min(im.size)
    im = im.crop(((im.width - s) // 2, (im.height - s) // 2, (im.width + s) // 2, (im.height + s) // 2))
    small = im.resize((insz, insz), Image.BICUBIC)
    x = np.asarray(small, np.float32)[None] / 255.0
    y = np.clip(f(tf.constant(x)).numpy()[0], 0, 1)
    Image.fromarray((y * 255 + 0.5).astype(np.uint8)).save(a[2] + "_rrdb.png")
