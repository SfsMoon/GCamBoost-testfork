# Pro Res Zoom (100x) on Tensor G3: research tools

Experimental. Goal: run the Pixel 10 Pro "Pro Res Zoom" model (flags
`camera.enable_centaur_*`, `camera.boba_jelly_*`) on Pixel 8 Pro (Tensor G3).

## Step 1: find the model and see what form it ships in

```sh
pip install tflite numpy
python3 scan_gcam.py GoogleCamera.apk          # or .apks/.xapk/dir/model file
python3 scan_gcam.py GoogleCamera.apk --json report.json
```

The scanner walks nested zips, finds every TFLite flatbuffer (also ones embedded
in `.so` files), greps for codenames (`centaur`, `boba_jelly`, `darwinn`,
`DISPATCH_OP`, ...) and prints a verdict per model:

* `PLAIN`: ordinary LiteRT graph. Can be AOT-compiled for `Tensor_G3`
  (or run with the GPU delegate).
* `MIXED`: part is precompiled NPU code, part is plain ops.
* `NPU_COMPILED`: only dispatch ops plus an opaque blob for Tensor G5.
  Can't be recompiled as is; the source graph has to be recovered first.

If nothing turns up in the APK, the model is probably downloaded at runtime:
pull `/data/data/com.google.android.GoogleCamera/` (root) from a device where
the feature was enabled, and scan that directory.
