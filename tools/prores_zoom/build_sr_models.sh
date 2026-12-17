#!/usr/bin/env bash
# Build the RRDB (ESRGAN x4) Pro Res Zoom stub packages. Used by .github/workflows/build-sr-models.yml;
# runs locally too (needs python3 with tensorflow-cpu, pillow, flatbuffers).
#
#   build_sr_models.sh OUT_DIR [--rrdb]
#
# Downloads the upscaler weights (not stored in this repo), builds encoder/decoder with make_esr_pipeline.py
# and packs each variant with the seg/aux/unet_v_auto stubs of stubs/centaur_esr.zip, ready for
# install_stub.sh DIR unet_v_auto. All models by Phhofm (github.com/Phhofm/models, CC-BY-4.0):
#   lsus2         4xLSDIRCompactC (compact, 0.6M params) after a 3x3 unsharp mask of amount 2, 256^2 4:2:0 latent
#   wide1/15/2    the same model on the flat-packed latent (luma 341^2, chroma 85^2), unsharp 1 / 1.5 / 2
#   esr           the current realesr-general-x4v3 decoder, for an A/B
# --rrdb also builds centaur_rrdb.zip with 4xNomos8kSC (RRDB) decoders, 256^2 and wide: the on-device TPU
# compiler service dies after ~13 s on them (DEAD_OBJECT), so they are for offline compiles with tpu_compile.
set -euo pipefail
OUT=$(realpath -m "${1:?usage: build_sr_models.sh OUT_DIR}")
HERE=$(dirname "$(realpath "$0")")
PY=${PYTHON:-python3}
mkdir -p "$OUT/weights" "$OUT/pkg"

fetch() {  # url file sha256
  [ -f "$OUT/weights/$2" ] || curl -sSfL --retry 4 -o "$OUT/weights/$2" "$1"
  echo "$3  $OUT/weights/$2" | sha256sum -c -
}
R=https://github.com/Phhofm/models/releases/download
fetch $R/4xNomos8kSC/4xNomos8kSC.pth Nomos8kSC.pth d73b89267320411c7eb0ec7ab56ab17f1044f2408fed211588cee845bee48407
fetch $R/4xLSDIRCompactC/4xLSDIRCompactC.pth LSDIRCompactC.pth 4e31d4b0fbc7cf19a91bdf8af25f129a1ce26726e69e2f1df732060e064b9adc

build() {  # name weights extra-args...
  local name=$1 w=$2; shift 2
  "$PY" "$HERE/make_esr_pipeline.py" "$OUT/weights/$w" "$OUT/pkg/$name" "$@"
  for f in seg aux unet_v_auto; do unzip -p "$HERE/stubs/centaur_esr.zip" "esr/$f.tflite" > "$OUT/pkg/$name/$f.tflite"; done
}
build lsus2 LSDIRCompactC.pth --arch compact --presharpen 2
build wide1 LSDIRCompactC.pth --arch compact --wide --presharpen 1
build wide15 LSDIRCompactC.pth --arch compact --wide --presharpen 1.5
build wide2 LSDIRCompactC.pth --arch compact --wide --presharpen 2
# the current compact decoder for an A/B, and the installer
(cd "$OUT/pkg" && unzip -oq "$HERE/stubs/centaur_esr.zip" 'esr/*')
cp "$HERE/install_stub.sh" "$HERE/run_stub_tests.sh" "$OUT/pkg/"

cat > "$OUT/pkg/LICENSES.txt" <<'TXT'
decoder.tflite contains the weights of models by Philip Hofmann (Phhofm), https://github.com/Phhofm/models,
licensed CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/):
  lsus2/, wide1/, wide15/, wide2/  4xLSDIRCompactC
  nomos/, nomos_wide/  4xNomos8kSC (centaur_rrdb.zip)
Converted to TensorFlow Lite without other changes. Architectures: Real-ESRGAN SRVGGNetCompact and
ESRGAN RRDBNet (BSD-3-Clause, https://github.com/xinntao/Real-ESRGAN).
TXT
rm -f "$OUT/centaur_sr.zip"
(cd "$OUT/pkg" && rm -f */check_roundtrip.png && zip -qr ../centaur_sr.zip .)
ls -la "$OUT/centaur_sr.zip"

# RRDB decoders go to a separate centaur_rrdb.zip: too big for the on-device compiler service, kept for
# offline compiles with tpu_compile (tpu_offline_probe.sh)
if [ "${2:-}" = --rrdb ]; then
  build() {  # name weights extra-args...
    local name=$1 w=$2; shift 2
    "$PY" "$HERE/make_esr_pipeline.py" "$OUT/weights/$w" "$OUT/rrdb/$name" "$@"
    for f in seg aux unet_v_auto; do unzip -p "$HERE/stubs/centaur_esr.zip" "esr/$f.tflite" > "$OUT/rrdb/$name/$f.tflite"; done
  }
  mkdir -p "$OUT/rrdb"
  build nomos Nomos8kSC.pth --arch rrdb --cut-every 2 --presharpen 1
  build nomos_wide Nomos8kSC.pth --arch rrdb --wide --cut-every 1 --presharpen 1
  cp "$OUT/pkg/LICENSES.txt" "$HERE/install_stub.sh" "$HERE/run_stub_tests.sh" "$HERE/tpu_offline_probe.sh" "$OUT/rrdb/"
  rm -f "$OUT/centaur_rrdb.zip"
  (cd "$OUT/rrdb" && rm -f */check_roundtrip.png && zip -qr ../centaur_rrdb.zip .)
  ls -la "$OUT/centaur_rrdb.zip"
fi
