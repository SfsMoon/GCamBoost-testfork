#!/usr/bin/env bash
# Build the RRDB (ESRGAN x4) Pro Res Zoom stub packages. Used by .github/workflows/build-sr-models.yml;
# runs locally too (needs python3 with tensorflow-cpu, pillow, flatbuffers).
#
#   build_sr_models.sh OUT_DIR
#
# Downloads the upscaler weights (not stored in this repo), builds encoder/decoder with make_esr_pipeline.py
# and packs each variant with the seg/aux/unet_v_auto stubs of stubs/centaur_esr.zip, ready for
# install_stub.sh DIR unet_v_auto.
#   nomos     4xNomos8kSC (CC-BY-4.0, Phhofm, github.com/Phhofm/models)
#   nomos_pt  the same with --phase-tail (no 1024^2 x 64 tensors, in case the TPU compiler chokes on them)
set -euo pipefail
OUT=$(realpath -m "${1:?usage: build_sr_models.sh OUT_DIR}")
HERE=$(dirname "$(realpath "$0")")
PY=${PYTHON:-python3}
mkdir -p "$OUT/weights" "$OUT/pkg"

fetch() {  # url file sha256
  [ -f "$OUT/weights/$2" ] || curl -sSfL --retry 4 -o "$OUT/weights/$2" "$1"
  echo "$3  $OUT/weights/$2" | sha256sum -c -
}
fetch https://github.com/Phhofm/models/releases/download/4xNomos8kSC/4xNomos8kSC.pth Nomos8kSC.pth \
  d73b89267320411c7eb0ec7ab56ab17f1044f2408fed211588cee845bee48407

build() {  # name weights extra-args...
  local name=$1 w=$2; shift 2
  "$PY" "$HERE/make_esr_pipeline.py" "$OUT/weights/$w" "$OUT/pkg/$name" --arch rrdb --fp16 "$@"
  for f in seg aux unet_v_auto; do unzip -p "$HERE/stubs/centaur_esr.zip" "esr/$f.tflite" > "$OUT/pkg/$name/$f.tflite"; done
}
build nomos Nomos8kSC.pth
build nomos_pt Nomos8kSC.pth --phase-tail

cat > "$OUT/pkg/LICENSES.txt" <<'TXT'
decoder.tflite in nomos/ and nomos_pt/ contains the weights of 4xNomos8kSC by Philip Hofmann (Phhofm),
https://github.com/Phhofm/models, licensed CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
Converted to TensorFlow Lite (float16) without other changes.
The network architecture is ESRGAN / Real-ESRGAN RRDBNet (BSD-3-Clause, https://github.com/xinntao/Real-ESRGAN).
TXT
(cd "$OUT/pkg" && rm -f */check_roundtrip.png && zip -qr ../centaur_nomos.zip .)
ls -la "$OUT/centaur_nomos.zip"
