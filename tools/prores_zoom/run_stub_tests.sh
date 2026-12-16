#!/data/data/com.termux/files/usr/bin/bash
# Runs the Pro Res Zoom stub test for each UNet variant, one after another:
# installs the stub models, clears logcat, waits for you to take a 100x photo
# and press Enter, then saves the log and the newest photo. At the end
# everything is packed into ~/storage/downloads/centaur_run.zip.
#
#   run_stub_tests.sh [STUB_DIR] [variants...]
#   default: ~/stub unet_zero unet_lo unet_hi
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
STUB=${1:-$HOME/stub}
shift || true
VARIANTS=${*:-unet_zero unet_lo unet_hi}
OUT=$HOME/centaur_run
CAM=/sdcard/DCIM/Camera
PAT='GCamBoost|ZoomPlus|CAM_tp|kepler|CAM_mxw|tflite|Darwinn|native  :|FATAL|DEBUG  |AndroidRuntime'

rm -rf "$OUT" && mkdir -p "$OUT"
for v in $VARIANTS; do
  echo
  echo "================ $v ================"
  bash "$HERE/install_stub.sh" "$STUB" "$v" 2>&1 | tee "$OUT/install_$v.txt"
  [ "${PIPESTATUS[0]}" = 0 ] || { echo "install failed, stopping. Send me $OUT/install_$v.txt"; exit 1; }
  last=$(ls -t "$CAM" 2>/dev/null | head -1)
  su -c "logcat -c"
  echo
  echo ">>> Open GCam, zoom to 100x, take a photo, wait until processing is done."
  read -r -p ">>> Then press Enter here... " _
  su -c "logcat -d" | grep -aiE "$PAT" > "$OUT/log_$v.txt" || true
  new=$(ls -t "$CAM" 2>/dev/null | head -1)
  if [ -n "$new" ] && [ "$new" != "$last" ]; then
    cp "$CAM/$new" "$OUT/photo_${v}_$new"
    echo "saved log ($(wc -l < "$OUT/log_$v.txt") lines) and photo $new"
  else
    echo "saved log ($(wc -l < "$OUT/log_$v.txt") lines); NO new photo found in $CAM"
  fi
done

cp "$HOME/centaur_paths.txt" "$OUT/" 2>/dev/null || true
rm -f ~/storage/downloads/centaur_run.zip
(cd "$OUT" && zip -q -0 ~/storage/downloads/centaur_run.zip ./*)
echo
echo "done: ~/storage/downloads/centaur_run.zip ($(du -h ~/storage/downloads/centaur_run.zip | cut -f1)). Upload it to Drive."
