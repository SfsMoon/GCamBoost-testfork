#!/data/data/com.termux/files/usr/bin/bash
# Runs the Pro Res Zoom stub test for each UNet variant, one after another:
# installs the stub models, clears logcat, waits for you to take a 100x photo
# and press Enter, then saves the log and the newest photo. At the end
# everything is packed into ~/storage/downloads/centaur_run.zip.
#
#   run_stub_tests.sh [STUB_DIR] [variants...]
#   default: ~/stub unet_zero unet_lo unet_hi
#   a variant may name a subfolder of STUB_DIR: h2/unet_v_auto installs
#   STUB_DIR/h2 with unet_v_auto
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
STUB=${1:-$HOME/stub}
shift || true
VARIANTS=${*:-unet_zero unet_lo unet_hi}
OUT=$HOME/centaur_run
CAM=/sdcard/DCIM/Camera
PAT='GCamBoost|ZoomPlus|CAM_tp|kepler|CAM_mxw|tflite|Darwinn|native  :|FATAL|DEBUG  |AndroidRuntime'

rm -rf "$OUT" && mkdir -p "$OUT"
for spec in $VARIANTS; do
  dir=$STUB; u=$spec
  case "$spec" in */*) dir=$STUB/${spec%/*}; u=${spec##*/};; esac
  v=$(echo "$spec" | tr / _)
  echo
  echo "================ $spec ================"
  bash "$HERE/install_stub.sh" "$dir" "$u" 2>&1 | tee "$OUT/install_$v.txt"
  [ "${PIPESTATUS[0]}" = 0 ] || { echo "install failed, stopping. Send me $OUT/install_$v.txt"; exit 1; }
  last=$(ls -t "$CAM" 2>/dev/null | head -1)
  su -c "logcat -c"
  # stream the log to a file the whole time, so a long or hung run does not
  # lose its beginning when the logcat ring buffer wraps
  su -c "logcat -v threadtime" > "$OUT/full_$v.txt" 2>/dev/null &
  echo
  echo ">>> Open GCam, zoom to 100x, take a photo, wait until processing is done"
  echo ">>> (if it hangs for more than ~3 minutes, just go on)."
  t0=$(date +%s)
  read -r -p ">>> Then press Enter here... " _
  echo "waited $(( $(date +%s) - t0 )) s" > "$OUT/time_$v.txt"
  su -c "pkill -f 'logcat -v threadtime'" 2>/dev/null || true
  sleep 1
  grep -aiE "$PAT" "$OUT/full_$v.txt" > "$OUT/log_$v.txt" || true
  gzip -f "$OUT/full_$v.txt"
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
(cd "$OUT" && zip -q -6 ~/storage/downloads/centaur_run.zip ./*)
echo
echo "done: ~/storage/downloads/centaur_run.zip ($(du -h ~/storage/downloads/centaur_run.zip | cut -f1)). Upload it to Drive."
