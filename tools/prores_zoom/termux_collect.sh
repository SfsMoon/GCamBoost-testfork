#!/data/data/com.termux/files/usr/bin/bash
# Collects everything needed for the Pro Res Zoom research, straight from the
# phone in Termux (root required). Read-only for the system: it only copies
# files into ~/prz_report and lists things.
#
#   pkg install -y python python-numpy git
#   pip install tflite
#   bash termux_collect.sh            # full run
#   bash termux_collect.sh --log      # only grab logcat after reproducing the crash

set -u
PKG=com.google.android.GoogleCamera
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HOME/prz_report"
mkdir -p "$OUT/apk" "$OUT/appdata"

if ! su -c true 2>/dev/null; then
  echo "No root (su) access. Grant Termux root in Magisk/KernelSU first."; exit 1
fi
ME="$(id -u):$(id -g)"

grab_log() {
  echo "[*] logcat (current buffer, filtered)"
  su -c "logcat -d -b main,system,crash" 2>/dev/null \
    | grep -iE "centaur|boba|jelly|zoomplus|darwinn|edgetpu|\btpu\b|litert|\btflite\b|DISPATCH_OP|LiteRtDispatch|MobileDataDownload|\bMDD\b|GoogleCamera.*(FATAL|crash)|AndroidRuntime|DEBUG.*Abort|libc.*Fatal" \
    > "$OUT/logcat_filtered.txt"
  echo "    $(wc -l < "$OUT/logcat_filtered.txt") lines -> $OUT/logcat_filtered.txt"
}

if [ "${1:-}" = "--log" ]; then grab_log; exit 0; fi

echo "[*] device"
{
  getprop ro.product.model; getprop ro.hardware; getprop ro.build.fingerprint
  su -c "dumpsys package $PKG" | grep -m2 -E "versionName|versionCode"
} | tee "$OUT/device.txt"

echo "[*] TPU / NN libraries and firmware on the device"
su -c "ls -la /vendor/lib64 /system/lib64 /system_ext/lib64 /product/lib64 2>/dev/null" \
  | grep -iE "darwinn|edgetpu|tpu|litert|tflite|neuralnet|dispatch|aicore" > "$OUT/tpu_libs.txt"
su -c "ls -la /vendor/firmware 2>/dev/null" | grep -iE "tpu|darwinn|edgetpu" >> "$OUT/tpu_libs.txt"
su -c "ls /vendor/etc/vintf/manifest* /vendor/etc/init 2>/dev/null; grep -rliE 'edgetpu|darwinn|neuralnetworks' /vendor/etc/init /vendor/etc/vintf 2>/dev/null" \
  >> "$OUT/tpu_libs.txt"
cat "$OUT/tpu_libs.txt"

echo "[*] copying GCam APKs"
for p in $(su -c "pm path $PKG" | sed 's/^package://'); do
  su -c "cp '$p' '$OUT/apk/' && chown $ME '$OUT/apk/$(basename "$p")'"
done
ls -la "$OUT/apk"

echo "[*] looking for downloaded models in GCam data (files > 512KB)"
su -c "find /data/data/$PKG /data/user_de/0/$PKG /data/media/0/Android/data/$PKG -type f -size +512k 2>/dev/null" \
  > "$OUT/appdata_files.txt"
cat "$OUT/appdata_files.txt"
while read -r f; do
  dst="$OUT/appdata/$(echo "$f" | sed 's#^/##; s#/#__#g')"
  su -c "cp '$f' '$dst' && chown $ME '$dst'"
done < "$OUT/appdata_files.txt"

echo "[*] scanning (this can take a minute)"
python3 "$HERE/scan_gcam.py" "$OUT/apk" "$OUT/appdata" --json "$OUT/scan.json" \
  | tee "$OUT/scan.txt"

grab_log
echo
echo "Done. Send me: $OUT/scan.txt $OUT/tpu_libs.txt $OUT/logcat_filtered.txt $OUT/device.txt"
echo "(scan.json too if it is not huge)"
