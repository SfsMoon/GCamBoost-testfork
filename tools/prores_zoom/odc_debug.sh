#!/data/data/com.termux/files/usr/bin/bash
# Runs the on-device compiler harness several ways and collects everything
# needed to see why it dies. Output: ~/tpu/odc_debug.txt
#
#   bash odc_debug.sh [model.tflite]     (default: ~/tpu/efficientnet_lite0.tflite)

set -u
T="$HOME/tpu"
BIN="$HOME/tpu_compile"
MODEL="${1:-$T/efficientnet_lite0.tflite}"
OUT="$T/odc_debug.txt"
cd "$T" || exit 1
command -v strace >/dev/null || pkg install -y strace >/dev/null 2>&1

{
  echo "=== model: $MODEL ($(stat -c %s "$MODEL") bytes)"
  ls -la "$BIN" "$T/libedgetpu_tflite_compiler.so"

  su -c "logcat -c" 2>/dev/null
  START="$(date '+%m-%d %H:%M:%S.000')"

  echo; echo "=== 1. plain run as termux user"
  "$BIN" "$MODEL" "$T/out_user.bin" 2>&1
  echo "EXIT CODE: $?"

  echo; echo "=== 2. strace (last 60 syscalls)"
  strace -f -tt -o "$T/strace.txt" "$BIN" "$MODEL" "$T/out_strace.bin" >/dev/null 2>&1
  echo "EXIT CODE: $?"
  tail -60 "$T/strace.txt"
  echo "--- files it tried to open:"
  grep -E 'openat|faccessat|newfstatat' "$T/strace.txt" | grep -vE '/data/data/com.termux|/apex/|/system/lib64' | tail -40
  echo "--- errors:"
  grep -E '= -1 E' "$T/strace.txt" | grep -vE 'ENOENT.*(/system/lib64|/vendor/lib64/hw|libc\+\+)' | tail -30
  echo "--- signals:"
  grep -E 'SIG|killed|exited' "$T/strace.txt" | tail -10

  echo; echo "=== 3. run as root"
  su -c "cd '$T' && '$BIN' '$MODEL' '$T/out_root.bin' 2>&1; echo EXIT CODE: \$?"

  echo; echo "=== 4. with dump_compiler_options"
  su -c "setprop vendor.darwinn.dump_compiler_options 1" 2>&1
  echo "prop now: $(getprop vendor.darwinn.dump_compiler_options)"
  "$BIN" "$MODEL" "$T/out_dump.bin" 2>&1 | head -150
  echo "EXIT CODE: ${PIPESTATUS[0]}"

  echo; echo "=== 5. logcat since start (filtered)"
  su -c "logcat -d -v time -b main,system,crash -T '$START'" 2>/dev/null \
    | grep -E 'tpu_compile|EdgeTpu|[Dd]arwi[nN]{2}|DEBUG   :|DEBUG :|libc    :|F DEBUG|avc: denied|Abort message|backtrace|#[0-9]{2} pc' \
    | tail -120

  echo; echo "=== 6. newest tombstone"
  su -c 'f=$(ls -t /data/tombstones/tombstone_* 2>/dev/null | grep -v "\.pb$" | head -1); [ -n "$f" ] && { ls -la "$f"; head -60 "$f"; }'

  echo; echo "=== outputs"
  ls -la "$T"/out_*.bin 2>/dev/null
} > "$OUT" 2>&1

cp "$OUT" "$HOME/storage/downloads/odc_debug.txt" 2>/dev/null
echo "Done: $OUT  (copied to Download/odc_debug.txt)"
