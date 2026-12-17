#!/data/data/com.termux/files/usr/bin/bash
# Compile models with the on-device Edge TPU compiler library outside its service (no 4 GB limit) and compare
# the result with what the service stored in /data/vendor/edgetpu/cache/. Needs root (su) for the cache.
#
#   bash tpu_offline_probe.sh [MODEL.tflite ...]
#
# Default models: ~/sr/wide15/{encoder,decoder}.tflite (already compiled by the service, for the comparison),
# then nomos/ and nomos_wide/ decoder.tflite next to this script (RRDB, which the service cannot compile).
# Result: ~/storage/downloads/tpu_probe.zip (report.txt, the service cache files newer than ~/sr/wide15,
# the offline outputs; outputs over 32 MB only as their first MB).
set -u
D=$(cd "$(dirname "$0")" && pwd)
T=$HOME/tpu; P=$T/probe; C=$P/cache/
LIB=$T/libedgetpu_tflite_compiler.so; TC=$HOME/tpu_compile
REP=$P/report.txt
rm -rf "$P"; mkdir -p "$C" "$P/vcache" "$P/out"
log() { echo "$@" | tee -a "$REP"; }

# compiler library and wrapper
if [ ! -s "$LIB" ]; then
  log "copying the compiler library from /vendor"
  su -c "cat /vendor/lib64/libedgetpu_tflite_compiler.so" > "$LIB"
fi
if [ ! -x "$TC" ]; then
  log "building tpu_compile"
  command -v clang >/dev/null || pkg install -y clang
  curl -sSfLo "$T/tpu_compile.c" https://raw.githubusercontent.com/sfsmoon/gcamboost-testfork/claude/beautiful-bohr-cno04l/tools/prores_zoom/tpu_compile.c
  clang -O2 -rdynamic -fno-omit-frame-pointer -o "$TC" "$T/tpu_compile.c" -ldl || exit 1
fi
# options: field 2 cache_dir = $C, field 3 chip_type = 16 (rio)
printf "\x12\x$(printf %02x ${#C})%s\x18\x10" "$C" > "$P/opts.pb"
log "lib $(stat -c %s "$LIB") B, opts $(od -An -tx1 "$P/opts.pb" | tr -d " \n")"
log "device $(getprop ro.product.device) build $(getprop ro.build.id), RAM $(awk '/MemTotal/{print $2}' /proc/meminfo) kB"

# the service cache
REF=$HOME/sr/wide15/decoder.tflite
su -c "ls -la /data/vendor/edgetpu/cache/" > "$P/vcache_ls.txt" 2>&1
log "service cache: $(grep -c '^-' "$P/vcache_ls.txt") files"
if [ -f "$REF" ] && [ $# -eq 0 ]; then
  su -c "find /data/vendor/edgetpu/cache -type f -newer '$REF' -size -65536k -exec cp {} '$P/vcache/' \; ; chown -R $(id -u):$(id -g) '$P/vcache'"
fi
(cd "$P/vcache" && for f in *; do [ -f "$f" ] && log "  vcache $f $(stat -c %s "$f") $(sha256sum "$f" | cut -c1-16)"; done)

pack() { (cd "$P" && rm -f ~/storage/downloads/tpu_probe.zip && zip -qr ~/storage/downloads/tpu_probe.zip . -x 'out/*.full'); }

compile() {  # model name
  local m=$1 n=$2 o=$P/out/$2.bin hwm=0 t0 t1 pid s
  [ -f "$m" ] || { log "== $n: $m not found"; return; }
  log "== $n: $m ($(stat -c %s "$m") B)"
  ls -1 "$C" > "$P/c_before"
  t0=$(date +%s)
  "$TC" "$m" "$o" "$LIB" "$P/opts.pb" > "$P/$n.log" 2>&1 &
  pid=$!
  while kill -0 $pid 2>/dev/null; do
    s=$(awk '/VmHWM/{print $2}' /proc/$pid/status 2>/dev/null); [ -n "$s" ] && hwm=$s
    sleep 1; t1=$(date +%s); [ $(( (t1 - t0) % 30 )) -eq 0 ] && echo "   ... $((t1 - t0)) s, peak RSS $((hwm / 1024)) MB"
  done
  wait $pid; local rc=$?
  t1=$(date +%s)
  log "   exit $rc after $((t1 - t0)) s, peak RSS $((hwm / 1024)) MB"
  grep -E "rc=|status|wrote|trap|#0|Check failed|^[FE][0-9]{4} " "$P/$n.log" | head -12 | tee -a "$REP"
  for f in $(ls -1 "$C" | grep -vxF -f "$P/c_before"); do
    log "   cache file $f $(stat -c %s "$C/$f") $(sha256sum "$C/$f" | cut -c1-16)"
    mv "$C/$f" "$P/out/$n.cachefile"
  done
  if [ -f "$o" ]; then
    log "   out $(stat -c %s "$o") $(sha256sum "$o" | cut -c1-16)"
    for v in "$P"/vcache/*; do
      [ -f "$v" ] || continue
      cmp -s "$o" "$v" && log "   == out identical to service cache $(basename "$v")"
      [ -f "$P/out/$n.cachefile" ] && cmp -s "$P/out/$n.cachefile" "$v" && log "   == cache file identical to service cache $(basename "$v")"
    done
    if [ "$(stat -c %s "$o")" -gt 33554432 ]; then mv "$o" "$o.full"; head -c 1048576 "$o.full" > "$o.head"; fi
    [ -f "$P/out/$n.cachefile" ] && [ "$(stat -c %s "$P/out/$n.cachefile")" -gt 33554432 ] && rm "$P/out/$n.cachefile"
  fi
  pack
}

if [ $# -gt 0 ]; then
  for m in "$@"; do compile "$m" "$(basename "$(dirname "$m")")_$(basename "$m" .tflite)"; done
else
  compile "$HOME/sr/wide15/encoder.tflite" wide15_encoder
  compile "$HOME/sr/wide15/decoder.tflite" wide15_decoder
  compile "$D/nomos/decoder.tflite" nomos_decoder
  compile "$D/nomos_wide/decoder.tflite" nomos_wide_decoder
fi
pack
log "done: ~/storage/downloads/tpu_probe.zip"
