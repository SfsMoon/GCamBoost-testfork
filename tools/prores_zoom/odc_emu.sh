#!/usr/bin/env bash
# Compile a .tflite for the Tensor G3 TPU (rio) with the Pixel 8 Pro on-device compiler library, on an x86
# Linux box under qemu user emulation.  odc_emu.sh MODEL.tflite OUT_DIR  ->  OUT_DIR/cache/<file>, OUT_DIR/log
#
# Needs (none of it is in this repo; the libraries are Google's):
#   ODC_ROOT  an Android root: system/bin/linker64 and system/lib64/{libc,libm,libdl,liblog,libc++}.so,
#             copied from the phone (/apex/com.android.runtime/..., /system/lib64/)
#   ODC_TOOL  tpu_compile built in Termux (tpu_compile.c)
#   ODC_LIB   /vendor/lib64/libedgetpu_tflite_compiler.so from the phone
#   qemu-aarch64-static (apt install qemu-user-static)
# The compiler writes its cache file and then fails with "Could not dlopen ashmem related libraries" while
# handing back the output fd; the cache file is the result (dgc_pack.cache_body reads it).
set -u
M=$(realpath "$1"); W=$(realpath -m "$2")
rm -rf "$W"; mkdir -p "$W/cache"
C=$W/cache/
printf "\x12\x$(printf %02x ${#C})%s\x18\x10" "$C" > "$W/opts.pb"   # cache_dir, chip_type 16 (rio)
t0=$(date +%s)
qemu-aarch64-static -L "$ODC_ROOT" "$ODC_TOOL" "$M" "$W/out.bin" "$ODC_LIB" "$W/opts.pb" > "$W/log" 2>&1
f=$(ls "$W/cache" | head -1)
if [ -n "$f" ]; then
  echo "ok $(basename "$M") $(( $(date +%s) - t0 )) s, $(stat -c %s "$W/cache/$f") B"
else
  echo "FAILED $(basename "$M") $(( $(date +%s) - t0 )) s: $(grep -m1 -oE 'status="[^<]{0,200}|Check failed.{0,120}|_exit\(1\)' "$W/log")"
  exit 1
fi
