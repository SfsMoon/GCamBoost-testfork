#!/data/data/com.termux/files/usr/bin/sh
# Compile every *.tflite in the current dir for G3 (P8P compiler) and G5 (Pixel 10 compiler).
# Usage: cd ~/tpu/qtest && sh ~/GCamBoost-testfork/tools/prores_zoom/compile_all.sh
T=~/GCamBoost-testfork/tools/prores_zoom
mkdir -p ~/tpu/cache ~/tpu/cache_g5
for m in *.tflite; do
  b=${m%.tflite}
  echo "=== $m"
  ~/tpu_compile "$m" "${b}_rio.bin" ~/tpu/libedgetpu_tflite_compiler.so $T/opts_rio_termux.pb 2>&1 | grep -E 'rc=|status|E1|wrote'
  [ -f ~/tpu/libedgetpu_tflite_compiler_p10.so ] && \
  ~/tpu_compile "$m" "${b}_buenos.bin" ~/tpu/libedgetpu_tflite_compiler_p10.so $T/opts_buenos_termux.pb 2>&1 | grep -E 'rc=|status|E1|wrote'
done
ls -la *.bin
