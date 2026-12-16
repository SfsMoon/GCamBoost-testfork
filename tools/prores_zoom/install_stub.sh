#!/data/data/com.termux/files/usr/bin/bash
# Replace the downloaded Pro Res Zoom (centaur_p25) TPU models in GCam's MDD
# storage with our own .tflite files. Needs root.
#
#   install_stub.sh DIR [UNET]      DIR holds seg/aux/encoder/decoder/<UNET>.tflite
#                                   UNET defaults to unet_zero
#
# The first run finds the MDD files by the sha1 of the original download and
# saves the paths to ~/centaur_paths.txt; later runs reuse that list, so you can
# swap the UNet variant again and again. Content is written with `cat >`, which
# keeps the owner and SELinux label of the original file.
set -e
DIR=${1:?usage: install_stub.sh DIR [UNET]}
UNET=${2:-unet_zero}
PKG=com.google.android.GoogleCamera
LIST=$HOME/centaur_paths.txt

# role -> sha1 of the original MDD file (MDD verifies downloads by sha1, so
# an untouched centaur file has exactly one of these). Two manifest builds
# are known: 11422 and 19523.
SHA="seg 31d5348247af6a4e90d067c61ee1022b8a229b84 49c52bdda861b6883e17aac9be2dcf542b5a5668
aux df87d79cdd3dca88ecd8b566c469ca3fbaa09546 e2c86a1439e54719af35f153fc75d4853c5fe812
encoder 3721f30e4f91d766ece23a4baddc4d5a2879a3cf 83fb27a3c862434f4c2d1d5a2d450280e640482b
decoder a4f6287518d2ae8fccd0c482672c097ae18a4b96 8538fb3d1763773fca7926fa74d1333cdf0b6bf9
unet fc68b16d5af9b02f1ac69264e69783b4bf686544 3897d53fa32be51cec0d66356605aae797c44cd5"

su -M -c true 2>/dev/null || { echo "your su does not support -M (global mount namespace)"; exit 1; }
su -M -c "ls -d /data/data/$PKG" >/dev/null || { echo "cannot see /data/data/$PKG even with su -M"; exit 1; }

if [ ! -s "$LIST" ]; then
  echo "hashing MDD files (takes a minute)..."
  # su -M: run in the global mount namespace. Without it su inherits Termux's
  # namespace, where Android's app data isolation hides other apps' /data/data.
  HASHES=$(su -M -c "find /data/data/$PKG /data/user_de/0/$PKG /data/data/com.google.android.gms/files -type f -path '*datadownload*' 2>/dev/null | while read -r f; do sha1sum \"\$f\"; done")
  : > "$LIST"
  while read -r role a b; do
    p=$(echo "$HASHES" | awk -v a="$a" -v b="$b" '$1==a || $1==b {print $2; exit}')
    if [ -z "$p" ]; then
      echo "NOT FOUND: $role. All hashed files:"; echo "$HASHES"
      rm -f "$LIST"; exit 1
    fi
    echo "$role $p" >> "$LIST"
  done <<< "$SHA"
fi
cat "$LIST"

su -c "am force-stop $PKG; pkill -f $PKG" || true
while read -r role p; do
  src="$DIR/$role.tflite"
  [ "$role" = unet ] && src="$DIR/$UNET.tflite"
  [ -f "$src" ] || { echo "missing $src"; exit 1; }
  su -M -c "cat '$src' > '$p'"
  [ "$(su -M -c "sha1sum '$p'" | cut -d' ' -f1)" = "$(sha1sum "$src" | cut -d' ' -f1)" ] || { echo "WRITE FAILED: $p"; exit 1; }
  echo "$role <- $(basename "$src") ($(stat -c %s "$src") B)"
done < "$LIST"
su -M -c "ls -laZ $(cut -d' ' -f2 "$LIST" | tr '\n' ' ')"
echo "done. Open GCam, zoom past 30x, take a photo."
