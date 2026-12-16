#!/data/data/com.termux/files/usr/bin/bash
# Replace the downloaded Pro Res Zoom (centaur_p25) TPU models in GCam's MDD
# storage with our own .tflite files. Needs root.
#
#   install_stub.sh DIR [UNET]      DIR holds seg/aux/encoder/decoder/<UNET>.tflite
#                                   UNET defaults to unet_zero
#
# The first run finds the MDD files by their original sha1 name or size and
# saves the paths to ~/centaur_paths.txt; later runs reuse that list, so you can
# swap the UNet variant again and again. Content is written with `cat >`, which
# keeps the owner and SELinux label of the original file.
set -e
DIR=${1:?usage: install_stub.sh DIR [UNET]}
UNET=${2:-unet_zero}
PKG=com.google.android.GoogleCamera
LIST=$HOME/centaur_paths.txt

# role  sha1-name                                  original size
ROLES="seg     31d5348247af6a4e90d067c61ee1022b8a229b84 9987776
aux     df87d79cdd3dca88ecd8b566c469ca3fbaa09546 2110272
encoder 3721f30e4f91d766ece23a4baddc4d5a2879a3cf 21915072
decoder a4f6287518d2ae8fccd0c482672c097ae18a4b96 45880000
unet    fc68b16d5af9b02f1ac69264e69783b4bf686544 938529728"

if [ ! -s "$LIST" ]; then
  echo "searching MDD files..."
  : > "$LIST"
  while read -r role sha size; do
    p=$(su -c "find /data/data/$PKG /data/user_de/0/$PKG -type f \( -name '*$sha*' -o -size ${size}c \) 2>/dev/null" | head -1)
    if [ -z "$p" ]; then echo "NOT FOUND: $role ($sha, $size B)"; rm -f "$LIST"; exit 1; fi
    echo "$role $p" >> "$LIST"
  done <<< "$ROLES"
fi
cat "$LIST"

su -c "am force-stop $PKG"
while read -r role p; do
  src="$DIR/$role.tflite"
  [ "$role" = unet ] && src="$DIR/$UNET.tflite"
  [ -f "$src" ] || { echo "missing $src"; exit 1; }
  su -c "cat '$src' > '$p'"
  echo "$role <- $(basename "$src") ($(stat -c %s "$src") B)"
done < "$LIST"
su -c "ls -laZ $(cut -d' ' -f2 "$LIST" | tr '\n' ' ')"
echo "done. Open GCam, zoom past 30x, take a photo."
