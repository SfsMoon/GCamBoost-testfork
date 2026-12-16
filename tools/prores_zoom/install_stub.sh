#!/data/data/com.termux/files/usr/bin/bash
# Replace the downloaded Pro Res Zoom (centaur_p25) TPU models in GCam's MDD
# storage with our own .tflite files. Needs root.
#
#   install_stub.sh DIR [UNET]      DIR holds seg/aux/encoder/decoder/<UNET>.tflite
#                                   UNET defaults to unet_zero
#
# The first run finds the MDD files by a tensor name only that model has and
# saves the paths to ~/centaur_paths.txt; later runs reuse that list, so you can
# swap the UNet variant again and again. Content is written with `cat >`, which
# keeps the owner and SELinux label of the original file.
set -e
DIR=${1:?usage: install_stub.sh DIR [UNET]}
UNET=${2:-unet_zero}
PKG=com.google.android.GoogleCamera
LIST=$HOME/centaur_paths.txt

# role -> a string only that model's tflite contains (signature key / tensor name)
ROLES="seg skin_probability_mask
aux serving_default_source:0
encoder serving_default_image_inputs:0
decoder serving_default_latents:0
unet serving_default_encoder_hidden_states:0"

if [ ! -s "$LIST" ]; then
  echo "searching MDD files (by content, takes a minute)..."
  CAND=$(su -c "find /data/data/$PKG /data/user_de/0/$PKG -type f -size +2048 2>/dev/null")
  : > "$LIST"
  while read -r role key; do
    p=""
    for f in $CAND; do
      case "$f" in *.so|*.apk|*.dex|*.odex|*.vdex|*.art) continue;; esac
      if su -c "$PREFIX/bin/grep -q -a -F '$key' '$f'"; then p=$f; break; fi
    done
    if [ -z "$p" ]; then
      echo "NOT FOUND: $role ($key). Files over 1 MB:"
      su -c "ls -la $CAND" 2>/dev/null
      rm -f "$LIST"; exit 1
    fi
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
