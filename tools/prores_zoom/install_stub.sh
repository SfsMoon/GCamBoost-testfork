#!/data/data/com.termux/files/usr/bin/bash
# Install our own Pro Res Zoom (centaur_p25) TPU models for GCam. Needs root and
# a GCam Boost build with the centaur model hook (CentaurModelHook).
#
#   install_stub.sh DIR [UNET]   DIR holds seg/aux/encoder/decoder/<UNET>.tflite
#                                UNET defaults to unet_zero
#   install_stub.sh --off        remove our models, GCam uses Google's again
#
# MDD's own downloads are NOT modified: MDD re-checks their sha1 during
# maintenance and drops the whole model group (100x turns off) if one was
# replaced. Instead our files go to files/gcamboost_centaur/ under the same
# names as the MDD files they stand in for, and the module opens them in place
# of the originals.
set -e
PKG=com.google.android.GoogleCamera
DATA=/data/data/$PKG
MDD=$DATA/files/datadownload/shared/public
OVR=$DATA/files/gcamboost_centaur
LIST=$HOME/centaur_paths.txt

su -M -c true 2>/dev/null || { echo "your su does not support -M (global mount namespace)"; exit 1; }
su -M -c "ls -d $DATA" >/dev/null || { echo "cannot see $DATA even with su -M"; exit 1; }

if [ "$1" = --off ]; then
  su -c "am force-stop $PKG" || true
  su -M -c "rm -rf '$OVR'"
  echo "removed $OVR. GCam uses the downloaded models again."
  exit 0
fi

DIR=${1:?usage: install_stub.sh DIR [UNET] | install_stub.sh --off}
UNET=${2:-unet_zero}

# role -> sha1 of the original MDD file. Two manifest builds are known: 11422
# and 19523.
SHA="seg 31d5348247af6a4e90d067c61ee1022b8a229b84 49c52bdda861b6883e17aac9be2dcf542b5a5668
aux df87d79cdd3dca88ecd8b566c469ca3fbaa09546 e2c86a1439e54719af35f153fc75d4853c5fe812
encoder 3721f30e4f91d766ece23a4baddc4d5a2879a3cf 83fb27a3c862434f4c2d1d5a2d450280e640482b
decoder a4f6287518d2ae8fccd0c482672c097ae18a4b96 8538fb3d1763773fca7926fa74d1333cdf0b6bf9
unet fc68b16d5af9b02f1ac69264e69783b4bf686544 3897d53fa32be51cec0d66356605aae797c44cd5"

for role in seg aux encoder decoder; do
  [ -f "$DIR/$role.tflite" ] || { echo "missing $DIR/$role.tflite"; exit 1; }
done
[ -f "$DIR/$UNET.tflite" ] || { echo "missing $DIR/$UNET.tflite"; exit 1; }

# Find the original files every time: MDD may have downloaded them again under
# new names. Only MDD's own folder is hashed, so this is quick.
echo "looking for the original model files..."
HASHES=$(su -M -c "for f in $MDD/datadownloadfile_*; do sha1sum \"\$f\"; done" 2>/dev/null)
: > "$LIST.new"
while read -r role a b; do
  p=$(echo "$HASHES" | awk -v a="$a" -v b="$b" '$1==a || $1==b {print $2; exit}')
  if [ -z "$p" ]; then
    rm -f "$LIST.new"
    echo "NOT FOUND: original $role model."
    echo "MDD files are missing or were modified (an older install_stub.sh wrote into them)."
    echo "Fix: GCam -> Settings -> Model download -> download Pro Zoom again, then run this again."
    exit 1
  fi
  echo "$role $p" >> "$LIST.new"
done <<< "$SHA"
mv "$LIST.new" "$LIST"

OWNER=$(su -M -c "stat -c %u:%g $DATA/files")
CTX=$(su -M -c "ls -Zd $DATA/files" | awk '{for (i = 1; i <= NF; i++) if ($i ~ /^u:object_r:/) print $i}')
[ -n "$CTX" ] || { echo "cannot read the SELinux label of $DATA/files"; exit 1; }

su -c "am force-stop $PKG" || true
su -M -c "rm -rf '$OVR' && mkdir -p '$OVR'"
while read -r role p; do
  src="$DIR/$role.tflite"
  [ "$role" = unet ] && src="$DIR/$UNET.tflite"
  dst=$OVR/$(basename "$p")
  su -M -c "cat '$src' > '$dst'"
  [ "$(su -M -c "sha1sum '$dst'" | cut -d' ' -f1)" = "$(sha1sum "$src" | cut -d' ' -f1)" ] || { echo "WRITE FAILED: $dst"; exit 1; }
  echo "$role <- $(basename "$src") ($(stat -c %s "$src") B) as $(basename "$p")"
done < "$LIST"
su -M -c "chown -R $OWNER '$OVR' && chmod 700 '$OVR' && chmod 600 '$OVR'/* && chcon -R '$CTX' '$OVR'"
su -M -c "ls -laZ '$OVR'"
echo "done. Open GCam, zoom past 30x, take a photo."
echo "The log should show 'centaur model datadownloadfile_... <- .../gcamboost_centaur/...' lines."
