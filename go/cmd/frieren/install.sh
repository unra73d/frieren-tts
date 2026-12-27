#!/bin/bash
# Installs the voice for every user of this machine: sudo ./install.sh [folder with the files]
# To undo: sudo rm -r /usr/local/bin/tts /usr/local/share/frieren
set -euo pipefail
umask 022
from="${1:-$(dirname "$(readlink -f "$0")")/files}" prefix="${PREFIX:-/usr/local}"
to="$prefix/share/frieren"
for f in frieren tts tempo model.onnx stress.bin lib/libonnxruntime.so english sherpa-onnx/lib; do
	[ -e "$from/$f" ] || { echo "Error: there is no $from/$f" >&2; exit 1; }
done
link="$(readlink "$prefix/bin/tts" || true)"
if [ -e "$prefix/bin/tts" ] && [ "$link" != ../share/frieren/tts ] && [ "$link" != ../share/siren/tts ]; then
	echo "Error: $prefix/bin/tts is there already and is something else." >&2
	exit 1
fi
mkdir -p "$prefix/bin" "$prefix/share"
rm -rf "$to.new"
cp -r --no-preserve=ownership,mode "$from" "$to.new"
chmod 755 "$to.new"/{frieren,tts,tempo}
ln -sfn /usr/bin/aura-frieren "$to.new/aura-frieren"
rm -rf "$to"
mv "$to.new" "$to"
ln -sfn ../share/frieren/tts "$prefix/bin/tts"
if [ "$link" = ../share/siren/tts ]; then # the first installation had this name
	rm -rf "$prefix/share/siren"
	pkill -x siren || true
fi
pkill -x frieren || true # the running voices still use the old files; the next call starts the new one
echo "Done: every user has the command tts now."
