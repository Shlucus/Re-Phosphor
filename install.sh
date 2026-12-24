#!/bin/sh
# Installs Re-Phosphor for this user, so that `rephos` (or its icon in the menu) opens the live view.
# Run it again to update. ./install.sh --remove takes everything away again. Nothing needs root.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
data=${XDG_DATA_HOME:-$HOME/.local/share}
home=$data/rephos
bin=$HOME/.local/bin
entry=$data/applications/rephos.desktop
path=$PATH
PATH=$PATH:$bin                 # uv is often there, and not every shell looks in it

ours() { [ "$(readlink "$bin/rephos" 2>/dev/null)" = "$home/venv/bin/rephos" ]; }

if [ "${1:-}" = "--remove" ]; then
    if ours; then rm "$bin/rephos"; fi
    rm -rf "$home/venv" "$home/rephos.svg" "$entry"
    rmdir "$home" 2>/dev/null || true
    echo "rephos is removed."
    exit 0
fi

mkdir -p "$home" "$bin" "$data/applications"
echo "Installing (the first time takes some minutes)..."
if python3 -c 'import sys, tkinter, venv, ensurepip; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
    python3 -m venv --clear "$home/venv"
    "$home/venv/bin/python" -m pip install --quiet "$here"
elif command -v uv >/dev/null; then
    uv venv --quiet --clear --python-preference only-managed --python 3.12 "$home/venv"
    uv pip install --quiet --python "$home/venv/bin/python" "$here"
else
    echo "Python 3.10 or newer with tkinter and venv is needed. On Debian, Ubuntu and Kali:" >&2
    echo "    sudo apt install python3-tk python3-venv" >&2
    exit 1
fi

if [ -e "$bin/rephos" ] || [ -L "$bin/rephos" ]; then
    if ! ours; then
        mv "$bin/rephos" "$bin/rephos.old"
        echo "Another rephos was in $bin: it is now called rephos.old."
    fi
fi
ln -sf "$home/venv/bin/rephos" "$bin/rephos"
cp "$here/assets/rephos.svg" "$home/rephos.svg"
cat > "$entry" <<END
[Desktop Entry]
Type=Application
Name=Re-Phosphor
Comment=Live view of a screen from its HDMI leak
Exec="$home/venv/bin/rephos" live --from-icon
Icon=$home/rephos.svg
Terminal=false
Categories=HamRadio;Science;
END

command -v rtl_tcp >/dev/null || command -v hackrf_transfer >/dev/null ||
    echo "For an RTL-SDR you also need: sudo apt install rtl-sdr"
echo "Done. Type: rephos"
case ":$path:" in
    *":$bin:"*) ;;
    *) echo "($bin is not on your PATH yet: log out and in, or run $bin/rephos)" ;;
esac
