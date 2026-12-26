#!/bin/sh
# Installs the PC tools into this folder (.venv).
set -e
cd "$(dirname "$0")"
PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
    echo "Installing uv, which manages Python and the packages (from astral.sh)..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv sync --frozen
echo
echo "Installed. Start the studio with: ./start.sh"
echo "Optional, to let Claude Code use pictures and folders on this computer:"
echo "  claude mcp add studio-pc -- uv --directory \"$PWD\" run ltx_studio_mcp.py"
