#!/bin/sh
cd "$(dirname "$0")"
PATH="$HOME/.local/bin:$PATH" exec uv run --frozen colab_auto_deploy.py --open
