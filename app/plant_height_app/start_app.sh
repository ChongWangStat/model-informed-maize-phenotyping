#!/usr/bin/env sh
set -eu
APP_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd); REPO_DIR=$(dirname "$APP_DIR"); ENV_DIR="$REPO_DIR/.venv-plant-height"
[ -x "$ENV_DIR/bin/python" ] || python3 -m venv "$ENV_DIR"
"$ENV_DIR/bin/python" -m pip install --upgrade pip >/dev/null
"$ENV_DIR/bin/python" -m pip install -r "$REPO_DIR/requirements.txt"
"$ENV_DIR/bin/python" -m streamlit run "$APP_DIR/app.py"
