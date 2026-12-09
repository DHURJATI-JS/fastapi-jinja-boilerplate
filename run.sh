#!/usr/bin/env bash
# Start the development server (http://127.0.0.1:8000). Extra args go to manage.py run.
#   bash run.sh                # HOST / PORT from .env; auto-reload in development
#   bash run.sh --port 8080    # any `manage.py run` option: --host, --port, --workers, --reload/--no-reload
# Needs the .venv created by install.sh. Stop the server with Ctrl+C.
set -euo pipefail
# Work from the project folder, wherever the script was started from.
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  echo ".venv not found - run ./install.sh first." >&2
  exit 1
fi
# exec: the server replaces this shell, so Ctrl+C and stop signals go straight to it.
exec .venv/bin/python manage.py run "$@"
