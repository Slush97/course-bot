#!/usr/bin/env bash
set -euo pipefail

# Run from repo root so PYTHONPATH points to src
cd "$(dirname "$0")"

open_file_manager() {
  # Opt-in: set OPEN_FILE_MANAGER=1 to open the repo folder in a GUI file manager.
  [ "${OPEN_FILE_MANAGER:-0}" = "1" ] || return 0
  if command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$(pwd)" >/dev/null 2>&1 &
  elif command -v open >/dev/null 2>&1; then
    open "$(pwd)" >/dev/null 2>&1 &
  else
    echo "OPEN_FILE_MANAGER=1 set, but no file manager launcher found (xdg-open/open)" >&2
  fi
}

open_file_manager

VENV_DIR=".venv"
if [[ -d "$VENV_DIR" && -f "$VENV_DIR/bin/activate" ]]; then
  # shellcheck disable=SC1090
  source "$VENV_DIR/bin/activate"
else
  echo "Warning: venv not found at $VENV_DIR. Continuing without activation." >&2
fi

export PYTHONPATH="${PYTHONPATH:-src}"

bot_pid=""

prompt_restart() {
  local status="${1:-0}"
  echo "Bot exited with status $status."
  read -rp "[r]estart / [q]uit (default: restart): " choice
  choice=${choice:-r}
  if [[ "$choice" =~ ^[Qq]$ ]]; then
    exit "$status"
  fi
}

cleanup_and_prompt() {
  local status="${1:-0}"
  if [[ -n "$bot_pid" ]]; then
    kill -INT "$bot_pid" 2>/dev/null || true
    wait "$bot_pid" 2>/dev/null || true
    bot_pid=""
  fi
  prompt_restart "$status"
}

trap 'cleanup_and_prompt 130' INT

while true; do
  echo "Starting bot... (press Ctrl+C for restart/quit menu)"
  set +e
  python -m bot.main &
  bot_pid=$!
  wait "$bot_pid"
  status=$?
  bot_pid=""
  set -e
  prompt_restart "$status"
done
