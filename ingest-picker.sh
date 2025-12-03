#!/usr/bin/env bash
set -euo pipefail

# Pick PDFs via a GUI file dialog and ingest them into RAG (bypasses Discord limits).
# Usage: ./ingest-picker.sh  (prompts for course ID and opens a file picker)

cd "$(dirname "$0")"

VENV_DIR=".venv"
if [[ -d "$VENV_DIR" && -f "$VENV_DIR/bin/activate" ]]; then
  # shellcheck disable=SC1090
  source "$VENV_DIR/bin/activate"
fi

if [[ -n "${COURSE_ID:-}" ]]; then
  COURSE_ID_INPUT="$COURSE_ID"
else
  read -rp "Enter course ID (Discord guild ID): " COURSE_ID_INPUT
fi

if [[ -z "$COURSE_ID_INPUT" ]]; then
  echo "Course ID is required." >&2
  exit 1
fi

pick_files() {
  python - <<'PY'
import sys
try:
    import tkinter as tk
    from tkinter import filedialog
except Exception as exc:
    print(f"tkinter not available: {exc}", file=sys.stderr)
    sys.exit(2)

root = tk.Tk()
root.withdraw()
paths = filedialog.askopenfilenames(
    title="Select PDF(s) to ingest",
    filetypes=[("PDF files", "*.pdf"), ("All files", "*.*")],
)
if not paths:
    sys.exit(1)
print("\0".join(paths))
PY
}

if ! mapfile -d '' FILES < <(pick_files); then
  echo "No files selected or picker unavailable." >&2
  exit 1
fi

if [[ ${#FILES[@]} -eq 0 ]]; then
  echo "No files selected." >&2
  exit 1
fi

echo "Ingesting ${#FILES[@]} file(s) into course ${COURSE_ID_INPUT}..."
python -m bot.uploader --course-id "$COURSE_ID_INPUT" "${FILES[@]}"
