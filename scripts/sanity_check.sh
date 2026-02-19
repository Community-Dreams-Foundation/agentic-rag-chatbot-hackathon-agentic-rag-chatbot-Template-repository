#!/usr/bin/env bash
set -euo pipefail

echo "== Agentic RAG Chatbot Sanity Check =="

rm -rf artifacts
mkdir -p artifacts

echo "Running: make sanity"
make sanity

OUT="artifacts/sanity_output.json"
if [[ ! -f "$OUT" ]]; then
  echo "ERROR: Missing $OUT"
  echo "Your 'make sanity' must generate: artifacts/sanity_output.json"
  exit 1
fi

# Display the output
echo ""
echo "=== Sanity Output ==="
cat "$OUT"
echo ""

# Check if verify script exists and run it
if [[ -f "scripts/verify_output.py" ]]; then
    python3 scripts/verify_output.py "$OUT"
fi

echo "OK: sanity check passed"