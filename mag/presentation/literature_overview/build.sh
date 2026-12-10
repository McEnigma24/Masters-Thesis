#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
MAIN="literature_overview"
export TEXINPUTS="${SCRIPT_DIR}/../beamer-AGH-master:${TEXINPUTS:-}"
if [[ "${1:-}" == "clean" ]]; then
  rm -f "${MAIN}.pdf" "${MAIN}.aux" "${MAIN}.log" "${MAIN}.nav" \
        "${MAIN}.out" "${MAIN}.snm" "${MAIN}.toc" "${MAIN}.vrb"
  exit 0
fi
pdflatex -interaction=nonstopmode "${MAIN}.tex"
pdflatex -interaction=nonstopmode "${MAIN}.tex"
echo "Done: ${SCRIPT_DIR}/${MAIN}.pdf"