#!/usr/bin/env bash
# Kompilacja prezentacji Beamer (motyw AGH z ../beamer-AGH-master).
# Użycie: ./build.sh          — buduje prezentacja.pdf
#         ./build.sh clean     — usuwa pliki pomocnicze i PDF

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MAIN="prezentacja"
export TEXINPUTS="${SCRIPT_DIR}/../beamer-AGH-master:${TEXINPUTS:-}"

if [[ "${1:-}" == "clean" ]]; then
  rm -f "${MAIN}.pdf" "${MAIN}.aux" "${MAIN}.log" "${MAIN}.nav" \
        "${MAIN}.out" "${MAIN}.snm" "${MAIN}.toc" "${MAIN}.vrb"
  echo "Usunięto artefakty kompilacji."
  exit 0
fi

if ! command -v pdflatex >/dev/null 2>&1; then
  echo "Błąd: brak pdflatex (np. pakiet texlive-latex-base)." >&2
  exit 1
fi

echo "TEXINPUTS=${TEXINPUTS}"
echo "Kompilacja ${MAIN}.tex (2 przebiegi pdflatex)..."

pdflatex -interaction=nonstopmode "${MAIN}.tex"
pdflatex -interaction=nonstopmode "${MAIN}.tex"

echo "Gotowe: ${SCRIPT_DIR}/${MAIN}.pdf"
