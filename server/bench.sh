#!/usr/bin/env bash
# Testet alle Varianten nacheinander. Fertige werden uebersprungen, Abbrechen und Neustarten ist also ok.
#   ./bench.sh                 alle
#   ./bench.sh bf16 nvfp4-ds   nur diese (mit bf16 dabei gibt es einen Vergleich zum Original)
#   STABLE=1 ./bench.sh ...    im selben Modus messen, in dem serve und embed laufen
set -uo pipefail
cd "$(dirname "$0")"
source config.sh
mkdir -p out
[ $# -gt 0 ] || set -- bf16 fp8 nvfp4 nvfp4-ds

for v in "$@"; do
  if [ -f "out/$v/result.json" ]; then echo "$v: schon fertig"; continue; fi
  ./serve.sh "$v" && /opt/venv/bin/python bench.py run "$v" || echo "!!! $v fehlgeschlagen, weiter mit der naechsten"
done
/opt/venv/bin/python bench.py report | tee out/report.md
