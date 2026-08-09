#!/usr/bin/env bash
# 編譯工作論文。需要 XeLaTeX/Tectonic、Noto Serif CJK TC、Python 3 + pikepdf。
set -euo pipefail

paper_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd "$paper_dir/.." && pwd)"
tectonic_bin="${TECTONIC_BIN:-tectonic}"
python_bin="${PYTHON_BIN:-python3}"
output_pdf="$paper_dir/inflation_inequality_tw.pdf"
export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-1786204800}"

mkdir -p "$paper_dir/build"
"$python_bin" "$repo_dir/scripts/verify_paper_numbers.py"
(
  cd "$paper_dir"
  "$tectonic_bin" -X compile main.tex --outdir build --keep-logs --keep-intermediates
)
cp "$paper_dir/build/main.pdf" "$output_pdf"
"$python_bin" "$paper_dir/fixtounicode.py" "$output_pdf"
"$python_bin" "$repo_dir/scripts/verify_paper_numbers.py" \
  --pdf "$output_pdf" --log "$paper_dir/build/main.log"
