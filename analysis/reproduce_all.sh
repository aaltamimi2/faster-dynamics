#!/usr/bin/env bash
# Single-command reproducible rebuild of release/ from runs/ (section 24).
# Safe to run on an empty or partial runs/ directory (emits PLANNED rows, zero fake data).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

RUNS_DIR="${1:-$REPO_ROOT/runs}"
RELEASE_DIR="${2:-$REPO_ROOT/release}"
VERDICTS_JSON="${3:-}"

mkdir -p "$RELEASE_DIR"

INGEST_ARGS=(--runs "$RUNS_DIR" --release "$RELEASE_DIR")
SPEED_ARGS=(--ledger "$RELEASE_DIR/ledger.csv" --out "$RELEASE_DIR/speed_summary.json")
if [[ -n "$VERDICTS_JSON" && -f "$VERDICTS_JSON" ]]; then
  INGEST_ARGS+=(--verdicts "$VERDICTS_JSON")
  SPEED_ARGS+=(--verdicts "$VERDICTS_JSON")
fi

# 1. Verify immutable spec & matrix invariants first.
python3 -B "$REPO_ROOT/src/nova_plan.py" verify >/dev/null

# 2. Ingest receipts into flat ledger + 240-row speed-input.csv (enforcing section 24 #3).
python3 -B "$SCRIPT_DIR/ingest.py" "${INGEST_ARGS[@]}"

# 3. Score 6-block paired speed cells.
python3 -B "$SCRIPT_DIR/score_speed.py" "${SPEED_ARGS[@]}"

# 4. Generate publication tables (CSV + Markdown).
TABLE_ARGS=(--release "$RELEASE_DIR" --speed-json "$RELEASE_DIR/speed_summary.json")
[[ -f "$RELEASE_DIR/g4_score.json" ]] && TABLE_ARGS+=(--g4-json "$RELEASE_DIR/g4_score.json")
[[ -f "$RELEASE_DIR/scale_summary.json" ]] && TABLE_ARGS+=(--scale-json "$RELEASE_DIR/scale_summary.json")
python3 -B "$SCRIPT_DIR/make_tables.py" "${TABLE_ARGS[@]}"

# 5. Generate figures via immutable figure-kit/add_results.py wrapper + §23 Figures 2-5.
FIG_ARGS=(--release "$RELEASE_DIR" --speed-json "$RELEASE_DIR/speed_summary.json")
[[ -f "$RELEASE_DIR/g4_score.json" ]] && FIG_ARGS+=(--g4-json "$RELEASE_DIR/g4_score.json")
[[ -f "$RELEASE_DIR/ablation_summary.json" ]] && FIG_ARGS+=(--ablation-json "$RELEASE_DIR/ablation_summary.json")
[[ -f "$RELEASE_DIR/scale_summary.json" ]] && FIG_ARGS+=(--scale-json "$RELEASE_DIR/scale_summary.json")
SOURCE_DATE_EPOCH=0 python3 -B "$SCRIPT_DIR/make_figures.py" "${FIG_ARGS[@]}"

# 6. Privacy scan across every generated text/JSON/CSV/MD file in release/.
python3 -B - "$REPO_ROOT/src" "$RELEASE_DIR" <<'PY'
import pathlib, sys
sys.path.insert(0, sys.argv[1])
from nova_common import scan_text_for_privacy
rdir = pathlib.Path(sys.argv[2])
hits = 0
for f in sorted(rdir.rglob("*")):
    if not f.is_file() or f.suffix.lower() in (".pdf", ".png", ".zst", ".gz"):
        continue
    if f.name == "SHA256SUMS.txt":
        continue
    h = scan_text_for_privacy(f.read_text(encoding="utf-8", errors="replace"))
    if h:
        print(f"PRIVACY_HIT {f}: {h}", file=sys.stderr)
        hits += len(h)
if hits:
    sys.exit(1)
print("RELEASE_PRIVACY_OK hits=0")
PY

# 7. Write release/SHA256SUMS.txt atomically.
(
  cd "$RELEASE_DIR"
  find . -type f ! -name 'SHA256SUMS.txt' ! -name '*.part' | sort | xargs -r sha256sum > .SHA256SUMS.txt.part
  mv .SHA256SUMS.txt.part SHA256SUMS.txt
)
echo "REPRODUCE_ALL_OK -> $RELEASE_DIR"
