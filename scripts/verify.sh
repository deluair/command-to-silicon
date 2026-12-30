#!/usr/bin/env bash
# Keep Python assertions active even when the caller enables optimization.
unset PYTHONOPTIMIZE
# Local CI parity script for deluair/command-to-silicon (zero hosted GitHub Actions!)
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== [verify.sh] Command-to-Silicon Local CI ==="

# 1. Zero billable hosted CI workflows
if [[ -d .github/workflows ]]; then
  echo "[FAIL] .github/workflows present (local CI only!)"
  exit 1
fi
echo "[PASS] Zero billable .github/workflows"

# 2. Emit all 3 standalone raw ARM64 machine-code binaries (stdlib only, 0 compiler!)
PYTHONPATH=. python3 silicon/build_all.py

# 3. Compile clang -O3 -mcpu=native reference baselines
mkdir -p build
clang -O3 -mcpu=native -lm baselines/c/ols.c -o build/c_ols
clang -O3 -mcpu=native -lm baselines/c/eci.c -o build/c_eci
clang -O3 -mcpu=native -lm baselines/c/var_mc.c -o build/c_var
echo "[PASS] Compiled C -O3 reference baselines"

# 4. Ruff lint check
uvx ruff check silicon/ baselines/python/ benchmarks/ tests/
echo "[PASS] Ruff lint clean"

# 5. Full pytest hardware + numerical parity + hygiene suite
PYTHONPATH=. uv run --with numpy,pandas,scipy,pytest pytest -q
echo "[PASS] Pytest hardware & numerical parity suite PASS"

# 6. Verify data/manifest.json SHA-256 receipts
python3 - <<'PY'
import hashlib, json, pathlib
m = json.loads(pathlib.Path("data/manifest.json").read_text())
for entry in m["files"]:
    p = pathlib.Path(entry["file"])
    assert p.exists(), f"Missing {p}"
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    assert got == entry["sha256"], f"SHA-256 mismatch for {p}"
print(f"[PASS] Verified {len(m['files'])} primary dataset SHA-256 receipts")
PY

echo "=== [verify.sh] ALL GATES PASSED ==="
