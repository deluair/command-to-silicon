"""Emit all 3 standalone raw ARM64 NEON machine-code binaries in <0.1s (zero compiler/linker)."""

from __future__ import annotations

import json
import pathlib
import time

from silicon.kernel_eci import build_eci_binary
from silicon.kernel_ols import build_ols_binary
from silicon.kernel_var import build_var_binary


def main() -> None:
    root = pathlib.Path(__file__).resolve().parent.parent
    build_dir = root / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    results = {
        "silicon_ols": build_ols_binary(build_dir / "silicon_ols"),
        "silicon_eci": build_eci_binary(build_dir / "silicon_eci"),
        "silicon_var": build_var_binary(build_dir / "silicon_var"),
    }
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    summary = {"emit_time_ms": round(elapsed_ms, 2), "binaries": results}
    (build_dir / "emit_manifest.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
