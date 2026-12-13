"""Zero-setup CLI launcher that ensures `src/` is on `sys.path`.

When invoked with no arguments (e.g. via VS Code Run button), executes a clean
offline mock run (`run --provider mock --run-id quick-demo`) so reviewers can
see the full 7-chapter SOP pipeline immediately.
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sop_pipeline.cli import main

if __name__ == "__main__":
    if len(sys.argv) == 1:
        print("No CLI subcommand provided — running default demo: `run --provider mock --run-id quick-demo`")
        print("Tip: pass `--help` to see all modes (run, generate, audit, resume, repair, ingest, report).")
        sys.exit(main(["run", "--provider", "mock", "--run-id", "quick-demo"]))
    sys.exit(main())
