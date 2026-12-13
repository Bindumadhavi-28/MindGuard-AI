"""Module entry point for `python -m sop_pipeline`."""

import sys

from sop_pipeline.cli import main

if __name__ == "__main__":
    sys.exit(main())
