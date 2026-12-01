"""Command-line entry point for the complete pipeline."""

import json
import sys
from pathlib import Path

from src.pipeline import run_pipeline


def main() -> int:
    try:
        metrics = run_pipeline(Path(__file__).resolve().parent.parent)
    except Exception as error:
        print(f"Pipeline failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
