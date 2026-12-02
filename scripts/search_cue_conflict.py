"""CLI for frozen C0 cue-conflict stage search."""

import argparse
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from filelock import Timeout

from cue_conflict import runner


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preflight = commands.add_parser("preflight", help="Check inputs and lock the pair plan before any model forward")
    preflight.add_argument("--cfg", type=Path, required=True)
    preflight.add_argument("--output", type=Path, required=True)
    preflight.add_argument("--reference", type=Path, help="Ready seed-0 protocol directory for fixed contrast bins")
    preflight.add_argument("--pair-seed", type=int, help="Resample meta-val with this seed (requires --reference)")
    score = commands.add_parser("score", help="Score the locked candidates and resume from complete records")
    score.add_argument("--protocol", type=Path, required=True)
    score.add_argument("--candidates", choices=runner.CANDIDATES, default="all")
    score.add_argument("--output", type=Path, required=True)
    export = commands.add_parser("export", help="Export unique mode/seed training configs from a complete search")
    export.add_argument("--run", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    summarize = commands.add_parser("summarize", help="Read paired epoch-299 formal endpoints")
    summarize.add_argument("--formal-dir", type=Path, required=True)
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    args = {key: value.resolve() if isinstance(value, Path) else value for key, value in args.items()}
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.chdir(ROOT)  # The native PASCAL dataset looks up auxiliary files from the repo root.
    try:
        if command == "score":
            args["candidate_set"] = args.pop("candidates")
        result = getattr(runner, command)(**args)
    except (ValueError, FileNotFoundError, RuntimeError, Timeout) as error:
        parser.exit(2, f"{command} failed: {error}\n")
    if command == "preflight" and result.get("status") == "coverage_only":
        parser.exit(2, f"Coverage only. See {args['output'] / 'coverage.json'}\n")
    if command == "score" and result["all_readouts_identical"]:
        print("All locked candidates have identical frozen readouts.")
    elif command == "score" and result["all_scores_tied"]:
        print("Every candidate ties on all three scoring methods.")
    if command == "export":
        print(f"Exported {len(result['runs'])} unique training runs.")
    print(f"{command} completed in {args.get('output', args.get('formal_dir'))}")


if __name__ == "__main__":
    main()
