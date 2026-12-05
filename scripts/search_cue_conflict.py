"""CLI for frozen C0 cue-conflict stage search."""

import argparse
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from filelock import Timeout

from cue_conflict import design, runner, search, top2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preflight = commands.add_parser("preflight", help="Check inputs and lock the pair plan before any model forward")
    preflight.add_argument("--cfg", type=Path, required=True)
    preflight.add_argument("--output", type=Path, required=True)
    preflight.add_argument("--reference", type=Path, help="Ready seed-0 protocol directory for fixed contrast bins")
    preflight.add_argument("--pair-seed", type=int, help="Resample meta-val with this seed (requires --reference)")
    preflight.add_argument("--score-ids", type=Path, help="Use the registered 500-image scoring subset and pairing protocol")
    preflight.add_argument("--dataset-root", type=Path, help="Local PASCAL root override")
    score = commands.add_parser("score", help="Score the locked candidates and resume from complete records")
    score.add_argument("--protocol", type=Path, required=True)
    score.add_argument("--candidates", choices=runner.CANDIDATES, default="all")
    score.add_argument("--output", type=Path, required=True)
    export = commands.add_parser("export", help="Export unique mode/seed training configs from a complete search")
    export.add_argument("--run", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    summarize = commands.add_parser("summarize", help="Read paired epoch-299 formal endpoints")
    summarize.add_argument("--formal-dir", type=Path, required=True)
    lock = commands.add_parser("lock-design", help="Register B (or B,C) and four disjoint data views")
    lock.add_argument("--suites", choices=("B", "B,C"), required=True)
    lock.add_argument("--cfg", type=Path, default=Path(design.DEFAULT_CFG))
    lock.add_argument("--dataset-root", type=Path, help="Local PASCAL root override")
    lock.add_argument("--pairing", choices=(design.RGB_PAIRING["name"],),
                      help="Register the training-calibrated RGB gap rule in a new experiment directory")
    lock.add_argument("--development-modes", nargs="*", default=(), help="Additional structures seen during development")
    lock.add_argument("--output", type=Path, required=True)
    replay = commands.add_parser("replay", help="Exercise the v2 policy on archived A scores")
    replay.add_argument("--design", type=Path, required=True)
    replay.add_argument("--archive", type=Path, required=True)
    prospective = commands.add_parser("search", help="Run budgeted, resumable v2 search and its audit")
    prospective.add_argument("--design", type=Path, required=True)
    prospective.add_argument("--protocol", type=Path, required=True)
    prospective.add_argument("--suite", choices=("B", "C"), required=True)
    top2_export = commands.add_parser("export-top2", help="Export deduplicated internal-view training runs")
    top2_export.add_argument("--design", type=Path, required=True)
    top2_export.add_argument("--output", type=Path, required=True)
    for name, help_text in (("select-internal", "Lock all winners from their internal epoch-299 means"),
                            ("evaluate-official", "Evaluate locked winners on the official holdout"),
                            ("summarize-top2", "Report search and paired official endpoint comparisons")):
        commands.add_parser(name, help=help_text).add_argument("--formal-dir", type=Path, required=True)
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    args = {key: value.resolve() if isinstance(value, Path) else value for key, value in args.items()}
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.chdir(ROOT)  # The native PASCAL dataset looks up auxiliary files from the repo root.
    try:
        if command == "score":
            args["candidate_set"] = args.pop("candidates")
        handlers = {"lock-design": design.lock_design, "replay": search.replay, "search": search.search,
                    "export-top2": top2.export_top2, "select-internal": top2.select_internal,
                    "evaluate-official": top2.evaluate_official, "summarize-top2": top2.summarize_top2}
        handler = handlers[command] if command in handlers else getattr(runner, command)
        result = handler(**args)
    except (ValueError, FileNotFoundError, RuntimeError, Timeout) as error:
        parser.exit(2, f"{command} failed: {error}\n")
    if command == "preflight" and result.get("status") == "coverage_only":
        parser.exit(2, f"Coverage only. See {args['output'] / 'coverage.json'}\n")
    if command == "score" and result["all_readouts_identical"]:
        print("All locked candidates have identical frozen readouts.")
    elif command == "score" and result["all_scores_tied"]:
        print("Every candidate ties on all three scoring methods.")
    if command in ("export", "export-top2"):
        print(f"Exported {len(result['runs'])} unique training runs.")
    destination = args.get("output") or args.get("formal_dir") or args["design"].parent
    print(f"{command} completed in {destination}")


if __name__ == "__main__":
    main()
