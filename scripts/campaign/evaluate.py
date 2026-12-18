#!/usr/bin/env python3
"""Select a checkpoint on validation prompts, then evaluate it once on test prompts.

    python scripts/campaign/evaluate.py RUN [RUN ...] --gpus 0,1

For every finished run:

1. screen: every saved checkpoint on the 64-prompt tuning subset
   (PickScore: first 64 validation prompts; OCR / GenEval: *_tuning_indices.txt);
2. validation: the best screened checkpoint on the full validation split
   (PickScore and OCR: 256 prompts; the GenEval validation split has 64
   prompts, so its screen is the validation measurement);
3. test: that checkpoint, once, on the test split (PickScore 1,024 prompts,
   OCR 762 prompts, GenEval 2,148 prompts).

With --guidance-scales G1 G2 ... the screen is repeated at each evaluation
guidance and the best (checkpoint, guidance) pair is carried forward; this is
used for DiffusionNFT, whose checkpoint at step 0 is never evaluated.

Outputs: $CAMPAIGN_DIR/eval/full/{screen,validation,test}/RUN/, and the chosen
checkpoint and guidance in .../validation/RUN/choice.json. A stage whose
selection.json exists is not recomputed. --no-test stops after validation.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    BUDGET_STEPS,
    CHECKPOINT_EVERY,
    EVAL_FULL,
    PROCESS_LOGS,
    eval_command,
    is_nft,
    now,
    parse_gpus,
    parse_run,
    read_json,
    read_selection,
    run_checked,
    run_on_gpus,
    saved_steps,
    stalled,
    write_json,
)


def checkpoints_argument(name: str) -> str:
    """'all' for campaign runs; an explicit list without step 0 for DiffusionNFT."""
    steps = saved_steps(name)
    if is_nft(name):
        steps = [step for step in steps if step > 0]
        if not steps:
            raise FileNotFoundError(f"{name} has no saved checkpoints")
        return ",".join(str(step) for step in steps)
    run = parse_run(name)
    expected = list(range(CHECKPOINT_EVERY[run["budget"]], BUDGET_STEPS[run["budget"]] + 1, CHECKPOINT_EVERY[run["budget"]]))
    missing = [step for step in expected if step not in steps]
    if missing:
        # A run stopped by the stall rule is evaluated on the checkpoints it saved.
        if not (stalled(name) and len(missing) < len(expected)):
            raise FileNotFoundError(f"{name} lacks checkpoints {missing}")
    return "all"


def evaluate_one(name: str, gpu: str, guidances: list[str] | None, run_test: bool) -> dict:
    task = parse_run(name)["task"]
    log = PROCESS_LOGS / f"eval-{name}.log"
    validation_dir = EVAL_FULL / "validation" / name
    choice_path = validation_dir / "choice.json"

    if choice_path.exists():
        choice = read_json(choice_path)
    else:
        checkpoints = checkpoints_argument(name)
        screens = []
        for guidance in guidances or [None]:
            out = EVAL_FULL / "screen" / name
            if guidance is not None:
                out = out / f"cfg{guidance}"
            if not (out / "selection.json").exists():
                run_checked(eval_command(name, out, "tuning", checkpoints, guidance), gpu, log)
            score, step = read_selection(name, out)
            screens.append({"guidance": guidance, "checkpoint_step": step, "screen_score": score})
        best = max(screens, key=lambda row: row["screen_score"])
        if task == "geneval":
            validation_score = best["screen_score"]
        else:
            if not (validation_dir / "selection.json").exists():
                command = eval_command(name, validation_dir, "validation", str(best["checkpoint_step"]), best["guidance"])
                run_checked(command, gpu, log)
            validation_score, _ = read_selection(name, validation_dir)
        choice = {
            "run": name,
            "screens": screens,
            "checkpoint_step": best["checkpoint_step"],
            "guidance": best["guidance"],
            "validation_score": validation_score,
            "chosen_at": now(),
        }
        write_json(choice_path, choice)

    result = {"run": name, "gpu": gpu, "state": "complete", "checkpoint_step": choice["checkpoint_step"],
              "guidance": choice["guidance"], "validation_score": choice["validation_score"]}
    if run_test:
        test_dir = EVAL_FULL / "test" / name
        if not (test_dir / "selection.json").exists():
            command = eval_command(name, test_dir, "test", str(choice["checkpoint_step"]), choice["guidance"])
            run_checked(command, gpu, log)
        write_json(test_dir / "choice.json", choice)
        result["test_score"], _ = read_selection(name, test_dir)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--guidance-scales", nargs="*", help="Evaluation guidance scales to screen (default: 4.5)")
    parser.add_argument("--no-test", action="store_true", help="Stop after checkpoint selection on validation")
    args = parser.parse_args()
    names = list(dict.fromkeys(args.runs))
    results = run_on_gpus(
        names,
        parse_gpus(args.gpus),
        lambda name, gpu: evaluate_one(name, gpu, args.guidance_scales or None, not args.no_test),
    )
    if any(result["state"] != "complete" for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
