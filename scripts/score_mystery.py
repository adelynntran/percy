"""Score step 1: do the predictors disagree more when they are about to be wrong?

    uv run python scripts/score_mystery.py --baseline   # the trivial predictors
    uv run python scripts/score_mystery.py              # the ones from percy/mystery/predictor.py
"""
from __future__ import annotations

import argparse

from percy.config import load_config
from percy.mystery.baseline import AverageOutcome
from percy.mystery.data import Questions, Scaler, check_settings, load_touches
from percy.mystery.scoring import answer, compare_evidence, report

SCORED = ("test", "heavy", "zero_gravity")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    cfg = load_config()
    try:
        check_settings(cfg)
        predictors = None
        if not args.baseline:
            from percy.mystery.predictor import load_predictors
            predictors = load_predictors()
    except (ImportError, ValueError, NotImplementedError) as error:
        raise SystemExit(f"error: {error}")
    train = load_touches("train")
    scaler = Scaler.fit(train)
    trivial = [AverageOutcome(Questions(train, scaler), seed) for seed in range(5)]
    baseline = {name: answer(trivial, name, scaler, cfg) for name in SCORED}
    answers = (baseline if predictors is None else
               {name: answer(predictors, name, scaler, cfg) for name in SCORED})
    evidence = compare_evidence(predictors or trivial, "test", scaler, cfg)
    print(report(answers, baseline, evidence))


if __name__ == "__main__":
    main()
