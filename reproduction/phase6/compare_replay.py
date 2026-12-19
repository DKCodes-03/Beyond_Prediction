"""Compare deterministic held-out metrics and decisions with the archived run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare(original: Path, replay: Path) -> int:
    historical = read_json(original / "held_out_evaluation.json")
    regenerated = read_json(replay / "held_out_evaluation.json")
    for key in ("test_example_count", "aggregate_statistics", "paired_seed_statistics"):
        if historical[key] != regenerated[key]:
            raise ValueError(f"held-out report differs in {key}")

    original_files = {p.name for p in (original / "predictions").glob("*.json")}
    replay_files = {p.name for p in (replay / "predictions").glob("*.json")}
    if not original_files or original_files != replay_files:
        raise ValueError("prediction file sets differ")
    keys = ("qa_id", "candidate_answer_ids", "predicted_answer_ids", "retrieved_fact_ids", "status")
    total = 0
    for name in sorted(original_files):
        expected = read_json(original / "predictions" / name)
        actual = read_json(replay / "predictions" / name)
        if len(expected) != len(actual):
            raise ValueError(f"prediction counts differ: {name}")
        for old, new in zip(expected, actual):
            if any(old[key] != new[key] for key in keys):
                raise ValueError(f"prediction differs: {name}, QA {old['qa_id']}")
            total += 1
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    total = compare(args.original, args.replay)
    print(f"Matched aggregate metrics, paired statistics, and {total} prediction decisions.")
    print("Floating-point scores and timing measurements were not compared.")


if __name__ == "__main__":
    main()
