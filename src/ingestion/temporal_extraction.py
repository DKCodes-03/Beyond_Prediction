"""Extract day-granularity temporal expressions for Phase 9."""

import argparse
import json
import re
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Any


_MONTHS = {
    name: number
    for number, name in enumerate(
        ("january", "february", "march", "april", "may", "june",
         "july", "august", "september", "october", "november", "december"),
        start=1,
    )
}
_MONTH = "|".join(_MONTHS)
_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_NAMED_DATE = re.compile(
    rf"(?:(?P<month>{_MONTH})\s+(?P<day>[0-9]{{1,2}}),?\s+"
    rf"|(?P<day_first>[0-9]{{1,2}})\s+(?P<month_second>{_MONTH})\s+)"
    r"(?P<year>[0-9]{4})",
    re.IGNORECASE,
)
_RELATIVE_DAYS = {
    "day before yesterday": -2,
    "yesterday": -1,
    "today": 0,
    "tomorrow": 1,
    "day after tomorrow": 2,
}
_NUMBER_WORDS = {
    **dict(zip(
        ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"),
        range(10),
        strict=True,
    )),
    **dict(zip(
        ("ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
         "seventeen", "eighteen", "nineteen"),
        range(10, 20),
        strict=True,
    )),
    **dict(zip(
        ("twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"),
        range(20, 100, 10),
        strict=True,
    )),
}
_SMALL_NUMBER_WORD = (
    r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen)"
)
_TENS_NUMBER_WORD = r"(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
_DAY_COUNT = rf"(?:[0-9]+|a|an|{_SMALL_NUMBER_WORD}|{_TENS_NUMBER_WORD}(?:[- ]{_SMALL_NUMBER_WORD})?)"
_DAY_OFFSET = re.compile(
    rf"(?:(?P<ago>{_DAY_COUNT}) days? ago|in (?P<ahead>{_DAY_COUNT}) days?)",
    re.IGNORECASE,
)
_EXPRESSION = re.compile(
    rf"(?<!\w)(?:"
    rf"(?P<iso>[0-9]{{4}}-[0-9]{{1,2}}-[0-9]{{1,2}})(?![-/][0-9])"
    rf"|(?P<named>{_NAMED_DATE.pattern})"
    rf"|(?P<relative>{'|'.join(_RELATIVE_DAYS)}|{_DAY_OFFSET.pattern})"
    rf")(?!\w)",
    re.IGNORECASE,
)


def _parse_iso(value: str) -> date:
    if not isinstance(value, str) or not _ISO_DATE.fullmatch(value):
        raise ValueError("expected a calendar date in YYYY-MM-DD form")
    return date.fromisoformat(value)


def _explicit_date(match: re.Match[str]) -> date:
    if match["iso"] is not None:
        return _parse_iso(match["iso"])
    month = match["month"] or match["month_second"]
    day = match["day"] or match["day_first"]
    return date(int(match["year"]), _MONTHS[month.casefold()], int(day))


def _relative_offset(match: re.Match[str]) -> int:
    if match["ago"] is not None:
        return -_day_count(match["ago"])
    if match["ahead"] is not None:
        return _day_count(match["ahead"])
    return _RELATIVE_DAYS[match["relative"].casefold()]


def _day_count(value: str) -> int:
    normalized = value.casefold().replace("-", " ")
    if normalized.isdecimal():
        return int(normalized)
    if normalized in ("a", "an"):
        return 1
    words = normalized.split()
    if len(words) == 1:
        return _NUMBER_WORDS[words[0]]
    return _NUMBER_WORDS[words[0]] + _NUMBER_WORDS[words[1]]


def extract_temporal_expressions(
    text: str, *, anchor_date: str | None = None
) -> dict[str, list[dict[str, Any]]]:
    """Return schema-ready timestamps and failures with half-open text spans."""
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    anchor = None
    if anchor_date is not None:
        try:
            anchor = _parse_iso(anchor_date)
        except ValueError as exc:
            raise ValueError("anchor_date must be a valid YYYY-MM-DD calendar date") from exc

    expressions = []
    failures = []
    for match in _EXPRESSION.finditer(text):
        expression = match.group()
        span = {"start": match.start(), "end": match.end()}
        is_relative = match["relative"] is not None
        try:
            if is_relative:
                if anchor is None:
                    failures.append({
                        "text": expression, **span, "reason": "missing_anchor_date",
                    })
                    continue
                normalized = anchor + timedelta(days=_relative_offset(match))
                timestamp = {
                    "text": expression, "date": normalized.isoformat(),
                    "kind": "relative", "anchor_date": anchor.isoformat(),
                }
            else:
                timestamp = {
                    "text": expression, "date": _explicit_date(match).isoformat(),
                    "kind": "explicit",
                }
        except (OverflowError, ValueError):
            failures.append({
                "text": expression, **span,
                "reason": "relative_date_out_of_range" if is_relative else "invalid_date",
            })
            continue
        expressions.append({"timestamp": timestamp, **span})
    return {"expressions": expressions, "failures": failures}


def evaluate_temporal_extraction(gold_path: str | Path) -> dict[str, Any]:
    """Measure correct expression/date pairs relative to the gold count."""
    records = json.loads(Path(gold_path).read_text(encoding="utf-8"))
    correct = expected = predicted = exact_cases = 0
    mismatches = []
    for record in records:
        result = extract_temporal_expressions(record["text"], anchor_date=record.get("anchor_date"))
        actual_dates = [
            [item["timestamp"]["text"], item["timestamp"]["date"]]
            for item in result["expressions"]
        ]
        gold_dates = record["dates"]
        correct += sum((Counter(map(tuple, actual_dates)) & Counter(map(tuple, gold_dates))).values())
        expected += len(gold_dates)
        predicted += len(actual_dates)
        reasons = [item["reason"] for item in result["failures"]]
        if actual_dates == gold_dates and reasons == record.get("failures", []):
            exact_cases += 1
        else:
            mismatches.append(record["id"])
    return {
        "gold_expressions": expected,
        "predicted_expressions": predicted,
        "correct_expressions": correct,
        "normalization_accuracy": correct / expected if expected else 0.0,
        "exact_cases": exact_cases,
        "total_cases": len(records),
        "mismatched_case_ids": mismatches,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 9 temporal expression extraction.")
    parser.add_argument("gold", type=Path, help="Path to the gold date fixture")
    args = parser.parse_args()
    print(json.dumps(evaluate_temporal_extraction(args.gold), indent=2))


if __name__ == "__main__":
    main()
