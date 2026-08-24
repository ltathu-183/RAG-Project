"""Aggregate human answer-review JSONL without pretending the rubric is objective."""
import argparse
import json
from pathlib import Path

FIELDS = ("source_correct", "grounded", "complete", "correct_refusal")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ratings", required=True, help="JSONL with booleans plus unsupported_claims integer")
    parser.add_argument("--output", default="artifacts/evaluation/answer_metrics.json")
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.ratings).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise SystemExit("No human ratings supplied; no answer-quality metric was produced.")
    for row in rows:
        missing = [field for field in (*FIELDS, "unsupported_claims") if field not in row]
        if missing: raise SystemExit(f"Rating {row.get('id')} missing: {', '.join(missing)}")
    result = {"method": "human_binary_rubric", "sample_count": len(rows),
              **{f"{field}_rate": sum(bool(r[field]) for r in rows) / len(rows) for field in FIELDS},
              "unsupported_claims_total": sum(int(r["unsupported_claims"]) for r in rows),
              "limitations": "Small manual samples are subjective; retain reviewer notes and adjudicate disagreements."}
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8"); print(json.dumps(result, indent=2))

if __name__ == "__main__": main()
