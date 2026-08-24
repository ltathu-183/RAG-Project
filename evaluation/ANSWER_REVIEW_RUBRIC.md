# Human answer review rubric

Create a JSONL file with `id`, `source_correct`, `grounded`, `complete`, `unsupported_claims`, `correct_refusal`, `reviewer`, and `notes`. Reviewers must inspect both the retrieved chunks and generated answer. `grounded` means every factual claim is supported; `complete` means the answer covers the supported parts of the question; `correct_refusal` applies to unanswerable examples. Preserve disagreements rather than averaging away uncertainty.

Run `python evaluation/evaluate_answers.py --ratings <ratings.jsonl>`. No answer-quality artifact is committed because a reproducible Gemini run and human ratings were unavailable; therefore no answer-quality number is claimed.
