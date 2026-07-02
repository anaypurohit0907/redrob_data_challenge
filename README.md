# Redrob Candidate Discovery Ranker

This repository contains a deterministic CPU-only ranker for the Redrob India Data + AI Challenge.

The default output to submit is:

```bash
outputs/submission_final.csv
```

The ranker uses only the Python standard library. It does not call external APIs, does not use a GPU, and does not require supervised training labels.

## Reproduce the final submission

Place `rank.py` in the same folder as the released `candidates.jsonl` file, then run:

```bash
python rank.py --candidates ./candidates.jsonl --out ./submission_final.csv
```

Validate:

```bash
python validate_submission.py ./submission_final.csv
```

Expected validator output:

```text
Submission is valid.
```

## Generate all five diagnostic outputs

```bash
python rank.py --candidates ./candidates.jsonl --generate-all --out-dir ./outputs
```

This writes:

```text
outputs/submission_final.csv
outputs/submission_technical_focus.csv
outputs/submission_availability_focus.csv
outputs/submission_honeypot_strict.csv
outputs/submission_recall_diverse.csv
outputs/comparison_report.csv
outputs/top25_final_audit.csv
```

## Methodology summary

The challenge has no public relevance labels, so the solution is a deterministic ranking system rather than a supervised model. The JD is for a Senior AI Engineer who can own Redrob's intelligence layer: retrieval, ranking, candidate-JD matching, embeddings, hybrid search, evaluation, and production iteration.

The ranker scores each candidate across seven groups of evidence:

1. Production career evidence for retrieval, search, ranking, recommendation systems, personalization, candidate-JD matching, offline/online evaluation, and shipped ML systems.
2. Skill evidence, capped to prevent keyword stuffing.
3. Current title and seniority fit.
4. Experience-band fit, centered around 5-9 years but not hard-filtered.
5. Redrob behavioral signals: recency, response rate, notice period, open-to-work status, recruiter saves, search appearances, interview completion, and verification.
6. Location/logistics: Pune/Noida preferred, major Indian tech cities welcome, relocation support considered.
7. Product-company fit and services-only penalties.

The code also applies trap suppression for impossible timelines, recent-company founding-date conflicts, profile/summary years mismatches, excessive zero-duration expert skills, and nontechnical AI keyword stuffing.

## Why this architecture

The submission spec prohibits network calls and requires the ranking step to run within five minutes on CPU. A hosted LLM call per candidate or a heavy local embedding model would be risky and unnecessary for this synthetic 100K-profile pool. The ranker instead extracts compact, interpretable signals and keeps only the top 100 candidates with a heap.

On the full released `candidates.jsonl`, generating all five outputs completed in roughly 25-28 seconds in this environment.

## Files

- `rank.py`: full ranking implementation.
- `outputs/submission_final.csv`: recommended final submission.
- `outputs/submission_*.csv`: four alternate diagnostic rankings.
- `outputs/comparison_report.csv`: internal comparison of the five outputs.
- `outputs/top25_final_audit.csv`: audit view of the final top 25.
- `requirements.txt`: no third-party dependencies.
- `submission_metadata.yaml`: template to fill before portal submission.

## Important note

The hidden ground truth is not public, so the comparison report uses internal proxy metrics rather than true leaderboard accuracy. Use `submission_final.csv` as the recommended submission because it balances JD fit, availability, logistics, and honeypot avoidance.
