# Five Output Comparison

Recommended submission: `outputs/submission_final.csv`.

All five output CSVs passed the provided validator.

| Variant | Best use | Key tradeoff |
|---|---|---|
| `submission_final.csv` | Submit this | Balanced technical fit, behavior, logistics, and trap suppression. |
| `submission_technical_focus.csv` | Diagnostic | Slightly stronger raw technical score, but admits one low-response/inactive profile and has less top-10 overlap with final. |
| `submission_availability_focus.csv` | Diagnostic | Better logistics/location profile, but slightly lower technical score. |
| `submission_honeypot_strict.csv` | Diagnostic/safe fallback | Same top-100 as final in this run, with harsher trap penalties. |
| `submission_recall_diverse.csv` | Diagnostic | More adjacent candidates, but weaker top-10 alignment and lower average top-10 score. |

The comparison CSV includes these internal proxy checks:

- average raw score and top-10 raw score;
- career evidence and best-role score;
- behavior and availability quality;
- counts for ideal, strong, and adjacent evidence;
- proxy honeypot flags;
- India/target-location/logistics counts;
- low-response and inactive-profile counts;
- top-10 overlap with the final output.

Because hidden labels are unavailable, these are not leaderboard metrics. They are sanity checks to compare risk profiles before choosing a submission.
