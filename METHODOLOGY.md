# Methodology and Problem Breakdown

## What the challenge is actually testing

The task is not ordinary keyword search. The JD explicitly says that candidates should be ranked by contextual fit: real production search/ranking/retrieval experience, product engineering judgment, evaluation discipline, and behavioral availability. The challenge docs also warn about keyword stuffers and honeypot profiles.

The hidden scoring emphasizes the top of the ranking: NDCG@10 has the largest weight, followed by NDCG@50, MAP, and P@10. That means the system should be conservative at the top: it is better to put ten highly defensible candidates first than to chase broader recall with risky profiles.

## Main design decision

There are no public labels. Training a supervised model would mostly fit noise or arbitrary pseudo-labels. The solution therefore uses a deterministic evidence ranker:

```text
candidate score = career evidence
                + skills
                + title/seniority
                + experience-band fit
                + behavior and availability
                + location and product-company fit
                - trap/consistency penalties
```

## Career evidence

The largest component reads role titles, industries, and descriptions. It gives the most credit to candidates who have built or owned:

- recruiter-facing search or candidate-JD matching systems;
- RAG ranking pipelines with BM25 + dense retrieval + reranking;
- large-scale semantic/vector search;
- learning-to-rank or recommendation systems;
- personalization and relevance systems;
- offline ranking metrics such as NDCG/MRR and online A/B testing;
- production deployment concerns like latency, drift, index refresh, and rollback.

Plain-language descriptions are also rewarded. The JD says a strong candidate may not say "RAG" or "Pinecone" but may still have built the right ranking/relevance system.

## Behavioral signals

Behavioral signals are treated as availability modifiers, not as replacements for technical fit. Strong candidates are boosted when they are recently active, responsive, open to work, have short notice periods, and have been saved/viewed by recruiters. Weak availability can push a technically strong candidate down, especially if response rate is very low or the profile has not been active for months.

## Trap handling

The ranker actively checks for profiles that should not reach the top 100:

- role start dates after end dates;
- role duration months inconsistent with date ranges;
- employment at Sarvam AI or Krutrim before plausible founding dates;
- profile-level years of experience inconsistent with career history;
- summary/headline years inconsistent with structured years;
- many expert/advanced skills with zero months used;
- nontechnical titles with unusually dense AI keyword lists;
- services-only career histories where the JD explicitly says fit is poor.

These checks are important because the challenge docs mention roughly 80 honeypots with impossible profiles and a Stage 3 honeypot-rate filter.

## Five generated outputs

The code generates five submissions to compare tradeoffs:

1. `submission_final.csv`: recommended balanced output.
2. `submission_technical_focus.csv`: emphasizes career/technical evidence more heavily.
3. `submission_availability_focus.csv`: emphasizes recency, response, notice, and location.
4. `submission_honeypot_strict.csv`: applies even harsher consistency penalties.
5. `submission_recall_diverse.csv`: allows more adjacent recommendation/NLP/production-ML fits.

All five are validator-safe. The final output is preferred because it keeps the strongest technical candidates while avoiding the extra low-response/inactive candidates that appear in the technical and recall variants.

## Complexity

The ranker streams `candidates.jsonl` and keeps only a small heap for each variant. It does not load the 100K candidates into memory. The code uses caches for repeated date parsing, text normalization, and role-description scoring.

Expected complexity:

```text
Time: O(N log K) for N candidates and K=100 retained rows per variant
Memory: O(K * variants) plus parser overhead
Dependencies: Python standard library only
```
