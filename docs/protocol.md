# Grading experiment

The decision is whether retrieving examples and policies adds value over a fixed prompt. The primary contrast is **RAG minus few-shot macro-F1**. Treat a small or uncertain quality gain cautiously, especially if false rejections, cost or latency rise. Also compare each with zero-shot and deterministic matching.

## What is fixed before scoring

- Thirty development replies in 10 scenario families supply examples and the retrieval configuration. Ninety held-out replies come from 29 other families. Labels and relevant policy IDs are provisional synthetic annotations. No human adjudication was performed.
- Each request receives only a question, target and reply. Compare a normalized matcher, zero-shot, a fixed prompt and retrieval. The three model arms share GPT-5.4 mini, the same instructions and output schema, no reasoning effort, temperature 0 and a 192-token output cap. Only the added context changes. The fixed order of rules is R03, R05, R09, R04, R10. Examples D005, D010 and D007 supply one of each outcome.
- Index each of 12 policies by title and text and each development example by question, target and reply. Embed with `text-embedding-3-small` at 256 dimensions. Rank both pools separately by cosine similarity. Add labels and rationales to the selected examples only after ranking. Retrieve three examples and the same number of policies as the fixed prompt. Measure actual input tokens because lengths differ.
- Choose the smallest of 1, 3 or 5 policies reaching 80% mean development Recall@K. Otherwise maximize recall, breaking ties toward smaller k. Freeze the choice in `results/development.json`. Recall for a case is the fraction of its annotated policy IDs found in the first k policies. Examples have no relevance labels. Development cases cannot retrieve examples from their own family.
- Use seed 710 for shuffled rounds of one case per family and randomized method order within cases. Send requests sequentially. A budget stop leaves paired blocks only. No held-out tuning, majority voting or selective retries of wrong grades.

## How to read the scores

Accuracy uses all attempted cases. Each of the three classes contributes equally to macro-F1. Per-class precision divides true positives by predicted positives, recall by actual positives. Undefined classification ratios count as zero. A system failure adds a miss to the actual class, never a learner grade. Report invalid outputs and total failures separately. Confusion rows are actual classes and columns are predictions plus failure.

False acceptance divides predicted correct on the two other classes by all non-correct references. False rejection divides predicted incorrect on correct references by all correct references. A clarification on a correct answer is a miss but not an explicit rejection. Clarification, invalid output and system failure rates use all attempted cases.

Resample whole scenario families with replacement 10,000 times, using identical draws across methods. Use the 2.5th and 97.5th percentiles of paired differences. These intervals describe uncertainty over this scenario mix. They exclude annotation error and run-to-run model variability. Error slices are descriptive. Single small categories do not establish a general advantage.

Measure end-to-end elapsed time per response, including the RAG query embedding, ranking, request, parsing and local bookkeeping. Summarize provider calls separately from local cache reads. Amortize neither index creation nor development probes into marginal cost per 1,000. Use observed token counts and standard prices, separating input cached by the provider from application cache hits. The estimates can differ from an invoice. Latency is specific to one sequential run.

## Replaying the saved run

`python -m evaltutor.evaluate` reads the primary rows, recomputes the metrics and prints two sensitivity analyses. The first keeps only the 88 cases with all four grades. The second uses the [two separate retry records](../results/recovery.jsonl) for the two HTTP 503 responses. All original grades, elapsed durations and failure labels remain in [the first-attempt file](../results/predictions.jsonl). The dashboard defaults to the first attempts. No other grades were resampled.

The held-out references comprise 32 correct, 35 incorrect and 23 unclear answers. The model snapshot returned by the API was `gpt-5.4-mini-2026-03-17`. Responses use the three fields in `Item`. Examples come from the development split. Rule citations must belong to the supplied set. Citations establish availability. They do not prove which policy caused a decision.

| Approach | Grading input | Grading output | Query embedding | Priced grades | Service failures |
|---|---:|---:|---:|---:|---:|
| Zero-shot | 22,039 | 5,471 | 0 | 89 | 1 |
| Few-shot | 51,001 | 5,567 | 0 | 90 | 0 |
| RAG | 49,635 | 5,699 | 2,332 | 89 | 1 |

Token counts above include every first attempt with usage. The RAG query total includes the successful embedding for a failed grade. Marginal cost averages only rows with grading usage, including their query when applicable. Pricing uses USD per million tokens at the standard tier. GPT-5.4 mini costs $0.75 for input, $0.075 for provider-cached input and $4.50 for output. Embeddings cost $0.02. No provider-cached input tokens were reported. Indexing 42 documents took 1,116 embedding tokens. Prices were cross-checked against the OpenAI entries in the `genai-prices` 0.4.2 and `litellm` 1.116.0 catalogs. Check [OpenAI pricing](https://developers.openai.com/api/docs/pricing) before a future live run.

Cached application responses have separate timings. They contribute no new request cost. The saved live trials contain no application cache hits. The UI replays the files directly. Offline custom queries use character TF-IDF over the same documents for illustration. They do not reproduce dense retrieval.

## Optional live experiment

Use synthetic replies only. The application reads process variables. `.env.example` documents the names and is never loaded. Provide `OPENAI_API_KEY` through your environment's secret manager. Verify available credit separately. The local guard cannot inspect account billing.

```bash
export EVALTUTOR_LIVE=1
export EVALTUTOR_MAX_COST_USD=1.00
python -m evaltutor.preflight
python -m evaltutor.evaluate --live --development --output .evaltutor/run
python -m evaltutor.evaluate --live --output .evaltutor/run --limit 3
python -m evaltutor.evaluate --live --output .evaltutor/run
```

The final command resumes the same run up to 90 cases. It skips completed blocks. An interrupted API run can be summarized with `python -m evaltutor.evaluate --output .evaltutor/run`. If a grading endpoint returned HTTP 503, use `python -m evaltutor.evaluate --live --retry-503 --output .evaltutor/run` for one separate check, then run the offline summary. The retry requires the same ledger, saved prompt hash and original evidence. Rerunning the summary never spends money. A new live run may produce different results.

The CLI and Streamlit share a SQLite [ledger](../evaltutor/budget.py) in `.evaltutor/budget.sqlite3`. It applies the lower of the configured cap, $1.00 and a $0.59 operating ceiling. The transport reserves one token per serialized byte plus 512 tokens of overhead and the maximum output. It commits the reservation before sending. Usage replaces a hold only after the model and token counts are validated. Timeouts and unpriced failures keep the hold. SDK retries are disabled. A short rate limit allows at most one retry with its own reservation.

Cache keys include the full graded request or the embedding text, model and dimension. The cache may contain synthetic model text and vectors. Keep this directory private and intact. Removing it or working from another copy loses that checkout's local history. It cannot enforce a cap on unrelated clients or guarantee promotional credit coverage.

The live Streamlit toggle also requires an explicit form submission. It always reuses bundled examples. A new reply can trigger three model calls, one query embedding and a one-time index build. Unset `EVALTUTOR_LIVE` to disable live requests.
