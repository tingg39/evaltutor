# How to reproduce the decision

From the project root in the [README environment](../README.md), these commands work with no key. The frozen records contain synthetic text and timings. Replaying them makes zero requests.

```bash
sha256sum -c docs/v1.sha256                 # Linux
python -m evaltutor.evaluate                # Original report, sensitivities and policy audit
python -m evaltutor.evaluate --development  # Local character TF-IDF on development
python -m evaltutor.challenge --dry-run     # Verify the design and reproduce the budget plan
python -m evaltutor.challenge               # Verify and score the sealed ET48 run
python -m pytest -q
```

## V1 · Does a fixed prompt suffice?

Thirty development replies across 10 scenario families supplied worked examples and policy selection. The [original 90 replies](../data/evaluation.jsonl) span 29 other families and 15 error categories. **E001–E006 are reservation demo and regression cases also exercised by tests.** Treat the original 90 as a benchmark with known examples. A retrospective check excludes that entire family. It cannot turn a previously reviewed benchmark into a fresh test.

The deterministic matcher normalizes a final answer. All three model approaches use the same [task, renderer, schema and request settings](../evaltutor/grading.py). Zero-shot gets no additional guidance. The fixed prompt supplies policies R03, R05, R09, R04, R10 and examples D005, D010, D007 in that order. RAG chooses both lists. The fixed prompt matched 22/23 clarification labels versus 13/23 zero-shot, with 1/58 versus 3/58 false approvals. Adding examples **and** policies changed the comparison. Neither intervention alone gets credit for that gain.

Each of 12 policies is indexed by title and text. Each development case is indexed by question, reference and reply. Grade and rationale are rendered only after selection. The query uses the same three fields. Rank by NumPy cosine similarity with stable ties, separately for policies and examples. Development search excludes same-family examples. Dense embeddings use `text-embedding-3-small` at 256 dimensions. Development mean policy recall at 1, 3 and 5 was 25.0%, 48.3% and 63.3%. None reached the 80% target, so the highest recall won, with ties going to smaller k. [The original selection](../results/development.json) fixes k at five plus three examples.

Seed 710 interleaves one case per active family and shuffles methods within cases. [First attempts](../results/predictions.jsonl) stay primary. A zero-shot HTTP 503 on E021 and a RAG HTTP 503 on E090 are misses with no learner grade. These two checks answer different questions.

- Removing all incomplete cases leaves 88, including the demos. Fixed and RAG each matched 84/88.
- Keeping the failures and excluding only the demos leaves 84 replies across 28 families. Matches in rules, zero, fixed and RAG order are 46, 73, 80 and 79.

[Separate retries](../results/recovery.jsonl) bring fixed and RAG to 86/90 each in a third analysis. They never replace first attempts. The original [summary](../results/summary.json) stays intact. The checksums at audited revision `22ab536`, development fingerprint, seeded block order, original experiment hash, rendered request hashes, evidence and retry links constrain replay. Interrupted runs outside the archive must be exact prefixes of the planned blocks.

### Exploratory retrieval audit

For each reply compute the fraction of its annotated policy IDs among five supplied policies, then average across 90 replies. No demonstration relevance labels exist. A static list gives each development reply one vote divided equally across its annotated IDs. Rank by total vote, then ascending ID. Its five are R09, R10, R08, R01 and R05. The sparse comparison fits character TF-IDF (`char_wb`, 3–5) once on the same 42 documents. Replaying the dense arm uses saved hits.

| Selector | Mean policy Recall@5 |
|---|---:|
| Original fixed order | 47.2% |
| Character TF-IDF | 50.6% |
| Development-weighted static list | 54.4% |
| Dense retrieval | 56.7% |

Only fixed and dense received grading calls in this comparison. The other two are coverage checks. In the next table each denominator counts replies annotated with that rule. A citation counts when the output names that specific ID. Matching the grade is measured independently on the same replies. A missing output contributes no citation or match.

| Rule | Retrieved | Cited | Grade matched |
|---|---:|---:|---:|
| R03 · self-correction | 1/9 | 1/9 | 8/9 |
| R05 · missing information | 2/11 | 2/11 | 10/11 |
| R12 · contradiction | 0/9 | 0/9 | 8/9 |

E020 illustrates the distinction. RAG retrieved R08 first and cited it, yet accepted 8 am for 8:30 am. On E070 it missed R03, cited R04 and R09 and still rejected Thursday for Tuesday. Neither citations nor agreement establish that a policy caused the decision.

## V2 · What changes when only one list is retrieved?

The supplied **ET48** challenge was authored with AI after the v1 review. These 24 designed pairs stress known weaknesses. They are deliberately selected, synthetic and provisionally labeled. No examples were added to the index. Do not pool the studies or tune on ET48.

[The frozen manifest](../results/v2/manifest.json) binds file hashes, task renderer, model and snapshot, embedding dimensions, selection, order, seed, token prices and scoring. Only [blind inputs](../data/v2/blind_inputs.jsonl) become `Item` objects. The scheduler uses only opaque pair membership. The labels file is hashed as bytes before inference. Its annotations and the design rationales are kept out of requests and ranking. Each query is embedded and ranked once for B, C and D. Ordered hits give rank within each pool. Original instructions, schema, output cap of 192, temperature 0, reasoning effort none and standard tier remain fixed.

| Arm | Policies | Examples |
|---|---|---|
| A | Fixed five | Fixed three |
| B | Dense top five | Fixed three |
| C | Fixed five | Dense top three |
| D | Dense top five | Dense top three |
| E | All twelve in file order | Fixed three |

Seed 710 shuffles pairs, then independently shuffles A–D for each reply. E was included by a budget rule before any outputs. It runs in a second pass after all A–D blocks, in the same pair order. Time or service changes could affect this exploratory comparison. No grades determine scheduling. Identical requests reuse the local cache and give no independent replication.

Predictions are checkpointed atomically after every search and grade. The stored sequence must be a prefix of the manifest, with matching request hashes, selections and snapshot. A completed sequence is sealed before any scoring join. The digest detects accidental changes, without providing a signature of provenance. A partial sequence is resumable but remains unscored. A missing original database, changed history, unresolved duplicate, model drift or insufficient block headroom prevents further calls.

### Scoring and uncertainty

Primary v2 contrast **D minus A macro-F1** uses first attempts. Each of 10,000 paired bootstrap draws resamples 24 whole pairs with replacement, preserving both replies and identical weights across arms. V1 uses whole scenario families instead. Report 2.5th and 97.5th percentiles. Each win or loss counts a reply where only one arm matched. A tie includes two misses. Score a pair only if both replies match, separately for 18 changes and 6 invariances. B−A and D−C vary policy selection. C−A and D−B vary example selection. These exploratory contrasts include ordering and content effects. E−A also changes prompt length.

Accuracy divides matches by all attempted replies. Macro-F1 is the unweighted mean of three class F1 scores. Failures are false negatives for the reference class, separate from explicit learner errors. Undefined class ratios contribute zero. Precision uses predicted class totals, recall uses reference totals. False approvals divide predictions of correct on either non-correct class by those two reference classes combined. Explicit false rejections divide incorrect predictions on correct answers by all correct references. Clarification recall divides matched clarifications by reference clarifications. Clarification frequency, invalid outputs and failures use all attempts. The intervals describe case mix under these annotations. They omit label uncertainty, run-to-run variability and real product outcomes.

### Observed ET48 results

All five arms graded all 48 replies with no service or validation failures. The classes each have 16 replies. Each numerator in the final two columns requires **both** grades in the pair to match. Every invariance pair passed, so the differences all come from changes.

| Arm | False approvals | Explicit false rejections | Clarification recall | Change | Preserve |
|---|---:|---:|---:|---:|---:|
| A | 0/32 | 1/16 | 16/16 | 16/18 | 6/6 |
| B | 0/32 | 0/16 | 16/16 | 15/18 | 6/6 |
| C | 1/32 | 0/16 | 15/16 | 17/18 | 6/6 |
| D | 1/32 | 0/16 | 15/16 | 15/18 | 6/6 |
| E | 0/32 | 0/16 | 16/16 | 17/18 | 6/6 |

| Contrast | Macro-F1 difference | Paired 95% interval | Wins / losses / ties |
|---|---:|---:|---:|
| **D−A** | **−.021** | **[−.118, +.069]** | **2 / 3 / 43** |
| B−A | −.021 | [−.100, +.047] | 1 / 2 / 45 |
| D−C | −.042 | [−.109, .000] | 0 / 2 / 46 |
| C−A | +.021 | [−.045, +.096] | 2 / 1 / 45 |
| D−B | +.0004 | [−.060, +.061] | 1 / 1 / 46 |
| E−A | +.021 | [.000, +.069] | 1 / 0 / 47 |

D helped on X016 and X018 but missed X032, X033 and X039 where A matched. In X018, “Green. I'll check the fabric.” contradicts the blue linen target. A and E focused on the missing fabric and asked a follow-up. C and D recognized the wrong color. These few examples cannot isolate why the models made their decisions. No corrections for multiple exploratory comparisons were made.

All 240 grades used `gpt-5.4-mini-2026-03-17`. The original 42-document index came from cache. The 48 fresh queries used 1,290 tokens ($0.00002580 combined). No identical generation requests were reused. The metered total for ET48 was **$0.17929605** with zero new holds. Each hypothetical standalone deployment of B, C or D includes the query cost once per item.

| Arm | Input tokens | Output tokens | Mean generation step | Estimated standalone mean / p95 |
|---|---:|---:|---:|---:|
| A | 27,235 | 3,031 | 983 ms | 983 / 1,289 ms |
| B | 27,092 | 3,054 | 933 ms | 1,208 / 1,526 ms |
| C | 26,835 | 3,048 | 932 ms | 1,207 / 1,551 ms |
| D | 26,692 | 3,143 | 959 ms | 1,234 / 1,881 ms |
| E | 38,899 | 3,103 | 1,039 ms | 1,039 / 1,456 ms |

### Owner sensitivity

This post-run check compared one project owner’s grades on 48 synthetic replies with the AI-authored provisional key. Joining by unique case ID gave 40/48 agreement (83.3%, unweighted Cohen’s κ = 0.75). The provisional key remains primary. There was no independent instructor validation.

| Arm | Key matches / 48 | Owner matches / 48 | Both match key / 24 pairs | Both match owner / 24 pairs |
|---|---:|---:|---:|---:|
| A | 46 | 40 | 22 | 17 |
| B | 45 | 39 | 21 | 16 |
| C | 47 | 39 | 23 | 16 |
| D | 45 | 37 | 21 | 14 |
| E | 47 | 41 | 23 | 18 |

With predictions held fixed, the D−A macro-F1 gap widened from −0.0209 (95% CI [−0.1179, +0.0687]) against the key to −0.0633 (95% CI [−0.1562, +0.0214]) against the owner. Wins/losses/ties went from 2/3/43 to 1/4/43. Both intervals use the same 10,000 whole-pair draws (seed 710). Four pairs changed their label relationship under the owner’s grades, so the table pools both design strata.

For a future rubric review, separate any instruction addressed to the grader from the meaning of the learner’s answer. This comparison left the rubric, prompts and original judgments unchanged.

Raw human grades are private. Reproducing the secondary comparison requires the single grades-only export outside Git and the sealed predictions.

```bash
python -m evaltutor.challenge --review "$PRIVATE_REVIEW"
```

Set `PRIVATE_REVIEW` to the absolute path of the ET48-v1 export. The command scores the saved predictions against each reference. To check agreement between references, join the export’s `grade` to `expected` in `provisional_labels.jsonl` by `case_id` and verify all 48 IDs occur once on each side. Keep the terminal output private.

## Latency, costs and the spending gate

V1 reports mean and p95 elapsed time of cold trials including failures. Historical marginal cost per 1,000 uses trials with reported generation usage plus their own embedding cost, excluding index creation. The independent stage totals include an embedding even if grading failed. Local cache hits retain available original usage for audit and incur zero new cost. Mixed trials count only fresh stages and stay out of cold latency. Provider-cached tokens use the discounted rate in the usage report. The private ledger conservatively charges the full input rate.

For ET48, total paid usage counts each shared lookup once. Each arm’s standalone latency estimate adds lookup and ranking time to B, C and D separately. The observed generation step already has the supplied context. Application cache hits are excluded from cold latency. These timings describe one sequential run and omit initial index creation. Estimates use the confirmed standard prices per million tokens for GPT-5.4 mini ($0.75 input, $0.075 provider-cached input, $4.50 output) and embeddings ($0.02). Verify [prices](https://developers.openai.com/api/docs/pricing) before any authorized resume.

The dry run plans 600 input and 70 output tokens for each A–D call, 900 and 70 for E, 30 per query and 1,116 for a cold index. The estimate is $0.19445. E required $0.21261 in available headroom after rounding up. The threshold takes the larger of the A–D estimate plus the largest A–D block and the full estimate plus the largest E block, including retry allowances. Each reservation bounds input by serialized UTF-8 bytes plus 512 and includes maximum output. All first attempts at their individual bounds would cost $0.913. The plan therefore checks affordability one pair at a time, including the maximum one short rate-limit retry per request. This permits safe early termination. Each call reserves within SQLite before transport and keeps unresolved holds. The original index is cached.

The private starting checkpoint fixes an additional $0.25 at most. The atomic cap is also bounded by the configured limit, $0.59 operating ceiling and $1 hard limit. No checkout can infer an account balance from these numbers. Use only the original workspace with its existing ledger and secret, original live opt-in, verified model access and pricing, unexpired eligible credits covering the study above the protected $20 reserve and cash fallback disabled. Never put credentials in Git. For an interrupted run only, after rechecking every condition, the resume command is

```bash
python -m evaltutor.challenge --live --confirmed-credit --confirmed-access-pricing
```

A sealed run sends no requests. The offline commands need neither a ledger nor credentials. No paid v1 rerun is needed.
