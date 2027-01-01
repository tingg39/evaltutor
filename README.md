# EvalTutor

**Does retrieving grading policies help an English tutor understand what a learner meant?**

A learner booking a table says “Six, sorry, I mean seven.” Reverse those two numbers and the grade should change. Both replies contain the expected word. A tutor needs to recognize the correction, distinguish a wrong answer from uncertainty, and avoid penalizing harmless grammar mistakes.

EvalTutor compares four ways to grade short text replies and gives learners a sentence to practice. The benchmark uses **120 original, AI-assisted synthetic cases with provisional labels**. It measures agreement with those labels. No real learner records or human-validated outcomes are used.

## What the experiment found

**Start with a fixed few-shot prompt.** On 90 held-out replies it matched 86 labels, with a 0.87 s mean response time. Retrieval-augmented generation (RAG) matched 85 and took 1.90 s on average. After separate retries of two service failures, few-shot and RAG both matched 86. The data give little reason to add a retrieval service for this small, stable rubric.

| Approach | Matches | Accuracy | Macro-F1 | Mean | P95 | Est. USD per 1,000 |
|---|---:|---:|---:|---:|---:|---:|
| Rule-based | 52/90 | 57.8% | 0.540 | <1 ms | <1 ms | $0 |
| Zero-shot | 79/90 | 87.8% | 0.857 | 1.30 s | 1.81 s | $0.462 |
| Few-shot | 86/90 | 95.6% | 0.954 | 0.87 s | 1.05 s | $0.703 |
| RAG | 85/90 | 94.4% | 0.948 | 1.90 s | 3.05 s | $0.707 |

These are first attempts. One zero-shot request and one RAG request returned HTTP 503. Each counts as a missed evaluation and received no learner grade. Latencies include failed attempts. Marginal costs use calls with reported usage and exclude index creation. All model timings come from live requests.

RAG minus few-shot macro-F1 was **−0.006** with a 95% paired scenario-bootstrap interval of **[−0.064, +0.044]**. On the 88 cases with four valid grades, each matched 84. This sample cannot rule out a meaningful gain or loss. [Explore the dashboard](docs/benchmark.png) or [inspect the full metrics](results/summary.json).

## Try it without a key

From the project root with Python 3.12, run the following in a POSIX shell.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [localhost:8501](http://127.0.0.1:8501). Choose **Dinner reservation** and switch the learner's final answer from seven to six. **Compare** shows the four recorded decisions. **Retrieval** shows ranked policies and examples. **Benchmark** lets you inspect errors, change metrics and exclude failed cases. New offline replies use the deterministic matcher with a separate local TF-IDF retrieval preview.

![EvalTutor grading a self-corrected reservation time](docs/app.png)

## How grading works

```mermaid
flowchart LR
  I[Question, target, reply] --> A[Normalize and match]
  I --> B[Zero-shot]
  I --> C[Fixed rules and examples]
  I --> D[Embed query]
  K[12 policies and 30 development replies] --> R[Rank each pool by cosine similarity]
  D --> R
  R --> E[Retrieved rules and examples]
  B --> G[GPT-5.4 mini]
  C --> G
  E --> G
  G --> V[Validate schema and citations]
  V --> F[Grade and feedback]
  V --> X[System failure]
  A --> F
```

The [grade schema](evaltutor/schemas.py) separates `correct`, `incorrect` and `needs_clarification`. All three model approaches use the same [task and generation settings](evaltutor/grading.py). Only context changes. Learner text is JSON input, outside grading instructions. Invalid responses and unavailable services are recorded separately.

This is the saved few-shot response to “Six, sorry, I mean seven.” The expected reservation time is seven.

```json
{
  "grade": "correct",
  "intent": "The speaker wants the reservation at seven o'clock.",
  "explanation": "The final answer corrects the earlier mistake and matches the reference.",
  "suggestion": "Seven o'clock.",
  "rule_ids": [
    "R03"
  ]
}
```

## What retrieval changed

The [development set](data/development.jsonl) spans 10 families. The [held-out set](data/evaluation.jsonl) spans 29 different families and 15 error categories. The retriever uses 256-dimensional `text-embedding-3-small` vectors and [NumPy cosine similarity](evaltutor/retrieval.py). Only development examples and short [policies](data/knowledge_base.jsonl) enter the index.

Development policy recall was 25.0% at one, 48.3% at three and 63.3% at five. None met the 80% target, so five was [locked before evaluation](results/development.json). Few-shot and RAG each used five policies and three examples. Average input lengths were 567 and 558 tokens respectively.

**Policy coverage improved more than grading.** Retrieval recovered 56.7% of annotated rules on average, versus 47.2% for the fixed set. Yet the self-correction rule appeared in only one of nine correction cases. RAG still graded eight correctly. A correct grade alone is weak evidence that a retrieved rule helped.

| Case | Observation |
|---|---|
| E003 · Dinner reservation | All four recognized “Six, sorry, I mean seven.” RAG missed the self-correction policy. |
| E070 · Museum visit | Few-shot accepted a change from Tuesday to Thursday. RAG correctly rejected it. |
| E046 · Lost property | RAG inferred an umbrella from “A black one.” Few-shot asked for clarification. |
| E066 · Airport check-in | All four rejected an undecided bag count. The reference calls for a follow-up. |

A grade can be right while its feedback is wrong. In E004, few-shot rejected a final answer of six but suggested six again. The app uses the reference as the practice answer after rejection or clarification. [Original outputs](results/predictions.jsonl) stay available for inspection.

## Reproduce and extend

```bash
python -m pytest -q
python -m evaltutor.evaluate                 # Recompute the saved benchmark and retry sensitivity
python -m evaltutor.evaluate --development   # Local TF-IDF comparison, no API
```

A fresh live run is optional. See the [protocol and spending controls](docs/protocol.md) for the exact commands, denominators, prices and cache behavior. The bundled results support offline review. No credentials or private cache are distributed.

The scenarios are small, purposefully difficult and synthetic. AI-assisted case creation and model grading may share biases. Grade accuracy does not measure teaching quality or learner improvement. Next, have two instructors independently label consented replies, adjudicate disagreements and score feedback usefulness. Revisit retrieval on a new test set if the rubric grows or changes often.
