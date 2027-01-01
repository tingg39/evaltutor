# EvalTutor

**Should an English practice app retrieve grading rules for every reply?** A beginner who says “Seven, sorry, I mean six” has made a definite mistake if the target is seven. “Maybe six or seven” needs a follow-up. A good tutor also accepts a paraphrase that conveys the target meaning.

**Start a pilot with a fixed prompt (A).** It matched 46/48 provisional labels and took about a second. Retrieving both policies and examples (D) added 0.25 s on average and matched one fewer label. The cost difference was tiny. The case for keeping retrieval out is simpler operation with no clear grading benefit here.

## What changed when we varied the prompt?

The second study, **ET48**, tested the same 48 replies in all five conditions. The first four form a 2×2 comparison. E checks whether the whole rubric fits in one prompt. A pair counts only when **both** replies match.

| Policies / examples | Matches | Macro-F1 | Pairs | Mean¹ | USD / 1k¹ |
|---|---:|---:|---:|---:|---:|
| A · Fixed / fixed | 46/48 | .958 | 22/24 | 0.98 s | $0.710 |
| B · Retrieved / fixed | 45/48 | .937 | 21/24 | 1.21 s | $0.710 |
| C · Fixed / retrieved | 47/48 | .979 | 23/24 | 1.21 s | $0.706 |
| D · Retrieved / retrieved | 45/48 | .937 | 21/24 | 1.23 s | $0.712 |
| E · All 12 / fixed | 47/48 | .979 | 23/24 | 1.04 s | $0.899 |

¹ Standalone estimates include one lookup per reply where needed. The experiment shared each lookup across B–D. [Results and denominators](results/v2/summary.json) · [Methods and costs](docs/protocol.md)

**D − A macro-F1 was −0.021** (95% paired bootstrap interval −0.118 to +0.069). D fixed two misses, introduced three and tied on 43. The interval allows gains and losses. E is worth checking with instructors next. It avoided A’s one false rejection without a retriever, at about $0.19 more per thousand. Its one extra match is weak evidence.

- **Helped · X016.** D accepted “Floor four for two people” for the fourth floor. A penalized the extra detail.
- **Hurt · X032.** D accepted “Friday. Actually, I still need to decide.” A asked for clarification.

The [original 90-reply study](results/summary.json) also favored the fixed prompt by one first-attempt match (86 vs. 85). Six reservation demos, E001–E006, also appear in regression tests. Excluding them retrospectively gives 80 vs. 79 across 84 replies. Separately, both matched 84/88 cases with four valid grades.

## Reproduce offline

Use Python 3.12. No API key is needed.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m evaltutor.evaluate
python -m evaltutor.challenge
python -m streamlit run app.py
```

Open [localhost:8501](http://127.0.0.1:8501) and choose **Museum visit**. The v1 fixed grader accepted Thursday for Tuesday and suggested Thursday again. [Practice](docs/practice.png) now shows the exercise target. **Compare** preserves the original mistake. An unclear grade prompts a follow-up first. New offline replies use a local matcher. The app explores v1, and the challenge command replays ET48.

<details>
<summary>Inspect one raw v1 judgment (reservation demo E003)</summary>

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

</details>

## What the results support

The project and v1 cases were AI-assisted. The supplied AI-authored ET48 pairs target weaknesses identified after v1 review. All labels are provisional. Similar biases in case writing and grading can inflate agreement. These synthetic tests cannot establish equivalence, teaching quality or gains for real learners. The next step is independent instructor review of grading and feedback.

[Grading prompt](evaltutor/grading.py) · [Retrieval](evaltutor/retrieval.py) · [Frozen design](results/v2/manifest.json) · [Recorded judgments](results/v2/predictions.json)
