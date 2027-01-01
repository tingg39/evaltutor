"""Streamlit viewer. Only an explicit form submission can send a custom reply."""

import json
from html import escape

import streamlit as st

from evaltutor.api import API, Unavailable
from evaltutor.budget import Blocked, configured_limit
from evaltutor.evaluate import read_run
from evaltutor.retrieval import Library
from evaltutor.runner import grade
from evaltutor.schemas import LABELS, METHODS, RESULTS, ROOT, Item, cases

NAMES = {"rules": "Rule-based", "zero": "Zero-shot", "few": "Few-shot", "rag": "RAG"}
GRADES = {
    "correct": "Correct",
    "incorrect": "Incorrect",
    "needs_clarification": "Needs clarification",
    "failure": "Unavailable",
}


def html(body):
    st.html(f'<div class="et">{body}</div>')


def status(label, large=False):
    return f'<span class="status {label} {"grade" if large else ""}">{GRADES[label]}</span>'


def table(headers, rows):
    headings = "".join(f"<th>{escape(h)}</th>" for h in headers)
    content = "".join(
        "<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>" for row in rows
    )
    html(
        f'<div class="table"><table><thead><tr>{headings}</tr></thead>'
        f"<tbody>{content}</tbody></table></div>"
    )


def load():
    lock, records, retries = read_run(RESULTS)
    test = cases("evaluation")
    rows = {row["case_id"]: {t["method"]: t for t in row["trials"]} for row in records}
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    recovery = {r["request_hash"]: r for r in retries}
    return test, rows, lock, summary, recovery


@st.cache_resource(show_spinner=False)
def local_index():
    lib = Library()
    lib.index()
    return lib


def evaluate_reply(item, live, test, rows, k):
    match = next((ex for ex in test if ex.item == item and ex.case_id in rows), None)
    if match:
        return item, rows[match.case_id], "Saved benchmark", match.case_id
    if not live:
        lib = local_index()
        hits, _ = lib.search(item, k)
        return (
            item,
            {"rules": grade(item, "rules", lib, k), "preview": {"hits": hits}},
            "Local demo",
            "",
        )
    api, lib = API(), Library()
    lib.index(api)
    trials = {m: grade(item, m, lib, k, api) for m in METHODS}
    sources = {t["source"] for m, t in trials.items() if m != "rules"}
    origin = "Local cache" if sources == {"cached"} else "Live run"
    return item, trials, origin, ""


def guidance(item, label):
    """Only the exercise target can supply practice text. Audit output stays separate."""
    if label is None:
        return "We couldn't check this reply. Please try again later.", None
    if label == "needs_clarification":
        return "Could you give one clear answer and add any missing details?", None
    return (
        "Compare your final answer with this example. Try saying it in your own words.",
        item.reference,
    )


def feedback_panel(item, trials, origin):
    options = [m for m in ("few", "rag", "zero", "rules") if m in trials]
    with st.container(key="judgement"):
        method = st.selectbox(
            "Practice using", options, format_func=NAMES.get, key=f"method-{len(options)}"
        )
        answer = trials[method]["feedback"]
        label = answer["grade"] if answer else None
        message, practice = guidance(item, label)
        if not answer:
            st.warning("System failure. " + message)
            return
        html(
            f'<div class="micro">{escape(origin)} · Practice</div>'
            f'<div class="reason">{escape(message)}</div>'
        )
        if practice:
            html(
                '<div class="line"></div><div class="micro">Exercise target</div>'
                f'<div class="correction">“{escape(practice)}”</div>'
            )
        else:
            st.info("Needs clarification · Edit your reply and try again.")
        st.caption("Open Compare for the original, unverified grades.")


def preview(item):
    html(
        f'<div class="snippet"><b>{escape(item.question)}</b><br>'
        f'“{escape(item.response)}” <span class="muted"> · Target &nbsp;'
        f"{escape(item.reference)}</span></div>"
    )


def compare(item, trials, origin):
    st.caption("Audit view · These are unverified judgments. Suggestions may contradict the exercise.")
    preview(item)
    if "rag" not in trials:
        st.json(trials["rules"]["feedback"])
        st.info(
            "Custom offline replies use the matcher only. Select a saved example for all four grades."
        )
        return
    labels = [(trials[m]["feedback"] or {}).get("grade", "failure") for m in METHODS]
    if "failure" in labels:
        message = "At least one approach returned no grade."
    elif len(set(labels)) == 1:
        message = "All four approaches agree."
    else:
        message = "The approaches disagree."
    html(
        f'<div class="lead">{message}</div><div class="muted">{origin} · '
        "Times reflect the recorded run.</div>"
    )
    blocks = []
    for m, label in zip(METHODS, labels, strict=True):
        t = trials[m]
        explanation = (t["feedback"] or {}).get("explanation", "No valid result.")
        source = "recorded" if origin == "Saved benchmark" else t["source"]
        blocks.append(
            f'<section class="method"><b>{NAMES[m]}</b><br>{status(label)}'
            f'<p>{escape(explanation)}</p><div class="muted">{t["latency_ms"]:,.1f} ms'
            f" · {source}</div></section>"
        )
    html('<div class="compare">' + "".join(blocks) + "</div>")
    with st.expander("Inspect the original structured feedback"):
        st.caption("These model outputs are shown verbatim for inspection only.")
        st.json({NAMES[m]: trials[m]["feedback"] or {"failure": trials[m]["error"]} for m in METHODS})


def evidence(item, trials, reference):
    preview(item)
    lib = Library()
    result = trials.get("rag", trials.get("preview", {}))
    if not result.get("hits"):
        st.info("No retrieval result is available.")
        return
    if "preview" in trials:
        st.info("Illustrative local TF-IDF matches. No API was used and no RAG grade was generated.")
    else:
        st.caption(
            "Cosine similarity compares the reply in context with each document. "
            "A high score measures similarity, not correctness. Cited rules appear in the model output."
        )
        if reference:
            missed = set(reference.rule_ids) - {h["id"] for h in result["hits"]}
            coverage = len(reference.rule_ids) - len(missed)
            details = ", ".join(f"{i} {lib.rules[i].title}" for i in sorted(missed))
            summary = f"Retrieved {coverage} of {len(reference.rule_ids)} annotated policies."
            if details:
                summary += " Missing from this context — " + details + "."
            html(f'<div class="note">{escape(summary)}</div>')
    cited = (result.get("feedback") or {}).get("rule_ids", [])
    for col, pool, title in zip(
        st.columns(2, gap="large"),
        [lib.rules, lib.examples],
        ["Grading policies", "Development examples"],
        strict=True,
    ):
        with col:
            html(f'<div class="section">{title}</div>')
            for h in result["hits"]:
                key = h["id"]
                if key not in pool:
                    continue
                doc = pool[key]
                if key in lib.rules:
                    name, detail = doc.title, escape(doc.text)
                else:
                    name = doc.scenario
                    detail = (
                        f"{escape(doc.question)}<br>Target · {escape(doc.reference)}<br>"
                        f"“{escape(doc.response)}” {status(doc.expected)}<br>{escape(doc.rationale)}"
                    )
                tag = '<span class="cited">Cited</span>' if key in cited else ""
                html(
                    f'<div class="evidence"><span class="score">{h["score"]:.3f}</span>'
                    f'<span class="id">{escape(key)}</span><b>{escape(name)}</b>{tag}<br>{detail}</div>'
                )


def paired_view(summary):
    metric = st.radio(
        "Metric", ["Macro-F1", "Accuracy"], horizontal=True, label_visibility="collapsed"
    )
    key = {"Macro-F1": "macro_f1", "Accuracy": "accuracy"}[metric]
    data = summary["paired"]
    if summary["complete_cases"] and st.checkbox("Only cases with four valid grades"):
        data = summary["complete_cases"]["paired"]
    names = ("rag-few", "rag-zero", "few-zero")
    extent = max(0.01, max(abs(x) for n in names for x in data[n][key + "_ci"])) * 1.1

    def position(value):
        return 50 + value * 50 / extent

    rows = []
    for name in names:
        first, second = name.split("-")
        value = data[name][key]
        lo, hi = data[name][key + "_ci"]
        rows.append(
            f'<div class="pair"><b>{NAMES[first]} − {NAMES[second]}</b>'
            '<div class="axis" aria-hidden="true">'
            f'<i style="left:{position(lo)}%; width:{position(hi) - position(lo)}%"></i>'
            f'<span style="left:{position(value)}%"></span></div>'
            f"<div>{value:+.3f} &nbsp; [{lo:+.3f}, {hi:+.3f}]</div></div>"
        )
    html("".join(rows))
    st.caption(
        "Dots show paired differences. Lines show 95% intervals across resampled scenarios. "
        "A line that crosses zero is compatible with an advantage for either method."
    )


def benchmark(test, rows, lock, summary, recovery):
    models, contrast = summary["models"], summary["paired"]["rag-few"]
    html(
        f'<div class="lead">{summary["n"]} synthetic replies · {summary["families"]} scenarios</div>'
        '<div class="muted">V1 first attempts against provisional labels. '
        "E001–E006 are reservation demos also used in regression tests.</div>"
    )
    table(
        [
            "Approach",
            "Accuracy",
            "Macro-F1",
            "False accept",
            "False reject",
            "Clarify",
            "Mean",
            "P95",
            "USD / 1k",
        ],
        [
            [
                NAMES[m],
                f"{s['accuracy']:.1%}",
                f"{s['macro_f1']:.3f}",
                f"{s['false_acceptance']:.1%}",
                f"{s['false_rejection']:.1%}",
                f"{s['clarification_rate']:.1%}",
                f"{s['mean_ms'] / 1000:.2f}s" if m != "rules" else "<1 ms",
                f"{s['p95_ms'] / 1000:.2f}s" if m != "rules" else "<1 ms",
                f"${s['usd_per_1000']:.3f}",
            ]
            for m, s in models.items()
        ],
    )
    low, high = contrast["macro_f1_ci"]
    html(
        f'<div class="note"><b>RAG vs. few-shot</b> &nbsp; Macro-F1 changed by '
        f"{contrast['macro_f1']:+.3f} (95% paired interval {low:+.3f} to {high:+.3f}). "
        f"RAG won {contrast['wins']} cases and lost {contrast['losses']}. "
        "The extra retrieval step showed no clear grading advantage.</div>"
    )
    st.caption(
        "Intervals resample scenarios. Times include failed attempts. Cost uses requests with "
        "reported usage and excludes index creation. A system failure counts as a miss."
    )
    clean = summary.get("complete_cases")
    if clean:
        failures = len(summary["complete_cases"]["excluded"])
        effect = clean["paired"]["rag-few"]["macro_f1"]
        fixed, dense = (round(clean["models"][m]["accuracy"] * clean["n"]) for m in ("few", "rag"))
        st.caption(
            f"On the {clean['n']} cases with four valid grades, the macro-F1 difference "
            f"was {effect:+.3f}. Few-shot matched {fixed}, RAG matched {dense}. "
            f"System failures affected {failures} cases."
        )
    views = ["Paired effects", "Error cases", "By category", "By grade", "Retrieval"] + (
        ["Retries"] if recovery else []
    )
    view = st.segmented_control(
        "Details", views, default="Paired effects", required=True, label_visibility="collapsed"
    )
    if view == "Paired effects":
        paired_view(summary)
        others = [c for c in test if c.scenario != "Dinner reservation"]
        counts = [
            sum((rows[c.case_id][m]["feedback"] or {}).get("grade") == c.expected for c in others)
            for m in METHODS
        ]
        st.caption(
            f"Retrospective check excluding the six demos ({len(others)} replies). "
            + " · ".join(f"{NAMES[m]} {n}/{len(others)}" for m, n in zip(METHODS, counts))
        )
    elif view == "By category":
        table(
            ["Category", "N", *NAMES.values(), f"Recall@{lock['k']}"],
            [
                [
                    name.replace("_", " ").title(),
                    s["n"],
                    *[f"{s['accuracy'][m]:.0%}" for m in METHODS],
                    f"{s['policy_recall']:.0%}",
                ]
                for name, s in summary["categories"].items()
            ],
        )
        st.caption(
            "Per-category accuracy and RAG policy recall. Small groups make individual errors matter."
        )
    elif view == "By grade":
        chosen = st.selectbox("Approach", METHODS, format_func=NAMES.get)
        s = models[chosen]
        table(
            [
                "Reference ↓ / Prediction →",
                "Correct",
                "Incorrect",
                "Clarify",
                "Failure",
                "Precision",
                "Recall",
            ],
            [
                [
                    GRADES[label],
                    *s["confusion"][i],
                    f"{s['precision'][i]:.1%}",
                    f"{s['recall'][i]:.1%}",
                ]
                for i, label in enumerate(LABELS)
            ],
        )
        st.caption(
            f"Invalid output rate {s['invalid_rate']:.1%} · Total system failure rate {s['failure_rate']:.1%}"
        )
    elif view == "Retrieval":
        table(
            ["Policies", "Development recall", "Selected"],
            [[k, f"{v:.1%}", "Yes" if int(k) == lock["k"] else ""] for k, v in lock["recall"].items()],
        )
        s = summary["retrieval"]
        st.write(
            f"On held-out data, the top {s['k']} policies recovered {s['recall']:.1%} "
            f"of the annotated rules on average. The fixed set covered {s['fixed_recall']:.1%}."
        )
    elif view == "Retries":

        def after_retry(method):
            correct = 0
            for case in test:
                if case.case_id not in rows:
                    continue
                t = rows[case.case_id][method]
                response = recovery.get(t.get("request_hash"), t)
                correct += (response["feedback"] or {}).get("grade") == case.expected
            return correct

        st.write(
            "The first run counts service failures as misses. Only failed requests were "
            "retried with identical prompts. Including those responses, few-shot matched "
            f"{after_retry('few')} of {len(rows)} references and RAG matched "
            f"{after_retry('rag')} of {len(rows)}."
        )
        table(
            ["Case", "Approach", "First attempt", "Separate retry"],
            [
                [
                    r["case_id"],
                    NAMES[r["method"]],
                    rows[r["case_id"]][r["method"]]["error"],
                    GRADES[(r["feedback"] or {}).get("grade", "failure")],
                ]
                for r in recovery.values()
            ],
        )
    else:
        errors = [
            c
            for c in test
            if c.case_id in rows
            and any((t["feedback"] or {}).get("grade") != c.expected for t in rows[c.case_id].values())
        ]
        if errors:
            errors.sort(
                key=lambda c: sum(
                    (t["feedback"] or {}).get("grade") == c.expected for t in rows[c.case_id].values()
                )
            )
            chosen = st.selectbox(
                "Inspect a disagreement with the reference",
                errors,
                format_func=lambda c: f"{c.case_id} · {c.scenario} · {c.response}",
            )
            preview(chosen.item)
            html(f"{status(chosen.expected)} &nbsp; {escape(chosen.rationale)}")
            table(
                ["Approach", "Grade", "Explanation"],
                [
                    [
                        NAMES[m],
                        GRADES[(t["feedback"] or {}).get("grade", "failure")],
                        (t["feedback"] or {}).get("explanation", "No valid result."),
                    ]
                    for m in METHODS
                    for t in [rows[chosen.case_id][m]]
                ],
            )


def main():
    st.set_page_config(page_title="EvalTutor • English feedback", layout="wide")
    st.html(ROOT / ".streamlit" / "style.css")
    try:
        test, rows, lock, summary, recovery = load()
    except (OSError, ValueError):
        st.error("The saved run failed validation. Restore the original v1 files before use.")
        return
    try:
        configured_limit()
        enabled = True
    except Blocked:
        enabled = False
    brand = (
        '<div class="brand"><span class="mark" aria-hidden="true"></span>EvalTutor'
        "<small>English response evaluation</small></div>"
    )
    live = False
    if enabled:
        logo, control = st.columns([5, 1], vertical_alignment="center")
        with logo:
            html(brand)
        with control:
            live = st.toggle("Live API", help="Off by default. Saved examples never call the API.")
    else:
        html(f'<div class="masthead">{brand}<span class="offline">Offline demo</span></div>')
    practice, comparison, inspection, dashboard = st.tabs(
        ["Grade a reply", "Compare", "Retrieval", "Benchmark"]
    )
    state = st.session_state
    with practice:
        form_col, feedback_col = st.columns([1.18, 1], gap="large")
        with form_col:
            left, right = st.columns([1, 1.15])
            scenario = left.selectbox("Scenario", list(dict.fromkeys(c.scenario for c in test)))
            options = [c for c in test if c.scenario == scenario]
            choice = right.selectbox(
                "Example reply",
                options,
                format_func=lambda x: x.response,
                index=2 if scenario == test[0].scenario else 0,
            )
            if state.get("choice") != choice.case_id:
                state.choice = choice.case_id
                state.reply = choice.response
                state.current = evaluate_reply(choice.item, False, test, rows, lock["k"])
            html(f'<div class="question">{escape(choice.question)}</div>')
            if choice.scenario == "Dinner reservation":
                st.caption("Reservation demo · also used in regression tests")
            with st.form("grade", border=False):
                reply = st.text_area("Learner reply", key="reply", max_chars=500, height=106)
                submit = st.form_submit_button("Evaluate reply", type="primary", width="stretch")
            if live:
                st.caption(
                    "New synthetic replies use live requests and a local cache. Keep personal information out."
                )
            else:
                st.caption(
                    "Offline mode · Saved examples include all four approaches. New replies use the rule-based matcher."
                )
            if submit:
                if not reply.strip():
                    state.current = None
                    st.warning("Enter a reply to grade.")
                else:
                    submitted = Item(
                        question=choice.question, reference=choice.reference, response=reply
                    )
                    try:
                        with st.spinner("Evaluating…"):
                            state.current = evaluate_reply(submitted, live, test, rows, lock["k"])
                    except (Blocked, Unavailable, ValueError):
                        st.warning("Live grading is unavailable. Showing the offline result.")
                        state.current = evaluate_reply(submitted, False, test, rows, lock["k"])
        if state.current:
            item, trials, origin, case_id = state.current
            with feedback_col:
                feedback_panel(item, trials, origin)
    if state.current:
        with comparison:
            compare(item, trials, origin)
        with inspection:
            evidence(item, trials, next((c for c in test if c.case_id == case_id), None))
    else:
        for area in (feedback_col, comparison, inspection):
            area.info("Evaluate a reply to see the result.")
    with dashboard:
        benchmark(test, rows, lock, summary, recovery)


if __name__ == "__main__":
    main()
