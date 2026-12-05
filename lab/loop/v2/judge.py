"""The loop's keep-or-drop rule (protocol v2, 2026-11-21): a candidate against the bar on the evaluation halves.

  python3 -I judge.py SPEC.json        prints a readable summary, then one line {"metrics": {...}}

SPEC: {"benches": {BENCH: {"questions": [ids of the evaluation half], "cand": [run dirs], "bar": [run dirs]}},
       "tracked": {BENCH: {"questions": [...], "cand": [...], "bar": [...]}}}       (tracked: reported, never decides)
Each run dir holds one try per question. Per benchmark, each question's candidate tries are averaged, likewise the
bar's, and the gain is the mean over questions of (candidate - bar), with its standard error from those
question-by-question differences (sd / sqrt(n)). The pooled gain is the plain average of the four benchmarks' gains
(each benchmark weighs the same) with standard error sqrt(sum se^2) / 4.
Keep if P(pooled gain > 0) >= 0.95 AND no benchmark has P(gain < -2 points) >= 0.90; otherwise drop.
Staged (2026-11-23): with "stage": "screen" in SPEC the candidate has 1 try; it is dropped early if P(better)
< 0.05 (a repair: if P(pooled gain < -2) >= 0.95) or a benchmark vetoes, and otherwise continues to 3 tries.
Repairs (2026-11-21): a narrow repair touches few questions, so the pooled gain cannot show it. A candidate
with a "repair" entry (its ground-truth test passes on its code and fails on the bar's, and an Acted-when regex) is also
kept when: the gain on the questions where it acted (a tool output in any try of either version matches the regex) is
not negative, AND P(pooled gain < -2 points) < 0.5, AND no benchmark vetoes. Otherwise the pooled rule decides.
Answer leaks: a try that opens (a tool call other than search on) a page of the benchmark's public dataset is a leak; questions with a leaked
try in either version are left out of the decision (counts and the gain with them are reported too).
"""
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from scores import SECTIONS, graded_rows, run_scores, tries  # noqa: E402

KEEP_P, VETO_P, VETO_POINTS = 0.95, 0.90, 2.0
TRIES_NEEDED = 3
LEAK = re.compile(r"huggingface\.co/datasets/[^\s\"'\\]{0,80}(finsearchcomp|financebench|finretrieval|findeepresearch)|"
                  r"randomtutu|patronus-?ai/financebench|daloopa/finretrieval|github\.com/[^\s\"'\\]{0,80}findeepresearch",
                  re.IGNORECASE)


def phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def leaked(run_dir):
    """Questions whose try opened (not just saw in search results) a page of a benchmark's public dataset."""
    out = set()
    for folder, q in tries(run_dir).items():
        t = Path(run_dir) / folder / "trajectory.json"
        if not (q and t.exists()):
            continue
        try:
            log = json.loads(t.read_text(errors="replace")).get("tool_log") or []
        except ValueError:
            continue
        if any(e.get("name") != "search" and LEAK.search(json.dumps(e.get("args"))) for e in log):
            out.add(q)
    return out


def tool_text(traj):
    try:
        msgs = json.loads(Path(traj).read_text(errors="replace")).get("messages") or []
    except ValueError:
        return ""
    return "\n".join(m["content"] for m in msgs if isinstance(m, dict) and m.get("role") == "tool"
                     and isinstance(m.get("content"), str))


def acted(dirs, pattern):
    out = set()
    for d in dirs:
        for folder, q in tries(d).items():
            if q and pattern.search(tool_text(Path(d) / folder / "trajectory.json")):
                out.add(q)
    return out


def repair_check(spec, per):
    """Gain on the questions where the repair acted, pooled over the benchmarks' questions (each question once)."""
    pattern = re.compile(spec["repair"]["acted_regex"])
    diffs, counts = [], {}
    for b, s in spec["benches"].items():
        qs = acted(s["cand"] + s["bar"], pattern) & set(s["questions"])
        leaks = set().union(*[leaked(d) for d in s["cand"] + s["bar"]])
        qs = sorted(qs - leaks)
        c, bar = side(s["cand"], b, qs), side(s["bar"], b, qs)
        diffs += [c[q] - bar[q] for q in qs]
        counts[b] = len(qs)
    gain = st.mean(diffs) if diffs else 0.0
    se = st.stdev(diffs) / math.sqrt(len(diffs)) if len(diffs) > 1 else float("inf")
    return {"acted_questions": counts, "acted_gain": round(gain, 2), "acted_se": round(se, 2),
            "test_ok": bool(spec["repair"].get("test_passes_on_candidate") and spec["repair"].get("test_fails_on_bar"))}


def sec_failure_rate(dirs):
    """Share of SEC tool calls that failed, over these runs (sec.gov throttling shows up here: 2026-11-23)."""
    calls = bad = 0
    for d in dirs:
        for folder in tries(d):
            t = Path(d) / folder / "trajectory.json"
            try:
                log = json.loads(t.read_text(errors="replace")).get("tool_log") or []
            except (OSError, ValueError):
                continue
            for e in log:
                if str(e.get("name", "")).startswith("sec_") or e.get("name") == "earnings_releases":
                    calls += 1
                    bad += e.get("ok") is False
    return round(100 * bad / calls, 1) if calls else 0.0


# FinDeepResearch's fact and analysis items, scored apart for information (2026-11-23; not part of the decision).
FDR_PARTS = {"facts": {"recognition", "calculation"}, "analysis": {"abstraction", "interpretation"}}


def fdr_parts(dirs, questions):
    """Per question, the mean over tries of FinDeepResearch's fact and analysis scores (sections 1-5, item weights)."""
    out = {part: {q: [] for q in questions} for part in FDR_PARTS}
    for d in dirs:
        seen = set()
        for r in graded_rows(d, "findeepresearch"):
            q = r["question_id"]
            if q not in out["facts"]:
                continue
            seen.add(q)
            items = [i for i in (r.get("details") or {}).get("items") or [] if i["no"].split(".")[0] in SECTIONS]
            for part, kinds in FDR_PARTS.items():
                sel = [i for i in items if i.get("method") in kinds]
                w = sum(i["weight"] for i in sel)
                out[part][q].append(100 * sum(i["weighted_mark"] for i in sel) / w if w else 0.0)
        for q in questions:
            if q not in seen:  # a report the run never produced counts as 0, as in the main score
                for part in FDR_PARTS:
                    out[part][q].append(0.0)
    return {part: {q: st.mean(v) for q, v in m.items() if v} for part, m in out.items()}


THROTTLE_GAP = 15.0  # points: candidate runs failing this much more often than the bar's were measured under throttling


def side(dirs, bench, questions):
    per_q = {q: [] for q in questions}
    for d in dirs:
        s = run_scores(d, bench)
        for q in questions:
            per_q[q].extend(s.get(q) or [0.0])  # a question a run never answered counts as 0 for that try
    return {q: st.mean(v) for q, v in per_q.items()}


def compare(bench, spec, drop_leaks=True):
    qs = list(spec["questions"])
    if bench == "fa2":
        qs = [str(int(q)) for q in qs]
    leaks_c = set().union(*[leaked(d) for d in spec["cand"]]) if bench != "fa2" else set()
    leaks_b = set().union(*[leaked(d) for d in spec["bar"]]) if bench != "fa2" else set()
    c, b = side(spec["cand"], bench, qs), side(spec["bar"], bench, qs)
    use = [q for q in qs if not (drop_leaks and q in leaks_c | leaks_b)]
    diffs = [c[q] - b[q] for q in use]
    gain = st.mean(diffs)
    se = st.stdev(diffs) / math.sqrt(len(diffs)) if len(diffs) > 1 else float("inf")
    parts = {}
    if bench == "findeepresearch":
        pc, pb = fdr_parts(spec["cand"], use), fdr_parts(spec["bar"], use)
        for part in FDR_PARTS:
            d = [pc[part][q] - pb[part][q] for q in use if q in pc[part] and q in pb[part]]
            if d:
                parts[f"{part}_gain"] = round(st.mean(d), 2)
                parts[f"{part}_se"] = round(st.stdev(d) / math.sqrt(len(d)), 2) if len(d) > 1 else None
    return {**parts, "cand": round(st.mean(c[q] for q in use), 2), "bar": round(st.mean(b[q] for q in use), 2),
            "gain": round(gain, 2), "se": round(se, 2), "n": len(use),
            "cand_tries": len(spec["cand"]), "bar_tries": len(spec["bar"]),
            "leak_questions_cand": len(leaks_c), "leak_questions_bar": len(leaks_b),
            "gain_with_leaks": round(st.mean(c[q] - b[q] for q in qs), 2),
            "sec_failed_pct_cand": sec_failure_rate(spec["cand"]) if bench != "fa2" else None,
            "sec_failed_pct_bar": sec_failure_rate(spec["bar"]) if bench != "fa2" else None,
            "p_better": round(phi(gain / se), 4) if se > 0 else float(gain > 0),
            "p_worse_2": round(phi((-VETO_POINTS - gain) / se), 4) if se > 0 else float(gain < -VETO_POINTS)}


def decide(spec):
    per = {b: compare(b, s) for b, s in spec["benches"].items()}
    tracked = {b: compare(b, s) for b, s in (spec.get("tracked") or {}).items()}
    gain = st.mean(r["gain"] for r in per.values())
    se = math.sqrt(sum(r["se"] ** 2 for r in per.values())) / len(per)
    p = phi(gain / se) if se > 0 else float(gain > 0)
    vetoed = [b for b, r in per.items() if r["p_worse_2"] >= VETO_P]
    screen = spec.get("stage") == "screen"
    short = [] if screen else [b for b, r in per.items() if min(r["cand_tries"], r["bar_tries"]) < TRIES_NEEDED]
    decision = "incomplete" if short else ("keep" if p >= KEEP_P and not vetoed else "drop")
    kept_by = "pooled" if decision == "keep" else None
    p_worse2 = phi((-VETO_POINTS - gain) / se) if se > 0 else float(gain < -VETO_POINTS)
    repair = repair_check(spec, per) if spec.get("repair") and not short else None
    if decision == "drop" and repair and repair["test_ok"] and repair["acted_gain"] >= 0 and p_worse2 < 0.5 and not vetoed \
            and sum(repair["acted_questions"].values()) > 0:
        decision, kept_by = "keep", "repair"
    throttled = [b for b, r in per.items() if (r["sec_failed_pct_cand"] or 0) - (r["sec_failed_pct_bar"] or 0) > THROTTLE_GAP]
    if throttled:  # an infrastructure fault, not a result: void, to be run again
        decision, kept_by = "void", None
    if screen and not throttled:
        repair_ok = bool(repair and repair["test_ok"])
        early_drop = vetoed or (p_worse2 >= 0.95 if repair_ok else p < 0.05)
        decision, kept_by = ("drop" if early_drop else "continue"), None
    return {"decision": decision, "kept_by": kept_by, "stage": "screen" if screen else "final", "throttled": throttled, "p_pooled_worse_2": round(p_worse2, 4), "repair": repair, "pooled_gain": round(gain, 2), "pooled_se": round(se, 2), "p_better": round(p, 4),
            "vetoed_by": vetoed, "short_of_tries": short, "benches": per, "tracked": tracked}


def summary(m):
    lines = [f"{'step 1 (1 try)' if m.get('stage') == 'screen' else 'decision'}: {m['decision']}  pooled gain {m['pooled_gain']:+.2f} ± {1.96 * m['pooled_se']:.2f} (95%), "
             f"P(better) {m['p_better']:.3f}, P(more than 2 points worse) {m['p_pooled_worse_2']:.3f}"
             + (f"; kept by the {m['kept_by']} rule" if m["kept_by"] else "")
             + (f"; vetoed by {', '.join(m['vetoed_by'])}" if m["vetoed_by"] else "")
             + (f"; VOID: sec.gov throttled your runs on {', '.join(m['throttled'])} (SEC tool failures far above the bar's);"
                " this does not count, and it will be run again" if m.get("throttled") else "")]
    if m.get("repair"):
        r = m["repair"]
        lines.append(f"  repair: ground-truth test {'passes on the candidate and fails on the bar' if r['test_ok'] else 'NOT confirmed'}; "
                     f"acted on {sum(r['acted_questions'].values())} questions {r['acted_questions']}, gain there "
                     f"{r['acted_gain']:+.2f} ± {1.96 * r['acted_se']:.2f} (95%)")
    for kind, rows in (("", m["benches"]), (" (tracked only)", m["tracked"])):
        for b, r in rows.items():
            lines.append(f"  {b}{kind}: candidate {r['cand']:.1f} vs bar {r['bar']:.1f}, gain {r['gain']:+.2f} ± "
                         f"{1.96 * r['se']:.2f} (95%) over {r['n']} questions, {r['cand_tries']}/{r['bar_tries']} tries; "
                         f"P(more than 2 points worse) {r['p_worse_2']:.3f}; leak questions {r['leak_questions_cand']}/"
                         f"{r['leak_questions_bar']}" + (f"; SEC tool failures {r['sec_failed_pct_cand']}%/{r['sec_failed_pct_bar']}%"
                                                          if r.get("sec_failed_pct_cand") is not None else ""))
            if "facts_gain" in r and "analysis_gain" in r:
                fs, an = r.get("facts_se") or 0, r.get("analysis_se") or 0
                lines.append(f"    of which facts {r['facts_gain']:+.2f} ± {1.96 * fs:.2f}, analysis {r['analysis_gain']:+.2f} ± "
                             f"{1.96 * an:.2f} (95%; shown for information, not part of the decision)")
    return "\n".join(lines)


if __name__ == "__main__":
    m = decide(json.loads(Path(sys.argv[1]).read_text()))
    print(summary(m))
    print(json.dumps({"metrics": m}))
