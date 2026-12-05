"""Keep-or-drop bookkeeping for the automated harness loop, applied by the scoring script (evaluate.sh), not the agent.

  python3 -I loop_state.py baseline STATE GRADED.jsonl...   one-time: the starting bar from the starting harness's tries
  python3 -I loop_state.py check    STATE STAGE SHA          may this commit run this stage now? (exit 3 and why if not)
  python3 -I loop_state.py record   STATE STAGE SHA RUN GRADED.jsonl VISIBLE_DIR [BAR_RUN BAR_GRADED.jsonl] [--operator]
                                                             score a finished pass, apply the rule, print the metrics line

The rule (2026-11-12; the keep bar lowered from 7 to 4 points and the second check added that evening) works
question by question on the 27 Finance Agent v2 practice questions, with partial credit scaled to 0-100:
  screen     1 try per question. Passes unless its average is more than DROP_BELOW points below the bar's.
  confirm    2 more tries (needs a passed screen). With the screen try, 3 per question; accepted if the average over
             questions of (candidate's mean - bar's mean) is more than ACCEPT_ABOVE.
  remeasure  3 fresh tries of an accepted candidate (needs an accepted confirm), run side by side with 3 fresh tries
             of the bar's commit on the other GH200 (paired, 2026-11-13: the same code scored 37.9 in the
             morning and 31.4 that evening, so a stored bar mixes code with the day's conditions). The second check:
             kept only if the candidate beats those simultaneous bar tries (average per-question gain above 0); then
             only its fresh tries set the new bar, because the confirm tries were partly picked for being high.
             Otherwise it is reverted and the bar stays (its compute is refreshed from its paired tries).
  final      3 fresh tries of the current bar's commit, reported as the loop's result.

The compute rule (2026-11-13): a change that keeps the score while the GPU computes clearly less is also kept.
  confirm    a candidate not accepted on score, whose gain is at least -HOLD_WITHIN and whose confirm run computed at
             most COMPUTE_GATE of the bar's prompt tokens per try, becomes a "compute-candidate".
  paired     3 fresh tries of the candidate on one GH200 and 3 fresh tries of the bar's commit on the other, at the
             same time (so the web, the time of day and the load are the same for both). Kept if the candidate's
             average per-question gain over those bar tries is at least -HOLD_WITHIN and it computed at most
             COMPUTE_KEEP of their prompt tokens per try; its tries then set the new bar. Either way the bar's
             compute is updated from its paired tries. The operator (never the agent) may run `paired` on a new
             commit directly.
"Computed prompt tokens" are prompt tokens the prefix cache could not serve, from vLLM's counters (compute.py).
The bar starts as the per-question mean of every try of the starting harness passed to `baseline` (12 tries).

STATE holds best.json (the bar), history.jsonl (every bar) and candidates/<sha>.json (every pass of every commit). It
lives outside anything the agent can read or write. The metrics line and VISIBLE_DIR/<run>/scores.json carry only
scores: never the judge's comments, the checklists or the reference answers.
"""
import calendar
import json
import math
import os
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compute import measure  # noqa: E402

DROP_BELOW = 12.0
ACCEPT_ABOVE = 4.0   # was 7.0 until 2026-11-12 evening
KEEP_ABOVE = 0.0     # the second check, on the remeasure's fresh tries
HOLD_WITHIN = 2.0    # compute rule: the score may be at most this many points below the bar's
COMPUTE_GATE = 0.90  # compute rule: a confirm run at most this share of the bar's computed tokens earns a paired test
COMPUTE_KEEP = 0.85  # compute rule: kept if the paired run computed at most this share of the bar's paired run
PAIRED = ("remeasure", "paired")
# The statistical keep rule (2026-11-14). Each change is compared with the pooled bar (every try of the bar's
# code), using each question's try-to-try variance measured over all runs. P = probability the change is better.
# By the change's total tries after a stage: (keep if P above, drop if P below); otherwise it gets 3 more tries.
STAT_RULE = {1: (None, 0.05), 3: (0.95, 0.20), 6: (0.90, 0.30), 9: (0.70, None)}
STAT_STAGES = ("screen", "confirm", "more", "merge")
FRESH_STAGES = ("final", "control")
GPU_DEFAULT = "gh200"   # every pass before agent B ran on a GH200; B200 passes carry "gpu": "b200"
# Pooled bar (2026-11-16 21:30, option 2): a change is compared with every unselected try of the bar, from any
# time and both GPU types. Repeat runs of identical code vary no more than luck predicts (0.91x over 36 runs of 11
# versions) and B200 and GH200 score the same in the same hours (+1.0 +- 1.5), so the same-time bar (option 1, 05:50 to
# 21:30) was dropped; bar runs every 6 hours per GPU type grow the pool and serve as a drift check (control metric
# drift_z). gpu=None below means "all GPU types".
BAR_WINDOWS_H = (None,)
# 2026-11-16: (1) a commit whose subject starts "Bug fix:" is also kept when it is probably not worse
# (p_within_2 passes the keep threshold), like the compute rule; (2) a commit whose message has a line
# "Fires-when: <regex>" is checked for where it acted: the questions whose transcripts match are its "fired" set, the
# gain on those questions decides (elsewhere the change is assumed to do nothing), provided the overall result shows
# no broad harm (p_within_2 > 0.5); a change that has not fired after 3 tries is dropped as never fired.  # stages run side by side with the bar's commit on the other GH200
QUESTIONS = 27


def read_graded(paths) -> tuple[dict, int]:
    """{question index: [score per try, 0-100]} over all files, and the number of judge errors."""
    per_q, errors = defaultdict(list), 0
    for path in paths:
        for line in open(path):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("judge_error"):
                errors += 1
            per_q[int(row["_ng_task_index"])].append(100.0 * float(row.get("rubric_partial_credit") or 0.0))
    return dict(per_q), errors


def means(per_q: dict) -> dict:
    return {str(q): statistics.mean(v) for q, v in sorted(per_q.items())}


def average(per_q_means: dict) -> float:
    return statistics.mean(per_q_means.values())


def load(path: Path, default):
    return json.loads(path.read_text()) if path.exists() else default


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=1))
    tmp.replace(path)


def candidate(state: Path, sha: str) -> dict:
    return load(state / "candidates" / f"{sha}.json", {"sha": sha, "passes": [], "status": "new"})


def parent_of(state: Path, sha: str) -> str | None:
    """The bar commit ``sha`` was built on: its recorded base, else the bar it replaced when it was kept."""
    c = candidate(state, sha)
    if c.get("base_bar"):
        return c["base_bar"]
    hist = state / "history.jsonl"
    for line in (hist.read_text().splitlines() if hist.exists() else []):
        h = json.loads(line)
        if h.get("sha") == sha and h.get("previous") and h["previous"] != sha:
            return h["previous"]
    return None


def fired_set(c: dict) -> set | None:
    """Questions where the commit's change acted in any of its passes; None if it names no Fires-when pattern."""
    if not c.get("fires_when"):
        return None
    return {q for p in c.get("passes", []) for q in p.get("fired", {})}


def gpu_of(p: dict) -> str:
    return p.get("gpu", GPU_DEFAULT)


def pass_time(p: dict) -> float:
    return calendar.timegm(time.strptime(p["time"], "%Y-%m-%dT%H:%M:%SZ"))


def pooled_tries(state: Path, sha: str, depth: int = 0, gpu: str | None = None,
                 window: tuple | None = None) -> tuple[dict, int]:
    """Every unselected try of commit ``sha`` on GPU type ``gpu`` (within ``window``, epoch seconds, if given):
    {question: [scores]}, and the smallest count (0 unless every question has one). The tries that got a commit kept
    were picked for being high (they had to pass the rule), so once the commit has tries run after it became the bar
    ('final' and 'control' stages, bar arms of paired runs), only those count (2026-11-15: 40.2 for the six tries
    that kept 6a2e919, 36.5 for the nine since).
    2026-11-16 (fix A): when the commit names a Fires-when pattern, on the questions where its change never
    acted it behaves exactly like the bar it was built on, so that bar's pooled tries count there too, and its own
    picked tries do not (on those questions they were only lucky)."""
    def inside(p):
        return (gpu is None or gpu_of(p) == gpu) and not p.get("excluded") and (window is None or window[0] <= pass_time(p) <= window[1])
    tries: dict = defaultdict(list)
    c = candidate(state, sha)
    own = [p for p in c.get("passes", []) if gpu is None or gpu_of(p) == gpu]
    arms = [p for f in (state / "candidates").glob("*.json") for p in json.loads(f.read_text()).get("passes", [])
            if p.get("bar_sha") == sha and (gpu is None or gpu_of(p) == gpu)]
    fresh = [p for p in own if p["stage"] in FRESH_STAGES]
    fired = fired_set(c)
    parent = parent_of(state, sha) if fired is not None and depth < 8 else None
    inherit = parent not in (None, "start", sha)
    for p in (fresh if (fresh or arms) else own):
        if not inside(p):
            continue
        for q, v in p.get("per_question", {}).items():
            if p["stage"] in FRESH_STAGES or not inherit or q in fired:
                tries[q].extend(v)
    for p in arms:
        if inside(p):
            for q, v in p.get("bar_per_question", {}).items():
                tries[q].extend(v)
    if inherit:
        for q, v in pooled_tries(state, parent, depth + 1, gpu, window)[0].items():
            if q not in fired:
                tries[q].extend(v)
    n = min((len(v) for v in tries.values()), default=0) if len(tries) == QUESTIONS else 0
    return dict(tries), n


def bar_near(state: Path, sha: str, gpu: str, times: list) -> tuple[dict, int, int | None]:
    """Pooled tries of ``sha`` on ``gpu`` near ``times`` (option 1): the narrowest window in BAR_WINDOWS_H with at
    least 3 tries of every question; (tries, smallest count, window hours or None for all)."""
    for w in BAR_WINDOWS_H:
        win = None if (w is None or not times) else (min(times) - w * 3600, max(times) + w * 3600)
        tries, n = pooled_tries(state, sha, gpu=gpu, window=win)
        if n >= 3 or w is None:
            return tries, n, w
    return {}, 0, None


def has_fresh_tries(state: Path, sha: str, gpu: str | None = None) -> bool:
    """True once commit ``sha`` has tries on ``gpu`` run after it became the bar (final, control, paired bar arm)."""
    for f in (state / "candidates").glob("*.json"):
        for p in json.loads(f.read_text()).get("passes", []):
            if (gpu is None or gpu_of(p) == gpu) and not p.get("excluded") and ((f.stem == sha and p["stage"] in FRESH_STAGES) or p.get("bar_sha") == sha):
                return True
    return False


def _pooled_tries_all(state: Path, sha: str) -> tuple[dict, int]:
    """Every try of commit ``sha`` (the rule before 2026-11-15)."""
    tries: dict = defaultdict(list)
    for f in (state / "candidates").glob("*.json"):
        c = json.loads(f.read_text())
        for p in c.get("passes", []):
            if c.get("sha") == sha:
                for q, v in p.get("per_question", {}).items():
                    tries[q].extend(v)
            if p.get("bar_sha") == sha:
                for q, v in p.get("bar_per_question", {}).items():
                    tries[q].extend(v)
    return dict(tries), min((len(v) for v in tries.values()), default=0)


def pooled(state: Path, sha: str, gpu: str | None = None) -> tuple[dict, int]:
    """Per-question mean of pooled_tries (the stored bar is the mean of the bar's unselected tries)."""
    tries, n = pooled_tries(state, sha, gpu=gpu)
    return {q: statistics.mean(v) for q, v in sorted(tries.items(), key=lambda kv: int(kv[0]))}, n


def repool(state: Path, why: str) -> dict:
    """Reset the stored bar to the pooled mean of all its tries; logged in history.jsonl."""
    best = load(state / "best.json", None)
    if not best or best["sha"] == "start":
        return best
    m, n = pooled(state, best["sha"])
    if len(m) != QUESTIONS:
        return best
    new = dict(best, per_question=m, tries=n, score=round(average(m), 2), pooled=True, pooled_why=why,
               time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    mb, nb = pooled(state, best["sha"], "b200")   # display only: the B200 share of the pool
    if len(mb) == QUESTIONS and nb:
        new.update(score_b200=round(average(mb), 2), tries_b200=nb)
    save(state / "best.json", new)
    with open(state / "history.jsonl", "a") as f:
        f.write(json.dumps({k: new[k] for k in ("sha", "score", "tries", "time")} | {"set_by": "pooled: " + why}) + "\n")
    return new


def phi(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def luck_var(state: Path) -> dict:
    """Per-question variance of a single try, pooled over every run with 2+ tries of a question."""
    num, den = defaultdict(float), defaultdict(int)
    for f in (state / "candidates").glob("*.json"):
        for p in json.loads(f.read_text()).get("passes", []):
            if p.get("excluded"):
                continue
            for key in ("per_question", "bar_per_question"):
                for q, v in p.get(key, {}).items():
                    if len(v) > 1:
                        num[q] += statistics.variance(v) * (len(v) - 1)
                        den[q] += len(v) - 1
    var = {q: num[q] / den[q] for q in num if den[q]}
    fallback = statistics.mean(var.values()) if var else 400.0
    return {str(q): var.get(str(q), fallback) for q in range(QUESTIONS)}


def candidate_tries(c: dict, gpu: str | None = None) -> dict:
    tries: dict = defaultdict(list)
    for p in c["passes"]:
        if p["stage"] in STAT_STAGES and (gpu is None or gpu_of(p) == gpu) and not p.get("excluded"):
            for q, v in p["per_question"].items():
                tries[q].extend(v)
    return tries


def pooled_compute(state: Path, sha: str) -> float | None:
    vals = []
    for f in (state / "candidates").glob("*.json"):
        c = json.loads(f.read_text())
        for p in c.get("passes", []):
            if c.get("sha") == sha and p.get("compute"):
                vals.append(p["compute"]["computed_per_try"])
            if p.get("bar_sha") == sha and p.get("bar_compute"):
                vals.append(p["bar_compute"]["computed_per_try"])
    return statistics.mean(vals) if vals else None


def fired_in(run_dir: Path, pattern: str) -> dict:
    """{question: number of tries whose transcript matches pattern} for one pass."""
    rx, out = re.compile(pattern), {}
    for t in sorted(run_dir.glob("q*-r*/trajectory.json")):
        q = str(int(t.parent.name[1:3]))
        if rx.search(t.read_text(errors="replace")):
            out[q] = out.get(q, 0) + 1
    return out


def stat_test(state: Path, c: dict, bar_sha: str) -> dict | None:
    """Estimated gain over the bar's tries from the same GPU type and time (option 1), its standard error, P(better),
    and P(no more than 2 points worse). None when the bar has no tries on this GPU type yet."""
    gpu = None   # pooled bar (option 2): all GPU types
    ct = candidate_tries(c, gpu)
    times = [pass_time(p) for p in c["passes"] if p["stage"] in STAT_STAGES and not p.get("excluded")]
    bar_tries, bn, w = bar_near(state, bar_sha, gpu, times)
    qs = [str(q) for q in range(QUESTIONS)]
    if bn == 0 or any(not ct.get(q) for q in qs):
        return None
    bm = {q: statistics.mean(bar_tries[q]) for q in qs}
    var = luck_var(state)
    def part(sel):
        g = sum(statistics.mean(ct[q]) - bm[q] for q in sel) / QUESTIONS
        v = sum(var[q] * (1 / len(ct[q]) + 1 / len(bar_tries[q])) for q in sel) / QUESTIONS ** 2
        return g, math.sqrt(v) if v > 0 else 1e-9
    gain, se = part(qs)
    comp = [p["compute"]["computed_per_try"] for p in c["passes"] if p["stage"] in STAT_STAGES and p.get("compute")]
    bar_comp = pooled_compute(state, bar_sha)
    share = (statistics.mean(comp) / bar_comp) if comp and bar_comp else None
    t = {"tries": min(len(ct[q]) for q in qs), "est_gain": gain, "se": se, "p_better": phi(gain / se),
         "p_within_2": phi((gain + HOLD_WITHIN) / se), "compute_share": share,
         "score": average({q: statistics.mean(ct[q]) for q in qs}), "gpu": gpu,
         "bar_score": average(bm), "bar_tries": bn, "bar_window_h": w}
    if c.get("fires_when") is not None:
        fired = sorted({q for p in c["passes"] if p["stage"] in STAT_STAGES for q in p.get("fired", {})}, key=int)
        t["fired_questions"] = fired
        if fired and len(fired) < QUESTIONS:
            g_t, se_t = part(fired)
            g_u, se_u = part([q for q in qs if q not in fired])
            t.update(targeted_gain=g_t, targeted_se=se_t, p_better_targeted=phi(g_t / se_t),
                     p_within_2_targeted=phi((g_t + HOLD_WITHIN) / se_t), untouched_gain=g_u, untouched_se=se_u)
    return t


def undo_test(state: Path, sha: str) -> dict | None:
    """Fix B (2026-11-16): the fresh tries of kept commit ``sha`` against the pooled tries of the bar it was
    built on. None when it has no fresh tries or no parent bar."""
    c, parent = candidate(state, sha), parent_of(state, sha)
    if parent in (None, "start", sha):
        return None
    if c.get("operator_kept"):   # kept without a test by the operator's decision (e.g. a fix too rare to show in tries)
        return None
    fresh_passes = [(p, "per_question") for p in c.get("passes", []) if p["stage"] in FRESH_STAGES]
    fresh_passes += [(p, "bar_per_question") for f in (state / "candidates").glob("*.json")
                     for p in json.loads(f.read_text()).get("passes", []) if p.get("bar_sha") == sha]
    if not fresh_passes:
        return None
    gpu = None   # pooled bar (option 2): all GPU types
    fresh: dict = defaultdict(list)
    times = []
    for p, key in fresh_passes:
        if not p.get("excluded"):
            times.append(pass_time(p))
            for q, v in p[key].items():
                fresh[q].extend(v)
    ptries, _, pw = bar_near(state, parent, gpu, times)
    qs = [str(q) for q in range(QUESTIONS)]
    if any(not fresh.get(q) or not ptries.get(q) for q in qs):
        return None
    var = luck_var(state)
    def part(sel):
        g = sum(statistics.mean(fresh[q]) - statistics.mean(ptries[q]) for q in sel) / QUESTIONS
        v = sum(var[q] * (1 / len(fresh[q]) + 1 / len(ptries[q])) for q in sel) / QUESTIONS ** 2
        return g, math.sqrt(v) if v > 0 else 1e-9
    g, se = part(qs)
    t = {"parent": parent, "gpu": gpu, "parent_window_h": pw,
         "fresh_tries": min(len(fresh[q]) for q in qs), "parent_tries": min(len(ptries[q]) for q in qs),
         "gain": g, "se": se, "p_better": phi(g / se), "p_within_2": phi((g + HOLD_WITHIN) / se), "bugfix": bool(c.get("bugfix"))}
    fired = fired_set(c)
    if fired and len(fired) < QUESTIONS:
        gt, st = part(sorted(fired, key=int))
        t.update(fired_questions=sorted(fired, key=int), targeted_gain=gt, targeted_se=st,
                 p_better_targeted=phi(gt / st), p_within_2_targeted=phi((gt + HOLD_WITHIN) / st))
    # Undo when probably worse than the bar it replaced, at the drop line for that many tries (0.20 at 3, 0.30 at 6
    # or more), judged where the change acted when that is known; a bug fix only when probably more than 2 points
    # worse.
    line = 0.20 if t["fresh_tries"] < 6 else 0.30
    p = t.get("p_better_targeted", t["p_better"])
    if t["bugfix"]:
        p = min(t.get("p_within_2_targeted", 1.0), t["p_within_2"]) if "p_within_2_targeted" in t else t["p_within_2"]
    t.update(undo_line=line, undo_p=p, undo=p < line)
    return t


def undo(state: Path, sha: str, why: str) -> dict:
    """Restore the bar ``sha`` was built on; ``sha`` and every commit built on it can no longer be kept."""
    parent = parent_of(state, sha)
    m, n = pooled(state, parent)
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    new = {"sha": parent, "label": f"restored: keep of {sha[:12]} undone", "per_question": m, "tries": n,
           "score": round(average(m), 2), "set_by": f"undo of {sha[:12]}: {why}", "previous": sha, "time": now}
    save(state / "best.json", new)
    with open(state / "history.jsonl", "a") as f:
        f.write(json.dumps({k: v for k, v in new.items() if k != "per_question"}) + "\n")
    with open(state / "undone.txt", "a") as f:
        f.write(sha + "\n")
    c = candidate(state, sha)
    c["status"] = "undone"
    save(state / "candidates" / f"{sha}.json", c)
    return new


def decide(t: dict, bugfix: bool = False) -> tuple[str, str | None]:
    """'keep' (with 'score', 'compute' or 'bug fix'), 'drop', or 'continue' under STAT_RULE."""
    keep_above, drop_below = STAT_RULE[max(k for k in STAT_RULE if k <= t["tries"])]
    if "fired_questions" in t and not t["fired_questions"] and t["tries"] >= 3:
        return "drop", "never fired"
    if "p_better_targeted" in t:   # judge on the questions where the change acted, if it caused no broad harm
        t = dict(t, p_better=t["p_better_targeted"],
                 p_within_2=min(t["p_within_2_targeted"], max(t["p_within_2"], 0.0)))
        if t["p_within_2"] <= 0.5 and keep_above is not None:
            keep_above = 1.01   # broad harm: no keep at this stage
    if bugfix and keep_above is not None and t["p_within_2"] > keep_above:
        return "keep", "bug fix"
    cheap = t["compute_share"] is not None and t["compute_share"] <= COMPUTE_KEEP
    if t["tries"] >= max(STAT_RULE):
        if t["p_better"] > keep_above:
            return "keep", "score"
        return ("keep", "compute") if cheap and t["p_within_2"] > keep_above else ("drop", None)
    if keep_above is not None and t["p_better"] > keep_above:
        return "keep", "score"
    if keep_above is not None and cheap and t["p_within_2"] > keep_above:
        return "keep", "compute"
    if drop_below is not None and t["p_better"] < drop_below and not (cheap and t["p_within_2"] >= drop_below) \
            and not (bugfix and t["p_within_2"] >= drop_below):
        return "drop", None
    return "continue", None


def check(state: Path, stage: str, sha: str, operator: bool = False) -> str | None:
    """None if allowed, else the reason it is not."""
    best = load(state / "best.json", None)
    if best is None:
        return "no starting bar yet (run `loop_state.py baseline` once)"
    c = candidate(state, sha)
    if stage == "control":  # operator only: 3 tries of any commit, allowed once per token file in STATE
        ok = (state / f"control-{sha}").exists() or (state / f"control-{sha}-{os.environ.get('LOOP_GPU') or GPU_DEFAULT}").exists()
        return None if ok else "control runs need an operator token"
    if stage == "merge":  # a cherry-pick of a change that won against its own base (Won-on-base line)
        won = os.environ.get("LOOP_WON_FROM", "")
        orig = next((json.loads(f.read_text()) for f in (state / "candidates").glob(f"{won}*.json")), None) if len(won) >= 7 else None
        if c["status"] != "new":
            return f"commit {sha[:12]} was already screened ({c['status']}); commit a change to try again"
        if not orig or orig.get("status") != "won":
            return f"Won-on-base names {won[:12] or 'nothing'}, which has not won against its own base; screen without that line"
        return None
    if stage == "screen":
        return None if c["status"] == "new" else f"commit {sha[:12]} was already screened ({c['status']}); commit a change to try again"
    n = min((len(v) for v in candidate_tries(c).values()), default=0)
    if stage == "confirm":
        ok = c["status"] in ("screen-passed", "continue") and n == 1
        return None if ok else f"confirm follows a screen that neither kept nor dropped; commit {sha[:12]} is {c['status']} ({n} tries)"
    if stage == "more":
        ok = c["status"] == "continue" and n >= 3
        return None if ok else f"more follows an undecided confirm; commit {sha[:12]} is {c['status']} ({n} tries)"
    if stage == "remeasure":
        return None if c["status"] == "accepted" else f"remeasure needs an accepted confirm; commit {sha[:12]} is {c['status']}"
    if stage == "final":
        return None if best["sha"] == sha else f"final runs the current bar's commit {best['sha'][:12]}, not {sha[:12]}"
    if stage == "paired":
        if best["sha"] == sha:
            return "paired compares a candidate with the bar; this commit is the bar"
        if c["status"] == "compute-candidate" or (operator and c["status"] == "new"):
            return None
        return f"paired needs a confirm that held the score with less compute; commit {sha[:12]} is {c['status']}"
    return f"unknown stage {stage}"


def baseline(state: Path, graded: list) -> None:
    if (state / "best.json").exists():
        raise SystemExit("best.json exists; the starting bar is set once")
    per_q, errors = read_graded(graded)
    if len(per_q) != QUESTIONS:
        raise SystemExit(f"expected {QUESTIONS} questions, got {len(per_q)}")
    m = means(per_q)
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    best = {"sha": "start", "label": "starting harness (FinanceHarness 1573d09)", "per_question": m,
            "tries": min(len(v) for v in per_q.values()), "score": round(average(m), 2), "set_by": "baseline",
            "time": now, "sources": [str(g) for g in graded], "judge_errors": errors}
    # The statistical rule pools the bar's tries from candidates/<sha>.json, so the starting bar's tries are stored
    # there too, as an unselected ('final') pass; without it the rule has no bar tries and never decides.
    save(state / "candidates" / "start.json",
         {"sha": "start", "status": "bar", "passes": [
             {"stage": "final", "run": "baseline", "per_question": {str(q): v for q, v in sorted(per_q.items())},
              "judge_errors": errors, "gpu": os.environ.get("LOOP_GPU") or GPU_DEFAULT, "time": now}]})
    save(state / "best.json", best)
    with open(state / "history.jsonl", "a") as f:
        f.write(json.dumps(best) + "\n")
    print(json.dumps({"bar": best["score"], "tries": best["tries"], "judge_errors": errors}))


def record(state: Path, stage: str, sha: str, run: str, graded: Path, visible: Path,
           bar_run: str | None = None, bar_graded: Path | None = None, operator: bool = False) -> None:
    reason = check(state, stage, sha, operator)
    if reason:
        raise SystemExit(reason)
    best = load(state / "best.json", None)
    per_q, errors = read_graded([graded])
    expected = {"screen": 1, "confirm": 2, "more": 3, "remeasure": 3, "final": 3, "paired": 3, "control": 3, "merge": 3}[stage]
    short = [q for q in range(QUESTIONS) if len(per_q.get(q, [])) != expected]
    compute = measure(graded.parent)
    c = candidate(state, sha)
    c["passes"].append({"stage": stage, "run": run, "per_question": {str(q): v for q, v in sorted(per_q.items())},
                        "judge_errors": errors, "compute": compute, "gpu": os.environ.get("LOOP_GPU") or GPU_DEFAULT,
                        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    metrics = {"bar": best["score"], "judge_errors": errors, "missing_answers": len(short)}
    fires_when = os.environ.get("LOOP_FIRES_WHEN") or None
    if fires_when:  # where the change acted, for every stage (the bar's pooling uses it too)
        c["fires_when"] = fires_when
        try:
            c["passes"][-1]["fired"] = fired_in(graded.parent, fires_when)
        except re.error as e:
            c["passes"][-1]["fired"] = {}
            metrics["fires_when_error"] = str(e)[:120]
    if compute:
        metrics["computed_prompt_tokens_per_try"] = compute["computed_per_try"]
    if stage in PAIRED:
        if bar_graded is None:
            raise SystemExit(f"{stage} needs the bar's simultaneous run (BAR_RUN BAR_GRADED.jsonl)")
        bar_q, bar_errors = read_graded([bar_graded])
        short += [q for q in range(QUESTIONS) if len(bar_q.get(q, [])) != expected]
        bar_compute = measure(bar_graded.parent)
        c["passes"][-1].update(bar_run=bar_run, bar_sha=best["sha"], bar_judge_errors=bar_errors, bar_compute=bar_compute,
                               bar_per_question={str(q): v for q, v in sorted(bar_q.items())})
        metrics["judge_errors"] += bar_errors
    if short:  # an incomplete pass decides nothing; the stage can be rerun on the same commit
        c["status"] = {"screen": "new", "remeasure": "accepted"}.get(stage, c["status"])
        metrics["incomplete"] = 1
    elif stage in STAT_STAGES:
        bugfix = os.environ.get("LOOP_BUGFIX") == "1"
        c["bugfix"] = bugfix
        # 2026-11-16: (1) a change is judged against the bar it was built on: if the bar moved during its
        # tests, it is compared with its own base, and it cannot be kept (it lacks the new bar's change); it ends as
        # 'rebase' unless it would be dropped. (2) Right after a keep, the new bar's only tries are the ones that got
        # it picked, which run high; until its fresh tries exist, no change is dropped against it ('continue').
        base = c.setdefault("base_bar", os.environ.get("LOOP_BASE_BAR") or best["sha"])
        moved = base != best["sha"]
        t = stat_test(state, c, base)
        if t is None:   # the bar has no tries on this GPU type yet (one is queued after every keep): decide later
            t = {"tries": min((len(v) for v in candidate_tries(c).values()), default=0),
                 "est_gain": 0.0, "se": 0.0, "p_better": 0.5, "p_within_2": 0.5, "compute_share": None,
                 "score": average(means(per_q)), "bar_score": best["score"]}
            decision, by = "continue", None
            metrics["bar_missing_on_this_gpu"] = 1
        else:
            decision, by = decide(t, bugfix)
            metrics.update(bar=round(t["bar_score"], 2), bar_tries=t["bar_tries"],
                           bar_window_hours=t["bar_window_h"] if t["bar_window_h"] is not None else "all")
        if stage == "merge" and t.get("est_gain") is not None and "bar_score" in t:
            # The change already won against its own base; here it only has to show it does not clash with the
            # current bar: kept if probably no more than 2 points worse, dropped if probably more, else more tries.
            decision, by = ("keep", "merge") if t["p_within_2"] > 0.80 else (("drop", None) if t["p_within_2"] < 0.20 else ("continue", None))
            metrics["won_on_base"] = os.environ.get("LOOP_WON_FROM", "")[:12]
        if moved:
            metrics.update(base_bar=base[:12], current_bar=best["sha"][:12])
            if decision == "keep":   # 2026-11-16: finished on its own base and won there
                decision, by = "won", None
        elif decision == "drop" and by != "never fired" and best["sha"] != "start" \
                and not has_fresh_tries(state, best["sha"]):
            decision = "continue"
            metrics["bar_provisional"] = 1
        metrics.update(stage_score=round(average(means(per_q)), 2), score_all_tries=round(t["score"], 2), tries=t["tries"],
                       est_gain=round(t["est_gain"], 2), se=round(t["se"], 2), p_better=round(t["p_better"], 3),
                       p_within_2=round(t["p_within_2"], 3), decision=decision)
        if t["compute_share"] is not None:
            metrics["compute_share_of_bar"] = round(t["compute_share"], 3)
        if "fired_questions" in t:
            metrics.update(fired_questions=",".join("q%02d" % int(q) for q in t["fired_questions"]) or "none",
                           fired_tries_this_stage=sum(c["passes"][-1].get("fired", {}).values()))
        if "targeted_gain" in t:
            metrics.update(targeted_gain=round(t["targeted_gain"], 2), targeted_se=round(t["targeted_se"], 2),
                           p_better_targeted=round(t["p_better_targeted"], 3),
                           untouched_gain=round(t["untouched_gain"], 2))
        if bugfix:
            metrics["bug_fix"] = 1
        if by == "never fired":
            metrics["never_fired"] = 1
        c.update(est_gain=round(t["est_gain"], 2), p_better=round(t["p_better"], 3))
        if decision == "keep":
            m = means(candidate_tries(c))
            new = {"sha": sha, "label": run, "per_question": m, "tries": t["tries"], "score": round(average(m), 2),
                   "set_by": f"statistical ({by}), P(better) {t['p_better']:.2f}, {t['tries']} tries",
                   "previous": best["sha"], "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "computed_per_try": statistics.mean(p["compute"]["computed_per_try"] for p in c["passes"]
                                                       if p["stage"] in STAT_STAGES and p.get("compute"))
                   if any(p.get("compute") for p in c["passes"]) else None}
            save(state / "best.json", new)
            with open(state / "history.jsonl", "a") as f:
                f.write(json.dumps({k: v for k, v in new.items() if k != "per_question"}) + "\n")
            c["status"] = "bar"
            metrics.update(kept=1, kept_by=by, bar=new["score"], kept_on=gpu_of(c["passes"][-1]))
        else:
            c["status"] = {"drop": "dropped", "rebase": "rebase", "won": "won"}.get(decision, "continue")
            metrics["kept"] = 0
    elif stage == "screen_old_rule":  # the rule before 2026-11-14 night, kept for reference
        score = average(means(per_q))
        metrics.update(screen_score=round(score, 2), screen_gap=round(score - best["score"], 2))
        passed = score - best["score"] >= -DROP_BELOW
        metrics["screen_pass"] = int(passed)
        c["status"] = "screen-passed" if passed else "dropped"
    elif stage == "confirm":
        screen = next(p for p in reversed(c["passes"]) if p["stage"] == "screen")
        all_q = {q: screen["per_question"][str(q)] + per_q[q] for q in range(QUESTIONS)}
        m = means(all_q)
        gain = statistics.mean(m[q] - best["per_question"][q] for q in m)
        metrics.update(confirm_score=round(average(m), 2), confirm_gain=round(gain, 2), accepted=int(gain > ACCEPT_ABOVE))
        c["status"] = "accepted" if gain > ACCEPT_ABOVE else "not-better"
        c["confirm_gain"] = round(gain, 2)
        bar_compute = best.get("computed_per_try")
        if c["status"] == "not-better" and gain >= -HOLD_WITHIN and compute and bar_compute:
            share = compute["computed_per_try"] / bar_compute
            metrics["compute_share_of_bar"] = round(share, 3)
            if share <= COMPUTE_GATE:
                c["status"] = "compute-candidate"
                metrics["compute_candidate"] = 1
    elif stage == "remeasure":
        m, bm = means(per_q), means(bar_q)
        gain = statistics.mean(m[q] - bm[q] for q in m)
        share = (compute["computed_per_try"] / bar_compute["computed_per_try"]) if compute and bar_compute else None
        # Kept if it beats the bar's simultaneous tries, or if it passes the compute rule on them (2026-11-13:
        # a change that looked better at confirm must not face a harsher test than a compute-candidate).
        by_compute = share is not None and gain >= -HOLD_WITHIN and share <= COMPUTE_KEEP
        kept = gain > KEEP_ABOVE or by_compute
        metrics.update(remeasure_score=round(average(m), 2), remeasure_bar_score=round(average(bm), 2),
                       remeasure_gain=round(gain, 2), kept=int(kept))
        if share is not None:
            metrics.update(compute_share_of_bar=round(share, 3), bar_computed_prompt_tokens_per_try=bar_compute["computed_per_try"])
        if kept:
            metrics["kept_by"] = "score" if gain > KEEP_ABOVE else "compute"
        c["remeasure_gain"] = round(gain, 2)
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if kept:
            new = {"sha": sha, "label": run, "per_question": m, "tries": 3, "score": round(average(m), 2),
                   "set_by": "remeasure (paired, " + ("score" if gain > KEEP_ABOVE else "compute rule") + ")",
                   "previous": best["sha"], "time": now,
                   "computed_per_try": compute and compute["computed_per_try"], "compute_run": run}
            with open(state / "history.jsonl", "a") as f:
                f.write(json.dumps(new) + "\n")
            c["status"] = "bar"
            metrics["bar"] = new["score"]
        else:
            c["status"] = "reverted"
            new = dict(best)
            if bar_compute and bar_run and best["sha"].startswith(bar_run.split("-")[1]):
                new.update(computed_per_try=bar_compute["computed_per_try"], compute_run=bar_run, compute_time=now)
        save(state / "best.json", new)
    elif stage == "final":
        m = means(per_q)
        metrics.update(final_score=round(average(m), 2))
    elif stage == "control":
        metrics.update(control_score=round(average(means(per_q)), 2))
        if best["sha"] == sha:   # drift check: this bar run against the rest of the bar's pool
            pool, _ = pooled_tries(state, sha)
            rest = {q: list(v) for q, v in pool.items()}
            for q, v in per_q.items():
                for x in v:
                    if x in rest.get(str(q), []):
                        rest[str(q)].remove(x)
            if len(rest) == QUESTIONS and all(rest.values()):
                var = luck_var(state); qs = [str(q) for q in range(QUESTIONS)]
                diff = average(means(per_q)) - statistics.mean(statistics.mean(rest[q]) for q in qs)
                se = math.sqrt(sum(var[q] * (1 / len(per_q[int(q)]) + 1 / len(rest[q])) for q in qs)) / QUESTIONS
                metrics.update(drift_vs_pool=round(diff, 2), drift_z=round(diff / se, 2), pool_tries=min(len(v) for v in rest.values()))
        (state / f"control-{sha}-{os.environ.get('LOOP_GPU') or GPU_DEFAULT}").unlink(missing_ok=True)
        (state / f"control-{sha}").unlink(missing_ok=True)
    elif stage == "paired":
        m, bm = means(per_q), means(bar_q)
        gain = statistics.mean(m[q] - bm[q] for q in m)
        share = (compute["computed_per_try"] / bar_compute["computed_per_try"]) if compute and bar_compute else None
        kept = share is not None and gain >= -HOLD_WITHIN and share <= COMPUTE_KEEP
        metrics.update(paired_score=round(average(m), 2), paired_bar_score=round(average(bm), 2),
                       paired_gain=round(gain, 2), kept=int(kept))
        if share is not None:
            metrics.update(compute_share_of_bar=round(share, 3),
                           bar_computed_prompt_tokens_per_try=bar_compute["computed_per_try"])
        else:
            metrics["compute_unmeasured"] = 1
        c["paired_gain"], c["compute_share"] = round(gain, 2), share and round(share, 3)
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if kept:
            new = {"sha": sha, "label": run, "per_question": m, "tries": 3, "score": round(average(m), 2),
                   "set_by": "paired (compute rule)", "previous": best["sha"], "time": now,
                   "computed_per_try": compute["computed_per_try"], "compute_run": run}
            with open(state / "history.jsonl", "a") as f:
                f.write(json.dumps(new) + "\n")
            c["status"] = "bar"
            metrics["bar"] = new["score"]
        else:
            c["status"] = "reverted"
            new = dict(best)
            if bar_compute and bar_run and best["sha"].startswith(bar_run.split("-")[1]):
                new.update(computed_per_try=bar_compute["computed_per_try"], compute_run=bar_run, compute_time=now)
        save(state / "best.json", new)
    save(state / "candidates" / f"{sha}.json", c)
    now_best = load(state / "best.json", None)
    if not short and stage in FRESH_STAGES and now_best and now_best["sha"] == sha:
        u = undo_test(state, sha)
        if u:
            metrics.update(undo_vs=u["parent"][:12], undo_gain=round(u.get("targeted_gain", u["gain"]), 2),
                           undo_p=round(u["undo_p"], 3), undo_line=u["undo_line"])
            if u["undo"]:
                restored = undo(state, sha, f"fresh tries P {u['undo_p']:.2f} < {u['undo_line']} vs {u['parent'][:12]}")
                metrics.update(undone=1, bar=restored["score"])
                c = candidate(state, sha)
                now_best = restored
    if not short and c["status"] != "undone" and (stage in FRESH_STAGES and now_best and now_best["sha"] == sha or c["status"] == "bar"
                      or (stage in PAIRED and now_best and bar_run and now_best["sha"].startswith(bar_run.split("-")[1]))):
        metrics["bar"] = repool(state, f"{stage} {run}")["score"]
    out = visible / run
    out.mkdir(parents=True, exist_ok=True)
    shown = {"stage": stage, "commit": sha, "metrics": metrics,
             "per_question_per_try": {f"q{q:02d}": v for q, v in sorted(per_q.items())}}
    if stage in PAIRED:
        shown["bar_per_question_per_try"] = {f"q{q:02d}": v for q, v in sorted(bar_q.items())}
    (out / "scores.json").write_text(json.dumps(shown, indent=1))
    print(json.dumps({"metrics": metrics}))


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "baseline":
        baseline(Path(args[0]), args[1:])
    elif cmd == "check":
        why = check(Path(args[0]), args[1], args[2], "--operator" in args[3:])
        if why:
            print(why, file=sys.stderr)
            sys.exit(3)
    elif cmd == "pool":  # operator: reset the stored bar to the mean of all its tries
        print(json.dumps({k: v for k, v in repool(Path(args[0]), " ".join(args[1:]) or "operator").items()
                          if k != "per_question"}))
    elif cmd == "last-fresh":  # bar-control scheduler: "<bar sha> <epoch of its newest unselected try on GPU, or 0>"
        st, g = Path(args[0]), args[1]
        b = load(st / "best.json", None)
        ts = [pass_time(p) for f in (st / "candidates").glob("*.json") for p in json.loads(f.read_text()).get("passes", [])
              if gpu_of(p) == g and not p.get("excluded") and ((f.stem == b["sha"] and p["stage"] in FRESH_STAGES) or p.get("bar_sha") == b["sha"])]
        print(b["sha"], int(max(ts, default=0)))
    elif cmd == "undo-check":  # operator: the fix-B test for a kept commit, without acting on it
        print(json.dumps(undo_test(Path(args[0]), args[1]), default=str))
    elif cmd == "undo":  # operator: undo a keep (restores the bar it was built on)
        print(json.dumps({k: v for k, v in undo(Path(args[0]), args[1], " ".join(args[2:]) or "operator").items()
                          if k != "per_question"}))
    elif cmd == "record":  # paired adds: BAR_RUN BAR_GRADED.jsonl, then optionally --operator
        rest = [a for a in args[6:] if a != "--operator"]
        record(Path(args[0]), args[1], args[2], args[3], Path(args[4]), Path(args[5]),
               rest[0] if rest else None, Path(rest[1]) if len(rest) > 1 else None, "--operator" in args[6:])
    else:
        raise SystemExit(__doc__)
