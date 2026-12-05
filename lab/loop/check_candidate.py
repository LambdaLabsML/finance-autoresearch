"""Refuse a loop candidate before it runs anywhere (used by score_daemon.sh, from the trusted checkout).

  python3 -I check_candidate.py TRUSTED_REPO BASE SHA       prints nothing and exits 0 if allowed, else the reason, exit 2

A candidate may only change harness/ (and the lab's .the_lab/ notes) relative to where it branched from the trusted
history, which must include the loop's starting commit (LOOP_MIN_TRUSTED, when set). Among the lines it adds to
harness/, it may not:
  - name a company or ticker from the questions the agents read (the 27 practice questions; under protocol v2
    also the analysis halves) (the rule: nothing specific to these questions; the model reads tool descriptions on
    every question, so even an example there is a hint), or
  - add operations the harness has no need for and that could reach beyond it on a shared cluster account: sudo,
    shell or process control, raw sockets and servers, native code, deleting directory trees, absolute paths into
    home or system folders, or anything about FrontierFinance (the study's sealed final test).
These checks catch mistakes; they are not a guarantee against code written to evade them.

Settings (environment): LOOP_NAMES_FILE, the name lists to refuse, separated by ":" (lines `company: <name>` and
`ticker: <symbol>`, as v2/build_names.py writes them; required); LOOP_MIN_TRUSTED, the loop's starting commit in the
trusted history (optional); LOOP_V2_STATE (protocol v2: names are checked in the change since the current bar).
"""
import os
import re
import subprocess
import sys
from pathlib import Path

MIN_TRUSTED = os.environ.get("LOOP_MIN_TRUSTED", "")  # the loop's starting commit (the study's: 2026-11-12)
ALLOWED_PATHS = re.compile(r"^(harness/|\.the_lab/)")
# LOOP_NAMES_FILE: name lists to refuse, separated by ":" (protocol v1: the practice questions' names; protocol v2 adds
# the companies and tickers of the analysis-half questions its agents read).
NAMES_FILES = [Path(p) for p in os.environ.get("LOOP_NAMES_FILE", "").split(":") if p]
RISKY = re.compile(r"\bsudo\b|subprocess|os\.(system|popen|exec\w*|spawn\w*|fork|kill)\b|\bpty\b|socketserver|"
                   r"http\.server|socket\.socket|ctypes|shutil\.rmtree|['\"](/home/|/etc/|/root\b|/data/|~/)|"
                   r"frontier.?finance", re.IGNORECASE)


def git(repo: str, *args: str) -> str:
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, check=True).stdout


def names() -> tuple[re.Pattern, re.Pattern]:
    tickers, companies = [], []
    for line in "\n".join(f.read_text() for f in NAMES_FILES).splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        kind, value = line.split(":", 1)
        value = value.strip()
        # An all-capitals name (e.g. "ABC", "XYZ") is matched like a ticker, as a whole word, so that code such as
        # _ABC_TIMEOUT is not refused.
        (tickers if kind == "ticker" or value.isupper() else companies).append(re.escape(value))
    never = "(?!)"  # an empty list matches nothing (an empty alternation would match everywhere)
    return (re.compile(r"(?<![A-Za-z0-9_])(" + ("|".join(tickers) or never) + r")(?![A-Za-z0-9_])"),
            re.compile(r"(?<![A-Za-z])(" + ("|".join(companies) or never) + r")(?![a-z])"))


def check(repo: str, base: str, sha: str) -> str | None:
    try:
        mb = git(repo, "merge-base", base, sha).strip()
    except subprocess.CalledProcessError:
        return "this commit does not branch from the loop's history"
    if MIN_TRUSTED and subprocess.run(["git", "-C", repo, "merge-base", "--is-ancestor", MIN_TRUSTED, mb]).returncode != 0:
        return "this commit branches from before the loop's starting commit"
    outside = [p for p in git(repo, "diff", "--name-only", mb, sha).splitlines() if not ALLOWED_PATHS.match(p)]
    if outside:
        return "only harness/ may change; this commit also changes: " + " ".join(outside[:8])
    ticker_re, company_re = names()
    problems = []
    # Protocol v2: names are checked in the candidate's own change (from the current bar), not in the bar itself.
    since = mb
    state = os.environ.get("LOOP_V2_STATE")
    if state:
        import json
        try:
            bar = json.loads((Path(state) / "best.json").read_text())["sha"]
            if subprocess.run(["git", "-C", repo, "merge-base", "--is-ancestor", bar, sha]).returncode == 0:
                since = bar
        except (OSError, ValueError, KeyError):
            pass
    for line in git(repo, "diff", "-U0", since, sha, "--", "harness").splitlines():
        if not line.startswith("+") or line.startswith("+++"):
            continue
        text = line[1:]
        # A browser User-Agent string ("... Intel Mac OS X ... AppleWebKit ...") names no company from the questions.
        ua = re.search(r"Mozilla/\d|AppleWebKit|Gecko/|KHTML", text)
        for pattern, what in (((None if ua else ticker_re), "a ticker from the questions you can read"),
                              ((None if ua else company_re), "a company from the questions you can read"),
                              (RISKY, "an operation the harness may not add")):
            if pattern is None:
                continue
            m = pattern.search(text)
            if m:
                problems.append(f"{what} ({m.group(0)!r}) in: {text.strip()[:120]}")
    if problems:
        return "refused: " + "; ".join(problems[:5]) + (f"; and {len(problems) - 5} more" if len(problems) > 5 else "")
    return None


if __name__ == "__main__":
    if not NAMES_FILES:
        print("the scoring helper has no LOOP_NAMES_FILE (the name lists to refuse); nothing is scored without one")
        sys.exit(2)
    missing = [str(f) for f in NAMES_FILES if not f.is_file()]
    if missing:
        print("a name list in LOOP_NAMES_FILE does not exist: " + " ".join(missing) + "; nothing is scored without it")
        sys.exit(2)
    why = check(*sys.argv[1:4])
    if why:
        print(why)
        sys.exit(2)
