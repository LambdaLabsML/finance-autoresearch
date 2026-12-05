"""The loop agent's own API spend per UTC day, from Claude Code's session logs.

  python3 -I spend.py SESSIONS_DIR [DAY]              prints {"day", "usd", "messages", "by_model"}; DAY defaults to today
  python3 -I spend.py SESSIONS_DIR SINCE UNTIL        the same for [SINCE, UNTIL), ISO times in UTC (2026-11-12T17:40:00Z)

SESSIONS_DIR is the agent's ~/.claude/projects. Each assistant message's usage is priced by the model recorded in it
(per million tokens: input, output, cache read; cache writes at 1.25x input, the 5-minute rate). Messages are counted
once even when the log repeats them. Prices from the Claude API model list as of 2026-11-12; an unknown model is priced
at the most expensive rate here, so the total errs high.
"""
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

PRICES = {  # USD per 1M tokens: input, output, cache read
    "claude-fable-5-1": (10.00, 50.00, 0.25),
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 0.20),
    "claude-sonnet-5": (2.00, 10.00, 0.20),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
}
WORST = PRICES["claude-fable-5-1"]


def price(model: str) -> tuple:
    for name, p in PRICES.items():
        if model == name or model.startswith(name + "-2") or model.startswith(name + "["):
            return p
    return WORST


def spend(sessions: Path, day: str, since: str = "", until: str = "") -> dict:
    seen, usd, by_model, n = set(), 0.0, defaultdict(float), 0
    for jsonl in sessions.rglob("*.jsonl"):
        for line in open(jsonl, errors="replace"):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            msg = row.get("message") if isinstance(row, dict) else None
            if not isinstance(msg, dict) or msg.get("role") != "assistant" or not msg.get("usage"):
                continue
            ts = str(row.get("timestamp", ""))
            if (since and not since <= ts < until) or (not since and not ts.startswith(day)):
                continue
            key = (msg.get("id"), row.get("requestId"))
            if key in seen:
                continue
            seen.add(key)
            u, model = msg["usage"], msg.get("model", "")
            inp, out, cread = price(model)
            cost = ((u.get("input_tokens") or 0) * inp + (u.get("output_tokens") or 0) * out
                    + (u.get("cache_read_input_tokens") or 0) * cread
                    + (u.get("cache_creation_input_tokens") or 0) * inp * 1.25) / 1e6
            usd += cost
            by_model[model] += cost
            n += 1
    return {"day": day, "usd": round(usd, 2), "messages": n, "by_model": {k: round(v, 2) for k, v in by_model.items()}}


if __name__ == "__main__":
    if len(sys.argv) > 3:
        print(json.dumps(spend(Path(sys.argv[1]), f"{sys.argv[2]}..{sys.argv[3]}", sys.argv[2], sys.argv[3])))
    else:
        day = sys.argv[2] if len(sys.argv) > 2 else datetime.now(timezone.utc).strftime("%Y-%m-%d")
        print(json.dumps(spend(Path(sys.argv[1]), day)))
