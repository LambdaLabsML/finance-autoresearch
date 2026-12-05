"""Print "id sha stage" for a valid scoring request file, else "bad bad bad" (used by score_daemon.sh)."""
import json
import re
import sys

try:
    r = json.load(open(sys.argv[1]))
    ok = (re.fullmatch(r"[A-Za-z0-9-]{1,80}", r.get("id", "")) and re.fullmatch(r"[0-9a-f]{40}", r.get("sha", ""))
          and r.get("stage") in ("screen", "confirm", "more", "remeasure", "final", "paired", "control", "probe"))
except (OSError, ValueError, AttributeError):
    ok = False
print(r["id"], r["sha"], r["stage"]) if ok else print("bad", "bad", "bad")
