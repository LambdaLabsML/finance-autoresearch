"""Prompt tokens the GPU actually computed per try in one practice run (the loop's compute measure).

  python3 -I compute.py RUN_DIR/qwen3.5-9b     prints {"tries", "prompt_per_try", "computed_per_try", ...}

practice.sbatch saves vLLM's own counters just before and just after the run (vllm_counters_{before,after}.txt), so
the one-question check that precedes the run is left out. "Computed" prompt tokens are the prompt tokens the prefix
cache could not serve: vllm:prefix_cache_queries - vllm:prefix_cache_hits. (vLLM's logged "Prefix cache hit rate"
covers only the most recent 1,000 requests, so it is not used.)
"""
import json
import re
import sys
from pathlib import Path

COUNTERS = ("prompt_tokens", "generation_tokens", "prefix_cache_queries", "prefix_cache_hits", "request_success")


def read_counters(path: Path) -> dict:
    totals = dict.fromkeys(COUNTERS, 0.0)
    for line in path.read_text().splitlines():
        m = re.match(r"vllm:([a-z_]+?)(?:_total)?(?:\{[^}]*\})? ([0-9.eE+-]+)$", line.strip())
        if m and m.group(1) in totals:
            totals[m.group(1)] += float(m.group(2))
    return totals


def measure(model_dir: Path) -> dict | None:
    """None when the run has no counter files (runs before 2026-11-13 evening)."""
    before, after = model_dir / "vllm_counters_before.txt", model_dir / "vllm_counters_after.txt"
    if not (before.exists() and after.exists()):
        return None
    b, a = read_counters(before), read_counters(after)
    d = {k: a[k] - b[k] for k in COUNTERS}
    tries = len(list(model_dir.glob("q*-r*/generation.json")))
    if not tries or d["prefix_cache_queries"] <= 0:
        return None
    computed = d["prefix_cache_queries"] - d["prefix_cache_hits"]
    return {"tries": tries, "prompt_per_try": round(d["prompt_tokens"] / tries),
            "computed_per_try": round(computed / tries), "output_per_try": round(d["generation_tokens"] / tries),
            "cache_reuse": round(d["prefix_cache_hits"] / d["prefix_cache_queries"], 4),
            "requests_per_try": round(d["request_success"] / tries, 1)}


if __name__ == "__main__":
    print(json.dumps(measure(Path(sys.argv[1]))))
