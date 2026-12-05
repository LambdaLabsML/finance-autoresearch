"""Run the public FinanceHarness on one Finance Agent v2 public question.

  $FH_PYTHON -I fh_one.py KIND MODEL QUESTION_INDEX REPEAT OUT_DIR

KIND picks FinanceHarness's own profile for the model: gpt (OpenAI), gemini (Google), or local (its open-weight
"qwen" profile pointed at a vLLM server at LOCAL_BASE_URL). The run uses research mode (the default for a one-off
question), and each model reads its own pages, as FinanceHarness already does for GPT and Gemini. Limits are Vals'
(2 hours, no step limit), set through FinanceHarness's own environment settings by run_financeharness.py.
For gpt, the model's turns and page reads go through responses_provider.py, because over the Chat Completions
interface FinanceHarness uses, OpenAI refuses tools with reasoning on for GPT-5.6 Luna and refuses Luna's "max"
effort outright. Reasoning effort is Vals' agent's level for each model, for the model's turns and its page reads
alike, since Vals' page reader also runs at the agent's settings.
FinanceHarness reports a failed page read only as an inaccessible page, so each reader error and each page read cut
off by the reader's output-token cap is recorded in generation.json. So are the token counts of the model's turns and
of its page reads, which FinanceHarness does not keep, so cost can be worked out, and how long each model turn and
each page read took (generation.json "timing"), so a try's time splits into model time and tool time.

VALS_QUESTIONS (environment) is Vals' data/public.csv, which orders the 27 questions. QUESTIONS_JSONL (environment,
optional) replaces it with another question set, one {"id", "question"} per line (for example a benchmark half).
FH_FIXES (environment, optional; comma-separated) runs a labeled variant with fixes for what stalled FinanceHarness on
filing questions. Both are in FinanceHarness PR #8; once a FinanceHarness has them, asking for them here is an error.
  sec_user_agent     sec.gov requests carry a declared User-Agent (FH_SEC_USER_AGENT), not the browser one, which
                     SEC answers with 403
  whole_page_reader  the page reader gets the whole page, not its first 24,000 characters, as Vals' agent's does
Without it, FinanceHarness runs unchanged.

Writes OUT_DIR/q<question>-r<repeat>/trajectory.json and generation.json, which to_gym.py converts for the grader.
"""
import asyncio
import contextvars
import csv
import json
import os
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlsplit

from financeharness.providers import chat, gemini, load_profiles
from financeharness.research import run_research, save_trajectory
from financeharness.runtime import agent, recovery
from financeharness.runtime.config import load_runtime_config
from financeharness.tools.research import visit_fetch, visit_reader
from google.genai import types

sys.path.insert(0, str(Path(__file__).parent))  # -I leaves out the script's own folder
import responses_provider  # noqa: E402
from responses_provider import ResponsesProvider  # noqa: E402

STATUS = {"answer": "success", "timeout": "max_time", "max_rounds": "max_turns"}  # anything else: "error"
# Vals' agent's levels (model-library's defaults for these models, recorded in every request of Vals' agent runs).
EFFORT = {"gpt-5.6-luna": "max", "gemini-3.8-flash": "high"}
FIXES = ("sec_user_agent", "whole_page_reader")
# A declared name in place of a browser's, which SEC's fair-access policy asks for (the SEC suggests a name and a
# contact email); the same setting and default as FinanceHarness PR #8.
SEC_USER_AGENT = os.environ.get("FH_SEC_USER_AGENT") or "FinanceHarness research agent"


def profiles(kind: str, model: str, env=os.environ):
    """The backbone and the reader for one model. The reader is always the same model as the backbone."""
    builtin = load_profiles(env=env)
    if kind in ("gpt", "gemini"):
        # The built-in profile names itself as its reader, but a lookup by name would return the built-in model
        # (gpt-5.6, gemini-3.6-flash), so the reader is passed explicitly as the same overridden profile.
        # The level rides FinanceHarness's own extra_body, which its Chat Completions path (the page reader) sends
        # as reasoning_effort; the connectors for the model's turns read it from there too.
        backbone = builtin[kind].model_copy(update={"model": model, "extra_body": {"reasoning_effort": EFFORT[model]}})
        return backbone, backbone
    if kind == "local":
        url = env["LOCAL_BASE_URL"]
        backbone = builtin["qwen"].model_copy(update={"model": model, "base_url": url})
        reader = builtin["qwen-reader"].model_copy(update={"model": model, "base_url": url})
        return backbone, reader
    raise SystemExit(f"unknown kind {kind}")


def status(termination: str) -> str:
    return STATUS.get(termination, "error")


def add_usage(total: dict, usage) -> None:
    """Add one response's token counts into total: every whole-number field of the vendor's usage record (OpenAI's
    or Google's), nested fields as dotted names, so nothing is renamed or dropped before costing. Each call's own
    counts are also kept, in total["per_call"], because some prices depend on the size of the call (OpenAI charges
    GPT-5.6 Luna more for prompts over 272,000 tokens)."""
    def walk(name, value, call):
        if hasattr(value, "model_dump"):
            value = value.model_dump()
        if isinstance(value, dict):
            for key, item in value.items():
                walk(f"{name}.{key}" if name else key, item, call)
        elif isinstance(value, int) and not isinstance(value, bool):
            call[name] = value

    if usage is not None:
        call = {}
        walk("", usage, call)
        for name, value in call.items():
            total[name] = total.get(name, 0) + value
        total["calls"] = total.get("calls", 0) + 1
        total.setdefault("per_call", []).append(call)


def use_responses_interface(turn_usage: dict) -> None:
    """Send the model's turns and FinanceHarness's page reads through the Responses-interface connector."""
    def build(profile, client=None):
        provider = ResponsesProvider(profile, client)
        provider.on_usage = lambda usage: add_usage(turn_usage, usage)
        return provider

    agent.provider_for = build
    visit_reader.complete = responses_provider.complete


def timed(calls: list, started: float, call):
    """call, wrapped to append [seconds since the try started, seconds the call took] to calls."""
    async def wrapper(*args, **kwargs):
        begun = time.monotonic()
        try:
            return await call(*args, **kwargs)
        finally:
            calls.append([round(begun - started, 3), round(time.monotonic() - begun, 3)])
    return wrapper


def time_turns(calls: list, started: float) -> None:
    """Time every model turn, whichever provider the run uses."""
    build = agent.provider_for

    def build_timed(profile, client=None):
        provider = build(profile, client)
        provider.generate = timed(calls, started, provider.generate)
        return provider

    agent.provider_for = build_timed


def record_local_turn_usage(turn_usage: dict) -> None:
    """Record the token counts of the model's turns over Chat Completions (the local profile), which FinanceHarness
    does not keep."""
    complete = chat.complete

    async def complete_and_record(*args, **kwargs):
        response = await complete(*args, **kwargs)
        add_usage(turn_usage, getattr(response, "usage", None))
        return response

    chat.complete = complete_and_record


def watch_page_reads(errors: list, read_usage: dict, read_calls: list, started: float) -> list:
    """Record each page-reader error in errors (FinanceHarness then reports the page as inaccessible), each read's
    token counts in read_usage and its timing in read_calls, and return a list that gets one entry per page read cut
    off by the reader's output-token cap."""
    read, truncated = timed(read_calls, started, visit_reader.complete), []

    async def read_and_record(*args, **kwargs):
        try:
            response = await read(*args, **kwargs)
        except Exception as error:
            errors.append(f"page reader {type(error).__name__}: {str(error)[:1000]}")
            raise
        add_usage(read_usage, getattr(response, "usage", None))
        if response.choices and response.choices[0].finish_reason == "length":
            truncated.append(1)
        return response

    visit_reader.complete = read_and_record
    return truncated


def use_gemini_thinking_level(turn_usage: dict) -> None:
    """Build FinanceHarness's own Gemini connection, with the profile's level set on every request (its Gemini
    provider asks for thoughts but sets no level, which leaves Google's default, medium), recording token counts."""
    def build(profile, client=None):
        client = client or gemini._build_client(profile)
        models = client.aio.models
        generate = models.generate_content
        level = types.ThinkingLevel(profile.extra_body["reasoning_effort"].upper())

        async def generate_content(*, model, contents, config):
            config.thinking_config.thinking_level = level
            response = await generate(model=model, contents=contents, config=config)
            add_usage(turn_usage, getattr(response, "usage_metadata", None))
            return response

        models.generate_content = generate_content
        return gemini.GeminiProvider(profile, client)

    agent.provider_for = build


_fetching_from_sec = contextvars.ContextVar("fetching_from_sec", default=False)


class FetchHeaders(Mapping):
    """FinanceHarness's fetch headers, with SEC_USER_AGENT in place of its browser User-Agent while a sec.gov page
    is fetched. FinanceHarness's fetcher builds its HTTP client from these headers on every fetch."""

    def __init__(self, browser: Mapping):
        self.browser = browser

    def current(self) -> Mapping:
        return {**self.browser, "User-Agent": SEC_USER_AGENT} if _fetching_from_sec.get() else self.browser

    def __getitem__(self, key):
        return self.current()[key]

    def __iter__(self):
        return iter(self.current())

    def __len__(self):
        return len(self.current())


def is_sec(url: str) -> bool:
    host = urlsplit(url).hostname or ""
    return host == "sec.gov" or host.endswith(".sec.gov")


def use_sec_user_agent() -> None:
    """Fix sec_user_agent: sec.gov requests carry SEC_USER_AGENT; every other site still gets FinanceHarness's
    browser User-Agent. The flag is per task, so fetches running side by side don't see each other's."""
    if hasattr(visit_fetch, "_headers_for"):
        raise SystemExit("this FinanceHarness already declares a User-Agent to sec.gov; drop sec_user_agent")
    fetch = visit_fetch._fetch_once
    visit_fetch._FETCH_HEADERS = FetchHeaders(visit_fetch._FETCH_HEADERS)

    async def fetch_once(url, timeout):
        flag = _fetching_from_sec.set(is_sec(url))
        try:
            return await fetch(url, timeout)
        finally:
            _fetching_from_sec.reset(flag)

    visit_fetch._fetch_once = fetch_once


def use_whole_page_reader() -> None:
    """Fix whole_page_reader: the reader's cut, text[:_READER_CHAR_BUDGET], keeps the whole page. A page too long for
    the model fails the read, which FinanceHarness shows the model as a reader error."""
    if not hasattr(visit_reader, "_READER_CHAR_BUDGET"):
        raise SystemExit("this FinanceHarness sets the reader's page length in reader.max_chars; drop whole_page_reader")
    visit_reader._READER_CHAR_BUDGET = None


def load_question(index: int) -> tuple:
    """(question ID or None, question text) at index, from QUESTIONS_JSONL when set, else Vals' public.csv."""
    if os.environ.get("QUESTIONS_JSONL"):
        rows = [json.loads(line) for line in open(os.environ["QUESTIONS_JSONL"]) if line.strip()]
        return rows[index]["id"], rows[index]["question"]
    with open(os.environ["VALS_QUESTIONS"], newline="") as f:
        return None, [r["Question"] for r in csv.DictReader(f)][index]


async def main(kind: str, model: str, index: int, repeat: int, out: Path) -> None:
    question_id, question = load_question(index)
    config = load_runtime_config()
    assert config.limits.run_wall_clock_s == int(os.environ["MAX_RUN_DURATION_S"]), "time limit not applied"
    assert config.limits.max_rounds == int(os.environ["MAX_LLM_CALL_PER_RUN"]), "step limit not applied"
    backbone, reader = profiles(kind, model)
    fixes = [f for f in os.environ.get("FH_FIXES", "").split(",") if f]
    assert set(fixes) <= set(FIXES), f"unknown fix in FH_FIXES: {fixes}"
    if "sec_user_agent" in fixes:
        use_sec_user_agent()
    if "whole_page_reader" in fixes:
        use_whole_page_reader()
    started = time.monotonic()
    usage = {"turns": {}, "page_reads": {}}
    timing = {"turns": [], "page_reads": []}  # [seconds since start, seconds taken] per call
    if kind == "gpt":
        use_responses_interface(usage["turns"])
    if kind == "gemini":
        use_gemini_thinking_level(usage["turns"])
    if kind == "local":
        record_local_turn_usage(usage["turns"])
    time_turns(timing["turns"], started)
    errors = []
    truncated_reads = watch_page_reads(errors, usage["page_reads"], timing["page_reads"], started)

    def on_event(event: str, data: dict) -> None:
        if event == "error":
            errors.append(str(data.get("error"))[:1000])

    # FinanceHarness reports only "model call failed after recovery"; record each underlying error as well (without
    # changing how it is handled), so a setup fault such as a rejected request is never mistaken for a wrong answer.
    classify = recovery.classify_model_error

    def classify_and_record(error: Exception):
        action = classify(error)
        errors.append(f"{type(error).__name__} -> {action}: {str(error)[:1000]}")
        return action

    recovery.classify_model_error = classify_and_record

    task_id = f"q{index:02d}-r{repeat}"
    trajectory = await run_research(question, profile=backbone, reader_profile=reader, mode="research",
                                    config=config, on_event=on_event)
    save_trajectory(trajectory, out / task_id / "trajectory.json")
    generation = {"task_id": task_id, "question_id": question_id, "status": status(trajectory["termination"]), "data": trajectory["prediction"],
                  "model": model, "termination": trajectory["termination"], "rounds": trajectory["rounds"],
                  "elapsed_s": trajectory["elapsed_s"], "sources": len(trajectory["citations"]),
                  "truncated_page_reads": len(truncated_reads), "errors": errors, "fixes": fixes, "usage": usage,
                  "timing": timing}
    (out / task_id / "generation.json").write_text(json.dumps(generation, indent=1))


if __name__ == "__main__":
    kind, model, index, repeat, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5])
    asyncio.run(main(kind, model, index, repeat, out))
