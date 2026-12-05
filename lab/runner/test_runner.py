"""Offline tests for the FinanceHarness runner (no model or network calls). Run with FinanceHarness's interpreter:

  $FH_PYTHON -I -m unittest discover -s lab/runner -p test_runner.py
"""
import asyncio
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import fh_one  # noqa: E402
import responses_provider  # noqa: E402
import run_financeharness  # noqa: E402

from financeharness.runtime import agent  # noqa: E402
from financeharness.runtime.config import load_runtime_config  # noqa: E402
from financeharness.tools.research import visit_fetch, visit_reader  # noqa: E402
from openai.types.responses import (  # noqa: E402
    ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText, ResponseReasoningItem, ResponseUsage)


class ProfileTests(unittest.TestCase):
    def test_cloud_models_read_their_own_pages(self):
        for kind, model in (("gpt", "gpt-5.6-luna"), ("gemini", "gemini-3.8-flash")):
            backbone, reader = fh_one.profiles(kind, model, env={})
            self.assertEqual((backbone.model, reader.model), (model, model))
        self.assertEqual(fh_one.profiles("gpt", "gpt-5.6-luna", env={})[0].adapter, "openai")
        self.assertEqual(fh_one.profiles("gemini", "gemini-3.8-flash", env={})[0].provider, "gemini")

    def test_cloud_models_get_vals_reasoning_levels_for_turns_and_page_reads(self):
        from financeharness.providers import build_create_kwargs
        for kind, model, level in (("gpt", "gpt-5.6-luna", "max"), ("gemini", "gemini-3.8-flash", "high")):
            reader = fh_one.profiles(kind, model, env={})[1]
            sent = build_create_kwargs(reader, [{"role": "user", "content": "page text"}])  # FinanceHarness's reader path
            self.assertEqual(sent["extra_body"], {"reasoning_effort": level})
        with self.assertRaises(KeyError):  # a model without a recorded Vals level is refused, not run at a default
            fh_one.profiles("gpt", "gpt-5.6", env={})

    def test_gemini_turns_carry_the_thinking_level(self):
        from google.genai import types
        sent = []

        async def generate_content(*, model, contents, config):
            sent.append(config.thinking_config)
            part = types.Part(text="ok")
            return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]),
                                                               finish_reason="STOP")],
                                   usage_metadata=types.GenerateContentResponseUsageMetadata(
                                       prompt_token_count=100, candidates_token_count=7, thoughts_token_count=40))

        client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))
        original, usage = agent.provider_for, {}
        try:
            fh_one.use_gemini_thinking_level(usage)
            profile = fh_one.profiles("gemini", "gemini-3.8-flash", env={})[0]
            turn = asyncio.run(agent.provider_for(profile, client).generate([{"role": "user", "content": "Q?"}]))
        finally:
            agent.provider_for = original
        self.assertEqual(turn.content, "ok")
        self.assertEqual(sent[0].thinking_level, types.ThinkingLevel.HIGH)
        self.assertTrue(sent[0].include_thoughts)  # FinanceHarness's own setting is kept
        self.assertEqual((usage["calls"], usage["prompt_token_count"], usage["thoughts_token_count"]), (1, 100, 40))

    def test_local_model_reads_its_own_pages_on_our_server(self):
        url = "http://127.0.0.1:23456/v1"
        backbone, reader = fh_one.profiles("local", "qwen3.8-27b", env={"LOCAL_BASE_URL": url})
        self.assertEqual((backbone.model, backbone.base_url), ("qwen3.8-27b", url))
        self.assertEqual((reader.model, reader.base_url), ("qwen3.8-27b", url))
        self.assertEqual(backbone.adapter, "qwen")  # FinanceHarness's thinking-on open-weight settings
        self.assertEqual(reader.extra_body["chat_template_kwargs"], {"enable_thinking": False})  # its reader settings
        self.assertEqual(reader.role, "reader")


class LimitTests(unittest.TestCase):
    def test_vals_limits_reach_financeharness(self):
        keys = Path(tempfile.mkdtemp()) / "keys.env"
        keys.write_text("OPENAI_API_KEY='sk-test'\nexport GEMINI_API_KEY=g-test\n")
        env = run_financeharness.environment("gpt", keys)
        config = load_runtime_config(env=env)
        self.assertEqual(config.limits.run_wall_clock_s, 7200)
        self.assertEqual(config.limits.max_rounds, 1000000)
        self.assertEqual(env["OPENAI_API_KEY"], "sk-test")
        self.assertEqual(run_financeharness.environment("gemini", keys)["GEMINI_API_KEY"], "g-test")
        keys.write_text("GEMINI_API_KEY=g-test\n")
        with self.assertRaises(KeyError):  # a missing key stops the run before any try starts
            run_financeharness.environment("gpt", keys)

    def test_question_selection(self):
        self.assertEqual(run_financeharness.question_list(""), list(range(27)))
        self.assertEqual(run_financeharness.question_list("2"), [0, 1])
        self.assertEqual(run_financeharness.question_list("0,3,24"), [0, 3, 24])
        for bad in ("3,3", "0,27"):
            with self.assertRaises(AssertionError):
                run_financeharness.question_list(bad)

    def test_terminations_map_to_vals_statuses(self):
        self.assertEqual([fh_one.status(t) for t in ("answer", "timeout", "max_rounds", "error", "length")],
                         ["success", "max_time", "max_turns", "error", "error"])


def reasoning(i):
    return ResponseReasoningItem(id=f"rs_{i}", type="reasoning", summary=[], encrypted_content=f"secret-{i}")


def call(i, name="calculator", arguments='{"expression": "2+2"}'):
    return ResponseFunctionToolCall(id=f"fc_{i}", type="function_call", call_id=f"call_{i}", name=name,
                                    arguments=arguments, status="completed")


def message(text):
    return ResponseOutputMessage(id="msg_1", type="message", role="assistant", status="completed",
                                 content=[ResponseOutputText(type="output_text", text=text, annotations=[])])


def response(*output, status="completed", incomplete=None, usage=None):
    return SimpleNamespace(output=list(output), status=status, usage=usage,
                           incomplete_details=SimpleNamespace(reason=incomplete) if incomplete else None)


def usage(input_tokens, output_tokens, reasoning_tokens):
    return ResponseUsage(input_tokens=input_tokens, output_tokens=output_tokens,
                         total_tokens=input_tokens + output_tokens,
                         input_tokens_details={"cached_tokens": 0, "cache_write_tokens": 0},
                         output_tokens_details={"reasoning_tokens": reasoning_tokens})


class FakeClient:
    """Records each request and replies with the next canned response."""

    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []
        self.responses = self

    async def create(self, **request):
        self.requests.append(request)
        return self.replies.pop(0)


TOOLS = [{"type": "function", "function": {"name": "calculator", "description": "Evaluate arithmetic.",
                                           "parameters": {"type": "object", "properties": {}}}}]


class ResponsesConnectorTests(unittest.TestCase):
    def provider(self, *replies):
        profile = fh_one.profiles("gpt", "gpt-5.6-luna", env={})[0]
        client = FakeClient(*replies)
        return responses_provider.ResponsesProvider(profile, client), client

    def test_request_matches_financeharness_gpt_settings(self):
        provider, client = self.provider(response(message("Done.")))
        history = [{"role": "system", "content": "You are an analyst."}, {"role": "user", "content": "Q?"}]
        asyncio.run(provider.generate(history, tools=TOOLS, max_tokens=16384))
        request = client.requests[0]
        self.assertEqual(request["model"], "gpt-5.6-luna")
        self.assertEqual(request["instructions"], "You are an analyst.")
        self.assertEqual(request["input"], [{"role": "user", "content": "Q?"}])
        self.assertEqual(request["max_output_tokens"], 16384)
        self.assertEqual((request["store"], request["include"]), (False, ["reasoning.encrypted_content"]))
        self.assertEqual(request["tools"][0]["name"], "calculator")
        self.assertNotIn("temperature", request)  # FinanceHarness's openai adapter drops it too
        self.assertEqual(request["reasoning"], {"effort": "max"})  # Vals' level for Luna

    def test_tool_turn_round_trips_reasoning_to_the_next_request(self):
        provider, client = self.provider(response(reasoning(1), call(1)), response(reasoning(2), message("4")))
        history = [{"role": "user", "content": "2+2?"}]
        turn = asyncio.run(provider.generate(history, tools=TOOLS))
        self.assertEqual(turn.finish_reason, "tool_calls")
        self.assertEqual([(c.id, c.name) for c in turn.tool_calls], [("call_1", "calculator")])
        history += [turn.to_message(), {"role": "tool", "tool_call_id": "call_1", "content": "4"}]
        final = asyncio.run(provider.generate(history, tools=TOOLS))
        self.assertEqual((final.content, final.finish_reason), ("4", "stop"))
        sent = client.requests[1]["input"]
        self.assertEqual([x.get("type") for x in sent], [None, "reasoning", "function_call", "function_call_output"])
        self.assertEqual(sent[1]["encrypted_content"], "secret-1")
        self.assertEqual(sent[3], {"type": "function_call_output", "call_id": "call_1", "output": "4"})

    def test_plain_assistant_turns_are_rebuilt(self):
        history = [{"role": "assistant", "content": "Draft.", "tool_calls": [
            {"id": "call_9", "type": "function", "function": {"name": "calculator", "arguments": "{}"}}]}]
        self.assertEqual(responses_provider.to_input(history)[1], [
            {"role": "assistant", "content": "Draft."},
            {"type": "function_call", "call_id": "call_9", "name": "calculator", "arguments": "{}"}])

    def test_finish_reasons_drive_financeharness_recovery(self):
        turn = responses_provider.turn_from_response
        self.assertEqual(turn(response(reasoning(1), status="incomplete", incomplete="max_output_tokens"))
                         .finish_reason, "length")
        self.assertEqual(turn(response(message(""), status="completed")).finish_reason, "error")
        self.assertEqual(turn(response(message("x"), status="incomplete", incomplete="content_filter"))
                         .finish_reason, "error")

    def test_gpt_runs_use_the_connector_for_turns_and_page_reads(self):
        original = agent.provider_for, visit_reader.complete
        try:
            fh_one.use_responses_interface({})
            profile = fh_one.profiles("gpt", "gpt-5.6-luna", env={})[0]
            self.assertIsInstance(agent.provider_for(profile), responses_provider.ResponsesProvider)
            self.assertIs(visit_reader.complete, responses_provider.complete)
        finally:
            agent.provider_for, visit_reader.complete = original

    def test_page_reader_gets_the_text_at_lunas_level(self):
        profile = fh_one.profiles("gpt", "gpt-5.6-luna", env={})[1]
        client = FakeClient(response(reasoning(1), message('{"facts": "revenue $4.2B"}')))
        reply = asyncio.run(responses_provider.complete(
            profile, [{"role": "system", "content": "Extract."}, {"role": "user", "content": "page"}],
            max_tokens=8192, client=client))
        self.assertEqual(reply.choices[0].message.content, '{"facts": "revenue $4.2B"}')
        self.assertEqual(client.requests[0]["reasoning"], {"effort": "max"})
        self.assertEqual(client.requests[0]["max_output_tokens"], 8192)
        self.assertNotIn("tools", client.requests[0])

    def test_page_read_failures_are_recorded(self):
        replies = [SimpleNamespace(choices=[SimpleNamespace(finish_reason="length")]), RuntimeError("401 bad key")]

        async def read(*args, **kwargs):
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply

        original = visit_reader.complete
        try:
            visit_reader.complete = read
            errors = []
            truncated = fh_one.watch_page_reads(errors, {}, [], 0.0)
            asyncio.run(visit_reader.complete())
            with self.assertRaises(RuntimeError):  # still raised, so FinanceHarness handles it as before
                asyncio.run(visit_reader.complete())
        finally:
            visit_reader.complete = original
        self.assertEqual(len(truncated), 1)
        self.assertEqual(errors, ["page reader RuntimeError: 401 bad key"])


class TokenCountTests(unittest.TestCase):
    def test_turns_and_page_reads_are_counted_separately(self):
        original = agent.provider_for, visit_reader.complete
        counts = {"turns": {}, "page_reads": {}}
        try:
            fh_one.use_responses_interface(counts["turns"])
            fh_one.watch_page_reads([], counts["page_reads"], [], 0.0)
            backbone, reader = fh_one.profiles("gpt", "gpt-5.6-luna", env={})
            turns = FakeClient(response(reasoning(1), call(1), usage=usage(1000, 300, 250)),
                               response(message("4"), usage=usage(1400, 20, 0)))
            provider = agent.provider_for(backbone, turns)
            for _ in range(2):
                asyncio.run(provider.generate([{"role": "user", "content": "2+2?"}], tools=TOOLS))
            page = FakeClient(response(message('{"summary": "x"}'), usage=usage(60000, 900, 800)))
            asyncio.run(visit_reader.complete(reader, [{"role": "user", "content": "page"}], client=page))
        finally:
            agent.provider_for, visit_reader.complete = original
        self.assertEqual({k: counts["turns"][k] for k in ("calls", "input_tokens", "output_tokens",
                                                          "output_tokens_details.reasoning_tokens")},
                         {"calls": 2, "input_tokens": 2400, "output_tokens": 320,
                          "output_tokens_details.reasoning_tokens": 250})
        self.assertEqual((counts["page_reads"]["calls"], counts["page_reads"]["input_tokens"]), (1, 60000))
        # each call's own counts are kept too, for prices that depend on the size of a call
        self.assertEqual([c["input_tokens"] for c in counts["turns"]["per_call"]], [1000, 1400])
        self.assertEqual(counts["page_reads"]["per_call"][0]["output_tokens_details.reasoning_tokens"], 800)


# FinanceHarness PR #8 adds both fixes; on a FinanceHarness that has them, the runner's versions are refused.
HAS_PR8_FIXES = hasattr(visit_fetch, "_headers_for")


class FixTests(unittest.TestCase):
    @unittest.skipIf(HAS_PR8_FIXES, "this FinanceHarness declares its own sec.gov User-Agent")
    def test_sec_user_agent_goes_only_to_sec_gov(self):
        import httpx
        seen = {}

        async def fetch_once(url, timeout):  # stands in for FinanceHarness's: builds its client from the headers
            await asyncio.sleep(0)  # lets the side-by-side fetches interleave
            seen[url] = httpx.AsyncClient(headers=visit_fetch._FETCH_HEADERS).headers["User-Agent"]

        original = visit_fetch._fetch_once, visit_fetch._FETCH_HEADERS
        browser = visit_fetch._FETCH_HEADERS["User-Agent"]
        urls = ["https://www.sec.gov/Archives/edgar/data/1647088/wsc-20241231.htm",
                "https://efts.sec.gov/LATEST/search-index?q=WillScot", "https://www.fool.com/earnings/",
                "https://notsec.gov.example.com/a"]
        try:
            visit_fetch._fetch_once = fetch_once
            fh_one.use_sec_user_agent()

            async def all_at_once():
                await asyncio.gather(*(visit_fetch._fetch_once(u, 5) for u in urls))

            asyncio.run(all_at_once())
        finally:
            visit_fetch._fetch_once, visit_fetch._FETCH_HEADERS = original
        self.assertEqual([seen[u] for u in urls], [fh_one.SEC_USER_AGENT, fh_one.SEC_USER_AGENT, browser, browser])
        self.assertEqual(visit_fetch._FETCH_HEADERS["User-Agent"], browser)  # restored for the other tests

    @unittest.skipIf(HAS_PR8_FIXES, "this FinanceHarness sets the page length in reader.max_chars")
    def test_whole_page_reader_sees_past_24000_characters(self):
        config = load_runtime_config(env={})
        reader = fh_one.profiles("gpt", "gpt-5.6-luna", env={})[1]
        page = "Cover page. " * 3000 + "Note 18: Adjusted EBITDA reconciliation"  # the note starts at 36,000
        sent = []

        async def read(profile, messages, **kwargs):
            sent.append(messages[-1]["content"])
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"summary": "x"}'),
                                                            finish_reason="stop")])

        original = visit_reader.complete, visit_reader._READER_CHAR_BUDGET
        try:
            visit_reader.complete = read
            for fixed in (False, True):
                if fixed:
                    fh_one.use_whole_page_reader()
                asyncio.run(visit_reader.read_page(reader, page, goal="reconciliation", client=None, config=config))
        finally:
            visit_reader.complete, visit_reader._READER_CHAR_BUDGET = original
        self.assertNotIn("Note 18", sent[0])  # FinanceHarness as is: first 24,000 characters only
        self.assertIn("Note 18", sent[1])

    def test_fixes_already_in_financeharness_are_refused(self):
        if HAS_PR8_FIXES:
            for fix in (fh_one.use_sec_user_agent, fh_one.use_whole_page_reader):
                with self.assertRaises(SystemExit):
                    fix()
            return

        def headers_for(url):  # what FinanceHarness PR #8 adds to visit_fetch
            return {}

        budget = visit_reader._READER_CHAR_BUDGET
        try:
            visit_fetch._headers_for = headers_for
            del visit_reader._READER_CHAR_BUDGET  # PR #8 moves it to reader.max_chars
            with self.assertRaises(SystemExit):
                fh_one.use_sec_user_agent()
            with self.assertRaises(SystemExit):
                fh_one.use_whole_page_reader()
        finally:
            del visit_fetch._headers_for
            visit_reader._READER_CHAR_BUDGET = budget


if __name__ == "__main__":
    unittest.main()
