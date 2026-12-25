"""Unit and end-to-end tests for verified-thinking."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import unittest
import urllib.error
import urllib.request

from verified_thinking.comparators import extract_answer
from verified_thinking.config import ProxyConfig, build_config, parse_model_and_mode
from verified_thinking.proxy import VerifiedThinkingServer


class ConfigTests(unittest.TestCase):
    def test_parse_model_suffix_and_ollama_tags(self) -> None:
        self.assertEqual(parse_model_and_mode("glm-5.4:fast"), ("glm-5.4", "fast"))
        self.assertEqual(parse_model_and_mode("glm-5.4:deep"), ("glm-5.4", "deep"))
        self.assertEqual(parse_model_and_mode("glm-5.4:verified"), ("glm-5.4", "verified"))
        # Preserve Ollama size tags
        self.assertEqual(parse_model_and_mode("gpt-oss:120b"), ("gpt-oss:120b", "deep"))
        self.assertEqual(parse_model_and_mode("gpt-oss:120b:verified"), ("gpt-oss:120b", "verified"))
        # Explicit thinking_level overrides suffix
        self.assertEqual(
            parse_model_and_mode("glm-5.4:fast", thinking_level="verified"),
            ("glm-5.4", "verified"),
        )
        with self.assertRaises(ValueError):
            parse_model_and_mode("glm-5.4", thinking_level="turbo")


class ComparatorTests(unittest.TestCase):
    def test_unfinished_always_abstains(self) -> None:
        ans = extract_answer(r"\boxed{42}", finish_reason="length", comparator="auto")
        self.assertIsNone(ans.canonical)
        self.assertEqual(ans.kind, "unfinished")

    def test_boxed_nested_braces_and_commas(self) -> None:
        ans = extract_answer(
            r"<think>scratch \boxed{99}</think>Therefore \boxed{1,234}.",
            finish_reason="stop",
            comparator="boxed",
        )
        self.assertEqual(ans.canonical, "1234")
        self.assertEqual(ans.kind, "boxed")

    def test_final_line(self) -> None:
        ans = extract_answer("Work...\nFINAL: 0042", finish_reason="stop", comparator="auto")
        self.assertEqual(ans.canonical, "42")
        self.assertEqual(ans.kind, "boxed")

    def test_json_canonicalization(self) -> None:
        a = extract_answer('```json\n{"b": 2, "a": 1}\n```', "stop", "auto")
        b = extract_answer('{"a":1,"b":2}', "stop", "auto")
        self.assertEqual(a.kind, "json")
        self.assertEqual(a.canonical, b.canonical)

    def test_choice_extraction(self) -> None:
        a = extract_answer("Reasoning summary.\nAnswer: (B)", "stop", "auto")
        b = extract_answer("b.", "stop", "choice")
        self.assertEqual(a.canonical, "B")
        self.assertEqual(b.canonical, "B")

    def test_prose_detected_in_auto(self) -> None:
        text = (
            "Here is an architectural overview of the two options.\n\n"
            "First, you can run the server locally and keep state separate."
        )
        ans = extract_answer(text, "stop", "auto")
        self.assertIsNone(ans.canonical)
        self.assertEqual(ans.kind, "prose")


class _MockUpstreamState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.requests: list[dict] = []
        self.responses: list[dict] = []


def _make_mock_upstream(state: _MockUpstreamState) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A003
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/v1/models":
                payload = {
                    "object": "list",
                    "data": [
                        {
                            "id": "Qwen4-35B-A3B",
                            "object": "model",
                            "capabilities": {"thinking_applicable": True},
                        },
                        {
                            "id": "tiny-nonthink",
                            "object": "model",
                            "capabilities": {"thinking_applicable": False},
                        },
                    ],
                }
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            with state.lock:
                state.requests.append(body)
                if state.responses:
                    reply = state.responses.pop(0)
                else:
                    reply = {
                        "id": "chatcmpl-default",
                        "object": "chat.completion",
                        "model": body["model"],
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": r"\boxed{7}"},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 50, "total_tokens": 60},
                    }
            raw = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    return ThreadingHTTPServer(("127.0.0.1", 0), Handler)


def _reply(content: str, finish: str = "stop", comp_tokens: int = 100) -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "Qwen4-35B-A3B",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish,
            }
        ],
        "usage": {
            "prompt_tokens": 20,
            "completion_tokens": comp_tokens,
            "total_tokens": 20 + comp_tokens,
        },
    }


class ProxyEndToEndTests(unittest.TestCase):
    def setUp(self) -> None:
        self.state = _MockUpstreamState()
        self.upstream = _make_mock_upstream(self.state)
        self.upstream_thread = threading.Thread(target=self.upstream.serve_forever, daemon=True)
        self.upstream_thread.start()
        up_port = self.upstream.server_address[1]

        config: ProxyConfig = build_config(
            upstream_url=f"http://127.0.0.1:{up_port}/v1",
            host="127.0.0.1",
            port=0,
        )
        self.proxy = VerifiedThinkingServer(("127.0.0.1", 0), config)
        self.proxy_thread = threading.Thread(target=self.proxy.serve_forever, daemon=True)
        self.proxy_thread.start()
        self.base = f"http://127.0.0.1:{self.proxy.server_address[1]}"

    def tearDown(self) -> None:
        self.proxy.shutdown()
        self.proxy.server_close()
        self.upstream.shutdown()
        self.upstream.server_close()

    def _post(self, payload: dict) -> tuple[int, dict, dict]:
        req = urllib.request.Request(
            f"{self.base}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, dict(resp.headers), json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, dict(exc.headers), json.loads(exc.read().decode("utf-8"))

    def test_models_expansion_respects_capabilities(self) -> None:
        with urllib.request.urlopen(f"{self.base}/v1/models", timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        ids = [m["id"] for m in data["data"]]
        self.assertIn("Qwen4-35B-A3B:fast", ids)
        self.assertIn("Qwen4-35B-A3B:deep", ids)
        self.assertIn("Qwen4-35B-A3B:verified", ids)
        self.assertIn("tiny-nonthink:fast", ids)
        self.assertNotIn("tiny-nonthink:verified", ids)

    def test_fast_and_deep_pass_through(self) -> None:
        self.state.responses = [_reply(r"\boxed{10}"), _reply(r"\boxed{20}")]
        st, hdrs, body = self._post(
            {"model": "Qwen4-35B-A3B:fast", "messages": [{"role": "user", "content": "hi"}]}
        )
        self.assertEqual(st, 200)
        self.assertEqual(hdrs.get("X-Verified-Thinking-Mode"), "fast")
        self.assertEqual(self.state.requests[0]["temperature"], 0.0)
        self.assertEqual(self.state.requests[0]["thinking_budget"], 512)
        self.assertEqual(body["verified_thinking"]["mode"], "fast")

        st2, hdrs2, _ = self._post(
            {
                "model": "Qwen4-35B-A3B",
                "thinking_level": "deep",
                "thinking_budget": 512,
                "messages": [{"role": "user", "content": "hard"}],
            }
        )
        self.assertEqual(st2, 200)
        self.assertEqual(hdrs2.get("X-Verified-Thinking-Mode"), "deep")
        self.assertEqual(self.state.requests[1]["temperature"], 0.6)
        self.assertEqual(self.state.requests[1]["thinking_budget"], 0)
        self.assertNotIn("thinking_level", self.state.requests[1])

    def test_verified_agrees_in_two_draws(self) -> None:
        self.state.responses = [_reply(r"\boxed{109}", comp_tokens=120), _reply(r"\boxed{109}", comp_tokens=130)]
        st, hdrs, body = self._post(
            {"model": "Qwen4-35B-A3B:verified", "seed": 100, "messages": [{"role": "user", "content": "q"}]}
        )
        self.assertEqual(st, 200)
        self.assertEqual(hdrs.get("X-Verified-Thinking-Status"), "agreed_2of2")
        self.assertEqual(body["verified_thinking"]["draws"], 2)
        self.assertEqual(body["verified_thinking"]["matched_answer"], "109")
        self.assertEqual(body["usage"]["completion_tokens"], 250)
        self.assertEqual(len(self.state.requests), 2)
        self.assertEqual(sorted(r["seed"] for r in self.state.requests), [100, 101])

    def test_verified_tiebreaker_third_draw(self) -> None:
        self.state.responses = [
            _reply(r"\boxed{99}", comp_tokens=100),
            _reply(r"\boxed{109}", comp_tokens=110),
            _reply(r"\boxed{109}", comp_tokens=90),
        ]
        st, hdrs, body = self._post(
            {"model": "Qwen4-35B-A3B:verified", "messages": [{"role": "user", "content": "q"}]}
        )
        self.assertEqual(st, 200)
        self.assertEqual(hdrs.get("X-Verified-Thinking-Status"), "agreed_2of3")
        self.assertEqual(body["verified_thinking"]["draws"], 3)
        self.assertEqual(body["verified_thinking"]["matched_answer"], "109")
        self.assertEqual(body["choices"][0]["message"]["content"], r"\boxed{109}")
        self.assertEqual(body["usage"]["completion_tokens"], 300)

    def test_verified_abstain_http_422(self) -> None:
        self.state.responses = [
            _reply(r"\boxed{1}"),
            _reply(r"\boxed{2}"),
            _reply(r"\boxed{3}"),
        ]
        st, hdrs, body = self._post(
            {
                "model": "Qwen4-35B-A3B:verified",
                "verified_abstain_policy": "http_422",
                "messages": [{"role": "user", "content": "q"}],
            }
        )
        self.assertEqual(st, 422)
        self.assertEqual(hdrs.get("X-Verified-Thinking-Status"), "abstained")
        self.assertEqual(body["verified_thinking"]["draws"], 3)

    def test_verified_downgrades_open_prose(self) -> None:
        prose = "First paragraph explaining design tradeoffs.\n\nSecond paragraph with next steps."
        self.state.responses = [_reply(prose), _reply(prose + " Extra sentence.")]
        st, hdrs, body = self._post(
            {"model": "Qwen4-35B-A3B:verified", "messages": [{"role": "user", "content": "write essay"}]}
        )
        self.assertEqual(st, 200)
        self.assertEqual(hdrs.get("X-Verified-Thinking-Status"), "downgraded_prose")
        self.assertEqual(body["verified_thinking"]["draws"], 2)

    def test_verified_sse_synthesis(self) -> None:
        self.state.responses = [_reply('{"ok": true}'), _reply('{"ok":true}')]
        req = urllib.request.Request(
            f"{self.base}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "Qwen4-35B-A3B:verified",
                    "stream": True,
                    "messages": [{"role": "user", "content": "json"}],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read().decode("utf-8")
            self.assertEqual(resp.headers.get("X-Verified-Thinking-Status"), "agreed_2of2")
            self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
            self.assertIn('"agreed_2of2"', raw)
            self.assertIn("data: [DONE]", raw)


if __name__ == "__main__":
    unittest.main()
