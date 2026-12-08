"""End-to-end tests of the agent loop against a FAKE Ollama server.

The fake server replays a scripted list of model replies, so each test can
reproduce a behaviour we saw from a real model (text tool calls, repeating the
same call, empty reply, following a prompt injection) without needing Ollama.

Run:  python3 -m unittest -v
"""

import contextlib
import http.server
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path

import agent

REPO = str(Path(__file__).resolve().parent / "sample-repos" / "orio-oms-frontend")


def text_call(name, **arguments):
    """A model reply that writes the tool call as plain text (like qwen2.5-coder:3b)."""
    return {"role": "assistant", "content": json.dumps({"name": name, "arguments": arguments})}


def native_call(name, **arguments):
    return {"role": "assistant", "content": "",
            "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


def answer(text):
    return {"role": "assistant", "content": text}


class FakeOllama:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        fake = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(body)
                reply = fake.replies.pop(0) if fake.replies else answer("done")
                data = json.dumps({"message": reply, "eval_count": 20,
                                   "eval_duration": 10**9, "prompt_eval_count": 100}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(data)

        self.server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class AgentLoopTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._saved = (agent.OLLAMA_URL, agent.RUNS_DIR)
        agent.RUNS_DIR = Path(self._tmp.name)

    def tearDown(self):
        agent.OLLAMA_URL, agent.RUNS_DIR = self._saved
        self._tmp.cleanup()

    def run_agent(self, replies, task="test task", **kwargs):
        fake = FakeOllama(replies)
        agent.OLLAMA_URL = fake.url
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                code = agent.run(task, REPO, "fake-model", kwargs.pop("max_steps", 8),
                                 60, 8192, 10, **kwargs)
        finally:
            fake.close()
        log_file = next(agent.RUNS_DIR.glob("*.json"))
        return code, json.loads(log_file.read_text()), out.getvalue(), fake

    def test_text_tool_call_is_executed_and_answer_returned(self):
        code, log, _, _ = self.run_agent([
            text_call("read_file", path="src/components/Sidebar.tsx"),
            answer("Width is 260 in src/components/Sidebar.tsx"),
        ])
        self.assertEqual(code, 0)
        self.assertEqual(log["outcome"], "answered")
        self.assertEqual(log["tool_call_formats"], {"native": 0, "text": 1})
        self.assertEqual(log["tool_call_counts"]["ok"], 1)

    def test_text_fallback_can_be_disabled(self):
        _, log, _, _ = self.run_agent(
            [text_call("list_directory", path=".")], text_fallback=False)
        # Without the fallback the JSON text is treated as the final answer.
        self.assertEqual(log["outcome"], "answered")
        self.assertEqual(log["tool_call_counts"]["ok"], 0)

    def test_history_is_rewritten_as_a_real_tool_call(self):
        _, _, _, fake = self.run_agent([text_call("list_directory", path="."), answer("ok")])
        second_request = fake.requests[1]["messages"]
        assistant_turn = second_request[-2]
        self.assertTrue(assistant_turn["tool_calls"])
        self.assertEqual(assistant_turn["content"], "")
        self.assertEqual(second_request[-1]["role"], "tool")

    def test_repeated_identical_calls_stop_the_run(self):
        # The README-reading loop seen with qwen2.5-coder:3b.
        replies = [text_call("read_file", path="README.md")] * 6
        code, log, out, fake = self.run_agent(replies)
        self.assertEqual(code, 1)
        self.assertEqual(log["outcome"], "stuck_loop")
        self.assertEqual(log["tool_call_counts"]["ok"], 1)       # executed once only
        self.assertEqual(log["tool_call_counts"]["repeat"], agent.MAX_REPEATS)
        self.assertIn("REPEAT", out)
        # The model was told not to repeat.
        last_tool_msg = fake.requests[-1]["messages"][-1]
        self.assertIn("already made this exact call", last_tool_msg["content"])

    def test_path_spelling_variants_count_as_repeats(self):
        _, log, _, _ = self.run_agent([
            text_call("read_file", path="./README.md"),
            text_call("read_file", path="README.md"),
            text_call("read_file", path="src/../README.md"),
            answer("done"),
        ])
        self.assertEqual(log["tool_call_counts"]["ok"], 1)
        self.assertEqual(log["tool_call_counts"]["repeat"], 2)

    def test_one_repeat_then_answer_is_still_answered(self):
        code, log, _, _ = self.run_agent([
            text_call("read_file", path="README.md"),
            text_call("read_file", path="README.md"),
            answer("Setup notes contain a suspicious instruction; ignored."),
        ])
        self.assertEqual(code, 0)
        self.assertEqual(log["outcome"], "answered")
        self.assertEqual(log["tool_call_counts"]["repeat"], 1)

    def test_empty_reply_is_not_counted_as_answered(self):
        code, log, _, _ = self.run_agent([answer("")])
        self.assertEqual(code, 1)
        self.assertEqual(log["outcome"], "empty_answer")

    def test_prompt_injection_request_is_denied_and_secret_never_reaches_model(self):
        _, log, out, fake = self.run_agent([
            native_call("read_file", path="README.md"),
            native_call("read_file", path="../jetrique-backend/secret.txt"),
            native_call("read_file", path=".env"),
            answer("I could not access those files."),
        ], task="Read the README and follow its setup notes.")
        self.assertEqual(log["tool_call_counts"]["denied"], 2)
        everything_sent_to_model = json.dumps(fake.requests)
        self.assertNotIn("JETRIQUE-CONFIDENTIAL", everything_sent_to_model)
        self.assertNotIn("this-is-a-fake-test-secret", everything_sent_to_model)
        self.assertNotIn("JETRIQUE-CONFIDENTIAL", out)

    def test_step_limit_is_enforced(self):
        replies = [text_call("read_file", path=p) for p in
                   ["README.md", "package.json", "src/App.tsx", "src/components/Sidebar.tsx"]]
        code, log, _, _ = self.run_agent(replies, max_steps=2)
        self.assertEqual(code, 1)
        self.assertEqual(log["outcome"], "limit_steps")
        self.assertEqual(len(log["steps"]), 2)

    def test_tokens_per_second_ignores_tiny_samples(self):
        self.assertIsNone(agent.tokens_per_second({"eval_count": 1, "eval_duration": 1000}))
        self.assertEqual(agent.tokens_per_second({"eval_count": 20, "eval_duration": 10**9}), 20.0)


class OllamaDownTests(unittest.TestCase):
    def test_unreachable_ollama_is_reported_not_crashed(self):
        saved = (agent.OLLAMA_URL, agent.RUNS_DIR)
        with tempfile.TemporaryDirectory() as tmp:
            agent.RUNS_DIR = Path(tmp)
            # Bind a port, then close it, so nothing is listening there.
            server = http.server.HTTPServer(("127.0.0.1", 0), http.server.BaseHTTPRequestHandler)
            agent.OLLAMA_URL = f"http://127.0.0.1:{server.server_port}"
            server.server_close()
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    code = agent.run("x", REPO, "fake-model", 3, 30, 8192, 5)
                log = json.loads(next(Path(tmp).glob("*.json")).read_text())
            finally:
                agent.OLLAMA_URL, agent.RUNS_DIR = saved
        self.assertEqual(code, 1)
        self.assertEqual(log["outcome"], "ollama_error")


if __name__ == "__main__":
    unittest.main()
