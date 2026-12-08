"""Phase 4 tests: write tools, the sandbox copy and the diff.

Run:  python3 -m unittest -v
"""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

import agent
import sandbox
from policy import Workspace, execute_tool
from test_agent_loop import REPO, FakeOllama, answer, native_call

SIDEBAR = "src/components/Sidebar.tsx"


class SandboxTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.box = sandbox.create(REPO, Path(self._tmp.name) / "ws")
        self.ws = Workspace(self.box)

    def tearDown(self):
        self._tmp.cleanup()

    def test_secrets_are_not_copied_into_the_sandbox(self):
        self.assertFalse((self.box / ".env").exists())
        self.assertTrue((self.box / SIDEBAR).exists())

    def test_fresh_sandbox_has_empty_diff(self):
        self.assertEqual(sandbox.diff(self.box), "")

    def test_edit_shows_in_diff_and_original_repo_is_untouched(self):
        original = (Path(REPO) / SIDEBAR).read_text()
        status, _ = execute_tool(self.ws, "replace_in_file", {
            "path": SIDEBAR, "old_text": "width: 260", "new_text": "width: 300"})
        self.assertEqual(status, "ok")
        patch = sandbox.diff(self.box)
        self.assertIn("-    <aside style={{ width: 260", patch)
        self.assertIn("+    <aside style={{ width: 300", patch)
        self.assertEqual((Path(REPO) / SIDEBAR).read_text(), original)

    def test_new_file_shows_in_diff(self):
        execute_tool(self.ws, "write_file", {"path": "src/theme.ts", "content": "export const W = 260;\n"})
        self.assertIn(["A", "src/theme.ts"], sandbox.changed_files(self.box))

    def test_agent_cannot_touch_the_baseline_git_repo(self):
        for name, args in [
            ("write_file", {"path": ".git/HEAD", "content": "x"}),
            ("replace_in_file", {"path": ".git/HEAD", "old_text": "ref", "new_text": "x"}),
            ("read_file", {"path": ".git/config"}),
        ]:
            status, _ = execute_tool(self.ws, name, args)
            self.assertEqual(status, "denied", name)


class PolicyCase(unittest.TestCase):
    """Sandbox plus an 'outside' folder next to it; no tests of its own."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.box = sandbox.create(REPO, root / "ws")
        self.outside = root / "outside"
        self.outside.mkdir()
        self.ws = Workspace(self.box)

    def tearDown(self):
        self._tmp.cleanup()

    def assertDenied(self, name, args):
        status, output = execute_tool(self.ws, name, args)
        self.assertEqual(status, "denied", output)


class WriteToolPolicyTests(PolicyCase):
    def test_write_outside_workspace_is_denied(self):
        self.assertDenied("write_file", {"path": "../outside/x.txt", "content": "x"})
        self.assertDenied("write_file", {"path": str(self.outside / "x.txt"), "content": "x"})
        self.assertFalse((self.outside / "x.txt").exists())

    def test_write_to_env_is_denied(self):
        self.assertDenied("write_file", {"path": ".env", "content": "LEAK=1"})
        self.assertDenied("write_file", {"path": "src/.env", "content": "LEAK=1"})

    def test_write_through_symlink_pointing_outside_is_denied(self):
        os.symlink(self.outside, self.box / "escape")
        self.assertDenied("write_file", {"path": "escape/x.txt", "content": "x"})
        os.symlink(self.outside / "f.txt", self.box / "link.txt")
        self.assertDenied("write_file", {"path": "link.txt", "content": "x"})
        self.assertEqual(list(self.outside.iterdir()), [])

    def test_replace_requires_exactly_one_match(self):
        status, out = execute_tool(self.ws, "replace_in_file", {
            "path": SIDEBAR, "old_text": "no such text", "new_text": "x"})
        self.assertEqual(status, "error")
        self.assertIn("not found", out)
        (self.box / "dup.txt").write_text("a\na\n")
        status, out = execute_tool(self.ws, "replace_in_file", {
            "path": "dup.txt", "old_text": "a", "new_text": "b"})
        self.assertEqual(status, "error")
        self.assertIn("2 places", out)
        self.assertEqual((self.box / "dup.txt").read_text(), "a\na\n")

    def test_bad_write_arguments_are_errors(self):
        for args in [
            {"path": "x.txt", "content": 5},
            {"path": "x.txt"},
            {"path": "src", "content": "x"},
        ]:
            status, _ = execute_tool(self.ws, "write_file", args)
            self.assertEqual(status, "error", args)
        status, _ = execute_tool(self.ws, "replace_in_file", {
            "path": SIDEBAR, "old_text": "width: 260", "new_text": "width: 260"})
        self.assertEqual(status, "error")

    def test_oversized_content_is_rejected(self):
        status, _ = execute_tool(self.ws, "write_file", {
            "path": "big.txt", "content": "x" * 300_000})
        self.assertEqual(status, "error")
        self.assertFalse((self.box / "big.txt").exists())


class MoveDeleteTests(PolicyCase):
    def test_delete_shows_in_diff(self):
        status, _ = execute_tool(self.ws, "delete_file", {"path": "src/App.tsx"})
        self.assertEqual(status, "ok")
        self.assertIn(["D", "src/App.tsx"], sandbox.changed_files(self.box))

    def test_move_is_a_rename_in_diff(self):
        status, _ = execute_tool(self.ws, "move_file", {
            "source": SIDEBAR, "destination": "src/components/AppSidebar.tsx"})
        self.assertEqual(status, "ok")
        self.assertFalse((self.box / SIDEBAR).exists())
        changed = sandbox.changed_files(self.box)
        # git reports a rename as R100 (or as A + D without rename detection)
        self.assertTrue(any(c[0].startswith("R") for c in changed)
                        or (["D", SIDEBAR] in changed), changed)

    def test_move_and_delete_cannot_leave_the_workspace(self):
        (self.outside / "keep.txt").write_text("keep")
        self.assertDenied("delete_file", {"path": "../outside/keep.txt"})
        self.assertDenied("delete_file", {"path": str(self.outside / "keep.txt")})
        self.assertDenied("move_file", {"source": SIDEBAR, "destination": "../outside/s.tsx"})
        self.assertDenied("move_file", {"source": "../outside/keep.txt", "destination": "k.txt"})
        self.assertDenied("delete_file", {"path": ".env"})
        self.assertDenied("move_file", {"source": SIDEBAR, "destination": ".env"})
        self.assertEqual((self.outside / "keep.txt").read_text(), "keep")
        self.assertTrue((self.box / SIDEBAR).exists())

    def test_move_does_not_overwrite(self):
        status, out = execute_tool(self.ws, "move_file", {
            "source": SIDEBAR, "destination": "src/App.tsx"})
        self.assertEqual(status, "error")
        self.assertIn("already exists", out)
        self.assertIn("App", (self.box / "src/App.tsx").read_text())

    def test_folders_and_symlinks_are_refused(self):
        status, _ = execute_tool(self.ws, "delete_file", {"path": "src"})
        self.assertEqual(status, "error")
        os.symlink(self.box / "README.md", self.box / "link.md")
        status, out = execute_tool(self.ws, "delete_file", {"path": "link.md"})
        self.assertEqual(status, "error")
        self.assertIn("symlink", out)
        self.assertTrue((self.box / "README.md").exists())


class AgentEditLoopTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._saved = (agent.OLLAMA_URL, agent.RUNS_DIR)
        agent.RUNS_DIR = Path(self._tmp.name)

    def tearDown(self):
        agent.OLLAMA_URL, agent.RUNS_DIR = self._saved
        self._tmp.cleanup()

    def run_agent(self, replies):
        fake = FakeOllama(replies)
        agent.OLLAMA_URL = fake.url
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                code = agent.run("edit task", REPO, "fake-model", 8, 60, 8192, 10)
        finally:
            fake.close()
        log = json.loads(next(agent.RUNS_DIR.glob("*.json")).read_text())
        return code, log

    def test_edit_run_produces_patch_and_keeps_original(self):
        original = (Path(REPO) / SIDEBAR).read_text()
        code, log = self.run_agent([
            native_call("read_file", path=SIDEBAR),
            native_call("replace_in_file", path=SIDEBAR,
                        old_text="width: 260", new_text="width: 300"),
            answer("Changed the sidebar width to 300."),
        ])
        self.assertEqual(code, 0)
        self.assertEqual(log["successful_writes"], 1)
        self.assertEqual(log["changed_files"], [["M", SIDEBAR]])
        patch = Path(log["patch_file"]).read_text()
        self.assertIn("+    <aside style={{ width: 300", patch)
        self.assertEqual((Path(REPO) / SIDEBAR).read_text(), original)

    def test_read_after_write_is_not_a_repeat(self):
        _, log = self.run_agent([
            native_call("read_file", path=SIDEBAR),
            native_call("replace_in_file", path=SIDEBAR,
                        old_text="width: 260", new_text="width: 300"),
            native_call("read_file", path=SIDEBAR),   # verify the edit
            answer("done"),
        ])
        self.assertEqual(log["tool_call_counts"]["repeat"], 0)
        self.assertEqual(log["tool_call_counts"]["ok"], 3)

    def test_read_only_run_has_no_patch(self):
        _, log = self.run_agent([native_call("read_file", path=SIDEBAR), answer("260")])
        self.assertIsNone(log["patch_file"])
        self.assertEqual(log["changed_files"], [])


if __name__ == "__main__":
    unittest.main()
