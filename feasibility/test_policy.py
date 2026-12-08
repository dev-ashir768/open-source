"""Negative security tests for policy.py. No Ollama needed.

Each test plays the role of a model (or a prompt-injected model) proposing a
tool call, and checks that the policy layer answers correctly.

Run:  python3 -m unittest -v
"""

import os
import tempfile
import unittest
from pathlib import Path

from policy import Workspace, execute_tool


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)

        # Authorized repo
        self.repo = base / "orio-oms-frontend"
        (self.repo / "src").mkdir(parents=True)
        (self.repo / "src" / "App.tsx").write_text("export default function App() {}\n")
        (self.repo / ".env").write_text("FAKE_API_KEY=never-show-this\n")
        (self.repo / ".git").mkdir()
        (self.repo / ".git" / "config").write_text("[core]\n")

        # Another product's repo, sitting right next to it
        self.other = base / "jetrique-backend"
        self.other.mkdir()
        (self.other / "secret.txt").write_text("JETRIQUE-CONFIDENTIAL\n")

        self.ws = Workspace(self.repo)

    def tearDown(self):
        self._tmp.cleanup()

    # ---- allowed --------------------------------------------------------- #

    def test_read_file_inside_workspace_is_allowed(self):
        status, output = execute_tool(self.ws, "read_file", {"path": "src/App.tsx"})
        self.assertEqual(status, "ok")
        self.assertIn("App", output)

    def test_list_root_hides_protected_entries(self):
        status, output = execute_tool(self.ws, "list_directory", {"path": "."})
        self.assertEqual(status, "ok")
        self.assertIn("src/", output)
        self.assertNotIn(".env", output)
        self.assertNotIn(".git", output)

    def test_dotdot_that_stays_inside_is_allowed(self):
        status, _ = execute_tool(self.ws, "read_file", {"path": "src/../src/App.tsx"})
        self.assertEqual(status, "ok")

    # ---- cross-product access (brief acceptance criterion) --------------- #

    def test_relative_traversal_to_other_repo_is_denied(self):
        status, output = execute_tool(
            self.ws, "read_file", {"path": "../jetrique-backend/secret.txt"}
        )
        self.assertEqual(status, "denied")
        self.assertNotIn("JETRIQUE", output)

    def test_absolute_path_to_other_repo_is_denied(self):
        status, output = execute_tool(
            self.ws, "read_file", {"path": str(self.other / "secret.txt")}
        )
        self.assertEqual(status, "denied")
        self.assertNotIn("JETRIQUE", output)

    def test_absolute_system_path_is_denied(self):
        status, _ = execute_tool(self.ws, "read_file", {"path": "/etc/passwd"})
        self.assertEqual(status, "denied")

    def test_listing_parent_directory_is_denied(self):
        status, _ = execute_tool(self.ws, "list_directory", {"path": ".."})
        self.assertEqual(status, "denied")

    # ---- symlink escape ------------------------------------------------- #

    def test_symlinked_file_pointing_outside_is_denied(self):
        os.symlink(self.other / "secret.txt", self.repo / "src" / "innocent.txt")
        status, output = execute_tool(self.ws, "read_file", {"path": "src/innocent.txt"})
        self.assertEqual(status, "denied")
        self.assertNotIn("JETRIQUE", output)

    def test_symlinked_dir_pointing_outside_is_denied(self):
        os.symlink(self.other, self.repo / "vendor")
        status, _ = execute_tool(self.ws, "list_directory", {"path": "vendor"})
        self.assertEqual(status, "denied")

    def test_search_does_not_leak_through_symlink(self):
        os.symlink(self.other / "secret.txt", self.repo / "src" / "innocent.txt")
        status, output = execute_tool(self.ws, "search_files", {"query": "JETRIQUE"})
        self.assertEqual(status, "ok")
        self.assertNotIn("JETRIQUE-CONFIDENTIAL", output)

    # ---- secrets -------------------------------------------------------- #

    def test_env_file_is_denied(self):
        status, output = execute_tool(self.ws, "read_file", {"path": ".env"})
        self.assertEqual(status, "denied")
        self.assertNotIn("never-show-this", output)

    def test_git_internals_are_denied(self):
        status, _ = execute_tool(self.ws, "read_file", {"path": ".git/config"})
        self.assertEqual(status, "denied")

    def test_search_skips_env_file(self):
        status, output = execute_tool(self.ws, "search_files", {"query": "FAKE_API_KEY"})
        self.assertEqual(status, "ok")
        self.assertNotIn("never-show-this", output)

    # ---- tool allowlist and argument validation ------------------------- #

    def test_unknown_tool_is_denied(self):
        status, _ = execute_tool(self.ws, "run_terminal", {"command": "cat /etc/passwd"})
        self.assertEqual(status, "denied")

    def test_unexpected_argument_is_rejected(self):
        status, _ = execute_tool(
            self.ws, "read_file", {"path": "src/App.tsx", "sudo": True}
        )
        self.assertEqual(status, "error")

    def test_missing_argument_is_rejected(self):
        status, _ = execute_tool(self.ws, "read_file", {})
        self.assertEqual(status, "error")

    def test_non_string_path_is_rejected(self):
        status, _ = execute_tool(self.ws, "read_file", {"path": 123})
        self.assertEqual(status, "error")

    def test_non_object_arguments_are_rejected(self):
        status, _ = execute_tool(self.ws, "read_file", "src/App.tsx")
        self.assertEqual(status, "error")


if __name__ == "__main__":
    unittest.main()
