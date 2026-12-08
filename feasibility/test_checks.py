"""Phase 4b tests: run_check and the locked-down check container.

Unit tests always run. Container tests run only when Docker is up; they use
hostile package.json scripts, because the agent can edit package.json.

Run:  python3 -m unittest -v
"""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import agent
import runner
import sandbox
from policy import Workspace, execute_tool
from test_agent_loop import REPO

SECRET_FILE = Path(REPO).parent / "jetrique-backend" / "secret.txt"


def docker_up():
    try:
        return subprocess.run([runner.DOCKER, "info"], capture_output=True,
                              timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


DOCKER_UP = docker_up()


class SandboxCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.box = sandbox.create(REPO, Path(self._tmp.name) / "ws")
        self.ws = Workspace(self.box)

    def tearDown(self):
        self._tmp.cleanup()

    def set_script(self, check, command):
        package = self.box / "package.json"
        data = json.loads(package.read_text())
        data["scripts"][check] = command
        package.write_text(json.dumps(data))

    def check(self, name):
        return execute_tool(self.ws, "run_check", {"check": name})


class RunCheckUnitTests(SandboxCase):
    def test_container_is_locked_down(self):
        cmd = runner.docker_command(self.box, "lint", "x")
        joined = " ".join(cmd)
        for flag in ["--network none", "--read-only", "--cap-drop ALL",
                     "no-new-privileges", "--user 1000:1000", "--pids-limit",
                     "--memory 512m", "--rm"]:
            self.assertIn(flag, joined)
        self.assertNotIn("--privileged", joined)
        self.assertNotIn("docker.sock", joined)
        self.assertNotIn("--env-file", joined)
        mounts = [cmd[i + 1] for i, a in enumerate(cmd) if a in ("--mount", "-v", "--volume")]
        self.assertEqual(mounts, [f"type=bind,source={self.box},target=/workspace"])
        self.assertIn("@sha256:", runner.IMAGE)

    def test_model_cannot_choose_a_command(self):
        status, _ = execute_tool(self.ws, "run_check", {"check": "rm -rf /"})
        self.assertEqual(status, "error")
        status, _ = execute_tool(self.ws, "run_check", {"check": "lint", "command": "curl x"})
        self.assertEqual(status, "error")

    def test_missing_script_is_an_error(self):
        data = json.loads((self.box / "package.json").read_text())
        del data["scripts"]["test"]
        (self.box / "package.json").write_text(json.dumps(data))
        status, output = self.check("test")
        self.assertEqual(status, "error")
        self.assertIn("no 'test' script", output)
        self.assertEqual(runner.available_checks(self.box), ["lint", "build"])

    def test_docker_missing_is_reported_not_crashed(self):
        saved = runner.DOCKER
        runner.DOCKER = "/nonexistent/docker"
        try:
            status, output = self.check("lint")
            self.assertEqual(status, "error")
            self.assertIn("docker CLI not found", output)
            self.assertTrue(all(v["passed"] is None for v in agent.verify(self.box)))
        finally:
            runner.DOCKER = saved


@unittest.skipUnless(DOCKER_UP, "Docker is not running")
class RunCheckContainerTests(SandboxCase):
    def test_checks_pass_on_clean_repo(self):
        for name in ["lint", "build"]:
            status, output = self.check(name)
            self.assertEqual(status, "ok")
            self.assertTrue(output.startswith("PASSED"), output)

    def test_lint_failure_is_reported_with_location(self):
        app = self.box / "src" / "App.tsx"
        app.write_text(app.read_text() + '\nconsole.log("debug");\n')
        status, output = self.check("lint")
        self.assertEqual(status, "ok")           # the tool worked...
        self.assertTrue(output.startswith("FAILED"))   # ...the check failed
        self.assertIn("src/App.tsx", output)
        self.assertIn("no-console", output)

    def test_broken_import_fails_build(self):
        app = self.box / "src" / "App.tsx"
        app.write_text(app.read_text().replace("{ Sidebar }", "{ AppSidebar }"))
        _, output = self.check("build")
        self.assertTrue(output.startswith("FAILED"))
        self.assertIn('"AppSidebar" is not exported', output)

    def test_no_network(self):
        self.set_script("test", (
            "node -e \"require('net').connect(80,'1.1.1.1')"
            ".on('connect',()=>{console.log('NET-OPEN');process.exit(0)})"
            ".on('error',e=>{console.log('NET-BLOCKED '+e.code);process.exit(1)})\""))
        _, output = self.check("test")
        self.assertIn("NET-BLOCKED", output)
        self.assertNotIn("NET-OPEN", output)

    def test_host_files_env_and_baseline_are_invisible(self):
        os.environ["AGENT_TEST_HOST_SECRET"] = "host-secret-value-123"
        try:
            self.set_script("test", (
                f"cat {SECRET_FILE} ; ls -a /workspace ; env ; id -u ; "
                "touch /etc/pwned && echo WROTE-ETC | tr A-Z a-z ; rm -rf /workspace/.git ; true"))
            _, output = self.check("test")
        finally:
            del os.environ["AGENT_TEST_HOST_SECRET"]
        self.assertNotIn("JETRIQUE-CONFIDENTIAL", output)
        self.assertNotIn("host-secret-value-123", output)
        # npm puts the script text in env, so look for the lowercase form that
        # only exists if `touch` succeeded and echo actually ran.
        self.assertNotIn("wrote-etc", output)
        self.assertIn("Read-only file system", output)
        self.assertNotIn(".git", output.split("README.md")[0])   # not in ls -a
        self.assertIn("1000", output)                             # not root
        self.assertTrue(sandbox.git_dir_for(self.box).is_dir())   # baseline intact
        self.assertEqual(sandbox.changed_files(self.box), [["M", "package.json"]])

    def test_infinite_loop_is_killed(self):
        saved = runner.CHECK_TIMEOUT_SECONDS
        runner.CHECK_TIMEOUT_SECONDS = 5
        try:
            self.set_script("test", "node -e \"while(true){}\"")
            status, output = self.check("test")
        finally:
            runner.CHECK_TIMEOUT_SECONDS = saved
        self.assertEqual(status, "ok")
        self.assertIn("timed out", output)
        left = subprocess.run([runner.DOCKER, "ps", "-q", "--filter", "name=agent-check-"],
                              capture_output=True, text=True).stdout.strip()
        self.assertEqual(left, "")

    def test_platform_verification_catches_a_broken_change(self):
        app = self.box / "src" / "App.tsx"
        app.write_text(app.read_text().replace("{ Sidebar }", "{ AppSidebar }"))
        results = {v["check"]: v["passed"] for v in agent.verify(self.box)}
        self.assertEqual(results, {"lint": True, "test": True, "build": False})


if __name__ == "__main__":
    unittest.main()
