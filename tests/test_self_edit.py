"""Isolated unit & integration tests for Billy Bass safe self-editing."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hardware import MotorController
from memory import BillyMemory
from self_edit import RELOAD_STATE_FILENAME, SELF_EDIT_COMMIT_PREFIX, SelfEditor

try:
    from tools import ToolRegistry
    _HAS_GENAI = True
except ImportError:
    ToolRegistry = None
    _HAS_GENAI = False


def _git(repo: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@local", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


class TestSelfEditor(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmp.name)
        _git(self.repo, "init", "-b", "main")
        (self.repo / "app.py").write_text(
            "VALUE = 1\n\ndef greet():\n    return f'hello {VALUE}'\n",
            encoding="utf-8",
        )
        (self.repo / "self_edit.py").write_text("# protected\n", encoding="utf-8")
        (self.repo / ".env").write_text("SECRET=123\n", encoding="utf-8")
        (self.repo / "tests").mkdir()
        (self.repo / "tests" / "test_app.py").write_text(
            "import unittest\n"
            "import app\n\n"
            "class TestApp(unittest.TestCase):\n"
            "    def test_greet(self):\n"
            "        self.assertTrue(app.greet().startswith('hello '))\n",
            encoding="utf-8",
        )
        _git(self.repo, "add", "app.py", "self_edit.py", "tests/test_app.py")
        _git(self.repo, "commit", "-m", "initial commit")

        self.editor = SelfEditor(
            repo_dir=self.repo,
            run_default_checks=True,
        )

    def tearDown(self):
        self._tmp.cleanup()

    def test_auto_branches_off_main_and_commits(self):
        res = self.editor.apply_edits(
            goal="bump VALUE to 2",
            edits=[{"path": "app.py", "old_text": "VALUE = 1", "new_text": "VALUE = 2"}],
            reload=True,
        )
        self.assertTrue(res["ok"], res)
        self.assertTrue(res["branched_from_protected"])
        self.assertTrue(res["branch"].startswith("billy/self-edit-"))
        self.assertEqual(_git(self.repo, "rev-parse", "--abbrev-ref", "HEAD"), res["branch"])
        self.assertIn(SELF_EDIT_COMMIT_PREFIX, _git(self.repo, "log", "-1", "--pretty=%s"))
        self.assertIn("VALUE = 2", (self.repo / "app.py").read_text(encoding="utf-8"))
        self.assertTrue(self.editor.reload_pending)
        self.assertTrue((self.repo / RELOAD_STATE_FILENAME).exists())

        # main branch must remain untouched
        main_content = _git(self.repo, "show", "main:app.py")
        self.assertIn("VALUE = 1", main_content)

    def test_syntax_error_auto_rolls_back(self):
        before = (self.repo / "app.py").read_text(encoding="utf-8")
        res = self.editor.apply_edits(
            goal="break syntax",
            edits=[
                {"path": "app.py", "old_text": "VALUE = 1", "new_text": "VALUE = ("},
                {"path": "new_mod.py", "action": "create", "new_text": "X = 1\n"},
            ],
            reload=True,
        )
        self.assertFalse(res["ok"])
        self.assertTrue(res.get("rolled_back"))
        self.assertEqual((self.repo / "app.py").read_text(encoding="utf-8"), before)
        self.assertFalse((self.repo / "new_mod.py").exists())
        self.assertFalse(self.editor.reload_pending)
        self.assertFalse((self.repo / RELOAD_STATE_FILENAME).exists())

    def test_failing_unit_test_auto_rolls_back(self):
        before = (self.repo / "app.py").read_text(encoding="utf-8")
        res = self.editor.apply_edits(
            goal="break greet contract",
            edits=[{"path": "app.py", "old_text": "return f'hello {VALUE}'", "new_text": "return 'oops'"}],
            reload=True,
        )
        self.assertFalse(res["ok"])
        self.assertTrue(res.get("rolled_back"))
        self.assertEqual((self.repo / "app.py").read_text(encoding="utf-8"), before)

    def test_protected_and_escaping_paths_blocked(self):
        for bad_path in ("self_edit.py", ".env", "../outside.py", ".git/config"):
            res = self.editor.apply_edits(
                goal=f"try edit {bad_path}",
                edits=[{"path": bad_path, "old_text": "a", "new_text": "b"}],
            )
            self.assertFalse(res["ok"], f"Expected {bad_path} to be blocked")

    def test_ambiguous_or_missing_old_text_rejected(self):
        res = self.editor.apply_edits(
            goal="missing snippet",
            edits=[{"path": "app.py", "old_text": "DOES_NOT_EXIST", "new_text": "X"}],
        )
        self.assertFalse(res["ok"])
        self.assertIn("not found", res["error"])

    def test_rollback_last_self_edit_only(self):
        # Refuses rollback on main / non-self-edit commit
        refused = self.editor.rollback_last(reload=False)
        self.assertFalse(refused["ok"])

        applied = self.editor.apply_edits(
            goal="update VALUE to 42",
            edits=[{"path": "app.py", "old_text": "VALUE = 1", "new_text": "VALUE = 42"}],
            reload=False,
        )
        self.assertTrue(applied["ok"], applied)
        self.assertIn("VALUE = 42", (self.repo / "app.py").read_text(encoding="utf-8"))

        rolled = self.editor.rollback_last(reload=False)
        self.assertTrue(rolled["ok"], rolled)
        self.assertIn("VALUE = 1", (self.repo / "app.py").read_text(encoding="utf-8"))

        # Second rollback refuses because HEAD is now the initial human commit
        refused_again = self.editor.rollback_last(reload=False)
        self.assertFalse(refused_again["ok"])

    def test_startup_watchdog_rolls_back_crashed_reload(self):
        applied = self.editor.apply_edits(
            goal="bad runtime change",
            edits=[{"path": "app.py", "old_text": "VALUE = 1", "new_text": "VALUE = 99"}],
            reload=True,
        )
        self.assertTrue(applied["ok"], applied)

        # Boot 1: transitions pending -> booting
        boot1 = SelfEditor(repo_dir=self.repo)
        self.assertIsNone(boot1.check_startup_watchdog())
        self.assertTrue(boot1.has_booting_reload())

        # Simulate crash before mark_reload_healthy -> Boot 2 watchdog auto-rolls back!
        boot2 = SelfEditor(repo_dir=self.repo)
        rb = boot2.check_startup_watchdog()
        self.assertIsNotNone(rb)
        self.assertTrue(rb["rolled_back"])
        self.assertIn("VALUE = 1", (self.repo / "app.py").read_text(encoding="utf-8"))
        self.assertFalse((self.repo / RELOAD_STATE_FILENAME).exists())

    def test_startup_watchdog_healthy_boot_clears_state(self):
        applied = self.editor.apply_edits(
            goal="good runtime change",
            edits=[{"path": "app.py", "old_text": "VALUE = 1", "new_text": "VALUE = 7"}],
            reload=True,
        )
        self.assertTrue(applied["ok"], applied)

        boot = SelfEditor(repo_dir=self.repo)
        self.assertIsNone(boot.check_startup_watchdog())
        healthy = boot.mark_reload_healthy()
        self.assertIsNotNone(healthy)
        self.assertFalse((self.repo / RELOAD_STATE_FILENAME).exists())
        self.assertIn("VALUE = 7", (self.repo / "app.py").read_text(encoding="utf-8"))

    def test_inspect_code_actions(self):
        listed = self.editor.inspect("list")
        self.assertIn("app.py", listed)
        self.assertNotIn(".env", listed)

        read_out = self.editor.inspect("read", path="app.py", start_line=1, end_line=10)
        self.assertIn("1: VALUE = 1", read_out)

        search_out = self.editor.inspect("search", query="greet")
        self.assertIn("app.py:3:", search_out)

        status_out = self.editor.inspect("status")
        self.assertIn("Branch: main", status_out)

    @unittest.skipUnless(_HAS_GENAI, "google-genai not installed in local test env")
    def test_tool_registry_exposes_self_edit_tools(self):
        mem = BillyMemory(path=self.repo / "mem.json")
        motors = MotorController(enabled=False)
        dummy_mcp = type("DummyMCP", (), {"tool_map": {}})()
        reg = ToolRegistry(ai=None, memory=mem, motors=motors, mcp=dummy_mcp, self_editor=self.editor)

        decls = reg.gemini_tools()[0].function_declarations
        names = {d.name for d in decls}
        self.assertTrue({"inspect_code", "self_edit", "rollback_self_edit"}.issubset(names))
        self.assertTrue(reg.is_instant_tool("inspect_code"))
        self.assertEqual(reg.ack_category_for("self_edit"), "self_edit")

        raw = reg.execute("self_edit", {
            "goal": "tool registry test",
            "edits": [{"path": "app.py", "old_text": "VALUE = 1", "new_text": "VALUE = 5"}],
            "reload": False,
        })
        parsed = json.loads(raw)
        self.assertTrue(parsed["ok"], parsed)


if __name__ == "__main__":
    unittest.main()
