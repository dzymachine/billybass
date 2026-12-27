"""Safe self-editing, verification, auto-rollback, and hot-reload for Billy Bass."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import py_compile
import re
import subprocess
import sys
import threading
import time
from typing import Any, Callable


RELOAD_STATE_FILENAME = ".billy_reload_state.json"
SELF_EDIT_COMMIT_PREFIX = "billy(self_edit):"
PROTECTED_BRANCHES = frozenset({"main", "master"})
PROTECTED_FILES = frozenset(
    {
        "self_edit.py",
        ".env",
        "gmail_credentials.json",
        "gmail_token.json",
        "mcp_servers.json",
        "billy_memory.json",
        RELOAD_STATE_FILENAME,
    }
)
PROTECTED_DIR_PARTS = frozenset({".git", ".venv", "billy-env", "__pycache__"})
PROTECTED_SUFFIXES = (".pyc", ".pyo", ".onnx", ".onnx.data", ".wav", ".ppn")
INSPECTABLE_SUFFIXES = (".py", ".md", ".txt", ".json", ".toml", ".yaml", ".yml", ".sh")
HARDWARE_SCRIPT_NAMES = frozenset({"motor_test.py", "head_test.py", "test_voice.py"})


class HotReloadRequested(Exception):
    """Raised cleanly after Billy finishes speaking so billy.py can tear down and os.execv."""


@dataclass
class EditSpec:
    path: str
    action: str = "replace"  # "replace" | "create" | "delete"
    old_text: str = ""
    new_text: str = ""
    replace_all: bool = False


class SelfEditor:
    """
    Guardrailed self-editing engine for Billy Bass on Raspberry Pi.

    Safety invariants:
    - Never modifies `main`/`master` directly (auto-creates a `billy/self-edit-*` branch).
    - Sandboxed to `repo_dir`; protects `self_edit.py`, `.git`, `.venv`, credentials, and binaries.
    - Snapshots pre-edit bytes for atomic rollback if any edit, syntax check, import smoke test,
      or unit/latency test fails.
    - Writes `.billy_reload_state.json` before `os.execv` so startup crashes automatically roll back
      to the previous known-good commit on next boot.
    """

    def __init__(
        self,
        repo_dir: str | Path | None = None,
        extra_verify_cmd: list[str] | None = None,
        run_default_checks: bool = True,
    ):
        self.repo_dir = Path(repo_dir or Path(__file__).resolve().parent).resolve()
        self.reload_state_path = self.repo_dir / RELOAD_STATE_FILENAME
        self.extra_verify_cmd = list(extra_verify_cmd) if extra_verify_cmd else None
        self.run_default_checks = run_default_checks
        self._lock = threading.Lock()
        self.reload_pending = False
        self.pending_goal = ""

    # ---------------- Git & Path Helpers ----------------

    def _git(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        cmd = [
            "git",
            "-c",
            "user.name=Billy Bass",
            "-c",
            "user.email=billy@local",
            *args,
        ]
        return subprocess.run(
            cmd,
            cwd=str(self.repo_dir),
            capture_output=True,
            text=True,
            timeout=15,
            check=check,
        )

    def _is_git_repo(self) -> bool:
        if not (self.repo_dir / ".git").exists():
            return False
        res = self._git("rev-parse", "--is-inside-work-tree", check=False)
        return res.returncode == 0 and res.stdout.strip() == "true"

    def _current_branch(self) -> str:
        res = self._git("rev-parse", "--abbrev-ref", "HEAD", check=False)
        return res.stdout.strip() if res.returncode == 0 else ""

    def _head_commit(self) -> str:
        res = self._git("rev-parse", "HEAD", check=False)
        return res.stdout.strip() if res.returncode == 0 else ""

    def _head_subject(self) -> str:
        res = self._git("log", "-1", "--pretty=%s", check=False)
        return res.stdout.strip() if res.returncode == 0 else ""

    def _resolve_repo_path(self, raw_path: str, *, allow_protected_read: bool = False) -> tuple[Path, str]:
        cleaned = (raw_path or "").strip().lstrip("/")
        if not cleaned:
            raise ValueError("File path is required.")
        candidate = (self.repo_dir / cleaned).resolve()
        if not candidate.is_relative_to(self.repo_dir):
            raise ValueError(f"Path escapes repository: {raw_path}")
        rel = candidate.relative_to(self.repo_dir)
        rel_posix = rel.as_posix()

        if any(part in PROTECTED_DIR_PARTS for part in rel.parts):
            raise ValueError(f"Access to protected directory is forbidden: {rel_posix}")
        if rel_posix.endswith(PROTECTED_SUFFIXES):
            raise ValueError(f"Binary/artifact file is not editable: {rel_posix}")
        if not allow_protected_read and (
            rel_posix in PROTECTED_FILES or rel.name in PROTECTED_FILES
        ):
            raise ValueError(f"Protected file cannot be modified by self_edit: {rel_posix}")
        if allow_protected_read and rel.name in {
            ".env",
            "gmail_credentials.json",
            "gmail_token.json",
            "mcp_servers.json",
        }:
            raise ValueError(f"Secret file cannot be read by inspect_code: {rel_posix}")
        return candidate, rel_posix

    def _ensure_feature_branch(self) -> tuple[str, bool]:
        """Switch off main/master/detached HEAD onto a dedicated self-edit feature branch."""
        branch = self._current_branch()
        if branch and branch not in PROTECTED_BRANCHES and branch != "HEAD":
            return branch, False

        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        new_branch = f"billy/self-edit-{stamp}"
        suffix = 1
        while (
            self._git("show-ref", "--verify", "--quiet", f"refs/heads/{new_branch}", check=False).returncode
            == 0
        ):
            suffix += 1
            new_branch = f"billy/self-edit-{stamp}-{suffix}"

        self._git("checkout", "-b", new_branch)
        return new_branch, True

    # ---------------- Inspection ----------------

    def inspect(
        self,
        action: str,
        *,
        path: str = "",
        query: str = "",
        start_line: int = 1,
        end_line: int = 140,
    ) -> str:
        act = (action or "list").strip().lower()
        if act == "list":
            return self._inspect_list()
        if act == "read":
            return self._inspect_read(path, start_line=start_line, end_line=end_line)
        if act == "search":
            return self._inspect_search(query, path=path)
        if act == "status":
            return self._inspect_status()
        if act == "diff":
            return self._inspect_diff(path=path)
        return f"Unknown inspect action '{action}'. Use: list, read, search, status, diff."

    def _iter_project_files(self) -> list[Path]:
        files: list[Path] = []
        for root, dirs, filenames in os.walk(self.repo_dir):
            dirs[:] = sorted(d for d in dirs if d not in PROTECTED_DIR_PARTS and not d.startswith("."))
            for fname in sorted(filenames):
                if fname.startswith(".") or fname in {"gmail_credentials.json", "gmail_token.json", "mcp_servers.json"}:
                    continue
                p = Path(root) / fname
                if p.suffix.lower() in INSPECTABLE_SUFFIXES:
                    files.append(p)
        return files

    def _inspect_list(self) -> str:
        lines = []
        for p in self._iter_project_files():
            rel = p.relative_to(self.repo_dir).as_posix()
            try:
                line_count = len(p.read_text(encoding="utf-8", errors="replace").splitlines())
            except Exception:
                line_count = 0
            tag = " [protected]" if rel in PROTECTED_FILES else ""
            lines.append(f"{rel} ({line_count} lines){tag}")
        return "\n".join(lines) if lines else "No project files found."

    def _inspect_read(self, path: str, *, start_line: int = 1, end_line: int = 140) -> str:
        target, rel = self._resolve_repo_path(path, allow_protected_read=True)
        if not target.is_file():
            return f"File not found: {rel}"
        all_lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(all_lines)
        start = max(1, int(start_line or 1))
        end = min(total, max(start, int(end_line or (start + 139))))
        if end - start + 1 > 220:
            end = start + 219
        numbered = [f"{i}: {all_lines[i - 1]}" for i in range(start, end + 1)]
        header = f"File: {rel} (lines {start}-{end} of {total})"
        return header + "\n" + "\n".join(numbered)

    def _inspect_search(self, query: str, path: str = "") -> str:
        q = (query or "").strip()
        if not q:
            return "Missing search query."
        try:
            pattern = re.compile(q, re.IGNORECASE)
        except re.error:
            pattern = re.compile(re.escape(q), re.IGNORECASE)

        if path.strip():
            target, _ = self._resolve_repo_path(path, allow_protected_read=True)
            candidates = [target] if target.is_file() else []
        else:
            candidates = self._iter_project_files()

        matches: list[str] = []
        for fpath in candidates:
            rel = fpath.relative_to(self.repo_dir).as_posix()
            try:
                text_lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
            except Exception:
                continue
            for idx, line in enumerate(text_lines, start=1):
                if pattern.search(line):
                    matches.append(f"{rel}:{idx}: {line.strip()[:160]}")
                    if len(matches) >= 40:
                        matches.append("... (truncated at 40 matches)")
                        return "\n".join(matches)
        return "\n".join(matches) if matches else f"No matches for '{q}'."

    def _inspect_status(self) -> str:
        if not self._is_git_repo():
            return f"Directory {self.repo_dir} is not a git repository."
        branch = self._current_branch()
        head = self._head_commit()[:8]
        subject = self._head_subject()
        st = self._git("status", "--short", check=False).stdout.strip()
        log = self._git("log", "-n", "5", "--oneline", check=False).stdout.strip()
        return (
            f"Branch: {branch}\n"
            f"HEAD: {head} {subject}\n"
            f"Working tree: {st or 'clean'}\n"
            f"Recent commits:\n{log}"
        )

    def _inspect_diff(self, path: str = "") -> str:
        if not self._is_git_repo():
            return "Not a git repository."
        args = ["diff"]
        if path.strip():
            _, rel = self._resolve_repo_path(path, allow_protected_read=True)
            args.extend(["--", rel])
        out = self._git(*args, check=False).stdout.strip()
        return out[:4000] if out else "No uncommitted diff."

    # ---------------- Verification Pipeline ----------------

    def _verify_syntax(self, target_py_files: list[Path]) -> tuple[bool, str]:
        checked = set()
        candidates = list(target_py_files)
        for p in self._iter_project_files():
            if p.suffix == ".py" and p.name not in HARDWARE_SCRIPT_NAMES:
                candidates.append(p)

        for py_path in candidates:
            if not py_path.exists() or py_path in checked:
                continue
            checked.add(py_path)
            rel = py_path.relative_to(self.repo_dir).as_posix()
            try:
                src = py_path.read_text(encoding="utf-8")
                ast.parse(src, filename=rel)
                py_compile.compile(str(py_path), doraise=True)
            except Exception as err:
                return False, f"Syntax check failed in {rel}: {err}"
        return True, f"syntax ok ({len(checked)} python files)"

    def _verify_smoke_import(self) -> tuple[bool, str]:
        if not (self.repo_dir / "billy.py").exists():
            return True, "smoke skipped (no billy.py)"

        smoke_code = "\n".join(
            [
                "import importlib.util, tempfile",
                "from pathlib import Path",
                "import config, hardware, memory, mcp_client, self_edit, billy",
                "m = hardware.MotorController(enabled=False)",
                "tmp = Path(tempfile.mkdtemp()) / 'mem.json'",
                "mem = memory.BillyMemory(path=tmp)",
                "has_genai = importlib.util.find_spec('google.genai') is not None",
                "has_numpy = importlib.util.find_spec('numpy') is not None",
                "decls_n = 0",
                "if has_numpy:",
                "    import voice",
                "if has_genai:",
                "    import tools, agent",
                "    if has_numpy:",
                "        import live_agent",
                "    dummy_mcp = type('M', (), {'tool_map': {}})()",
                "    reg = tools.ToolRegistry(ai=None, memory=mem, motors=m, mcp=dummy_mcp)",
                "    decls_n = len(reg.gemini_tools()[0].function_declarations)",
                "    assert decls_n >= 9, f'expected >=9 tools, got {decls_n}'",
                "print('smoke-ok', decls_n)",
            ]
        )
        res = subprocess.run(
            [sys.executable, "-c", smoke_code],
            cwd=str(self.repo_dir),
            capture_output=True,
            text=True,
            timeout=15,
        )
        if res.returncode != 0:
            err = (res.stderr or res.stdout).strip()[-600:]
            return False, f"Import/boot smoke test failed: {err}"

        cli_res = subprocess.run(
            [sys.executable, "billy.py", "--help"],
            cwd=str(self.repo_dir),
            capture_output=True,
            text=True,
            timeout=15,
        )
        if cli_res.returncode != 0:
            err = (cli_res.stderr or cli_res.stdout).strip()[-400:]
            return False, f"billy.py --help failed: {err}"
        return True, res.stdout.strip()

    def _run_cmd_check(self, cmd: list[str], label: str, timeout: int = 30) -> tuple[bool, str]:
        try:
            res = subprocess.run(
                cmd,
                cwd=str(self.repo_dir),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, f"{label} timed out after {timeout}s"
        if res.returncode != 0:
            tail = (res.stderr or res.stdout or "").strip()[-700:]
            return False, f"{label} failed (exit {res.returncode}): {tail}"
        return True, f"{label} passed"

    def verify(self, modified_paths: list[Path] | None = None) -> tuple[bool, str]:
        """Run syntax, import/boot smoke, latency benchmark, and unit tests."""
        py_targets = [p for p in (modified_paths or []) if p.suffix == ".py"]
        ok, msg = self._verify_syntax(py_targets)
        if not ok:
            return False, msg
        reports = [msg]

        if self.extra_verify_cmd is not None:
            ok, msg = self._run_cmd_check(self.extra_verify_cmd, "custom verify")
            if not ok:
                return False, msg
            reports.append(msg)

        if self.run_default_checks:
            ok, msg = self._verify_smoke_import()
            if not ok:
                return False, msg
            reports.append(msg)

            bench_file = self.repo_dir / "bench_latency.py"
            if bench_file.exists():
                ok, msg = self._run_cmd_check([sys.executable, "bench_latency.py"], "bench_latency.py")
                if not ok:
                    return False, msg
                reports.append(msg)

            tests_dir = self.repo_dir / "tests"
            if tests_dir.is_dir() and any(tests_dir.glob("test_*.py")):
                ok, msg = self._run_cmd_check(
                    [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py"],
                    "unittest",
                )
                if not ok:
                    return False, msg
                reports.append(msg)

        return True, "; ".join(reports)

    # ---------------- Atomic Apply + Commit + Rollback ----------------

    def _parse_edits(self, raw_edits: list[dict[str, Any]]) -> list[EditSpec]:
        if not raw_edits or not isinstance(raw_edits, list):
            raise ValueError("Provide a non-empty list of edits.")
        specs: list[EditSpec] = []
        for idx, item in enumerate(raw_edits):
            if not isinstance(item, dict):
                raise ValueError(f"Edit #{idx + 1} must be an object.")
            action = str(item.get("action") or "replace").strip().lower()
            if action not in ("replace", "create", "delete"):
                raise ValueError(f"Edit #{idx + 1} invalid action '{action}'.")
            specs.append(
                EditSpec(
                    path=str(item.get("path") or ""),
                    action=action,
                    old_text=str(item.get("old_text") or ""),
                    new_text=str(item.get("new_text") or ""),
                    replace_all=bool(item.get("replace_all", False)),
                )
            )
        return specs

    def _compute_updated_contents(self, specs: list[EditSpec]) -> tuple[dict[Path, bytes | None], dict[Path, str | None], list[str]]:
        """
        Validate all edits in memory before touching disk.
        Returns (snapshots, new_contents, rel_paths).
        """
        snapshots: dict[Path, bytes | None] = {}
        working_text: dict[Path, str | None] = {}
        rel_paths: list[str] = []

        for idx, spec in enumerate(specs):
            target, rel = self._resolve_repo_path(spec.path)
            if rel not in rel_paths:
                rel_paths.append(rel)

            if target not in snapshots:
                if target.exists():
                    raw = target.read_bytes()
                    snapshots[target] = raw
                    working_text[target] = raw.decode("utf-8")
                else:
                    snapshots[target] = None
                    working_text[target] = None

            current = working_text[target]
            if spec.action == "create":
                if current is not None:
                    raise ValueError(f"Edit #{idx + 1}: cannot create '{rel}', file already exists.")
                working_text[target] = spec.new_text
            elif spec.action == "delete":
                if current is None:
                    raise ValueError(f"Edit #{idx + 1}: cannot delete '{rel}', file does not exist.")
                working_text[target] = None
            else:
                if current is None:
                    raise ValueError(
                        f"Edit #{idx + 1}: file '{rel}' does not exist (use action='create' for new files)."
                    )
                if not spec.old_text:
                    raise ValueError(f"Edit #{idx + 1}: old_text is required for action='replace' in '{rel}'.")
                count = current.count(spec.old_text)
                if count == 0:
                    raise ValueError(
                        f"Edit #{idx + 1}: old_text not found in '{rel}'. Use inspect_code to read exact lines first."
                    )
                if count > 1 and not spec.replace_all:
                    raise ValueError(
                        f"Edit #{idx + 1}: old_text matched {count} times in '{rel}'. Include more surrounding context."
                    )
                working_text[target] = (
                    current.replace(spec.old_text, spec.new_text)
                    if spec.replace_all
                    else current.replace(spec.old_text, spec.new_text, 1)
                )

        return snapshots, working_text, rel_paths

    def _restore_snapshots(self, snapshots: dict[Path, bytes | None]):
        for target, original in snapshots.items():
            if original is None:
                if target.exists():
                    target.unlink()
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(original)

    def apply_edits(
        self,
        goal: str,
        edits: list[dict[str, Any]],
        reload: bool = True,
    ) -> dict[str, Any]:
        """
        Apply targeted edits on a feature branch, verify syntax/imports/tests,
        auto-rollback on any failure, commit on success, and optionally stage hot-reload.
        """
        clean_goal = re.sub(r"\s+", " ", (goal or "").strip())[:120]
        if not clean_goal:
            return {"ok": False, "error": "A short goal description is required."}

        with self._lock:
            if not self._is_git_repo():
                return {"ok": False, "error": "Git repository is required for safe self_edit."}

            try:
                specs = self._parse_edits(edits)
                snapshots, new_contents, rel_paths = self._compute_updated_contents(specs)
            except Exception as err:
                return {"ok": False, "error": str(err)}

            branch, branched = self._ensure_feature_branch()
            prev_commit = self._head_commit()

            try:
                for target, content in new_contents.items():
                    if content is None:
                        if target.exists():
                            target.unlink()
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_text(content, encoding="utf-8")

                ok, verify_msg = self.verify(modified_paths=list(new_contents.keys()))
                if not ok:
                    self._restore_snapshots(snapshots)
                    return {
                        "ok": False,
                        "rolled_back": True,
                        "branch": branch,
                        "error": f"Verification failed and edits were rolled back: {verify_msg}",
                    }

                self._git("add", "-A", "--", *rel_paths)
                diff_cached = self._git("diff", "--cached", "--quiet", check=False)
                if diff_cached.returncode == 0:
                    return {
                        "ok": True,
                        "changed": False,
                        "branch": branch,
                        "commit": prev_commit[:8],
                        "verify": verify_msg,
                        "reload": False,
                        "message": "No file bytes changed after edits.",
                    }

                self._git("commit", "-m", f"{SELF_EDIT_COMMIT_PREFIX} {clean_goal}")
                new_commit = self._head_commit()
            except Exception as err:
                self._restore_snapshots(snapshots)
                self._git("reset", "HEAD", "--", *rel_paths, check=False)
                return {
                    "ok": False,
                    "rolled_back": True,
                    "branch": branch,
                    "error": f"Edit failed and was rolled back: {err}",
                }

            if reload:
                self._write_reload_state(
                    {
                        "status": "pending",
                        "attempts": 0,
                        "previous_commit": prev_commit,
                        "new_commit": new_commit,
                        "branch": branch,
                        "goal": clean_goal,
                        "timestamp": time.time(),
                    }
                )
                self.reload_pending = True
                self.pending_goal = clean_goal

            return {
                "ok": True,
                "changed": True,
                "branch": branch,
                "branched_from_protected": branched,
                "files": rel_paths,
                "previous_commit": prev_commit[:8],
                "commit": new_commit[:8],
                "verify": verify_msg,
                "reload": bool(reload),
            }

    def rollback_last(self, reload: bool = True) -> dict[str, Any]:
        """Undo the most recent `billy(self_edit):` commit on the current feature branch."""
        with self._lock:
            if not self._is_git_repo():
                return {"ok": False, "error": "Not a git repository."}
            branch = self._current_branch()
            if branch in PROTECTED_BRANCHES:
                return {"ok": False, "error": f"Refusing rollback on protected branch '{branch}'."}

            subject = self._head_subject()
            if not subject.startswith(SELF_EDIT_COMMIT_PREFIX):
                return {
                    "ok": False,
                    "error": f"Latest commit '{subject}' is not a Billy self_edit commit; refusing automatic reset.",
                }

            prev_commit = self._head_commit()
            parent = self._git("rev-parse", "HEAD~1", check=False)
            if parent.returncode != 0:
                return {"ok": False, "error": "No parent commit to roll back to."}

            target_commit = parent.stdout.strip()
            touched = self._git("diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD", check=False)
            touched_files = [f for f in touched.stdout.splitlines() if f.strip()]
            if touched_files:
                dirty = self._git("status", "--porcelain", "--", *touched_files, check=False).stdout.strip()
                if dirty:
                    return {
                        "ok": False,
                        "error": f"Uncommitted changes exist in touched files: {dirty}",
                    }

            self._git("reset", "--hard", target_commit)
            ok, verify_msg = self.verify()
            if not ok:
                self._git("reset", "--hard", prev_commit, check=False)
                return {
                    "ok": False,
                    "error": f"Rollback target failed verification ({verify_msg}); kept {prev_commit[:8]}.",
                }

            if reload:
                self._write_reload_state(
                    {
                        "status": "pending",
                        "attempts": 0,
                        "previous_commit": prev_commit,
                        "new_commit": target_commit,
                        "branch": branch,
                        "goal": f"rollback {prev_commit[:8]}",
                        "timestamp": time.time(),
                    }
                )
                self.reload_pending = True
                self.pending_goal = f"rollback {prev_commit[:8]}"

            return {
                "ok": True,
                "branch": branch,
                "reverted_commit": prev_commit[:8],
                "commit": target_commit[:8],
                "verify": verify_msg,
                "reload": bool(reload),
            }

    # ---------------- Reload State & Crash Watchdog ----------------

    def _write_reload_state(self, data: dict[str, Any]):
        tmp = self.reload_state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self.reload_state_path)

    def _read_reload_state(self) -> dict[str, Any] | None:
        if not self.reload_state_path.exists():
            return None
        try:
            raw = json.loads(self.reload_state_path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else None
        except Exception:
            return None

    def clear_reload_state(self):
        self.reload_pending = False
        self.pending_goal = ""
        if self.reload_state_path.exists():
            try:
                self.reload_state_path.unlink()
            except Exception:
                pass

    def check_startup_watchdog(self) -> dict[str, Any] | None:
        """
        Called at the start of billy.py before importing/initializing heavy subsystems.
        - On the first boot after hot-reload (`status == 'pending'`), marks `status = 'booting'`.
        - If a previous boot crashed before calling `mark_reload_healthy()` (`status == 'booting'`
          or `attempts >= 1`), automatically rolls back git to `previous_commit`!
        """
        state = self._read_reload_state()
        if not state:
            return None

        status = state.get("status")
        attempts = int(state.get("attempts", 0))
        prev_commit = str(state.get("previous_commit") or "").strip()
        new_commit = str(state.get("new_commit") or "").strip()

        if status == "pending" and attempts == 0:
            state["status"] = "booting"
            state["attempts"] = 1
            state["boot_started_at"] = time.time()
            self._write_reload_state(state)
            return None

        if prev_commit and self._is_git_repo():
            rolled = self._perform_watchdog_reset(prev_commit, new_commit)
            self.clear_reload_state()
            return {
                "rolled_back": rolled,
                "previous_commit": prev_commit[:8],
                "failed_commit": new_commit[:8],
                "goal": state.get("goal", ""),
            }

        self.clear_reload_state()
        return None

    def has_booting_reload(self) -> bool:
        state = self._read_reload_state()
        return bool(state and state.get("status") == "booting")

    def mark_reload_healthy(self) -> dict[str, Any] | None:
        state = self._read_reload_state()
        if not state:
            return None
        self.clear_reload_state()
        return state

    def watchdog_rollback(self) -> dict[str, Any] | None:
        """Called from billy.py startup exception handler when a freshly reloaded build crashes."""
        state = self._read_reload_state()
        if not state:
            return None
        prev_commit = str(state.get("previous_commit") or "").strip()
        new_commit = str(state.get("new_commit") or "").strip()
        rolled = False
        if prev_commit and self._is_git_repo():
            rolled = self._perform_watchdog_reset(prev_commit, new_commit)
        self.clear_reload_state()
        return {
            "rolled_back": rolled,
            "previous_commit": prev_commit[:8],
            "failed_commit": new_commit[:8],
            "goal": state.get("goal", ""),
        }

    def _perform_watchdog_reset(self, prev_commit: str, failed_commit: str = "") -> bool:
        if failed_commit:
            # Preserve failed attempt on a lightweight local branch for later inspection
            self._git("branch", "-f", f"billy/failed-{failed_commit[:8]}", failed_commit, check=False)
        res = self._git("reset", "--hard", prev_commit, check=False)
        return res.returncode == 0

    def exec_reload(self, exec_fn: Callable[[str, list[str]], None] = os.execv):
        """Replace the current Python process with a fresh instance of itself."""
        print("[SelfEdit] Hot-reloading Billy Bass...")
        sys.stdout.flush()
        sys.stderr.flush()
        exec_fn(sys.executable, [sys.executable, *sys.argv])
