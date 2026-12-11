from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time
from typing import Any

import requests

from config import MCP_CONFIG_FILE

MAX_TOOL_RESULT_CHARS = 3500


def _sanitize_name(text: str) -> str:
    """Gemini function names must match [a-zA-Z_][a-zA-Z0-9_.-]{0,63}."""
    cleaned = re.sub(r"[^a-zA-Z0-9_]", "_", text)
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"t_{cleaned}"
    return cleaned[:64]


def _extract_mcp_text(result: Any) -> str:
    """Convert an MCP tools/call result payload into compact plain text."""
    if isinstance(result, dict):
        content = result.get("content")
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    if item.get("type") == "text" and item.get("text"):
                        parts.append(str(item["text"]))
                    elif "data" in item:
                        parts.append(f"[{item.get('type', 'data')} content]")
                else:
                    parts.append(str(item))
            text = "\n".join(parts).strip()
        else:
            text = json.dumps(result, ensure_ascii=False)
    else:
        text = str(result)

    if len(text) > MAX_TOOL_RESULT_CHARS:
        text = text[:MAX_TOOL_RESULT_CHARS] + "\n...[truncated for speed]"
    return text or "(empty tool result)"


class StdioMCPServer:
    """Lightweight JSON-RPC 2.0 MCP client over stdio (zero extra dependencies)."""

    def __init__(self, name: str, command: str, args: list[str], env: dict[str, str] | None = None, cwd: str | None = None):
        self.name = name
        self.command = command
        self.args = args
        self.env = env or {}
        self.cwd = cwd
        self.proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._req_id = 0
        self.tools: list[dict] = []

    def start(self, timeout: float = 15.0):
        merged_env = os.environ.copy()
        for k, v in self.env.items():
            # Expand ${ENV_VAR} references if used in mcp_servers.json
            merged_env[k] = os.path.expandvars(str(v))

        self.proc = subprocess.Popen(
            [self.command, *self.args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=merged_env,
            cwd=self.cwd,
            text=True,
            bufsize=1,
        )
        self._rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "billy-bass-agent", "version": "1.0.0"},
            },
            timeout=timeout,
        )
        self._notify("notifications/initialized", {})
        listed = self._rpc("tools/list", {}, timeout=timeout)
        self.tools = list(listed.get("tools") or [])

    def _notify(self, method: str, params: dict):
        if not self.proc or not self.proc.stdin:
            return
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()

    def _rpc(self, method: str, params: dict, timeout: float = 20.0) -> dict:
        with self._lock:
            if not self.proc or self.proc.poll() is not None:
                raise RuntimeError(f"MCP server '{self.name}' is not running.")
            self._req_id += 1
            req_id = self._req_id
            payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
            assert self.proc.stdin is not None and self.proc.stdout is not None
            self.proc.stdin.write(json.dumps(payload) + "\n")
            self.proc.stdin.flush()

            result_box: list[dict] = []
            err_box: list[Exception] = []

            def _reader():
                try:
                    while True:
                        line = self.proc.stdout.readline()
                        if not line:
                            err_box.append(RuntimeError(f"MCP server '{self.name}' closed stdout."))
                            return
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            msg = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        # Skip notifications/other IDs until our response arrives
                        if msg.get("id") == req_id:
                            result_box.append(msg)
                            return
                except Exception as exc:
                    err_box.append(exc)

            t = threading.Thread(target=_reader, daemon=True)
            t.start()
            t.join(timeout=timeout)
            if t.is_alive():
                raise TimeoutError(f"MCP server '{self.name}' timed out on {method} after {timeout}s.")
            if err_box:
                raise err_box[0]
            msg = result_box[0]
            if "error" in msg and msg["error"]:
                raise RuntimeError(f"MCP error from '{self.name}': {msg['error']}")
            return msg.get("result") or {}

    def call_tool(self, tool_name: str, arguments: dict, timeout: float = 25.0) -> str:
        try:
            res = self._rpc("tools/call", {"name": tool_name, "arguments": arguments}, timeout=timeout)
            return _extract_mcp_text(res)
        except Exception as err:
            # Attempt one transparent restart if process exited
            if not self.proc or self.proc.poll() is not None:
                try:
                    self.start(timeout=12.0)
                    res = self._rpc("tools/call", {"name": tool_name, "arguments": arguments}, timeout=timeout)
                    return _extract_mcp_text(res)
                except Exception as retry_err:
                    return f"MCP tool '{tool_name}' failed after restart: {retry_err}"
            return f"MCP tool '{tool_name}' failed: {err}"

    def close(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=3)
            except Exception:
                self.proc.kill()


class HttpMCPServer:
    """
    Lightweight Streamable HTTP MCP client (ideal for Pi 3: run heavy MCP servers
    like Gmail/IMAP on your Mac or home server and talk over LAN with near-zero Pi RAM).
    """

    def __init__(self, name: str, url: str, headers: dict[str, str] | None = None):
        self.name = name
        self.url = url
        self.headers = {
            k: os.path.expandvars(str(v))
            for k, v in (headers or {}).items()
        }
        self.session = requests.Session()
        self.session_id: str | None = None
        self._lock = threading.Lock()
        self._req_id = 0
        self.tools: list[dict] = []

    def start(self, timeout: float = 15.0):
        self._rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "billy-bass-agent", "version": "1.0.0"},
            },
            timeout=timeout,
        )
        try:
            self._post({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}, timeout=5.0)
        except Exception:
            pass
        listed = self._rpc("tools/list", {}, timeout=timeout)
        self.tools = list(listed.get("tools") or [])

    def _post(self, payload: dict, timeout: float) -> requests.Response:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **self.headers,
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        resp = self.session.post(self.url, headers=headers, json=payload, timeout=timeout)
        resp.raise_for_status()
        if "Mcp-Session-Id" in resp.headers:
            self.session_id = resp.headers["Mcp-Session-Id"]
        return resp

    def _parse_response(self, resp: requests.Response, req_id: int) -> dict:
        ctype = resp.headers.get("Content-Type", "")
        if "text/event-stream" in ctype:
            # Parse SSE `data: {...}` lines
            for line in resp.text.splitlines():
                if line.startswith("data:"):
                    raw = line[5:].strip()
                    if not raw:
                        continue
                    try:
                        msg = json.loads(raw)
                        if msg.get("id") == req_id or "result" in msg or "error" in msg:
                            return msg
                    except json.JSONDecodeError:
                        continue
            raise RuntimeError(f"No JSON-RPC payload found in SSE response from '{self.name}'.")
        return resp.json()

    def _rpc(self, method: str, params: dict, timeout: float = 20.0) -> dict:
        with self._lock:
            self._req_id += 1
            req_id = self._req_id
            payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
            resp = self._post(payload, timeout=timeout)
            msg = self._parse_response(resp, req_id)
            if "error" in msg and msg["error"]:
                raise RuntimeError(f"MCP error from '{self.name}': {msg['error']}")
            return msg.get("result") or {}

    def call_tool(self, tool_name: str, arguments: dict, timeout: float = 25.0) -> str:
        try:
            res = self._rpc("tools/call", {"name": tool_name, "arguments": arguments}, timeout=timeout)
            return _extract_mcp_text(res)
        except Exception as err:
            return f"MCP tool '{tool_name}' failed: {err}"

    def close(self):
        self.session.close()


class MCPManager:
    """Loads mcp_servers.json, connects to servers in parallel, and exposes discovered tools."""

    def __init__(self, config_path: Path = MCP_CONFIG_FILE):
        self.config_path = Path(config_path)
        self.servers: dict[str, StdioMCPServer | HttpMCPServer] = {}
        # Maps exposed Gemini tool name -> (server, original_tool_name, tool_schema)
        self.tool_map: dict[str, tuple[StdioMCPServer | HttpMCPServer, str, dict]] = {}

    def start(self):
        if not self.config_path.exists():
            print(f"[MCP] No {self.config_path.name} found (optional — copy mcp_servers.example.json to connect email/MCP).")
            return

        try:
            cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
        except Exception as err:
            print(f"[MCP] Failed to parse {self.config_path}: {err}")
            return

        raw_servers = cfg.get("mcpServers") or cfg.get("servers") or {}
        if not raw_servers:
            return

        def _connect(name: str, spec: dict):
            if spec.get("disabled"):
                return
            t0 = time.time()
            try:
                if "url" in spec:
                    srv: StdioMCPServer | HttpMCPServer = HttpMCPServer(
                        name=name,
                        url=spec["url"],
                        headers=spec.get("headers"),
                    )
                elif "command" in spec:
                    srv = StdioMCPServer(
                        name=name,
                        command=spec["command"],
                        args=list(spec.get("args") or []),
                        env=spec.get("env"),
                        cwd=spec.get("cwd"),
                    )
                else:
                    print(f"[MCP] Skipping '{name}': needs 'command' or 'url'.")
                    return

                srv.start(timeout=float(spec.get("timeout", 15.0)))
                self.servers[name] = srv
                for tool in srv.tools:
                    orig_name = tool.get("name", "")
                    if not orig_name:
                        continue
                    exposed = _sanitize_name(f"mcp_{name}__{orig_name}")
                    self.tool_map[exposed] = (srv, orig_name, tool)
                print(f"[MCP] Connected '{name}' ({len(srv.tools)} tools, {time.time() - t0:.2f}s)")
            except Exception as err:
                print(f"[MCP] Failed to connect '{name}': {err}")

        with ThreadPoolExecutor(max_workers=min(4, len(raw_servers))) as pool:
            futures = [pool.submit(_connect, n, s) for n, s in raw_servers.items()]
            for f in futures:
                f.result()

    def call(self, exposed_name: str, arguments: dict) -> str:
        entry = self.tool_map.get(exposed_name)
        if not entry:
            return f"Unknown MCP tool: {exposed_name}"
        srv, orig_name, _ = entry
        return srv.call_tool(orig_name, arguments)

    def close(self):
        for srv in self.servers.values():
            try:
                srv.close()
            except Exception:
                pass
