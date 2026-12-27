#!/usr/bin/env python3
"""
Lightweight, zero-dependency Streamable HTTP MCP server for sending iMessages from a Mac.

Run this on the Mac signed into your iCloud / Messages account (on the same Wi-Fi as Billy):
    python3 imessage_mcp_server.py

Optional shared secret (recommended on shared Wi-Fi):
    IMESSAGE_MCP_TOKEN="your-secret" python3 imessage_mcp_server.py

Quick permission & send test (replace with your own number):
    python3 imessage_mcp_server.py --test "+15551234567" "Hey from Billy Bass!"
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import socket
import subprocess
import sys
from typing import Any

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "billy-imessage-mcp", "version": "1.0.0"}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "lookup_contact",
        "description": (
            "Search macOS Contacts by name to find a person's phone number or email "
            "before sending them an iMessage."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Person's first name, last name, or nickname (e.g. 'Mom', 'Alex').",
                }
            },
            "required": ["name"],
        },
    },
    {
        "name": "send_imessage",
        "description": (
            "Send an iMessage (or SMS fallback) from the user's Mac Messages app. "
            "IMPORTANT: Always read back the exact recipient and message and get a quick "
            "verbal confirmation from the user BEFORE calling this tool, unless they already "
            "explicitly confirmed the exact text and recipient."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "recipient": {
                    "type": "string",
                    "description": "Phone number (e.g. '+15551234567') or Apple ID email.",
                },
                "message": {
                    "type": "string",
                    "description": "Plain-text message body to send.",
                },
            },
            "required": ["recipient", "message"],
        },
    },
]

_LOOKUP_APPLESCRIPT = r"""
on run argv
    set queryStr to item 1 of argv
    set outputLines to {}
    tell application "Contacts"
        set matchedPeople to (every person whose name contains queryStr)
        repeat with p in matchedPeople
            set pName to name of p
            set pPhones to {}
            repeat with ph in phones of p
                set end of pPhones to (value of ph as string)
            end repeat
            set pEmails to {}
            repeat with em in emails of p
                set end of pEmails to (value of em as string)
            end repeat
            set AppleScript's text item delimiters to ", "
            set lineStr to pName & " | phones: " & (pPhones as string) & " | emails: " & (pEmails as string)
            set end of outputLines to lineStr
            if (count of outputLines) >= 8 then exit repeat
        end repeat
    end tell
    set AppleScript's text item delimiters to linefeed
    return outputLines as string
end run
"""

_SEND_APPLESCRIPT = r"""
on run argv
    set targetHandle to item 1 of argv
    set msgBody to item 2 of argv
    tell application "Messages"
        try
            set targetService to 1st account whose service type = iMessage
            set targetBuddy to participant targetHandle of targetService
            send msgBody to targetBuddy
            return "sent_imessage"
        on error
            set targetService to 1st account whose service type = SMS
            set targetBuddy to participant targetHandle of targetService
            send msgBody to targetBuddy
            return "sent_sms"
        end try
    end tell
end run
"""


def _run_osascript(script: str, args: list[str], timeout: float = 15.0) -> str:
    proc = subprocess.run(
        ["osascript", "-", *args],
        input=script,
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "Unknown AppleScript error").strip()
        raise RuntimeError(err)
    return (proc.stdout or "").strip()


def lookup_contact(name: str) -> str:
    q = (name or "").strip()
    if not q:
        return "Please provide a contact name to search."
    out = _run_osascript(_LOOKUP_APPLESCRIPT, [q])
    if not out:
        return f"No contacts found matching '{q}'."
    return out


def send_imessage(recipient: str, message: str) -> str:
    to = (recipient or "").strip()
    body = (message or "").strip()
    if not to:
        return "Missing recipient phone number or Apple ID email."
    if not body:
        return "Missing message text."
    mode = _run_osascript(_SEND_APPLESCRIPT, [to, body])
    kind = "iMessage" if "imessage" in mode.lower() else "SMS"
    print(f"[iMessage MCP] Sent {kind} to {to}: {body!r}", flush=True)
    return f"Sent {kind} to {to}: \"{body}\""


def dispatch_tool(name: str, arguments: dict[str, Any]) -> str:
    if name == "lookup_contact":
        return lookup_contact(str(arguments.get("name", "")))
    if name == "send_imessage":
        return send_imessage(
            str(arguments.get("recipient", "")),
            str(arguments.get("message", "")),
        )
    raise ValueError(f"Unknown tool: {name}")


def _get_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"


def make_handler(auth_token: str | None):
    class MCPHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Keep terminal output clean; tool calls log explicitly.
            pass

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "server": SERVER_INFO["name"]})
                return
            self._send_json(404, {"error": "POST JSON-RPC to /mcp"})

        def do_POST(self) -> None:
            if self.path not in ("/mcp", "/"):
                self._send_json(404, {"error": "Not found"})
                return

            if auth_token:
                got = self.headers.get("Authorization", "")
                if got != f"Bearer {auth_token}":
                    self._send_json(401, {"error": "Unauthorized"})
                    return

            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode("utf-8")
                req = json.loads(body) if body else {}
            except Exception as err:
                self._send_json(
                    400,
                    {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(err)}},
                )
                return

            req_id = req.get("id")
            method = req.get("method", "")
            params = req.get("params") or {}

            # JSON-RPC notifications (no id) get 202 Accepted
            if req_id is None:
                self.send_response(202)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            try:
                if method == "initialize":
                    result = {
                        "protocolVersion": PROTOCOL_VERSION,
                        "capabilities": {"tools": {}},
                        "serverInfo": SERVER_INFO,
                    }
                elif method == "tools/list":
                    result = {"tools": TOOLS}
                elif method == "tools/call":
                    tool_name = params.get("name", "")
                    tool_args = params.get("arguments") or {}
                    text = dispatch_tool(tool_name, tool_args)
                    result = {"content": [{"type": "text", "text": text}]}
                elif method == "ping":
                    result = {}
                else:
                    self._send_json(
                        200,
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": {"code": -32601, "message": f"Method not found: {method}"},
                        },
                    )
                    return

                self._send_json(200, {"jsonrpc": "2.0", "id": req_id, "result": result})
            except Exception as err:
                self._send_json(
                    200,
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "isError": True,
                            "content": [{"type": "text", "text": f"Error: {err}"}],
                        },
                    },
                )

    return MCPHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="macOS iMessage MCP Server for Billy Bass")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument(
        "--test",
        nargs=2,
        metavar=("RECIPIENT", "MESSAGE"),
        help="Send one test iMessage and exit (great for triggering macOS permission prompts)",
    )
    args = parser.parse_args()

    if args.test:
        print(send_imessage(args.test[0], args.test[1]))
        return

    token = os.environ.get("IMESSAGE_MCP_TOKEN", "").strip() or None
    lan_ip = _get_lan_ip()
    url = f"http://{lan_ip}:{args.port}/mcp"

    server = ThreadingHTTPServer((args.host, args.port), make_handler(token))
    print(f"\nBilly iMessage MCP server running on {url}")
    if token:
        print("Auth: Bearer token enabled (IMESSAGE_MCP_TOKEN)")
    else:
        print("Auth: None (LAN only — set IMESSAGE_MCP_TOKEN to require a secret)")

    snippet: dict[str, Any] = {"url": url}
    if token:
        snippet["headers"] = {"Authorization": f"Bearer {token}"}
    print("\nAdd this inside 'mcpServers' in ~/billybass/mcp_servers.json on the Pi:")
    print(json.dumps({"imessage": snippet}, indent=2))
    print("\nPress Ctrl+C to stop.\n", flush=True)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping iMessage MCP server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    if sys.platform != "darwin":
        print("Warning: imessage_mcp_server.py is designed for macOS (Messages.app).", file=sys.stderr)
    main()
