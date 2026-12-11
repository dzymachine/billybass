"""
Ultra-lightweight Gmail MCP Server (pure Python stdio JSON-RPC 2.0 + Gmail REST API).

Designed for Raspberry Pi 3:
- ~20MB RAM, zero Node/FastMCP/google-api-python-client discovery overhead.
- Uses persistent TLS session + parallel metadata fetches (~250ms for 5 emails).
- Run `python3 gmail_mcp_server.py --auth` once on a machine with a browser to
  create `gmail_token.json`, then copy `gmail_token.json` to your Pi.
"""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from email.mime.text import MIMEText
import html
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

import requests

BASE_DIR = Path(__file__).resolve().parent
CREDENTIALS_PATH = Path(os.environ.get("GMAIL_CREDENTIALS_PATH", BASE_DIR / "gmail_credentials.json"))
TOKEN_PATH = Path(os.environ.get("GMAIL_TOKEN_PATH", BASE_DIR / "gmail_token.json"))
SCOPES = ["https://www.googleapis.com/auth/gmail.modify"]
GMAIL_API = "https://gmail.googleapis.com/gmail/v1/users/me"

TOOLS = [
    {
        "name": "list_unread_emails",
        "description": "List recent unread emails from the user's Gmail inbox with sender, subject, date, snippet, and ID.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of unread emails to return (default 5, max 10).",
                }
            },
        },
    },
    {
        "name": "search_emails",
        "description": "Search Gmail using standard Gmail query syntax (e.g. 'from:alex', 'subject:flight', 'newer_than:2d', 'is:starred').",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Gmail search query."},
                "max_results": {"type": "integer", "description": "Max emails to return (default 5, max 10)."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "read_email",
        "description": "Read the full plain-text content of a specific Gmail message by its message_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "message_id": {"type": "string", "description": "The Gmail message ID from list_unread_emails or search_emails."}
            },
            "required": ["message_id"],
        },
    },
    {
        "name": "draft_email",
        "description": "Create a Gmail draft email.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "to": {"type": "string", "description": "Recipient email address."},
                "subject": {"type": "string", "description": "Email subject line."},
                "body": {"type": "string", "description": "Plain-text email body."},
            },
            "required": ["to", "subject", "body"],
        },
    },
    {
        "name": "send_email",
        "description": "Send an email from the user's Gmail account.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "to": {"type": "string", "description": "Recipient email address."},
                "subject": {"type": "string", "description": "Email subject line."},
                "body": {"type": "string", "description": "Plain-text email body."},
            },
            "required": ["to", "subject", "body"],
        },
    },
]


class GmailClient:
    def __init__(self):
        self.http = requests.Session()
        self._creds = None

    def _get_token(self) -> str:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials

        if self._creds is None:
            if not TOKEN_PATH.exists():
                raise RuntimeError(
                    f"Missing {TOKEN_PATH}. Run `python3 gmail_mcp_server.py --auth` first to sign in to Gmail."
                )
            self._creds = Credentials.from_authorized_user_file(str(TOKEN_PATH), SCOPES)

        if self._creds.expired and self._creds.refresh_token:
            self._creds.refresh(Request())
            TOKEN_PATH.write_text(self._creds.to_json(), encoding="utf-8")

        if not self._creds.valid:
            raise RuntimeError("Gmail OAuth token is invalid. Re-run `python3 gmail_mcp_server.py --auth`.")
        return self._creds.token

    def _request(self, method: str, path: str, **kwargs) -> dict:
        headers = kwargs.pop("headers", {})
        headers["Authorization"] = f"Bearer {self._get_token()}"
        resp = self.http.request(method, f"{GMAIL_API}{path}", headers=headers, timeout=15, **kwargs)
        resp.raise_for_status()
        return resp.json() if resp.content else {}

    def _fetch_summary(self, msg_id: str) -> str:
        data = self._request(
            "GET",
            f"/messages/{msg_id}",
            params=[
                ("format", "metadata"),
                ("metadataHeaders", "From"),
                ("metadataHeaders", "Subject"),
                ("metadataHeaders", "Date"),
            ],
        )
        hdrs = {h["name"].lower(): h["value"] for h in data.get("payload", {}).get("headers", [])}
        sender = hdrs.get("from", "Unknown")
        subject = hdrs.get("subject", "(no subject)")
        date = hdrs.get("date", "")
        snippet = html.unescape(data.get("snippet", "")).strip()
        return f"- ID: {msg_id} | From: {sender} | Subject: {subject} | Date: {date} | Snippet: {snippet}"

    def search(self, query: str, max_results: int = 5) -> str:
        limit = max(1, min(int(max_results or 5), 10))
        res = self._request("GET", "/messages", params={"q": query, "maxResults": limit})
        msgs = res.get("messages") or []
        if not msgs:
            return f"No emails found for query: {query}"

        with ThreadPoolExecutor(max_workers=min(5, len(msgs))) as pool:
            lines = list(pool.map(lambda m: self._fetch_summary(m["id"]), msgs))
        return f"Found {len(lines)} email(s):\n" + "\n".join(lines)

    def _extract_body(self, payload: dict) -> str:
        mime = payload.get("mimeType", "")
        body_data = (payload.get("body") or {}).get("data")
        if mime == "text/plain" and body_data:
            return base64.urlsafe_b64decode(body_data).decode("utf-8", errors="replace")

        parts = payload.get("parts") or []
        # Prefer text/plain
        for part in parts:
            if part.get("mimeType") == "text/plain" and (part.get("body") or {}).get("data"):
                return base64.urlsafe_b64decode(part["body"]["data"]).decode("utf-8", errors="replace")
        # Recurse into multipart children
        for part in parts:
            text = self._extract_body(part)
            if text:
                return text
        # Fallback to HTML stripped of tags
        if mime == "text/html" and body_data:
            raw_html = base64.urlsafe_b64decode(body_data).decode("utf-8", errors="replace")
            return html.unescape(re.sub(r"<[^>]+>", " ", raw_html))
        return ""

    def read_email(self, message_id: str) -> str:
        data = self._request("GET", f"/messages/{message_id}", params={"format": "full"})
        payload = data.get("payload") or {}
        hdrs = {h["name"].lower(): h["value"] for h in payload.get("headers", [])}
        body = re.sub(r"\s+", " ", self._extract_body(payload)).strip()
        if not body:
            body = html.unescape(data.get("snippet", "")).strip()
        if len(body) > 2500:
            body = body[:2500] + "... [truncated]"
        return (
            f"From: {hdrs.get('from', 'Unknown')}\n"
            f"Subject: {hdrs.get('subject', '(no subject)')}\n"
            f"Date: {hdrs.get('date', '')}\n"
            f"Body: {body}"
        )

    def _build_raw_mime(self, to: str, subject: str, body: str) -> str:
        msg = MIMEText(body)
        msg["to"] = to
        msg["subject"] = subject
        return base64.urlsafe_b64encode(msg.as_bytes()).decode("ascii")

    def draft_email(self, to: str, subject: str, body: str) -> str:
        raw = self._build_raw_mime(to, subject, body)
        res = self._request("POST", "/drafts", json={"message": {"raw": raw}})
        return f"Draft created (id={res.get('id')}) to {to} with subject '{subject}'."

    def send_email(self, to: str, subject: str, body: str) -> str:
        raw = self._build_raw_mime(to, subject, body)
        res = self._request("POST", "/messages/send", json={"raw": raw})
        return f"Email sent (id={res.get('id')}) to {to} with subject '{subject}'."


def run_oauth_flow():
    from google_auth_oauthlib.flow import InstalledAppFlow

    if not CREDENTIALS_PATH.exists():
        raise SystemExit(
            f"Missing {CREDENTIALS_PATH}.\n"
            "Download your OAuth Desktop App JSON from Google Cloud Console (Gmail API enabled)\n"
            f"and save it as {CREDENTIALS_PATH}."
        )
    flow = InstalledAppFlow.from_client_secrets_file(str(CREDENTIALS_PATH), SCOPES)
    creds = flow.run_local_server(port=0)
    TOKEN_PATH.write_text(creds.to_json(), encoding="utf-8")
    print(f"Saved Gmail OAuth token to {TOKEN_PATH}")


def run_mcp_stdio():
    gmail = GmailClient()

    def handle_tool(name: str, args: dict[str, Any]) -> str:
        if name == "list_unread_emails":
            return gmail.search("is:unread in:inbox", max_results=args.get("max_results", 5))
        if name == "search_emails":
            return gmail.search(str(args.get("query", "")), max_results=args.get("max_results", 5))
        if name == "read_email":
            return gmail.read_email(str(args.get("message_id", "")))
        if name == "draft_email":
            return gmail.draft_email(str(args.get("to", "")), str(args.get("subject", "")), str(args.get("body", "")))
        if name == "send_email":
            return gmail.send_email(str(args.get("to", "")), str(args.get("subject", "")), str(args.get("body", "")))
        return f"Unknown tool: {name}"

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue

        req_id = msg.get("id")
        method = msg.get("method", "")
        params = msg.get("params") or {}

        if method == "notifications/initialized" or req_id is None:
            continue

        try:
            if method == "initialize":
                result = {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "billy-gmail-mcp", "version": "1.0.0"},
                }
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "tools/call":
                text = handle_tool(params.get("name", ""), params.get("arguments") or {})
                result = {"content": [{"type": "text", "text": text}]}
            else:
                result = {}
            resp = {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as err:
            resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(err)}}

        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lightweight Gmail MCP server for Billy Bass")
    parser.add_argument("--auth", action="store_true", help="Run one-time OAuth sign-in to create gmail_token.json")
    args = parser.parse_args()
    if args.auth:
        run_oauth_flow()
    else:
        run_mcp_stdio()
