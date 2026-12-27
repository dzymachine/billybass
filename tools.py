import json
import time
from typing import Any, Callable

from google import genai
from google.genai import types
import requests

from config import DEEP_MODELS, DEFAULT_LOCATION, MODELS
from hardware import MotorController
from mcp_client import MCPManager
from memory import BillyMemory
from self_edit import SelfEditor

# WMO Weather interpretation codes for Open-Meteo
_WMO_CODES = {
    0: "clear skies",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "foggy",
    48: "icy fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "heavy drizzle",
    61: "light rain",
    63: "moderate rain",
    65: "heavy rain",
    71: "light snow",
    73: "moderate snow",
    75: "heavy snow",
    77: "snow grains",
    80: "light rain showers",
    81: "rain showers",
    82: "heavy rain showers",
    85: "light snow showers",
    86: "heavy snow showers",
    95: "thunderstorms",
    96: "thunderstorms with hail",
    99: "severe thunderstorms with hail",
}


def _json_schema_to_gemini(schema: dict | None) -> types.Schema:
    """Convert an MCP JSON Schema dict into a Gemini types.Schema safely."""
    if not isinstance(schema, dict):
        return types.Schema(type=types.Type.OBJECT, properties={})

    raw_type = schema.get("type", "object")
    if isinstance(raw_type, list):
        raw_type = next((t for t in raw_type if t != "null"), "string")

    type_map = {
        "object": types.Type.OBJECT,
        "string": types.Type.STRING,
        "number": types.Type.NUMBER,
        "integer": types.Type.INTEGER,
        "boolean": types.Type.BOOLEAN,
        "array": types.Type.ARRAY,
    }
    g_type = type_map.get(str(raw_type).lower(), types.Type.STRING)
    kwargs: dict[str, Any] = {"type": g_type}
    if schema.get("description"):
        kwargs["description"] = str(schema["description"])[:300]

    if g_type == types.Type.OBJECT:
        props = schema.get("properties") or {}
        kwargs["properties"] = {
            k: _json_schema_to_gemini(v)
            for k, v in props.items()
            if isinstance(v, dict)
        }
        req = schema.get("required")
        if isinstance(req, list) and req:
            kwargs["required"] = [r for r in req if r in kwargs["properties"]]
    elif g_type == types.Type.ARRAY:
        items = schema.get("items")
        kwargs["items"] = _json_schema_to_gemini(items if isinstance(items, dict) else {"type": "string"})
    elif g_type == types.Type.STRING and isinstance(schema.get("enum"), list):
        kwargs["enum"] = [str(e) for e in schema["enum"][:20]]

    return types.Schema(**kwargs)


class ToolRegistry:
    """All built-in + MCP tools available to Billy's agent loop."""

    def __init__(
        self,
        ai: genai.Client,
        memory: BillyMemory,
        motors: MotorController,
        mcp: MCPManager,
        self_editor: SelfEditor | None = None,
    ):
        self.ai = ai
        self.memory = memory
        self.motors = motors
        self.mcp = mcp
        self.self_editor = self_editor or SelfEditor()
        self.http = requests.Session()
        self._geo_cache: dict[str, tuple[float, float, str]] = {}

        self._handlers: dict[str, Callable[[dict], str]] = {
            "get_weather": self._tool_get_weather,
            "web_search": self._tool_web_search,
            "deep_dive": self._tool_deep_dive,
            "remember_fact": self._tool_remember_fact,
            "forget_fact": self._tool_forget_fact,
            "emote": self._tool_emote,
            "inspect_code": self._tool_inspect_code,
            "self_edit": self._tool_self_edit,
            "rollback_self_edit": self._tool_rollback_self_edit,
        }

    def ack_category_for(self, tool_name: str) -> str:
        """Map a tool name to a pre-cached <50ms spoken acknowledgment clip."""
        low = tool_name.lower()
        if "self_edit" in low:
            return "self_edit"
        if "weather" in low:
            return "weather"
        if "deep_dive" in low:
            return "deep_dive"
        if "search" in low and not low.startswith("mcp_"):
            return "search"
        if any(k in low for k in ("mail", "gmail", "imap", "inbox", "message", "email")):
            return "email"
        if any(k in low for k in ("remember", "forget", "memory")):
            return "memory"
        if "emote" in low:
            return "emote"
        return "default"

    def is_instant_tool(self, tool_name: str) -> bool:
        """Tools that finish in <10ms don't need a spoken 'on it' filler clip."""
        return tool_name in ("remember_fact", "forget_fact", "emote", "inspect_code")

    def gemini_tools(self) -> list[types.Tool]:
        """Build Gemini FunctionDeclarations for all built-in + MCP tools."""
        decls = [
            types.FunctionDeclaration(
                name="get_weather",
                description="Get current weather and today's forecast for a city/location. Leave location empty to use the user's remembered location.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "location": types.Schema(
                            type=types.Type.STRING,
                            description="City or place name, e.g. 'Seattle' or 'San Francisco, CA'. Optional if known in memory.",
                        ),
                    },
                ),
            ),
            types.FunctionDeclaration(
                name="web_search",
                description="Search the live web for quick current facts, news, sports scores, hours, or answers.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "query": types.Schema(
                            type=types.Type.STRING,
                            description="Concise web search query.",
                        ),
                    },
                    required=["query"],
                ),
            ),
            types.FunctionDeclaration(
                name="deep_dive",
                description="Research a topic the user is curious about or wants to learn more about. Uses live web knowledge and deeper synthesis.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "topic": types.Schema(
                            type=types.Type.STRING,
                            description="The topic or question to explore in more detail.",
                        ),
                        "focus": types.Schema(
                            type=types.Type.STRING,
                            description="Optional specific angle, e.g. 'how it works', 'history', 'recent breakthroughs'.",
                        ),
                    },
                    required=["topic"],
                ),
            ),
            types.FunctionDeclaration(
                name="remember_fact",
                description="Save a small persistent fact about the user (e.g. name, location, preferences, projects) to remember across conversations.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "key": types.Schema(
                            type=types.Type.STRING,
                            description="Short snake_case key, e.g. 'location', 'name', 'favorite_team'.",
                        ),
                        "value": types.Schema(
                            type=types.Type.STRING,
                            description="Short value to remember.",
                        ),
                    },
                    required=["key", "value"],
                ),
            ),
            types.FunctionDeclaration(
                name="forget_fact",
                description="Remove a previously remembered fact from Billy's memory.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "key": types.Schema(
                            type=types.Type.STRING,
                            description="Key or topic to forget.",
                        ),
                    },
                    required=["key"],
                ),
            ),
            types.FunctionDeclaration(
                name="emote",
                description="Physically move Billy's fish body/tail as an expression. Safe and quick.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "action": types.Schema(
                            type=types.Type.STRING,
                            enum=["tail_wag", "head_turn", "excited", "double_take", "nod"],
                            description="Which physical movement to perform.",
                        ),
                    },
                    required=["action"],
                ),
            ),
            types.FunctionDeclaration(
                name="inspect_code",
                description="Read-only inspection of Billy's own codebase (list files, read line ranges, search text, check git status or diff). Always inspect before calling self_edit.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "action": types.Schema(
                            type=types.Type.STRING,
                            enum=["list", "read", "search", "status", "diff"],
                            description="Inspection action to perform.",
                        ),
                        "path": types.Schema(
                            type=types.Type.STRING,
                            description="Relative repo file path (required for 'read', optional filter for 'search' or 'diff').",
                        ),
                        "query": types.Schema(
                            type=types.Type.STRING,
                            description="Search string or regex (required for 'search').",
                        ),
                        "start_line": types.Schema(
                            type=types.Type.INTEGER,
                            description="1-indexed start line for 'read' (default 1).",
                        ),
                        "end_line": types.Schema(
                            type=types.Type.INTEGER,
                            description="1-indexed end line for 'read' (default 140).",
                        ),
                    },
                    required=["action"],
                ),
            ),
            types.FunctionDeclaration(
                name="self_edit",
                description="Safely edit Billy's own code on a feature branch with automatic syntax, import, and test verification, auto-rollback on failure, git commit, and optional hot-reload after speaking.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "goal": types.Schema(
                            type=types.Type.STRING,
                            description="Short description of the change for the commit message.",
                        ),
                        "edits": types.Schema(
                            type=types.Type.ARRAY,
                            description="Atomic list of targeted file edits.",
                            items=types.Schema(
                                type=types.Type.OBJECT,
                                properties={
                                    "path": types.Schema(
                                        type=types.Type.STRING,
                                        description="Relative file path in Billy's repo, e.g. 'config.py' or 'tools.py'.",
                                    ),
                                    "action": types.Schema(
                                        type=types.Type.STRING,
                                        enum=["replace", "create", "delete"],
                                        description="Edit operation (default 'replace').",
                                    ),
                                    "old_text": types.Schema(
                                        type=types.Type.STRING,
                                        description="Exact existing text to replace (must match uniquely for 'replace').",
                                    ),
                                    "new_text": types.Schema(
                                        type=types.Type.STRING,
                                        description="Replacement text (or full content for 'create').",
                                    ),
                                    "replace_all": types.Schema(
                                        type=types.Type.BOOLEAN,
                                        description="Replace all matches of old_text in the file (default false).",
                                    ),
                                },
                                required=["path"],
                            ),
                        ),
                        "reload": types.Schema(
                            type=types.Type.BOOLEAN,
                            description="Hot-reload Billy after this reply finishes (default true).",
                        ),
                    },
                    required=["goal", "edits"],
                ),
            ),
            types.FunctionDeclaration(
                name="rollback_self_edit",
                description="Undo Billy's most recent self_edit commit on the feature branch, verify the restored code, and hot-reload.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "reload": types.Schema(
                            type=types.Type.BOOLEAN,
                            description="Hot-reload Billy after rolling back (default true).",
                        ),
                    },
                ),
            ),
        ]

        # Dynamically append all discovered MCP tools (email, etc.)
        for exposed_name, (srv, orig_name, tool_def) in self.mcp.tool_map.items():
            desc = (tool_def.get("description") or f"MCP tool {orig_name} on server {srv.name}").strip()
            input_schema = tool_def.get("inputSchema") or {"type": "object", "properties": {}}
            decls.append(
                types.FunctionDeclaration(
                    name=exposed_name,
                    description=f"[{srv.name}] {desc}"[:400],
                    parameters=_json_schema_to_gemini(input_schema),
                )
            )

        return [types.Tool(function_declarations=decls)]

    def execute(self, name: str, args: dict[str, Any]) -> str:
        t0 = time.time()
        try:
            if name in self._handlers:
                result = self._handlers[name](args or {})
            elif name in self.mcp.tool_map:
                result = self.mcp.call(name, args or {})
            else:
                result = f"Unknown tool: {name}"
        except Exception as err:
            result = f"Tool '{name}' encountered an error: {err}"
        dt = time.time() - t0
        preview = result.replace("\n", " ")[:120]
        print(f"  [Tool] {name}({args}) -> {dt:.2f}s | {preview}")
        return result

    # ---------------- Built-in Tool Implementations ----------------

    def _geocode(self, location: str) -> tuple[float, float, str] | None:
        key = location.strip().lower()
        if key in self._geo_cache:
            return self._geo_cache[key]
        resp = self.http.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": location, "count": 1, "language": "en", "format": "json"},
            timeout=6,
        )
        resp.raise_for_status()
        results = resp.json().get("results") or []
        if not results:
            return None
        r = results[0]
        label = ", ".join(p for p in [r.get("name"), r.get("admin1"), r.get("country_code")] if p)
        coords = (float(r["latitude"]), float(r["longitude"]), label)
        self._geo_cache[key] = coords
        return coords

    def _tool_get_weather(self, args: dict) -> str:
        loc = (args.get("location") or "").strip()
        if not loc:
            loc = self.memory.get_fact("location") or self.memory.get_fact("city") or DEFAULT_LOCATION
        if not loc:
            return "Location unknown. Ask the user what city they want the weather for, and offer to remember it."

        coords = self._geocode(loc)
        if not coords:
            return f"Could not find a location named '{loc}'."
        lat, lon, label = coords
        resp = self.http.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m",
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "temperature_unit": "fahrenheit",
                "wind_speed_unit": "mph",
                "timezone": "auto",
                "forecast_days": 1,
            },
            timeout=6,
        )
        resp.raise_for_status()
        data = resp.json()
        cur = data.get("current") or {}
        daily = data.get("daily") or {}
        code = int(cur.get("weather_code", 0))
        cond = _WMO_CODES.get(code, "mixed conditions")
        temp = round(cur.get("temperature_2m", 0))
        feels = round(cur.get("apparent_temperature", temp))
        wind = round(cur.get("wind_speed_10m", 0))
        hum = cur.get("relative_humidity_2m", 0)
        hi = round((daily.get("temperature_2m_max") or [temp])[0])
        lo = round((daily.get("temperature_2m_min") or [temp])[0])
        rain = (daily.get("precipitation_probability_max") or [0])[0]
        return (
            f"Weather for {label}: currently {temp}°F (feels like {feels}°F), {cond}, "
            f"wind {wind} mph, humidity {hum}%. Today's high {hi}°F, low {lo}°F, {rain}% chance of precipitation."
        )

    def _grounded_query(self, prompt: str, models: list[tuple[str, str]], max_tokens: int) -> str:
        last_err = None
        for model_name, think_level in models:
            try:
                resp = self.ai.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        tools=[types.Tool(google_search=types.GoogleSearch())],
                        thinking_config=types.ThinkingConfig(thinking_level=think_level),
                        max_output_tokens=max_tokens,
                    ),
                )
                text = (resp.text or "").strip()
                if text:
                    return text
            except Exception as err:
                last_err = err
        return f"Search failed: {last_err}"

    def _tool_web_search(self, args: dict) -> str:
        query = (args.get("query") or "").strip()
        if not query:
            return "Missing search query."
        prompt = (
            f"Answer this search query concisely and factually in plain text (no markdown, max 3 short sentences): {query}"
        )
        return self._grounded_query(prompt, MODELS, max_tokens=220)

    def _tool_deep_dive(self, args: dict) -> str:
        topic = (args.get("topic") or "").strip()
        focus = (args.get("focus") or "").strip()
        if not topic:
            return "Missing topic."
        focus_clause = f" focusing on {focus}" if focus else ""
        prompt = (
            f"Give an engaging, accurate, plain-text briefing about '{topic}'{focus_clause} "
            f"for a voice assistant to explain aloud. Include the core concept, 2 fascinating concrete details, "
            f"and suggest 1 natural follow-up angle the listener might want to explore next. "
            f"Keep it under 120 words, no markdown or bullet points."
        )
        return self._grounded_query(prompt, DEEP_MODELS, max_tokens=360)

    def _tool_remember_fact(self, args: dict) -> str:
        return self.memory.remember(str(args.get("key", "")), str(args.get("value", "")))

    def _tool_forget_fact(self, args: dict) -> str:
        return self.memory.forget(str(args.get("key", "")))

    def _tool_emote(self, args: dict) -> str:
        return self.motors.emote(str(args.get("action", "tail_wag")))

    def _tool_inspect_code(self, args: dict) -> str:
        return self.self_editor.inspect(
            str(args.get("action", "list")),
            path=str(args.get("path") or ""),
            query=str(args.get("query") or ""),
            start_line=int(args.get("start_line") or 1),
            end_line=int(args.get("end_line") or 140),
        )

    def _tool_self_edit(self, args: dict) -> str:
        res = self.self_editor.apply_edits(
            goal=str(args.get("goal") or ""),
            edits=list(args.get("edits") or []),
            reload=bool(args.get("reload", True)),
        )
        return json.dumps(res, ensure_ascii=False)

    def _tool_rollback_self_edit(self, args: dict) -> str:
        res = self.self_editor.rollback_last(reload=bool(args.get("reload", True)))
        return json.dumps(res, ensure_ascii=False)
