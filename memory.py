import json
from pathlib import Path
import threading
import time

from config import MEMORY_FILE

MAX_FACTS = 40
MAX_NOTES = 10


class BillyMemory:
    """Lightweight JSON-backed persistent memory for Billy (Pi 3 friendly)."""

    def __init__(self, path: Path = MEMORY_FILE):
        self.path = Path(path)
        self._lock = threading.Lock()
        self.data = {"facts": {}, "notes": []}
        self._load()

    def _load(self):
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self.data["facts"] = dict(raw.get("facts") or {})
                self.data["notes"] = list(raw.get("notes") or [])
        except Exception as err:
            print(f"[Memory] Could not load {self.path}: {err}")

    def _save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    def remember(self, key: str, value: str) -> str:
        clean_key = key.strip().lower().replace(" ", "_")[:50]
        clean_val = value.strip()[:240]
        if not clean_key or not clean_val:
            return "Nothing saved: key and value are required."
        with self._lock:
            self.data["facts"][clean_key] = clean_val
            # Trim oldest facts if over limit
            while len(self.data["facts"]) > MAX_FACTS:
                oldest = next(iter(self.data["facts"]))
                del self.data["facts"][oldest]
            self._save()
        return f"Remembered {clean_key}: {clean_val}"

    def forget(self, key: str) -> str:
        clean_key = key.strip().lower().replace(" ", "_")
        with self._lock:
            if clean_key in self.data["facts"]:
                del self.data["facts"][clean_key]
                self._save()
                return f"Forgot {clean_key}."
            # Fuzzy fallback: remove keys containing the term
            matches = [k for k in list(self.data["facts"]) if clean_key in k]
            if matches:
                for k in matches:
                    del self.data["facts"][k]
                self._save()
                return f"Forgot {', '.join(matches)}."
        return f"No memory found matching '{key}'."

    def add_note(self, note: str) -> str:
        clean = note.strip()[:240]
        if not clean:
            return "Empty note ignored."
        with self._lock:
            self.data["notes"].append({"ts": int(time.time()), "text": clean})
            self.data["notes"] = self.data["notes"][-MAX_NOTES:]
            self._save()
        return f"Saved note: {clean}"

    def get_fact(self, key: str, default: str = "") -> str:
        with self._lock:
            return self.data["facts"].get(key.strip().lower(), default)

    def format_for_prompt(self) -> str:
        """Compact memory block injected into system instructions (~50-150 tokens)."""
        with self._lock:
            facts = dict(self.data["facts"])
            notes = list(self.data["notes"][-5:])
        if not facts and not notes:
            return ""
        lines = ["\nMEMORY (what you remember about the user):"]
        for k, v in facts.items():
            lines.append(f"- {k}: {v}")
        if notes:
            lines.append("Recent notes:")
            for n in notes:
                lines.append(f"- {n.get('text', '')}")
        return "\n".join(lines) + "\n"
