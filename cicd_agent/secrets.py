"""Secrets manager access (section 7 of the prompt).

Only the tool layer calls this module. The LLM and messages only ever see a
`credentials_ref`, never the values. Every value loaded is registered for redaction, so
it is masked if it shows up in logs, messages or files written by the agent.

credentials_ref formats:
  env:PREFIX              -> reads env vars PREFIX_<NAME>, returned as {<NAME>: value}
  file:/path/vault.json#k -> reads key k (a dict) from a JSON vault file
  (add `keyvault:`, `aws-sm:` or `vault:` resolvers here for a real secrets manager)
"""
from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path

_known: set[str] = set()
_lock = threading.Lock()

_PATTERNS = [
    re.compile(r'''(?i)(password|passwd|secret|token|api[_-]?key|client[_-]?secret|access[_-]?key)(\s*[=:]\s*)([^\s"',}\]]+)'''),
    re.compile(r"AKIA[0-9A-Z]{16}"),                       # AWS access key id
    re.compile(r"ghp_[A-Za-z0-9]{30,}"),                   # GitHub token
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
]


class SecretsError(RuntimeError):
    pass


def _register(values: dict[str, str]) -> None:
    with _lock:
        for v in values.values():
            if isinstance(v, str) and len(v) >= 4:
                _known.add(v)


def resolve(credentials_ref: str | None) -> dict[str, str]:
    if not credentials_ref:
        return {}
    kind, _, rest = credentials_ref.partition(":")
    if kind == "env":
        prefix = rest.rstrip("_") + "_"
        values = {k[len(prefix):]: v for k, v in os.environ.items() if k.startswith(prefix)}
    elif kind == "file":
        path, _, key = rest.partition("#")
        data = json.loads(Path(path).read_text())
        values = data[key] if key else data
    else:
        raise SecretsError(f"Unsupported credentials_ref type '{kind}'")
    if not values:
        raise SecretsError(f"No credentials found for reference '{credentials_ref}'")
    _register(values)
    return values


def redact(text: str) -> str:
    if not text:
        return text
    with _lock:
        known = sorted(_known, key=len, reverse=True)
    for v in known:
        text = text.replace(v, "***")
    text = _PATTERNS[0].sub(lambda m: f"{m.group(1)}{m.group(2)}***", text)
    for p in _PATTERNS[1:]:
        text = p.sub("***", text)
    return text


def redact_obj(obj):
    """Redact every string inside a JSON-like structure."""
    if isinstance(obj, str):
        return redact(obj)
    if isinstance(obj, dict):
        return {k: redact_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [redact_obj(v) for v in obj]
    return obj


def scan_for_exposed_secrets(root: Path, max_files: int = 2000) -> list[str]:
    """Return repo files that look like they contain a real secret (safety stop, section 7)."""
    hits: list[str] = []
    skip = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build"}
    strong = _PATTERNS[1:]
    for i, p in enumerate(root.rglob("*")):
        if i > max_files:
            break
        if any(part in skip for part in p.parts) or not p.is_file() or p.stat().st_size > 512_000:
            continue
        if p.name in (".env",) or p.suffix in (".pem", ".key"):
            hits.append(str(p.relative_to(root)))
            continue
        try:
            txt = p.read_text(errors="ignore")
        except OSError:
            continue
        if any(pt.search(txt) for pt in strong):
            hits.append(str(p.relative_to(root)))
    return hits
