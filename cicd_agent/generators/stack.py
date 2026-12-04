"""Stack detection (workflow step 4) from files such as package.json or requirements.txt."""
from __future__ import annotations

import json
import re
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Stack:
    language: str                    # node | python | static | go | java | unknown
    framework: str | None = None
    runtime_version: str | None = None
    package_manager: str | None = None
    port: int = 8080
    build_cmd: str | None = None
    start_cmd: str | None = None
    lint_cmd: str | None = None
    test_cmd: str | None = None
    install_cmd: str | None = None
    sandbox_image: str = "alpine:3.20"
    entry: str | None = None
    env_vars: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _read(p: Path) -> str:
    try:
        return p.read_text(errors="ignore")
    except OSError:
        return ""


_SKIP = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build", "deploy"}


def _source_files(root: Path, exts: tuple[str, ...]):
    for p in root.rglob("*"):
        if p.suffix in exts and p.is_file() and not any(s in p.parts for s in _SKIP):
            yield p


def _env_vars(root: Path, exts: tuple[str, ...], patterns: list[str]) -> list[str]:
    found: set[str] = set()
    regs = [re.compile(p) for p in patterns]
    for f in _source_files(root, exts):
        txt = _read(f)
        for r in regs:
            found.update(r.findall(txt))
    return sorted(v for v in found if v not in {"PORT", "NODE_ENV"})


def detect_stack(root: Path) -> Stack:
    root = Path(root)
    pkg = root / "package.json"
    if pkg.exists():
        return _node(root, json.loads(_read(pkg) or "{}"))
    if (root / "requirements.txt").exists() or (root / "pyproject.toml").exists():
        return _python(root)
    if (root / "go.mod").exists():
        return Stack("go", runtime_version="1.22", port=8080, build_cmd="go build -o app .",
                     start_cmd="./app", test_cmd="go test ./...", lint_cmd="go vet ./...",
                     sandbox_image="golang:1.22", install_cmd="go mod download",
                     env_vars=_env_vars(root, (".go",), [r'os\.Getenv\("([A-Z0-9_]+)"\)']))
    if (root / "pom.xml").exists():
        return Stack("java", framework="maven", runtime_version="21", port=8080,
                     build_cmd="mvn -q -DskipTests package", test_cmd="mvn -q test",
                     start_cmd="java -jar app.jar", sandbox_image="maven:3.9-eclipse-temurin-21")
    if (root / "index.html").exists():
        return Stack("static", framework="nginx", port=80, sandbox_image="nginx:1.27-alpine")
    return Stack("unknown")


def _node(root: Path, pkg: dict) -> Stack:
    deps = {**pkg.get("dependencies", {}), **pkg.get("devDependencies", {})}
    scripts = pkg.get("scripts", {})
    fw = next((f for f in ("next", "vite", "@nestjs/core", "express", "fastify", "react-scripts") if f in deps), None)
    pm = "pnpm" if (root / "pnpm-lock.yaml").exists() else "yarn" if (root / "yarn.lock").exists() else "npm"
    install = {"npm": "npm ci" if (root / "package-lock.json").exists() else "npm install",
               "yarn": "yarn install --frozen-lockfile", "pnpm": "pnpm install --frozen-lockfile"}[pm]
    run = "npm run" if pm == "npm" else pm
    engines = str(pkg.get("engines", {}).get("node", ""))
    m = re.search(r"(\d{2})", engines)
    version = m.group(1) if m else "22"
    port = 3000
    for f in _source_files(root, (".js", ".ts", ".mjs", ".cjs")):
        pm_ = re.search(r"PORT\s*\|\|\s*(\d{2,5})", _read(f)) or re.search(r"listen\(\s*(\d{2,5})", _read(f))
        if pm_:
            port = int(pm_.group(1)); break
    static_spa = fw in ("vite", "react-scripts") and "start" not in scripts
    return Stack(
        language="node", framework=fw, runtime_version=version, package_manager=pm, port=80 if static_spa else port,
        install_cmd=install,
        build_cmd=f"{run} build" if "build" in scripts else None,
        start_cmd=None if static_spa else (f"{run} start" if "start" in scripts else f"node {pkg.get('main', 'index.js')}"),
        lint_cmd=f"{run} lint" if "lint" in scripts else None,
        test_cmd=f"{run} test" if "test" in scripts and "no test specified" not in scripts["test"] else None,
        sandbox_image=f"node:{version}-slim", entry=pkg.get("main"),
        env_vars=_env_vars(root, (".js", ".ts", ".mjs", ".cjs"), [r"process\.env\.([A-Z0-9_]+)"]),
    )


def _python(root: Path) -> Stack:
    reqs = _read(root / "requirements.txt").lower()
    if (root / "pyproject.toml").exists():
        try:
            data = tomllib.loads(_read(root / "pyproject.toml"))
            reqs += " ".join(data.get("project", {}).get("dependencies", [])).lower()
        except tomllib.TOMLDecodeError:
            pass
    fw = next((f for f in ("fastapi", "flask", "django", "streamlit") if f in reqs), None)
    entry = next((c for c in ("main.py", "app.py", "app/main.py", "src/main.py", "manage.py", "server.py")
                  if (root / c).exists()), None)
    module = (entry or "main.py")[:-3].replace("/", ".")
    port, start = 8000, f"python {entry or 'main.py'}"
    if fw == "fastapi":
        start = f"uvicorn {module}:app --host 0.0.0.0 --port 8000"
    elif fw == "flask":
        port, start = 5000, f"gunicorn -b 0.0.0.0:5000 {module}:app"
    elif fw == "django":
        proj = next((p.parent.name for p in root.glob("*/wsgi.py")), "config")
        start = f"gunicorn -b 0.0.0.0:8000 {proj}.wsgi:application"
    elif fw == "streamlit":
        port, start = 8501, f"streamlit run {entry or 'app.py'} --server.port 8501 --server.address 0.0.0.0"
    has_tests = (root / "tests").exists() or any(root.glob("test_*.py"))
    return Stack(
        language="python", framework=fw, runtime_version="3.12", package_manager="pip", port=port,
        install_cmd="pip install -r requirements.txt" if (root / "requirements.txt").exists() else "pip install .",
        start_cmd=start, entry=entry,
        lint_cmd="pip install -q ruff && ruff check .",
        test_cmd="pip install -q pytest pytest-cov && python -m pytest -q -p no:cacheprovider --cov=. --cov-report=json:coverage.json" if has_tests else None,
        sandbox_image="python:3.12-slim",
        env_vars=_env_vars(root, (".py",), [r'os\.environ\[["\']([A-Z0-9_]+)["\']\]',
                                            r'os\.(?:getenv|environ\.get)\(["\']([A-Z0-9_]+)["\']']),
    )
