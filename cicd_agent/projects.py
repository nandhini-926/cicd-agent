"""Project registry: import a GitHub repository or a local directory, keep a local mirror the
agent pulls exact commits from, analyse the code, and store the client's config.

A registered project means the Orchestrator (or the dashboard, through the Orchestrator)
can start a run with just {"project_id": ...}: the agent fetches the latest commit of the
project's branch, pins the run to that exact commit, and finds repo + config itself.

GitHub: public repositories need nothing. For private repositories and for listing "your"
repositories, set GITHUB_TOKEN (a fine-grained token with read access to contents). The
token is only used by this module, is never written to logs, and never reaches the model.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from . import secrets as secrets_mgr
from .config import ClientConfig
from .generators.stack import detect_stack

GITHUB_RE = re.compile(r"^(?:https?://github\.com/|git@github\.com:)?([\w.-]+)/([\w.-]+?)(?:\.git)?/?$")
SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build", ".next", "vendor", "target"}


class ProjectError(RuntimeError):
    pass


def github_token() -> str | None:
    tok = os.getenv("GITHUB_TOKEN") or None
    if tok:
        secrets_mgr._register({"GITHUB_TOKEN": tok})
    return tok


def parse_github(repo: str) -> tuple[str, str]:
    m = GITHUB_RE.match((repo or "").strip())
    if not m:
        raise ProjectError("Give a GitHub repository as owner/name or https://github.com/owner/name")
    return m.group(1), m.group(2)


def repo_token(credentials_ref: str | None) -> str | None:
    """The client's repository token, from the secrets manager (section 5). Falls back to GITHUB_TOKEN for public search."""
    if credentials_ref:
        vals = secrets_mgr.resolve(credentials_ref)
        for k in ("GIT_TOKEN", "GITHUB_TOKEN", "TOKEN", "PAT"):
            if vals.get(k):
                return vals[k]
        raise ProjectError(f"No GIT_TOKEN found under the secret reference {credentials_ref}")
    return github_token()


def clone_url(owner: str, name: str, token: str | None = None) -> str:
    tok = token if token is not None else github_token()
    return f"https://x-access-token:{tok}@github.com/{owner}/{name}.git" if tok else f"https://github.com/{owner}/{name}.git"


def authed_url(origin: str, token: str | None) -> str:
    """URL with credentials for git. GitHub owner/name or https URLs get the token; local paths stay as they are."""
    if GITHUB_RE.match(origin or "") and ("github.com" in origin or not origin.startswith(("/", ".", "file:"))):
        o, n = parse_github(origin)
        return clone_url(o, n, token or None) if token else f"https://github.com/{o}/{n}.git"
    if token and origin.startswith("https://"):
        return origin.replace("https://", f"https://oauth2:{token}@", 1)
    return origin


def check_access(origin: str, token: str | None) -> dict:
    """Section 5.1: confirm the repository is reachable and the access works, in plain words."""
    try:
        heads = _git(["ls-remote", "--heads", authed_url(origin, token)], timeout=60)
    except ProjectError as e:
        msg = str(e).lower()
        if "authentication" in msg or "403" in msg or "401" in msg or "could not read username" in msg:
            why = "The repository refused the access token. Check that the token is valid, not expired, and has read access."
        elif "not found" in msg or "repository" in msg and "exist" in msg:
            why = "The repository was not found. Check the link, or that the token can see this (private) repository."
        elif "could not resolve host" in msg or "timed out" in msg:
            why = "The repository host could not be reached from the agent. Check the link and the network."
        else:
            why = f"The repository could not be read: {str(e)[:200]}"
        return {"ok": False, "reason": why}
    branches = sorted(l.split("refs/heads/", 1)[1] for l in heads.splitlines() if "refs/heads/" in l)
    return {"ok": True, "branches": branches}


PROTECTED = {"main", "master", "trunk", "production", "prod", "release"}


def push_branch(workdir: Path, origin: str, token: str | None, branch: str, default_branch: str | None) -> dict:
    """Section 5: generated files go on a separate branch for the client to review and merge. Never main/default."""
    if branch in PROTECTED or (default_branch and branch == default_branch) or not branch.startswith("cicd/"):
        raise ProjectError(f"Refusing to push to '{branch}': the agent only pushes to its own cicd/* branches.")
    _git(["push", "--quiet", "--force", authed_url(origin, token), f"HEAD:refs/heads/{branch}"], workdir, timeout=300)
    return {"branch": branch, "remote": origin}


def _git(args: list[str], cwd: Path | None = None, timeout: int = 300) -> str:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    p = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=timeout, env=env)
    if p.returncode:
        raise ProjectError(secrets_mgr.redact(p.stderr.strip()[-400:]) or f"git {args[0]} failed")
    return p.stdout.strip()


# ---------------------------------------------------------------- GitHub helpers
def github_status() -> dict:
    tok = github_token()
    if not tok:
        return {"connected": False, "mode": "public", "detail": "Public repositories only. Set GITHUB_TOKEN for private ones."}
    try:
        r = httpx.get("https://api.github.com/user", headers={"Authorization": f"Bearer {tok}"}, timeout=10)
        if r.status_code == 200:
            u = r.json()
            return {"connected": True, "mode": "token", "login": u.get("login"), "name": u.get("name"), "avatar": u.get("avatar_url")}
        return {"connected": False, "mode": "token", "detail": f"GitHub rejected the token (HTTP {r.status_code})"}
    except httpx.HTTPError as e:
        return {"connected": False, "mode": "token", "detail": f"GitHub not reachable: {type(e).__name__}"}


def github_repos(q: str = "") -> list[dict]:
    """With a token: the user's repositories filtered by q. Without: public search."""
    tok = github_token()
    pick = lambda r: {"full_name": r["full_name"], "description": r.get("description"), "private": r.get("private", False),
                      "default_branch": r.get("default_branch"), "stars": r.get("stargazers_count", 0),
                      "language": r.get("language"), "updated": r.get("pushed_at")}
    try:
        if tok:
            r = httpx.get("https://api.github.com/user/repos", params={"per_page": 100, "sort": "pushed"},
                          headers={"Authorization": f"Bearer {tok}"}, timeout=15)
            r.raise_for_status()
            items = [pick(x) for x in r.json()]
            return [x for x in items if q.lower() in x["full_name"].lower()][:30]
        if len(q.strip()) < 2:
            return []
        if "/" in q and GITHUB_RE.match(q.strip()):
            o, n = parse_github(q)
            return [{"full_name": f"{o}/{n}", "description": "Use this repository", "private": False,
                     "default_branch": None, "stars": None, "language": None, "updated": None}]
        r = httpx.get("https://api.github.com/search/repositories", params={"q": f"{q} in:name", "per_page": 15},
                      headers={"Accept": "application/vnd.github+json"}, timeout=15)
        r.raise_for_status()
        return [pick(x) for x in r.json().get("items", [])]
    except httpx.HTTPStatusError as e:
        why = "GitHub's search rate limit was hit; wait a minute (or set GITHUB_TOKEN)" if e.response.status_code in (403, 429) \
            else f"GitHub answered HTTP {e.response.status_code}"
        raise ProjectError(f"{why}. You can still type owner/name.")
    except httpx.HTTPError as e:
        raise ProjectError(f"GitHub not reachable ({type(e).__name__}). You can still type owner/name.")


def github_branches(repo: str) -> dict:
    """Branches via `git ls-remote` (no API rate limit)."""
    o, n = parse_github(repo)
    url = clone_url(o, n)
    heads = _git(["ls-remote", "--heads", url], timeout=60)
    branches = sorted(l.split("refs/heads/", 1)[1] for l in heads.splitlines() if "refs/heads/" in l)
    default = None
    try:
        sym = _git(["ls-remote", "--symref", url, "HEAD"], timeout=60)
        m = re.search(r"ref: refs/heads/(\S+)\s+HEAD", sym)
        default = m.group(1) if m else None
    except ProjectError:
        pass
    if not branches:
        raise ProjectError("Repository has no branches, or it does not exist / is private without a token")
    return {"repo": f"{o}/{n}", "branches": branches, "default": default or ("main" if "main" in branches else branches[0])}


# ---------------------------------------------------------------- code analysis ("understand the code")
CATEGORIES = [
    ("Source code", {".py", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".go", ".java", ".kt", ".rb", ".php", ".cs", ".rs"}),
    ("Templates / HTML", {".html", ".htm", ".ejs", ".hbs", ".pug", ".jinja", ".j2", ".vue", ".svelte"}),
    ("Styles", {".css", ".scss", ".sass", ".less"}),
    ("Configuration", {".json", ".yml", ".yaml", ".toml", ".ini", ".cfg", ".env", ".xml"}),
    ("Docs", {".md", ".rst", ".txt"}),
]
LANG = {".py": "Python", ".js": "JavaScript", ".mjs": "JavaScript", ".cjs": "JavaScript", ".jsx": "JavaScript",
        ".ts": "TypeScript", ".tsx": "TypeScript", ".go": "Go", ".java": "Java", ".kt": "Kotlin", ".rb": "Ruby",
        ".php": "PHP", ".cs": "C#", ".rs": "Rust"}
DB_HINTS = {"pg": "PostgreSQL", "postgres": "PostgreSQL", "psycopg2": "PostgreSQL", "psycopg": "PostgreSQL", "asyncpg": "PostgreSQL",
            "mysql": "MySQL", "mysql2": "MySQL", "pymysql": "MySQL", "mongoose": "MongoDB", "mongodb": "MongoDB", "pymongo": "MongoDB",
            "redis": "Redis", "ioredis": "Redis", "sqlite3": "SQLite", "better-sqlite3": "SQLite", "prisma": "Database (Prisma)",
            "@prisma/client": "Database (Prisma)", "sqlalchemy": "SQL database", "sequelize": "SQL database", "typeorm": "SQL database"}
AUTH_HINTS = {"jsonwebtoken": "JWT", "pyjwt": "JWT", "jose": "JWT", "passport": "Passport", "bcrypt": "Passwords",
              "bcryptjs": "Passwords", "flask-login": "Session login", "next-auth": "NextAuth", "authlib": "OAuth"}
EXT_HINTS = {"stripe": "Payments (Stripe)", "razorpay": "Payments (Razorpay)", "nodemailer": "Email", "@sendgrid/mail": "Email",
             "twilio": "SMS (Twilio)", "aws-sdk": "AWS", "@aws-sdk/client-s3": "AWS S3", "boto3": "AWS", "openai": "OpenAI",
             "axios": "HTTP APIs", "requests": "HTTP APIs", "httpx": "HTTP APIs", "node-fetch": "HTTP APIs"}
ENDPOINT_RE = re.compile(r"""(?:app|router|api|bp|blueprint)\.(?:get|post|put|patch|delete|route)\s*\(\s*['"]|@(?:app|router|api|bp)\.(?:get|post|put|patch|delete|route)\(""")


def _deps(root: Path) -> set[str]:
    deps: set[str] = set()
    pkg = root / "package.json"
    if pkg.exists():
        try:
            d = json.loads(pkg.read_text(errors="ignore"))
            deps |= {k.lower() for k in {**d.get("dependencies", {}), **d.get("devDependencies", {})}}
        except ValueError:
            pass
    for req in ("requirements.txt", "requirements-dev.txt"):
        f = root / req
        if f.exists():
            for line in f.read_text(errors="ignore").splitlines():
                m = re.match(r"\s*([A-Za-z0-9_.\-]+)", line)
                if m and not line.strip().startswith("#"):
                    deps.add(m.group(1).lower())
    py = root / "pyproject.toml"
    if py.exists():
        deps |= {m.lower() for m in re.findall(r'"([A-Za-z0-9_.\-]+)\s*[<>=~!]?', py.read_text(errors="ignore"))}
    return deps


def analyse(root: Path) -> dict:
    files, cats, langs, tests, endpoints, big = 0, {}, {}, 0, 0, 0
    for p in root.rglob("*"):
        if not p.is_file() or any(s in p.parts for s in SKIP_DIRS):
            continue
        files += 1
        ext = p.suffix.lower()
        rel = p.relative_to(root).as_posix().lower()
        for name, exts in CATEGORIES:
            if ext in exts:
                cats[name] = cats.get(name, 0) + 1
                break
        if ext in LANG:
            langs[LANG[ext]] = langs.get(LANG[ext], 0) + 1
            if re.search(r"(^|/)(tests?|__tests__|spec)/|(_test|\.test|\.spec|test_)", rel):
                tests += 1
            elif p.stat().st_size < 400_000:
                endpoints += len(ENDPOINT_RE.findall(p.read_text(errors="ignore")))
        if p.stat().st_size > 5_000_000:
            big += 1
    if tests:
        cats["Tests"] = tests
    stack = detect_stack(root)
    deps = _deps(root)
    dbs = sorted({v for k, v in DB_HINTS.items() if k in deps})
    auth = sorted({v for k, v in AUTH_HINTS.items() if k in deps})
    ext = sorted({v for k, v in EXT_HINTS.items() if k in deps})
    frontend = next((f for f in ("react", "next", "vue", "svelte", "@angular/core") if f in deps), None)
    if not frontend and cats.get("Templates / HTML"):
        frontend = "html"
    signals = [
        {"label": "Dockerfile already in repo", "on": (root / "Dockerfile").exists(), "kind": "info"},
        {"label": "Lockfile present", "on": any((root / f).exists() for f in ("package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "Pipfile.lock", "go.sum")), "kind": "good"},
        {"label": "Unit tests found", "on": bool(tests), "kind": "good"},
        {"label": "Test script defined", "on": bool(stack.test_cmd), "kind": "good"},
        {"label": "Lint script defined", "on": bool(stack.lint_cmd), "kind": "good"},
        {"label": "Existing CI (.github/workflows)", "on": (root / ".github" / "workflows").exists(), "kind": "info"},
        {"label": "Security + test reports", "on": (root / "reports" / "security_report.json").exists() and (root / "reports" / "test_report.json").exists(), "kind": "good"},
        {"label": f"{len(stack.env_vars)} environment variables", "on": bool(stack.env_vars), "kind": "warn"},
        {"label": ".env file committed", "on": (root / ".env").exists(), "kind": "bad"},
        {"label": "Very large files", "on": bool(big), "kind": "warn"},
    ]
    components = [{"id": "users", "label": "Users / Clients", "sub": "browsers · API consumers"}]
    if frontend:
        components.append({"id": "frontend", "label": {"react": "React frontend", "next": "Next.js app", "vue": "Vue frontend",
                           "svelte": "Svelte frontend", "@angular/core": "Angular frontend"}.get(frontend, "Web pages"), "sub": "UI · client-side"})
    if stack.language != "static":
        components.append({"id": "backend", "label": f"{(stack.framework or stack.language).title()} backend".replace("Express backend", "Express backend"),
                           "sub": f"{endpoints} endpoints detected · port {stack.port}"})
    if auth:
        components.append({"id": "auth", "label": "Authentication", "sub": ", ".join(auth)})
    if dbs:
        components.append({"id": "db", "label": " / ".join(dbs[:2]), "sub": "data store"})
    if ext:
        components.append({"id": "ext", "label": "External services", "sub": ", ".join(ext[:3])})
    return {"files": files, "categories": cats, "languages": dict(sorted(langs.items(), key=lambda x: -x[1])),
            "stack": stack.to_dict(), "signals": signals, "components": components, "endpoints": endpoints,
            "databases": dbs, "auth": auth, "external": ext, "deployable": stack.language != "unknown"}


# ---------------------------------------------------------------- registry
class ProjectRegistry:
    def __init__(self, data_dir: Path) -> None:
        self.dir = Path(data_dir) / "projects"
        self.repos = Path(data_dir) / "repos"
        self.configs = Path(data_dir) / "configs"
        for d in (self.dir, self.repos, self.configs):
            d.mkdir(parents=True, exist_ok=True)

    def _file(self, pid: str) -> Path:
        return self.dir / f"{pid}.json"

    def list(self) -> list[dict]:
        out = [json.loads(p.read_text()) for p in self.dir.glob("*.json")]
        return sorted(out, key=lambda x: x.get("created_at", ""), reverse=True)

    def get(self, pid: str) -> dict | None:
        f = self._file(pid)
        return json.loads(f.read_text()) if f.exists() else None

    def save(self, proj: dict) -> dict:
        self._file(proj["project_id"]).write_text(json.dumps(proj, indent=2))
        return proj

    def _slug(self, name: str) -> str:
        base = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:40] or "project"
        pid, i = base, 2
        while self._file(pid).exists():
            pid, i = f"{base}_{i}", i + 1
        return pid

    def register(self, body: dict) -> dict:
        source = body.get("source", "github")
        if source == "github":
            owner, repo = parse_github(body.get("repo", ""))
            name = body.get("name") or repo
        elif source == "local":
            path = Path(body.get("path") or "").expanduser()
            if not path.is_dir():
                raise ProjectError(f"Folder not found on the agent machine: {path}")
            name = body.get("name") or path.name
        else:
            raise ProjectError("source must be 'github' or 'local'")
        pid = body.get("project_id") or self._slug(name)
        mirror = self.repos / f"{pid}.git"
        if mirror.exists():
            shutil.rmtree(mirror)
        t0 = time.time()
        cref = body.get("credentials_ref") or None
        token = repo_token(cref) if source == "github" else None
        if source == "github":
            acc = check_access(f"{owner}/{repo}", token)
            if not acc["ok"]:
                raise ProjectError(acc["reason"])
            _git(["clone", "--quiet", "--mirror", clone_url(owner, repo, token), str(mirror)], timeout=600)
            branch = body.get("branch") or _git(["symbolic-ref", "--short", "HEAD"], mirror)
            origin = f"https://github.com/{owner}/{repo}"
        else:
            branch = self._snapshot_local(path, mirror, body.get("branch"))
            origin = str(path)
        proj = {"project_id": pid, "name": name, "source": source, "origin": origin, "branch": branch,
                "credentials_ref": cref, "default_branch": branch,
                "mirror": str(mirror), "config_ref": str(self.configs / f"{pid}.json"),
                "created_at": datetime.now(timezone.utc).isoformat(), "import_ms": int((time.time() - t0) * 1000)}
        cfg = self._config(pid, body)
        Path(proj["config_ref"]).write_text(cfg.model_dump_json(indent=2))
        self.save(proj)
        return self.refresh(pid)

    def _snapshot_local(self, path: Path, mirror: Path, branch: str | None) -> str:
        """A local git repo is mirrored as-is. A plain folder is committed as a snapshot so runs pin an exact version."""
        if (path / ".git").exists():
            _git(["clone", "--quiet", "--mirror", str(path.resolve()), str(mirror)])
            return branch or _git(["symbolic-ref", "--short", "HEAD"], mirror)
        work = Path(tempfile.mkdtemp(prefix="snap-"))
        try:
            shutil.copytree(path, work / "src", ignore=shutil.ignore_patterns(*SKIP_DIRS))
            src = work / "src"
            _git(["init", "-q", "-b", "main"], src)
            if mirror.exists():
                # build on the previous snapshot, and only add a commit when the folder actually changed
                _git(["fetch", "-q", str(mirror), "main"], src)
                _git(["reset", "-q", "--soft", "FETCH_HEAD"], src)
                _git(["add", "-A"], src)
                if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=src).returncode == 0:
                    return "main"
                _git(["-c", "user.name=cicd-agent", "-c", "user.email=cicd@local", "commit", "-qm", "snapshot"], src)
                _git(["push", "-q", str(mirror), "main"], src)
            else:
                _git(["add", "-A"], src)
                _git(["-c", "user.name=cicd-agent", "-c", "user.email=cicd@local", "commit", "-qm", "snapshot", "--allow-empty"], src)
                _git(["clone", "--quiet", "--mirror", str(src), str(mirror)])
        finally:
            shutil.rmtree(work, ignore_errors=True)
        return "main"

    @staticmethod
    def _config(pid: str, body: dict) -> ClientConfig:
        data = {"project_id": pid}
        for k in ("hosting", "ci", "cd", "approvals", "notifications", "max_build_retries", "budget_limit", "approval_timeout_s"):
            if body.get(k) is not None:
                data[k] = body[k]
        return ClientConfig.model_validate(data)

    def refresh(self, pid: str) -> dict:
        """Fetch the latest commits, pin the branch head, and analyse that commit."""
        proj = self.get(pid)
        if not proj:
            raise ProjectError(f"Unknown project {pid}")
        mirror = Path(proj["mirror"])
        if proj["source"] == "github":
            owner, repo = parse_github(proj["origin"])
            _git(["remote", "set-url", "origin", clone_url(owner, repo, repo_token(proj.get("credentials_ref")))], mirror)
            _git(["fetch", "--quiet", "--prune", "origin", "+refs/heads/*:refs/heads/*", "+refs/tags/*:refs/tags/*"], mirror, timeout=600)
            _git(["remote", "set-url", "origin", f"https://github.com/{owner}/{repo}.git"], mirror)   # no token at rest
        elif not (Path(proj["origin"]) / ".git").exists():
            self._snapshot_local(Path(proj["origin"]), mirror, proj["branch"])
        else:
            _git(["fetch", "--quiet", "--prune", "origin", "+refs/heads/*:refs/heads/*"], mirror)
        sha = _git(["rev-parse", f"{proj['branch']}^{{commit}}"], mirror)
        info = _git(["log", "-1", "--format=%an%x1f%s%x1f%cI", sha], mirror).split("\x1f")
        work = Path(tempfile.mkdtemp(prefix="analyse-"))
        try:
            _git(["clone", "--quiet", "--no-checkout", str(mirror), str(work / "src")])
            _git(["-c", "advice.detachedHead=false", "checkout", "--quiet", sha], work / "src")
            analysis = analyse(work / "src")
        finally:
            shutil.rmtree(work, ignore_errors=True)
        proj.update(commit=sha, version=sha[:7], commit_author=info[0], commit_message=info[1][:120],
                    commit_date=info[2] if len(info) > 2 else None, analysis=analysis,
                    refreshed_at=datetime.now(timezone.utc).isoformat())
        return self.save(proj)

    def task_for(self, pid: str, ref: str | None = None) -> dict:
        """Fill a task from the registry: latest commit of the branch (or the given ref), exact and pinned."""
        proj = self.refresh(pid)
        sha = proj["commit"]
        if ref and ref != proj["branch"]:
            sha = _git(["rev-parse", f"{ref}^{{commit}}"], Path(proj["mirror"]))
        return {"project_id": pid, "repo_path": proj["mirror"], "config_ref": proj["config_ref"],
                "version": sha[:7], "commit": sha, "ref": ref or proj["branch"], "source": proj["source"],
                "origin": proj["origin"], "git_credentials_ref": proj.get("credentials_ref"),
                "default_branch": proj.get("default_branch") or proj["branch"]}
