"""Run reports and stage analytics, built only from the event log (the audit trail).

run_stages(): for one run, every stage with: what the agent did, passed / failed / skipped,
               how long it took, and why it failed (with log references).
stage_stats(): across runs, per stage: how many runs reached it, passed, failed, and the
               pass % / fail % (of runs that reached the stage), plus the most common failure.
render_html(): a self-contained, printable HTML report for one run.
"""
from __future__ import annotations

import html
from collections import Counter

# key, label, group
STAGES = [
    ("config", "Check task + settings", "Prepare"), ("pull", "Get code", "Prepare"), ("stack", "Understand the code", "Prepare"),
    ("plan", "Plan", "Prepare"), ("files", "Write deploy files", "Prepare"),
    ("build", "Build", "CI"), ("lint", "Lint", "CI"), ("tests", "Unit tests", "CI"), ("reports", "Security + test reports", "CI"),
    ("push", "Save deploy files", "CI"),
    ("approve_prov", "Approve resources", "Provision"), ("provision", "Provision", "Provision"), ("image", "Build + push image", "Provision"),
    ("staging", "Deploy to staging", "Staging"), ("staging_health", "Staging health + smoke", "Staging"),
    ("signoff", "Production sign-off", "Production"), ("promote", "Promote image", "Production"),
    ("production", "Deploy to production", "Production"),
    ("prod_health", "Production health", "Production"),
]
LABEL = {k: l for k, l, _ in STAGES}
FAIL_STAGE = {  # run.stage value when the run stopped -> report stage key
    "start": "config", "inspect": "config", "get_code": "pull", "analyze": "stack", "findings": "stack", "plan": "plan",
    "deploy_files": "files", "ci_reports": "reports", "settings": "push", "cost": "approve_prov", "approve_no_tests": "tests",
    "build_image": "image", "promote": "promote", "decision": "prod_health", "update": "prod_health",
    "validate_task": "pull", "pull_code": "pull", "load_config": "config", "detect_stack": "stack",
    "ci_build": "build", "ci_lint": "lint", "ci_tests": "tests", "ci_coverage": "tests", "ci_report_gate": "reports",
    "push_files": "push", "approve_provision": "approve_prov", "provision": "provision", "build_push_image": "image",
    "approve_staging": "staging", "deploy_staging": "staging", "check_staging": "staging_health",
    "approve_production": "signoff", "deploy_production": "production", "check_production": "prod_health",
    "rollback_production": "prod_health",
}


def _last(E, action, env=None):
    xs = [e for e in E if e["action"] == action and (env is None or e["environment"] == env)]
    return xs[-1] if xs else None


def run_stages(run: dict, events: list[dict]) -> list[dict]:
    E = sorted(events, key=lambda e: e["id"])
    out = {k: {"key": k, "label": l, "group": g, "status": "skipped", "did": "", "detail": "", "ms": None, "logs": []}
           for k, l, g in STAGES}

    def put(k, status, did, detail="", ms=None, logs=None):
        out[k].update(status=status, did=did, detail=detail, ms=ms, logs=[x for x in (logs or []) if x])

    e = _last(E, "code_pulled")
    if e:
        put("pull", "passed" if e["status"] == "ok" else "failed",
            f"Checked out commit {str(e['metadata'].get('commit', ''))[:8]} and scanned it for committed secrets" if e["status"] == "ok" else "Tried to check out the version",
            e["metadata"].get("error", ""), e["duration_ms"])
    e = _last(E, "config_loaded")
    if e:
        put("config", "passed" if e["status"] == "ok" else "failed", f"Loaded client config: {e['metadata'].get('provider')}", e["metadata"].get("error", ""), e["duration_ms"])
    e = _last(E, "stack_detected")
    if e:
        m = e["metadata"]
        ca = (_last(E, "code_analyzed") or {}).get("metadata", {})
        sc = ca.get("secret_counts") or {}
        put("stack", "passed" if e["status"] == "ok" else "failed",
            f"{(ca['app_type'][0].upper() + ca['app_type'][1:]) if ca.get('app_type') else 'Detected'}: {m.get('language')}{'/' + m['framework'] if m.get('framework') else ''}, port {m.get('port')}"
            + (f"; possible secrets: {', '.join(f'{v} {k}' for k, v in sc.items() if v)}" if any(sc.values()) else ""), "", e["duration_ms"])
    e = _last(E, "plan_made")
    if e:
        sk = e["metadata"].get("skipped") or []
        put("plan", "passed", e["metadata"].get("plan", "")[:200], ("Skipped: " + "; ".join(f"{x.get('step')} ({x.get('why')})" for x in sk)) if sk else "")
    e = _last(E, "files_generated")
    if e:
        put("files", "passed", f"Wrote {', '.join(f.split('/')[-1] for f in e['metadata'].get('files', []))}", "", e["duration_ms"])
    builds = [x for x in E if x["action"] in ("build_passed", "build_failed")]
    retries = [x for x in E if x["action"] == "retry"]
    if builds:
        b = builds[-1]
        put("build", "passed" if b["action"] == "build_passed" else "failed",
            f"Built the app in the sandbox ({len(builds)} attempt{'s' if len(builds) > 1 else ''}"
            + (f", {len(retries)} retr{'ies' if len(retries) > 1 else 'y'} after fixing deploy files" if retries else "") + ")",
            "; ".join(r["metadata"].get("cause", "") for r in retries), sum(x["duration_ms"] or 0 for x in builds), [x["metadata"].get("log") for x in builds])
    e = _last(E, "lint_passed") or _last(E, "lint_failed")
    if e:
        put("lint", "passed" if e["action"] == "lint_passed" else "failed", "Ran the project's linter", "", e["duration_ms"], [e["metadata"].get("log")])
    e = _last(E, "tests_passed") or _last(E, "tests_failed")
    if e:
        cov = e["metadata"].get("coverage")
        put("tests", "passed" if e["action"] == "tests_passed" else "failed",
            "Ran the full unit test suite" + (f", coverage {cov}%" if cov is not None else ""),
            (f"coverage {cov}% < required {e['metadata'].get('min_coverage')}%" if e["action"] == "tests_failed" and cov is not None
             and e["metadata"].get("min_coverage") and cov < e["metadata"]["min_coverage"] else
             f"minimum {e['metadata'].get('min_coverage')}%" if e["metadata"].get("min_coverage") else ""),
            e["duration_ms"], [e["metadata"].get("log")])
    e = _last(E, "reports_checked")
    if e:
        c = e["metadata"].get("counts") or {}
        put("reports", "passed" if e["status"] == "ok" else "failed",
            f"Checked Security + Testing reports (block on {e['metadata'].get('block_on')})" + (": " + ", ".join(f"{v} {k}" for k, v in c.items()) if c else ""),
            ("missing: " + ", ".join(e["metadata"].get("missing") or [])) if e["metadata"].get("missing") else "")
    e = _last(E, "files_pushed")
    if e:
        put("push", "passed" if e["status"] == "ok" else "failed", f"Committed deploy/ on {e['metadata'].get('branch')}, tag {e['metadata'].get('tag')}", "", e["duration_ms"])
    appr = {x["metadata"].get("stage"): x for x in E if x["action"] == "approval_received"}
    asked = {x["metadata"].get("stage") for x in E if x["action"] == "approval_requested"}
    a = appr.get("approve_provision")
    if a:
        put("approve_prov", "passed" if a["status"] == "approved" else "failed",
            f"Asked the client to approve resources: {a['status']} by {a['metadata'].get('approved_by') or 'client'}", "", a["duration_ms"])
    elif "approve_provision" in asked:
        put("approve_prov", "waiting", "Waiting for the client to approve resources")
    e = _last(E, "provisioned")
    if e:
        if not a and "approve_provision" not in asked:
            put("approve_prov", "passed", "No approval needed by config")
        cr = e["metadata"].get("created") or []
        put("provision", "passed" if e["status"] == "ok" else "failed",
            (f"Created {len(cr)} resource(s)" if cr else "Reused existing resources") if e["status"] == "ok" else "Tried to create resources",
            e["metadata"].get("error", ""), e["duration_ms"])
    e = _last(E, "image_pushed")
    if e:
        put("image", "passed", f"Built and pushed {e['metadata'].get('image')}", "", e["duration_ms"])
    e = _last(E, "deployed_staging")
    if e:
        put("staging", "passed", f"Deployed revision to {e['metadata'].get('url')}", "", e["duration_ms"])
    h = _last(E, "health_check_passed", "staging") or _last(E, "health_check_failed", "staging")
    if h:
        put("staging_health", "passed" if h["status"] == "ok" else "failed",
            f"Checked health + {len(h['metadata'].get('smoke') or [])} smoke path(s)", "" if h["status"] == "ok" else h["metadata"].get("detail", ""), h["duration_ms"])
    a = appr.get("approve_production")
    if a:
        put("signoff", "passed" if a["status"] == "approved" else "failed",
            f"Client sign-off: {a['status']} by {a['metadata'].get('approved_by') or 'client'}", "", a["duration_ms"])
    elif "approve_production" in asked:
        put("signoff", "waiting", "Waiting for the client's production sign-off")
    e = _last(E, "image_promoted")
    if e:
        put("promote", "passed", f"Copied the tested image to {e['metadata'].get('image')} (no rebuild)", "", e["duration_ms"])
    e = _last(E, "deployed_production")
    if e:
        put("production", "passed", f"Deployed new revision to {e['metadata'].get('url')} (previous kept live until healthy)", "", e["duration_ms"])
    h = _last(E, "health_check_passed", "production") or _last(E, "health_check_failed", "production")
    if h:
        put("prod_health", "passed" if h["status"] == "ok" else "failed", "Checked production health",
            "" if h["status"] == "ok" else h["metadata"].get("detail", ""), h["duration_ms"])
    for rb in (x for x in E if x["action"] == "rolled_back"):
        k = "prod_health" if rb["environment"] == "production" else "staging_health"
        out[k]["detail"] = (out[k]["detail"] + " · " if out[k]["detail"] else "") + "rolled back to the previous revision"

    # where the run stopped: mark that stage failed with the reason, if events did not already say so
    end = _last(E, "task_failed")
    if run.get("status") in ("failed", "cancelled") and end:
        k = FAIL_STAGE.get(end["metadata"].get("stage") or run.get("stage"))
        if k:
            st = out[k]
            if st["status"] in ("skipped", "waiting", "passed") and not (k == "build" and st["status"] == "passed"):
                st["status"] = "cancelled" if run["status"] == "cancelled" else "failed"
                st["did"] = st["did"] or "Stopped here"
            st["detail"] = end["metadata"].get("summary") or st["detail"]
            st["diagnosis"] = end["metadata"].get("diagnosis")
            st["needs"] = end["metadata"].get("needs")
            st["client_action"] = end["metadata"].get("client_action")
            st["logs"] = st["logs"] + [a for a in (end["metadata"].get("artifacts") or []) if a not in st["logs"]]
    if run.get("status") == "running":
        nxt = next((s for s in out.values() if s["status"] == "skipped"), None)
        if nxt and not any(s["status"] == "waiting" for s in out.values()):
            nxt["status"] = "running"
            nxt["did"] = "In progress"
    elif run.get("status") == "success" and not _last(E, "deployed_production"):
        for k in ("signoff", "promote", "production", "prod_health"):
            out[k]["did"] = "Not part of this run (staging only)"
    return list(out.values())


def stage_stats(runs: list[dict], events: list[dict]) -> list[dict]:
    by_run: dict[str, list] = {}
    for e in events:
        by_run.setdefault(e["run_id"], []).append(e)
    agg = {k: {"key": k, "label": l, "group": g, "reached": 0, "passed": 0, "failed": 0, "reasons": Counter(), "ms": []}
           for k, l, g in STAGES}
    finished = [r for r in runs if r["status"] != "running"]
    for r in finished:
        for s in run_stages(r, by_run.get(r["run_id"], [])):
            a = agg[s["key"]]
            if s["status"] == "passed":
                a["reached"] += 1; a["passed"] += 1
            elif s["status"] in ("failed", "cancelled"):
                a["reached"] += 1; a["failed"] += 1
                a["reasons"][(s.get("detail") or "failed")[:140]] += 1
            if s["ms"]:
                a["ms"].append(s["ms"])
    out = []
    for a in agg.values():
        n = a["reached"]
        out.append({"key": a["key"], "label": a["label"], "group": a["group"], "runs": len(finished), "reached": n,
                    "passed": a["passed"], "failed": a["failed"],
                    "pass_pct": round(100 * a["passed"] / n, 1) if n else None,
                    "fail_pct": round(100 * a["failed"] / n, 1) if n else None,
                    "avg_ms": int(sum(a["ms"]) / len(a["ms"])) if a["ms"] else None,
                    "top_failure": a["reasons"].most_common(1)[0][0] if a["reasons"] else None})
    return out


def run_report(run: dict, events: list[dict]) -> dict:
    stages = run_stages(run, events)
    done = [s for s in stages if s["status"] in ("passed", "failed", "cancelled")]
    passed = sum(s["status"] == "passed" for s in done)
    failed_at = next((s for s in stages if s["status"] in ("failed", "cancelled")), None)
    groups = []
    for g in dict.fromkeys(s["group"] for s in stages):
        gs = [s for s in stages if s["group"] == g]
        st = "failed" if any(s["status"] in ("failed", "cancelled") for s in gs) else \
             "waiting" if any(s["status"] in ("waiting", "running") for s in gs) else \
             "passed" if any(s["status"] == "passed" for s in gs) else "skipped"
        groups.append({"group": g, "status": st, "passed": sum(s["status"] == "passed" for s in gs), "total": len(gs)})
    return {"run": run, "stages": stages, "groups": groups,
            "summary": {"stages_run": len(done), "passed": passed, "failed": len(done) - passed,
                        "pass_pct": round(100 * passed / len(done), 1) if done else None,
                        "fail_pct": round(100 * (len(done) - passed) / len(done), 1) if done else None,
                        "failed_at": failed_at["label"] if failed_at else None,
                        "events": len(events)}}


def render_html(rep: dict, project: dict | None = None) -> str:
    r, s = rep["run"], rep["summary"]
    esc = lambda x: html.escape(str(x if x is not None else ""))
    color = {"passed": "#1d8657", "failed": "#c03a33", "cancelled": "#b8730c", "waiting": "#b8730c", "running": "#2f6db1", "skipped": "#8a929a"}
    rows = "".join(
        f"<tr><td>{esc(st['group'])}</td><td><b>{esc(st['label'])}</b></td><td style='color:{color[st['status']]};font-weight:600'>{esc(st['status'])}</td>"
        f"<td>{esc(st['did'])}{'<br><span class=m>' + esc(st['detail']) + '</span>' if st.get('detail') else ''}"
        f"{'<br><span class=m>Why: ' + esc(st['diagnosis']) + '</span>' if st.get('diagnosis') else ''}"
        f"{'<br><span class=m>What to do: ' + esc(st['client_action']) + '</span>' if st.get('client_action') else ''}</td>"
        f"<td>{esc(round(st['ms'] / 1000, 1)) + ' s' if st.get('ms') else ''}</td></tr>" for st in rep["stages"])
    title = (project or {}).get("name") or r.get("project_id")
    result = {"success": "Deployed", "failed": f"Failed at {s['failed_at']}", "cancelled": f"Cancelled at {s['failed_at']}", "running": "In progress"}.get(r["status"], r["status"])
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>CI/CD report · {esc(title)} {esc(r.get('version'))}</title>
<style>body{{font:14px/1.5 -apple-system,Segoe UI,Inter,sans-serif;color:#1b1f23;margin:32px;max-width:1000px}}h1{{font-size:22px;margin:0}}
.k{{display:flex;gap:12px;margin:18px 0}}.k div{{border:1px solid #e6e8eb;border-radius:10px;padding:10px 14px;flex:1}}.k b{{display:block;font-size:20px}}
table{{width:100%;border-collapse:collapse;margin-top:12px}}td,th{{border-bottom:1px solid #e6e8eb;padding:8px;text-align:left;vertical-align:top}}th{{color:#69717a;font-weight:500;font-size:12px}}
.m{{color:#69717a;font-size:12.5px}}</style></head><body>
<h1>CI/CD run report · {esc(title)}</h1>
<p class=m>Run {esc(r['run_id'])} · version {esc(r.get('version'))} · started {esc(r.get('started_at'))} · finished {esc(r.get('finished_at') or '—')}</p>
<div class=k><div>Result<b>{esc(result)}</b></div><div>Stages run<b>{s['stages_run']}</b></div><div>Passed<b style="color:#1d8657">{s['passed']} ({esc(s['pass_pct'])}%)</b></div>
<div>Failed<b style="color:#c03a33">{s['failed']} ({esc(s['fail_pct'])}%)</b></div></div>
{('<p><b>Live URL:</b> ' + esc(r['live_url']) + '</p>') if r.get('live_url') else ''}
<p>{esc(r.get('summary') or '')}</p>
<table><tr><th>Phase</th><th>Stage</th><th>Result</th><th>What the agent did</th><th>Time</th></tr>{rows}</table>
<p class=m>Generated by the CI/CD agent from {s['events']} logged events.</p></body></html>"""
