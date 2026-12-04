"""PDF report generated at the end of every run (section 10 of the prompt).

Built only from the run's event log, which is already redacted: no secret values can reach the report.
Plain-language sections first; the technical detail is in a separate section at the end.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

from ..secrets import redact

INK, MUTED, LINE, ACCENT = colors.HexColor("#0f172a"), colors.HexColor("#64748b"), colors.HexColor("#e2e8f0"), colors.HexColor("#2563eb")
OK, BAD, WARN = colors.HexColor("#15803d"), colors.HexColor("#b91c1c"), colors.HexColor("#b45309")

ss = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=20, leading=24, textColor=INK, alignment=TA_LEFT, spaceAfter=2)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=13, leading=16, textColor=INK, spaceBefore=12, spaceAfter=6)
BODY = ParagraphStyle("b", parent=ss["BodyText"], fontName="Helvetica", fontSize=10, leading=14, textColor=INK)
SMALL = ParagraphStyle("s", parent=BODY, fontSize=8.5, leading=11, textColor=MUTED)
CELL = ParagraphStyle("c", parent=BODY, fontSize=8.5, leading=11)


def P(text, style=BODY):
    return Paragraph(escape(redact(str(text if text is not None else "-"))), style)


def table(rows, widths, header=True):
    data = [[c if not isinstance(c, str) else P(c, CELL) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9"))]
    t.setStyle(TableStyle(st))
    return t


def kv(pairs, w=(45 * mm, 125 * mm)):
    return table([[k, v if v not in (None, "", []) else "-"] for k, v in pairs], w, header=False)


def _t(ts):
    try:
        return datetime.fromisoformat(ts).strftime("%Y-%m-%d %H:%M:%S UTC")
    except Exception:
        return ts or "-"


def build_pdf(toolkit, run_id: str, registry=None) -> Path:
    store = toolkit.store
    ev = list(reversed(store.events(run_id=run_id, limit=5000)))
    run = next((r for r in store.runs(limit=10000) if r["run_id"] == run_id), {}) or {}
    pid = run.get("project_id") or (ev[0]["project_id"] if ev else "unknown")
    by = {}
    for e in ev:
        by.setdefault(e["action"], []).append(e)
    last = lambda a: (by.get(a) or [None])[-1]
    meta = lambda a: (last(a) or {}).get("metadata", {})
    end = last("task_completed") or last("task_failed") or {}
    em = end.get("metadata", {}) if end else {}
    outcome = {"success": "Succeeded", "failed": "Failed", "stopped": "Stopped safely", "cancelled": "Stopped safely"}.get(
        run.get("status"), (run.get("status") or "in progress").title())

    out_dir = toolkit.artifact_dir(pid) / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{run_id}.pdf"
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                            title=f"CI/CD report {pid} {run.get('version')}", author="CI/CD Agent")
    s = []

    # ---------- header + 1. summary
    s += [P(f"CI/CD run report", H1), P(f"{pid} · version {run.get('version') or '-'} · run {run_id}", SMALL), Spacer(1, 6)]
    color = OK if run.get("status") == "success" else BAD if run.get("status") == "failed" else WARN
    badge = Table([[Paragraph(f"<b>{escape(outcome)}</b>", ParagraphStyle("x", parent=BODY, textColor=colors.white))]],
                  colWidths=[40 * mm])
    badge.hAlign = "LEFT"
    badge.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), color), ("LEFTPADDING", (0, 0), (-1, -1), 6)]))
    s += [badge, Spacer(1, 6)]
    s += [P("1. Summary", H2), P(run.get("summary") or em.get("summary") or "The run has not finished yet.")]
    env = "production" if by.get("deployed_production") else "staging" if by.get("deployed_staging") else "none"
    s += [Spacer(1, 4), kv([("Outcome", outcome), ("Version", run.get("version")), ("Environment reached", env),
                            ("Live address", run.get("live_url") or em.get("live_url")), ("Staging address", run.get("staging_url")),
                            ("Started", _t(run.get("started_at"))), ("Finished", _t(run.get("finished_at"))),
                            ("What went wrong", em.get("what_went_wrong") or (em.get("diagnosis") if run.get("status") != "success" else None) or "Nothing")])]
    plan = meta("plan_made")
    if plan:
        s += [Spacer(1, 6), Paragraph("<b>Plan.</b> " + escape(redact(plan.get("plan", ""))), BODY)]
        if plan.get("skipped"):
            s += [P("Skipped steps: " + "; ".join(f"{x.get('step')} ({x.get('why')})" for x in plan["skipped"]), SMALL)]

    # ---------- 2. settings
    cfg = meta("config_loaded").get("config") or {}
    h, ci, cd = cfg.get("hosting", {}), cfg.get("ci", {}), cfg.get("cd", {})
    st = cfg.get("storage") or next((e["metadata"].get("value") for e in by.get("settings_saved", []) if e["metadata"].get("field") == "storage"), None)
    s += [P("2. Settings used", H2), kv([
        ("Hosting", f"{h.get('provider') or '-'} {h.get('region') or ''} {h.get('service') or ''}".strip()),
        ("Environments", ", ".join(h.get("environments") or [])),
        ("Checks", ", ".join(k for k in ("lint", "unit_tests", "security_scan_check") if ci.get(k)) or "-"),
        ("Minimum coverage", f"{ci.get('min_coverage')}%" if ci.get("min_coverage") is not None else "not set"),
        ("Blocking rule", ci.get("block_on")), ("Automatic staging deploy", "yes" if cd.get("auto_deploy") else "no"),
        ("Automatic rollback", "yes" if cd.get("auto_rollback") else "no"),
        ("Approvals required", ", ".join(cfg.get("approvals") or []) + " (production sign-off is always required)"),
        ("Who may approve", ", ".join(cfg.get("approvers") or []) or "anyone verified by the Orchestrator"),
        ("Budget limit", f"${cfg.get('budget_limit')}/month" if cfg.get("budget_limit") is not None else "not set"),
        ("Container storage", (f"{st.get('mode')} registries, staging images kept {st.get('staging_retention_days')} days" if isinstance(st, dict) else "not chosen")),
    ])]
    asked = [e["metadata"] for e in by.get("settings_saved", [])]
    if asked:
        s += [Spacer(1, 4), P("Settings the client gave during this run: " + ", ".join(a.get("field", "") for a in asked), SMALL)]

    # ---------- 3. code source
    rc, cp, ca = meta("repository_connected"), meta("code_pulled"), meta("code_analyzed")
    sk = meta("stack_detected")
    s += [P("3. Code source and exact commit", H2), kv([
        ("Source", {"internal": "Platform repository (approved tag)", "github": "Client's Git repository", "local": "Client folder"}.get(cp.get("source"), cp.get("source"))),
        ("Repository", rc.get("origin") or cp.get("origin")), ("Branch", cp.get("branch")), ("Commit", cp.get("commit")),
        ("Application type", ca.get("app_type")),
        ("Languages / framework", f"{sk.get('language') or '-'}{' / ' + sk['framework'] if sk.get('framework') else ''}"),
        ("Start command / port", f"{sk.get('start_cmd') or 'static web server'} / {sk.get('port') or '-'}"),
        ("Database", ", ".join(ca.get("databases") or []) or "none detected"),
        ("Settings it expects", ", ".join(ca.get("env_vars") or []) or "none"),
        ("Existing Dockerfile / pipeline", f"{'yes' if (ca.get('existing') or {}).get('dockerfile') else 'no'} / {len((ca.get('existing') or {}).get('pipeline') or [])} file(s)"),
    ])]

    # ---------- 4. tests + security
    tests = meta("tests_passed") or meta("tests_failed")
    rep = meta("reports_checked")
    secrets_found = by.get("secret_found", [])
    sc = Counter(e["status"] for e in secrets_found)
    s += [P("4. Tests, coverage and security findings", H2), kv([
        ("Build", "passed" if by.get("build_passed") else "failed" if by.get("build_failed") else "not run"),
        ("Lint", "passed" if by.get("lint_passed") else "failed" if by.get("lint_failed") else "not run"),
        ("Unit tests", "passed" if by.get("tests_passed") else "failed" if by.get("tests_failed") else "not run"),
        ("Coverage", f"{tests.get('coverage')}% (minimum {tests.get('min_coverage')}%)" if tests.get("coverage") is not None else "not measured"),
        ("Security / Testing reports", ("blocked the release" if (last("reports_checked") or {}).get("status") == "failed" else "nothing blocking") if rep else "not checked"),
        ("Findings by severity", ", ".join(f"{v} {k}" for k, v in (rep.get("counts") or {}).items()) or "none"),
        ("Possible secrets in code", ", ".join(f"{v} {k}" for k, v in sc.items()) or "none found"),
        ("Instruction-like text in the repo", f"{len(by.get('injection_found', []))} place(s), ignored" if by.get("injection_found") else "none"),
    ])]
    if secrets_found:
        s += [Spacer(1, 4), table([["Severity", "Kind", "File", "Line"]] + [[e["status"], e["metadata"].get("kind"), e["metadata"].get("file"), str(e["metadata"].get("line"))]
                                                                            for e in secrets_found[:25]], [22 * mm, 45 * mm, 85 * mm, 18 * mm]),
              P("Values are never shown. Remove these from the code and rotate them.", SMALL)]

    # ---------- 5. timeline with reasoning
    dec = by.get("decision", [])
    s += [P("5. Timeline and reasoning", H2)]
    if dec:
        s += [table([["Time", "Action", "Why", "Result"]] + [[_t(e["timestamp"])[11:19], e["metadata"].get("tool"), e["metadata"].get("reason"), e["metadata"].get("outcome")]
                                                             for e in dec[:150]], [17 * mm, 32 * mm, 70 * mm, 55 * mm])]
    else:
        s += [P("No decisions were recorded.")]

    # ---------- 6. deployment
    ip, pr, prov = meta("image_pushed"), meta("image_promoted"), meta("provisioned")
    stor = pr.get("storage") or ip.get("storage") or prov.get("storage") or {}
    s += [P("6. Deployment details", H2), kv([
        ("Resources created", ", ".join(f"{c.get('type')} {c.get('name')}" for c in (prov.get("created") or [])) or ("reused existing" if by.get("provisioned") else "none")),
        ("Staging image", ip.get("image")), ("Production image", pr.get("image")),
        ("Staging image repository", stor.get("staging_repository") or stor.get("staging")),
        ("Production image repository", stor.get("production_repository") or stor.get("production")),
        ("Staging image retention", f"{stor.get('staging_retention_days')} days" if stor.get("staging_retention_days") else None),
        ("Staging", f"{meta('deployed_staging').get('url')} (revision {meta('deployed_staging').get('revision')})" if by.get("deployed_staging") else None),
        ("Production", f"{meta('deployed_production').get('url')} (revision {meta('deployed_production').get('revision')}, {meta('deployed_production').get('strategy')})" if by.get("deployed_production") else None),
        ("Deploy files branch", meta("files_pushed").get("client_branch") or meta("files_pushed").get("branch")),
    ])]

    # ---------- 7. retries, failures, rollbacks
    rows = [["When", "What", "Detail"]]
    for e in ev:
        if e["action"] in ("build_failed", "lint_failed", "tests_failed", "retry", "rolled_back", "health_check_failed", "refused", "limit_reached") or (e["status"] == "failed" and e["action"] not in ("decision",)):
            m = e["metadata"]
            rows.append([_t(e["timestamp"])[11:19], e["action"].replace("_", " "), m.get("reason") or m.get("detail") or m.get("error") or ", ".join(m.get("fixed_files") or []) or m.get("log") or ""])
    s += [P("7. Retries, failures and rollbacks", H2), table(rows, [18 * mm, 40 * mm, 116 * mm]) if len(rows) > 1 else P("None.")]

    # ---------- 8. approvals
    ap = by.get("approval_received", [])
    s += [P("8. Approvals", H2)]
    s += [table([["Step", "Decision", "By", "When"]] + [[e["metadata"].get("stage"), e["metadata"].get("decision"), e["metadata"].get("approved_by") or "-", _t(e["timestamp"])] for e in ap],
                [45 * mm, 30 * mm, 50 * mm, 49 * mm])] if ap else [P("No approvals were requested in this run.")]
    rec = meta("recommendation_made")
    if rec:
        s += [Spacer(1, 4), P(f"Agent recommendation before sign-off: {(last('recommendation_made') or {}).get('status', '').upper()} - {rec.get('reasoning')}")]

    # ---------- 9. cost
    cost = meta("cost_estimated").get("cost") or {}
    s += [P("9. Cost", H2), kv([("Estimated monthly cost", f"${cost.get('monthly_usd')}" if cost else "not estimated (nothing was created)"),
                                ("Breakdown", ", ".join(f"{k}: ${v}" for k, v in (cost.get("breakdown") or {}).items()) or None),
                                ("Budget limit", meta("cost_estimated").get("budget") and f"${meta('cost_estimated').get('budget')}/month")])]

    # ---------- 10. next steps
    fu = em.get("follow_ups") or []
    s += [P("10. Next steps", H2)] + ([P(f"• {x}") for x in fu] or [P("Nothing is needed from you." if run.get("status") == "success" else "Resend the task once the issue above is fixed.")])
    if em.get("needs"):
        s += [P(f"Who needs to act: {em['needs'].replace('_', ' ')}", SMALL)]

    # ---------- technical appendix
    s += [PageBreak(), P("Technical details", H2), P("Full event log of this run (already redacted). Logs are stored with the project and referenced by path.", SMALL), Spacer(1, 4)]
    erows = [["Time", "Event", "Status", "Env", "ms"]] + [[_t(e["timestamp"])[11:19], e["action"], e["status"], e["environment"] or "", str(e["duration_ms"] or "")]
                                                          for e in ev if e["action"] != "decision"]
    s += [table(erows, [18 * mm, 55 * mm, 35 * mm, 30 * mm, 20 * mm])]
    files = meta("files_generated").get("files") or []
    if files:
        s += [Spacer(1, 6), P("Generated files: " + ", ".join(files), SMALL)]
    logs = sorted({m.get("log") for e in ev for m in [e["metadata"]] if m.get("log")})
    if logs:
        s += [P("Logs: " + ", ".join(logs), SMALL)]

    def footer(canvas, d):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(18 * mm, 9 * mm, f"CI/CD Agent · {pid} {run.get('version') or ''} · {run_id} · no secret values are included")
        canvas.drawRightString(A4[0] - 18 * mm, 9 * mm, f"Page {d.page}")
        canvas.restoreState()

    doc.build(s, onFirstPage=footer, onLaterPages=footer)
    return path
