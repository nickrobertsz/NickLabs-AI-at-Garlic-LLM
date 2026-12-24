#!/usr/bin/env python3
"""Helpers for the native-app tooling. parse_ftp_list: Fat PS4 worker proposal (reviewed, unchanged logic).
render_evidence: Slim PS4 worker proposal, corrected by Claude (failure bullets, n/a for None, section/blank-line structure, type safety)."""

def parse_ftp_list(lines):
    result = {}
    for line in lines:
        if not line or line.strip() == "":
            continue
        parts = line.split(None, 8)
        if len(parts) < 9:
            continue
        name = parts[8].strip()
        if name in ("", ".", ".."):
            continue
        try:
            size = int(parts[4].strip())   # fields: perms links owner group SIZE month day year/time name (Fat proposal used [5]: fixed)
        except ValueError:
            continue
        result[name] = {"size": size, "is_dir": parts[0].startswith("d"), "perms": parts[0]}
    return result

def _na(v):
    return "n/a" if v is None else v

def render_evidence(console, smoke, diag, when):
    passed = bool(smoke and smoke.get("ok") and diag and diag.get("verdict") == "ready")
    out = [f"# NickLabs AI on Garlic LLM hardware evidence: {console} ({when})", "", f"**Verdict:** {'PASS' if passed else 'NOT PASSED'}", "", "## Boot journal", ""]
    if diag is None:
        out.append("- no journal available")
    else:
        for key in ("verdict", "ip", "port", "model", "ctx_limit", "gpu_reserved_mib", "load_seconds", "last_stage"):
            out.append(f"- {key}: {_na(diag.get(key))}")
        failures = diag.get("failures") or []
        if failures:
            out.append("- Failures:")
            out.extend(f"  - `{str(f).replace('`', chr(39))}`" for f in failures)
    out += ["", "## API smoke test", ""]
    if smoke is None:
        out.append("- not run")
    else:
        out += ["| check | result | seconds | detail |", "|---|---|---|---|"]
        for c in smoke.get("checks") or []:
            try:
                sec = f"{float(c.get('seconds', 0)):.2f}"
            except (TypeError, ValueError):
                sec = "n/a"
            detail = str(c.get("detail", "")).replace("|", "/").replace("\n", " ").replace("\r", " ")[:120]
            out.append(f"| {c.get('name', '')} | {'PASS' if c.get('ok') else 'FAIL'} | {sec} | {detail} |")
    return "\n".join(out) + "\n"

def format_status_line(results, when):
    """Fat PS4 worker proposal, accepted unchanged (logic verified by tests)."""
    parts = [when]
    for name in sorted(results):
        data = results[name] or {}
        serving, passed = data.get("serving", False), data.get("passed", None)
        if not serving:
            parts.append(f"{name}=down")
        elif passed is True:
            parts.append(f"{name}=serving:PASS")
        elif passed is False:
            parts.append(f"{name}=serving:FAIL")
        else:
            parts.append(f"{name}=serving:unchecked")
    return " ".join(parts)

def next_action(results):
    """Slim PS4 worker proposal; fixed by Claude (rule 3 referenced an undefined name `served`, a NameError exactly when a console serves but fails)."""
    d = {k: (v or {}) for k, v in results.items()}
    if not any(v.get("serving", False) for v in d.values()):
        return "install the PKG on a console (Package Installer, title NLNA00001) and launch it"
    if any(v.get("passed") is True for v in d.values()):
        return "deploy the gateway integration: ENABLE=1 native-app/tools/deploy_gateway.sh"
    if any(v.get("serving", False) and v.get("passed") is False for v in d.values()):
        return "read native-app/evidence/ and the boot log; run tools/diagnose_boot.py; fix and re-stage"
    return "run tools/watch_native.py --once to collect evidence"
