"""Audit log manager for the Federation Health Console.
Records operator decisions, reasons, and the preview summary shown at decision time,
for medical AI compliance.
"""

import json
from pathlib import Path
from datetime import datetime
import pandas as pd

AUDIT_FILE = Path("runs/audit_log.json")

# EXCLUDED / RETAINED answer an exclusion preview (active center);
# RE-ADMITTED / QUARANTINED answer a re-admission preview (shadow center).
DECISIONS = ("EXCLUDED", "RETAINED", "QUARANTINED", "RE-ADMITTED")

AUDIT_COLUMNS = ["Zaman", "Koşum ID", "Tur", "Merkez", "Karar", "Gerekçe", "Önizleme Özeti"]


def load_audit_log():
    if not AUDIT_FILE.exists():
        return []
    try:
        return json.loads(AUDIT_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def log_decision(run_id, round_t, client_id, decision, operator_note, preview_summary=None):
    """
    Log an operator decision about one center.
    decision: one of DECISIONS ('EXCLUDED' | 'RETAINED' | 'QUARANTINED' | 'RE-ADMITTED')
    """
    if decision not in DECISIONS:
        raise ValueError(f"Unknown decision '{decision}', expected one of {DECISIONS}")
    AUDIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    records = load_audit_log()

    entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "run_id": run_id,
        "round": round_t,
        "client_id": int(client_id),
        "decision": decision,
        "operator_note": operator_note,
        "preview_summary": preview_summary or {}
    }

    records.append(entry)
    AUDIT_FILE.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    return entry


def last_decision(run_id, client_id, decisions=DECISIONS):
    """Most recent record for (run_id, client_id) whose decision is in `decisions`, or None."""
    matches = [r for r in load_audit_log()
               if r.get("run_id") == run_id and r.get("client_id") == int(client_id)
               and r.get("decision") in decisions]
    return matches[-1] if matches else None


def _summary_text(prev):
    # New records carry a balanced-accuracy summary; older ones only a rare-class cost string.
    return prev.get("summary_str") or prev.get("rare_cost_str") or "—"


def get_audit_df():
    records = load_audit_log()
    if not records:
        return pd.DataFrame(columns=AUDIT_COLUMNS)

    rows = []
    for r in records:
        prev = r.get("preview_summary", {})
        rows.append({
            "Zaman": r["timestamp"],
            "Koşum ID": r["run_id"],
            "Tur": r["round"],
            "Merkez": f"Center {r['client_id']}",
            "Karar": r["decision"],
            "Gerekçe": r["operator_note"],
            "Önizleme Özeti": _summary_text(prev)
        })
    return pd.DataFrame(rows, columns=AUDIT_COLUMNS)
