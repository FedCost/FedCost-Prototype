"""Pure helpers for the Streamlit console (app.py): run classification, client roles, the deviation
card and the constraint filter. No Streamlit imports here, so everything is unit-testable."""

import math

import numpy as np

from contract import CLASS_NAMES, N_CLASSES, N_CLIENTS

RARE_CLASSES = ("DF", "VASC")
AGG_RULES = ("fedavg", "trimmed", "krum")


# ---------- Run classification (meta first, run name only as a fallback) ----------
def run_agg(meta, run_name=""):
    agg = str(meta.get("aggregation") or meta.get("agg") or "").lower()
    if agg:
        return agg
    low = run_name.lower()
    return next((r for r in AGG_RULES if r in low), "")


def run_attack(meta):
    """Attacking center id, or None for an attack-free run."""
    atk = meta.get("attack_client") if "attack_client" in meta else meta.get("attack")
    if atk is None or str(atk).strip().lower() in ("none", "null", "", "-1"):
        return None
    return int(atk)


def run_eps(meta):
    """Nominal DP epsilon of the run; math.inf when DP is off."""
    eps = meta.get("dp_eps")
    return math.inf if eps is None else float(eps)


def is_dp_run(meta):
    return math.isfinite(run_eps(meta))


def is_shadow_run(meta):
    return bool(meta.get("shadow_clients"))


def is_partial_data_run(meta):
    return float(meta.get("data_fraction", 1.0)) < 1.0


def is_clean_fedavg(meta, run_name=""):
    """True only for runs the RQ3 reference (attack-free, non-DP, full-data FedAvg; Sevval's 64 coalitions)
    can be compared with. DP, shadow-mode and partial-data (e.g. 30%) runs train a different model."""
    return (run_agg(meta, run_name) == "fedavg"
            and run_attack(meta) is None
            and not is_dp_run(meta)
            and not is_shadow_run(meta)
            and not is_partial_data_run(meta))


def is_grid_run(meta):
    """Member of the rule x epsilon grid: attack-free, full coalition, no shadow, full data."""
    return (run_agg(meta) in AGG_RULES
            and run_attack(meta) is None
            and not meta.get("excluded_clients")
            and not is_shadow_run(meta)
            and not is_partial_data_run(meta)
            and not meta.get("is_synthetic"))


def eps_label(eps):
    return "∞" if not math.isfinite(eps) else f"{eps:g}"


# ---------- Client roles ----------
def client_role(meta, c_info, k):
    """'shadow' (quarantined, still training), 'left_out' (not in the coalition, no update),
    'flagged' (excluded/trimmed by the aggregation rule this round) or 'active'."""
    if c_info.get("shadow") or int(k) in (meta.get("shadow_clients") or []):
        return "shadow"
    if int(k) in (meta.get("excluded_clients") or []):
        return "left_out"
    if c_info.get("excluded"):
        return "flagged"
    return "active"


ROLE_LABELS = {
    "active": "DAHİL",
    "flagged": "DIŞLANDI / KIRPILDI",
    "shadow": "KARANTİNA (GÖLGE)",
    "left_out": "KOALİSYON DIŞI",
}


# ---------- Deviation card ----------
def _nan_list(vals):
    return np.array([np.nan if v is None else v for v in vals], dtype=float)


def deviation_card(clients_round, k, meta):
    """Plain facts for one center's deviation: update norm against the median of centers that trained this
    round, and the classes where its local recall is furthest from the other centers' median.
    Returns None for a center that did not train (left out of the coalition)."""
    c = clients_round.get(str(k), {})
    role = client_role(meta, c, k)
    if role == "left_out" or not c:
        return None

    trained = [j for j in range(N_CLIENTS)
               if client_role(meta, clients_round.get(str(j), {}), j) != "left_out"
               and str(j) in clients_round]
    norms = [float(clients_round[str(j)].get("update_norm", 0.0)) for j in trained]
    med_norm = float(np.median(norms)) if norms else 0.0
    norm = float(c.get("update_norm", 0.0))
    norm_ratio = norm / med_norm if med_norm > 0 else float("nan")

    own = _nan_list(c.get("class_recall", [np.nan] * N_CLASSES))
    peers = [_nan_list(clients_round[str(j)].get("class_recall", [np.nan] * N_CLASSES))
             for j in trained if j != k]
    gaps = []
    if peers:
        P = np.vstack(peers)
        with np.errstate(all="ignore"):
            all_nan = np.all(np.isnan(P), axis=0)
            peer_med = np.where(all_nan, np.nan, np.nanmedian(np.where(all_nan, 0.0, P), axis=0))
        diff = own - peer_med
        order = [i for i in np.argsort(-np.abs(np.nan_to_num(diff, nan=0.0))) if not np.isnan(diff[i])]
        gaps = [{"class": CLASS_NAMES[i], "own": float(own[i]), "peer_median": float(peer_med[i]),
                 "diff": float(diff[i])} for i in order[:2]]

    card = {"client": int(k), "role": role, "reason": c.get("reason"),
            "update_norm": norm, "median_norm": med_norm, "norm_ratio": norm_ratio,
            "class_gaps": gaps, "dp": None}
    if "clipped_frac" in c:
        ccf = _nan_list(c.get("class_clipped_frac", [np.nan] * N_CLASSES))
        top = int(np.nanargmax(ccf)) if not np.all(np.isnan(ccf)) else None
        card["dp"] = {"clipped_frac": float(c["clipped_frac"]),
                      "top_class": CLASS_NAMES[top] if top is not None else None,
                      "top_class_frac": float(ccf[top]) if top is not None else float("nan"),
                      "rare_clipped": {name: float(ccf[CLASS_NAMES.index(name)]) for name in RARE_CLASSES}}
    return card


# ---------- Constraint filter (Tab 4) ----------
def rare_recall(recalls):
    """Mean recall over the rare classes (DF, VASC), the same definition as the console header."""
    return float(np.nanmean([recalls[CLASS_NAMES.index(n)] for n in RARE_CLASSES]))


def grid_row(run_name, last_round):
    meta = last_round.get("meta", {})
    rec = last_round.get("global_class_recall", [np.nan] * N_CLASSES)
    return {"run": run_name, "agg": run_agg(meta, run_name), "eps": run_eps(meta), "seed": meta.get("seed"),
            "rounds": int(last_round.get("round", -1)) + 1,
            "dp_clip": meta.get("dp_clip"), "dp_delta": meta.get("dp_delta"),
            "bal_acc": float(np.nanmean(rec)), "rare_recall": rare_recall(rec),
            **{n: float(rec[CLASS_NAMES.index(n)]) for n in RARE_CLASSES}}


def dedupe_grid(rows):
    """Keeps one run per configuration (rule, epsilon, clip, delta, seed, rounds): the engine is deterministic
    in these, so e.g. lifecycle_p2_f100_full_s0 duplicates fedavg_atkNone_s0. The first run name wins."""
    seen, out = set(), []
    for r in sorted(rows, key=lambda r: r["run"]):
        key = (r["agg"], r["eps"], r.get("dp_clip"), r.get("dp_delta"), r["seed"], r.get("rounds"))
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def apply_constraints(rows, min_rare_recall, max_eps):
    """Marks each grid row with whether it satisfies rare_recall >= min_rare_recall and eps <= max_eps.
    A filter, not a recommender: rows keep a fixed rule/epsilon order and are not ranked."""
    out = []
    for r in rows:
        ok_rare = r["rare_recall"] >= min_rare_recall
        ok_eps = r["eps"] <= max_eps
        out.append({**r, "ok_rare": ok_rare, "ok_eps": ok_eps, "passes": ok_rare and ok_eps})
    rule_order = {a: i for i, a in enumerate(AGG_RULES)}
    return sorted(out, key=lambda r: (rule_order.get(r["agg"], 99), -r["eps"], r["seed"] or 0, r["run"]))
