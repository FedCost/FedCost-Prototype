"""Console-side tests: preview (both directions) against real engine runs, audit decisions, console helpers."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import audit_log
import console_utils as cu
import contract
import engine
import preview
from contract import FEAT_DIM, N_CLASSES, N_CLIENTS


@pytest.fixture
def mini_features(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(contract, "FEATURES_DIR", tmp_path / "features")
    monkeypatch.setattr(contract, "RUNS_DIR", tmp_path / "runs")
    rng = np.random.default_rng(0)
    protos = rng.normal(0, 1, (N_CLASSES, FEAT_DIM))
    for k in range(N_CLIENTS):
        for split, n in (("train", 80), ("test", 40)):
            y = rng.integers(0, N_CLASSES, n)
            contract.save_features(k, split, protos[y] + rng.normal(0, 1, (n, FEAT_DIM)), y)
    return tmp_path


def round_log(run_id, t):
    return json.loads((contract.RUNS_DIR / run_id / f"round_{t}.json").read_text())


# ---------- preview vs engine ----------
@pytest.mark.parametrize("agg", ["fedavg", "trimmed", "krum"])
def test_preview_matches_engine(mini_features, agg):
    """Re-aggregating every participating update must reproduce the engine's logged global recall: same
    aggregation rule and same evaluation set. If the engine starts filtering the test set (e.g. duplicate
    rows), preview.load_eval_set must apply the same filter, or this test fails."""
    engine.run(agg, rounds=2, seed=1, run_id="m")
    res = preview.preview_exclusion("m", 1, [3], rule=agg)
    assert res["has_real_features"]
    assert np.allclose(res["full_recalls"], round_log("m", 1)["global_class_recall"], atol=1e-9)


def test_preview_exclusion_in_shadow_run_uses_current_global_as_baseline(mini_features):
    engine.run("fedavg", rounds=2, seed=2, run_id="sh", shadow_clients=[2])
    logged = round_log("sh", 1)["global_class_recall"]
    res = preview.preview_exclusion("sh", 1, [0], rule="fedavg")
    assert res["base_clients"] == [0, 1, 3, 4, 5]                 # shadow center 2 is not in the current model
    assert res["kept_clients"] == [1, 3, 4, 5]
    assert np.allclose(res["full_recalls"], logged)


def test_preview_readmission_gain_is_full_minus_preview(mini_features):
    engine.run("fedavg", rounds=2, seed=2, run_id="sh", shadow_clients=[2])
    logged = round_log("sh", 1)["global_class_recall"]
    res = preview.preview_readmission("sh", 1, [2], rule="fedavg")
    assert np.allclose(res["current_recalls"], logged)            # current = quarantined global model
    gain = np.array(res["full_recalls"]) - np.array(res["preview_recalls"])
    assert np.allclose(res["gain_recalls"], gain)
    assert res["bal_acc_gain"] == pytest.approx(res["full_balanced_acc"] - res["preview_balanced_acc"])
    assert res["stale"] == (res["bal_acc_gain"] >= preview.STALE_BAL_GAIN)
    # lifecycle_sim's reverse use of preview_exclusion gives the same numbers
    rev = preview.preview_exclusion("sh", 1, [2], rule="fedavg")
    assert np.allclose(rev["full_recalls"], res["readmitted_recalls"])


def test_preview_readmission_rejects_active_center(mini_features):
    engine.run("fedavg", rounds=1, seed=2, run_id="sh", shadow_clients=[2])
    with pytest.raises(ValueError):
        preview.preview_readmission("sh", 0, [1])


def test_stale_flag_follows_threshold(mini_features, monkeypatch):
    engine.run("fedavg", rounds=1, seed=2, run_id="sh", shadow_clients=[2])
    gain = preview.preview_readmission("sh", 0, [2])["bal_acc_gain"]
    monkeypatch.setattr(preview, "STALE_BAL_GAIN", gain - 1e-6)
    assert preview.preview_readmission("sh", 0, [2])["stale"] is True
    monkeypatch.setattr(preview, "STALE_BAL_GAIN", gain + 1e-6)
    assert preview.preview_readmission("sh", 0, [2])["stale"] is False


def test_rank_centers_modes(mini_features):
    engine.run("fedavg", rounds=1, seed=2, run_id="sh", shadow_clients=[2])
    excl = preview.rank_centers("sh", 0, mode="exclusion")
    assert sorted(r["client"] for r in excl) == [0, 1, 3, 4, 5]
    assert [r["bal_delta"] for r in excl] == sorted((r["bal_delta"] for r in excl), reverse=True)
    single = preview.preview_exclusion("sh", 0, [excl[0]["client"]])
    assert excl[0]["bal_delta"] == pytest.approx(single["bal_acc_delta"])
    readm = preview.rank_centers("sh", 0, mode="readmission")
    assert [r["client"] for r in readm] == [2]
    assert readm[0]["bal_delta"] == pytest.approx(preview.preview_readmission("sh", 0, [2])["bal_acc_gain"])


def test_preview_explanation_names_no_class(mini_features):
    """The preview headline is the balanced-accuracy direction; it must not promise per-class amounts."""
    engine.run("fedavg", rounds=1, seed=2, run_id="m")
    expl = preview.preview_exclusion("m", 0, [1])["explanation"]
    assert "dengeli doğruluk" in expl
    assert not any(name in expl for name in contract.CLASS_NAMES)


# ---------- audit log ----------
def test_audit_readmitted_decision(tmp_path, monkeypatch):
    monkeypatch.setattr(audit_log, "AUDIT_FILE", tmp_path / "audit.json")
    audit_log.log_decision("r", 3, 2, "QUARANTINED", "q", {"summary_str": "x"})
    entry = audit_log.log_decision("r", 9, 2, "RE-ADMITTED", "geri alındı", {"summary_str": "y"})
    assert entry["decision"] == "RE-ADMITTED"
    assert audit_log.last_decision("r", 2, ("QUARANTINED",))["round"] == 3
    assert audit_log.last_decision("r", 2)["decision"] == "RE-ADMITTED"
    df = audit_log.get_audit_df()
    assert list(df["Karar"]) == ["QUARANTINED", "RE-ADMITTED"]
    assert list(df["Önizleme Özeti"]) == ["x", "y"]
    with pytest.raises(ValueError):
        audit_log.log_decision("r", 0, 1, "READMITTED", "typo")


def test_audit_df_empty_has_same_columns(tmp_path, monkeypatch):
    monkeypatch.setattr(audit_log, "AUDIT_FILE", tmp_path / "none.json")
    assert list(audit_log.get_audit_df().columns) == audit_log.AUDIT_COLUMNS


# ---------- console helpers ----------
CLEAN = {"agg": "fedavg", "aggregation": "fedavg", "attack": None, "attack_client": None, "seed": 0}


@pytest.mark.parametrize("extra, expected", [
    ({}, True),
    ({"dp_eps": 8.0, "dp_clip": 10.0, "dp_delta": 1e-5}, False),
    ({"shadow_clients": [1]}, False),
    ({"data_fraction": 0.3, "split_seed": 42}, False),
    ({"attack": 0, "attack_client": 0}, False),
    ({"agg": "trimmed", "aggregation": "trimmed"}, False),
])
def test_is_clean_fedavg(extra, expected):
    assert cu.is_clean_fedavg({**CLEAN, **extra}, "run") is expected


def test_is_clean_fedavg_on_engine_meta():
    """Uses engine.run_meta so the check follows the engine's real meta keys."""
    assert cu.is_clean_fedavg(engine.run_meta("fedavg", None, 0, [1] * 6))
    assert not cu.is_clean_fedavg(engine.run_meta("fedavg", None, 0, [1] * 6, dp_eps=3.0))
    assert not cu.is_clean_fedavg(engine.run_meta("fedavg", None, 0, [1] * 6, shadow_clients=[2]))
    assert not cu.is_clean_fedavg(engine.run_meta("fedavg", None, 0, [1] * 6, data_fraction=0.3))
    assert not cu.is_clean_fedavg(engine.run_meta("fedavg", 0, 0, [1] * 6))


def grid(run, agg, eps, rare, seed=0):
    return {"run": run, "agg": agg, "eps": eps, "seed": seed, "rounds": 15, "dp_clip": None, "dp_delta": None,
            "bal_acc": 0.3, "rare_recall": rare, "DF": rare, "VASC": rare}


def test_constraint_filter_and_order():
    rows = [grid("k3", "krum", 3.0, 0.12), grid("f8", "fedavg", 8.0, 0.08),
            grid("finf", "fedavg", math.inf, 0.19), grid("t3", "trimmed", 3.0, 0.0)]
    out = cu.apply_constraints(rows, min_rare_recall=0.10, max_eps=8.0)
    assert [r["run"] for r in out] == ["finf", "f8", "t3", "k3"]   # fixed rule / eps order, not ranked
    assert {r["run"]: r["passes"] for r in out} == {"finf": False, "f8": False, "t3": False, "k3": True}
    assert next(r for r in out if r["run"] == "finf")["ok_rare"] is True
    assert all(r["passes"] for r in cu.apply_constraints(rows, 0.0, math.inf))


def test_dedupe_grid_keeps_one_run_per_configuration():
    rows = [grid("lifecycle_p2_f100_full_s0", "fedavg", math.inf, 0.19), grid("fedavg_atkNone_s0", "fedavg", math.inf, 0.19),
            grid("fedavg_atkNone_s1", "fedavg", math.inf, 0.2, seed=1)]
    assert [r["run"] for r in cu.dedupe_grid(rows)] == ["fedavg_atkNone_s0", "fedavg_atkNone_s1"]


def test_is_grid_run():
    assert cu.is_grid_run(engine.run_meta("krum", None, 0, [1] * 6, dp_eps=8.0))
    assert not cu.is_grid_run(engine.run_meta("krum", 0, 0, [1] * 6))
    assert not cu.is_grid_run(engine.run_meta("fedavg", None, 0, [1] * 6, excluded_clients=[1]))
    assert not cu.is_grid_run(engine.run_meta("fedavg", None, 0, [1] * 6, shadow_clients=[1]))


def test_deviation_card(mini_features):
    engine.run("fedavg", rounds=1, seed=2, run_id="dp", dp_eps=8.0, excluded_clients=[5], shadow_clients=[2])
    rec = round_log("dp", 0)
    clients, meta = rec["clients"], rec["meta"]
    assert cu.deviation_card(clients, 5, meta) is None                # left out: did not train
    card = cu.deviation_card(clients, 2, meta)
    assert card["role"] == "shadow"
    norms = [clients[str(k)]["update_norm"] for k in range(5)]
    assert card["norm_ratio"] == pytest.approx(clients["2"]["update_norm"] / np.median(norms))
    assert len(card["class_gaps"]) == 2
    assert abs(card["class_gaps"][0]["diff"]) >= abs(card["class_gaps"][1]["diff"])
    assert 0.0 <= card["dp"]["clipped_frac"] <= 1.0
    assert cu.client_role(meta, clients["0"], 0) == "active"
