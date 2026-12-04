> **Kaynak:** helper raporu, 3–4 Aralık 2026. **Tur rejimi:** 50 tur (ana rejim), 5 seed; ek metrik. Ham çıktılar `results/` altında (git dışı).

# Supplementary 50-Round PR-AUC Analysis (RQ1 Models)

**Script:** `scripts/prauc.py` (`.venv/bin/python scripts/prauc.py`)  
**Outputs:** `results/prauc/prauc_per_seed.csv`, `results/prauc/prauc_summary.csv`, `results/prauc/prauc_diagnostics.json`  
**Runs:** 30 runs (`agg` in `{fedavg, trimmed, krum}` × `attack` in `{None, 0}` × `seed` in `0..4`, `rounds=50`, `run_id=prauc_{agg}_atk{attack}_s{seed}`; intermediate updates `r0..r48` removed, `r49` retained).  
**Pooled Test Set:** $N = 4{,}650$ across all 6 Fed-ISIC2019 centers; metric is one-vs-rest step-wise Average Precision (identical to `sklearn.metrics.average_precision_score`, grouping tied scores) on softmax probabilities from the reconstructed round-49 global head $W = \text{AGG}[\text{agg}](U_{49}, \text{sizes})$. Values below are $\text{mean} \pm \text{std}$ ($\text{ddof}=0$, matching `scripts/sweep.py`) over seeds `0..4`.

---

## 1. Mandatory Determinism & Weight-Reconstruction Checks

1. **Row-index alignment check (`scripts/sweep.py`):** In `scripts/sweep.py` (lines 88–90), `res = [one_run(agg, atk, s, ...) for s in range(args.seeds)]` stacks seed `s` directly at row index `[s]` in `sweep_raw.npz` under key `f"{agg}_atk{attack}_dpinf"`.
2. **Determinism vs. 50-round sweep (`results/r50/attacks_c0_c3/sweep_raw.npz`):** Across all 30 runs (240 class-recall comparisons between `runs/prauc_*/round_49.json` `global_class_recall` and `sweep_raw.npz[f"{agg}_atk{attack}_dpinf"][seed]`):
   $$\max |\text{diff}| = \mathbf{0.000 \times 10^{0}} \quad (\le 10^{-12}\text{ threshold — PASSED})$$
3. **Round-49 global $W$ reconstruction check:** Re-aggregating `runs/prauc_*/updates/r49_c{0..5}.npy` with `engine.AGG[agg]` and training sizes (via `scripts/bootstrap_ci.py`'s `reconstruct_global_weights`) reproduces `round_49.json` argmax class recall across all 30 runs with:
   $$\max |\text{diff}| = \mathbf{0.000 \times 10^{0}} \quad (\text{PASSED})$$

---

## 2. Per-Class Argmax Recall and One-vs-Rest PR-AUC (All 8 Classes, 50 Rounds, 5 Seeds)

### 2.1 Unattacked (`attack = None`)

| Class (idx) | $N_{\text{test}}$ | Prevalence | FedAvg Recall | FedAvg PR-AUC | Trimmed Recall | Trimmed PR-AUC | Krum Recall | Krum PR-AUC |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MEL (0)** | 853 | 0.1834 | 0.497 ± 0.025 | 0.652 ± 0.002 | 0.401 ± 0.040 | 0.624 ± 0.005 | 0.166 ± 0.027 | 0.366 ± 0.014 |
| **NV (1)** | 2,242 | 0.4822 | 0.920 ± 0.003 | 0.880 ± 0.001 | 0.941 ± 0.011 | 0.882 ± 0.002 | 0.943 ± 0.013 | 0.809 ± 0.003 |
| **BCC (2)** | 674 | 0.1449 | 0.628 ± 0.030 | 0.703 ± 0.003 | 0.295 ± 0.018 | 0.634 ± 0.003 | 0.070 ± 0.041 | 0.371 ± 0.007 |
| **AK (3)** | 155 | 0.0333 | 0.263 ± 0.025 | 0.324 ± 0.003 | 0.086 ± 0.015 | 0.259 ± 0.001 | 0.000 ± 0.000 | 0.077 ± 0.001 |
| **BKL (4)** | 476 | 0.1024 | 0.365 ± 0.053 | 0.420 ± 0.002 | 0.437 ± 0.077 | 0.371 ± 0.007 | 0.117 ± 0.055 | 0.124 ± 0.016 |
| **DF (5)** | 55 | 0.0118 | 0.135 ± 0.036 | 0.455 ± 0.004 | 0.055 ± 0.000 | 0.159 ± 0.006 | 0.000 ± 0.000 | 0.022 ± 0.002 |
| **VASC (6)** | 52 | 0.0112 | 0.542 ± 0.008 | 0.632 ± 0.001 | 0.481 ± 0.021 | 0.608 ± 0.005 | 0.054 ± 0.051 | 0.088 ± 0.064 |
| **SCC (7)** | 143 | 0.0308 | 0.091 ± 0.010 | 0.266 ± 0.003 | 0.029 ± 0.011 | 0.194 ± 0.002 | 0.000 ± 0.000 | 0.057 ± 0.002 |
| **Macro avg** | 4,650 | 0.1250 | **0.430 ± 0.007** | **0.542 ± 0.001** | **0.341 ± 0.007** | **0.466 ± 0.003** | **0.169 ± 0.006** | **0.239 ± 0.011** |

### 2.2 Label-Flip Attack at Center 0 (`attack = 0`, $y \mapsto 7 - y$)

| Class (idx) | $N_{\text{test}}$ | Prevalence | FedAvg Recall | FedAvg PR-AUC | Trimmed Recall | Trimmed PR-AUC | Krum Recall | Krum PR-AUC |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MEL (0)** | 853 | 0.1834 | 0.046 ± 0.014 | 0.197 ± 0.002 | 0.303 ± 0.061 | 0.485 ± 0.006 | 0.166 ± 0.027 | 0.366 ± 0.014 |
| **NV (1)** | 2,242 | 0.4822 | 0.423 ± 0.018 | 0.814 ± 0.001 | 0.909 ± 0.019 | 0.871 ± 0.001 | 0.943 ± 0.013 | 0.809 ± 0.003 |
| **BCC (2)** | 674 | 0.1449 | 0.007 ± 0.001 | 0.262 ± 0.007 | 0.057 ± 0.006 | 0.493 ± 0.008 | 0.070 ± 0.041 | 0.371 ± 0.007 |
| **AK (3)** | 155 | 0.0333 | 0.031 ± 0.009 | 0.054 ± 0.002 | 0.000 ± 0.000 | 0.125 ± 0.006 | 0.000 ± 0.000 | 0.077 ± 0.001 |
| **BKL (4)** | 476 | 0.1024 | 0.441 ± 0.040 | 0.260 ± 0.006 | 0.519 ± 0.068 | 0.267 ± 0.006 | 0.117 ± 0.055 | 0.124 ± 0.016 |
| **DF (5)** | 55 | 0.0118 | 0.160 ± 0.018 | 0.016 ± 0.000 | 0.029 ± 0.015 | 0.041 ± 0.002 | 0.000 ± 0.000 | 0.022 ± 0.002 |
| **VASC (6)** | 52 | 0.0112 | 0.200 ± 0.023 | 0.012 ± 0.000 | 0.323 ± 0.033 | 0.463 ± 0.016 | 0.054 ± 0.051 | 0.088 ± 0.064 |
| **SCC (7)** | 143 | 0.0308 | 0.091 ± 0.015 | 0.026 ± 0.000 | 0.006 ± 0.003 | 0.058 ± 0.001 | 0.000 ± 0.000 | 0.057 ± 0.002 |
| **Macro avg** | 4,650 | 0.1250 | **0.175 ± 0.005** | **0.205 ± 0.001** | **0.268 ± 0.009** | **0.350 ± 0.003** | **0.169 ± 0.006** | **0.239 ± 0.011** |

*(Note: Krum rejects center `c0` at every round in both `attack=None` and `attack=0`, yielding identical trajectories across all 5 seeds.)*

---

## 3. Rare-Class Focus: DF (Class 5, $N=55$) and VASC (Class 6, $N=52$)

### 3.1 Rule-by-Rule Comparison Against Prevalence

| Condition & Rule | DF Recall | DF PR-AUC (Prev = `0.0118`) | DF $\times$ Prev | DF Pred-as-NV | VASC Recall | VASC PR-AUC (Prev = `0.0112`) | VASC $\times$ Prev | VASC Pred-as-NV |
| :--- | :---: | :---: | ---: | :---: | :---: | :---: | ---: | :---: |
| **No attack — FedAvg** | 0.135 ± 0.036 | **0.455 ± 0.004** | 38.4× | 54.9% | 0.542 ± 0.008 | **0.632 ± 0.001** | 56.5× | 28.5% |
| **No attack — Trimmed** | 0.055 ± 0.000 | **0.159 ± 0.006** | 13.4× | 70.5% | 0.481 ± 0.021 | **0.608 ± 0.005** | 54.4× | 43.1% |
| **No attack — Krum** | 0.000 ± 0.000 | **0.022 ± 0.002** | 1.8× | 75.6% | 0.054 ± 0.051 | **0.088 ± 0.064** | 7.8× | 71.9% |
| **Attack c0 — FedAvg** | 0.160 ± 0.018 | **0.016 ± 0.000** | 1.4× | 17.8% | 0.200 ± 0.023 | **0.012 ± 0.000** | 1.1× | 56.5% |
| **Attack c0 — Trimmed** | 0.029 ± 0.015 | **0.041 ± 0.002** | 3.5× | 68.0% | 0.323 ± 0.033 | **0.463 ± 0.016** | 41.4× | 55.8% |
| **Attack c0 — Krum** | 0.000 ± 0.000 | **0.022 ± 0.002** | 1.8× | 75.6% | 0.054 ± 0.051 | **0.088 ± 0.064** | 7.8× | 71.9% |

- **FedAvg:** Under no attack, both classes are **far above prevalence**: DF achieves PR-AUC `0.455 ± 0.004` (`38.4×` its `0.0118` prevalence) despite an argmax recall of only `0.135 ± 0.036`, and VASC achieves PR-AUC `0.632 ± 0.001` (`56.5×` its `0.0112` prevalence; recall `0.542 ± 0.008`). Under `attack = 0`, label flipping ($y \mapsto 7 - y$) maps center 0's abundant BCC (2) and NV (1) samples onto DF (5) and VASC (6), creating spurious argmax recall (`0.160` DF, `0.200` VASC) while collapsing PR-AUC right onto prevalence (`0.016` DF = `1.4×`, `0.012` VASC = `1.1×`).
- **Trimmed Mean:** Even where argmax recall is near zero on DF (`0.055 ± 0.000` unattacked, `0.029 ± 0.015` under `attack = 0`), PR-AUC remains **clearly above prevalence** at `0.159 ± 0.006` (`13.4×` prevalence) unattacked and `0.041 ± 0.002` (`3.5×` prevalence) under `attack = 0`. On VASC, PR-AUC stays very strong in both regimes: `0.608 ± 0.005` (`54.4×` prevalence, recall `0.481`) unattacked and `0.463 ± 0.016` (`41.4×` prevalence, recall `0.323`) under `attack = 0`.
- **Krum:** Where argmax recall collapses to `~0`, **DF and VASC diverge sharply**. On **DF** (recall `0.000 ± 0.000` across all 5 seeds), Krum PR-AUC is **not meaningfully preserved**: it collapses to `0.022 ± 0.002` (per-seed range `0.020–0.025`, barely above the `0.0118` prevalence baseline at `1.8×`, a 95% drop from FedAvg's `0.455`). On **VASC** (recall `0.054 ± 0.051`: `0.154` on seed 0 where Krum selects center `c1` with 45 VASC train cases, and `0.019–0.038` on seeds 1–4 where Krum selects small NV-heavy `c5` with only 2 VASC train cases), PR-AUC averages `0.088 ± 0.064` (`7.8×` prevalence; `0.213` on seed 0 and `0.049–0.078` on seeds 1–4) — still measurably above the `0.0112` prevalence baseline (`4.3×–19.1×`), though losing 86% of FedAvg's AP (`0.632`).

### 3.2 Interpretation: Information Lost vs. Decision Shifted to NV

Comparing PR-AUC against argmax recall separates pure **decision-threshold shift toward the majority class NV (48.2% prevalence)** from **genuine representation/ranking loss** in the linear head. Under unattacked FedAvg and Trimmed Mean, low DF argmax recall (`0.135` and `0.055`) is predominantly an argmax calibration effect rather than complete feature erasure: `54.9%` (FedAvg) and `70.5%` (Trimmed Mean) of true DF lesions are assigned to NV because NV's class bias and prior dominate softmax probabilities ($\bar{P}(\text{NV}\mid y=\text{DF}) = 0.404$ and $0.502$ vs. $\bar{P}(\text{DF}\mid y=\text{DF}) = 0.158$ and $0.115$), yet ranking DF probabilities across samples still concentrates true positives near the top (`0.455` and `0.159` PR-AUC, `38.4×` and `13.4×` prevalence), although coordinate trimming does incur partial ranking loss (`0.455 → 0.159`) by clipping tail coordinates from rare-class-rich centers `c0` and `c2`. Under Krum, by contrast, the collapse is primarily **true information loss**: selecting a single majority-dominated client (`c1` or `c5`, which is 79–94% NV and holds only 4–23 DF training cases) both shifts `75.6%` of DF and `71.9%` of VASC predictions to NV ($\bar{P}(\text{NV}) = 0.629$ and $0.564$) *and* destroys rare-class ranking directions, driving DF PR-AUC down to `0.022` (`1.8×` prevalence) and VASC PR-AUC down to `0.088` (`7.8×` prevalence, `0.049` when `c5` is chosen). Finally, because the pooled test split contains only **55 DF** and **52 VASC** positive cases, finite-sample tail PR-AUC and recall estimates are inherently noisy — a handful of top-ranked positives shifts step-wise AP substantially (as seen in Krum VASC's seed-to-seed swing from `0.049` to `0.213`).
