# FedCost — Class-Level Cost of Protection and Exclusion in Federated Medical Imaging

**FedCost** is a measurement framework and operator decision-support console for cross-hospital federated learning. It quantifies—per disease class—what recall is lost when Byzantine-robust aggregation (**Trimmed Mean**, **Krum**), record-level **differential privacy (DP-SGD)**, or **hospital exclusion** is applied to non-IID medical imaging data (**Fed-ISIC2019**, 6 real clinical centers, 8 skin lesion classes).

> **Core finding:** Under severe hospital and class imbalance (`NV` = 48.8% vs. rare `DF` and `VASC` ≈ 1% each), deviation-based defenses systematically penalize honest hospitals even without an attack, and DP noise shifts which centers defenses exclude. Overall accuracy masks these drops, while per-class recall and PR-AUC expose them.

---

## Key Verified Results (50 Rounds, 20 Seeds)

All main results below use frozen `EfficientNet-B0` (`IMAGENET1K_V1`) 1280-d features with a linear softmax head (`W ∈ ℝ¹²⁸¹ˣ⁸`, 10,248 parameters) trained over **50 federation rounds** and **20 independent seeds (0–19)** on the pooled test set (`N = 4,650`).

| Condition (`Rule / Attack / Nominal ε`) | Bal. Acc (20s) | `NV` (~49%) | `BCC` | `DF` (~1%) | `VASC` (~1%) | `DF / VASC` PR-AUC (5s) | Defense Behavior (1,000 rounds) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `FedAvg / Clean / ∞` *(baseline)* | **0.435 ± 0.010** | 0.917 | 0.634 | **0.156** | **0.543** | 0.455 / 0.632 | None excluded |
| `Trimmed Mean / Clean / ∞` | 0.339 ± 0.011 | 0.939 | 0.285 | 0.051 | 0.481 | 0.159 / 0.608 | Flags honest `c0` in **100%** of rounds |
| `Krum / Clean / ∞` | 0.168 ± 0.007 | 0.948 | 0.053 | **0.000** | 0.072 | **0.022** / 0.088 | Selects smallest `c5` (**98%**); drops 5/6 |
| `FedAvg / Clean / ε = 8` | 0.325 ± 0.020 | 0.820 | 0.490 | 0.049 | 0.219 | — | None excluded |
| `FedAvg / Clean / ε = 3` | 0.278 ± 0.010 | 0.757 | 0.410 | 0.035 | 0.100 | — | None excluded (`VASC` −81.6%, `DF` −77.9% rel.) |
| `Trimmed Mean / Clean / ε = 3` | 0.267 ± 0.010 | 0.820 | 0.330 | **0.017** | 0.119 | — | Target shifts `c0 → honest c2` (**100%**) |
| `Krum / Clean / ε = 3` | 0.187 ± 0.010 | 0.750 | 0.030 | 0.077 | 0.211 | — | Shifts `c5 → c1` (**20/20**); `MEL` drops to **0.101** |
| `FedAvg / c0 Attack / ∞` | 0.175 ± 0.005 | — | — | 0.165* | 0.214* | **0.016 / 0.012** | *Argmax recall misleading; PR-AUC at random |
| `Trimmed / c0 Attack / ∞` | 0.273 ± 0.015 | — | — | 0.033 | 0.350 | 0.041 / **0.463** | Preserves `VASC` ranking (41.4× prevalence) |

### Additional Findings & Honest Limits
- **Weighting vs. trimming decomposition (5 seeds):** 57.9% of Trimmed Mean's balanced-accuracy drop and 93.8% of its `VASC` drop come from equal averaging (`1/6` weights) rather than coordinate trimming; trimming drives the additional `BCC` and `AK` loss.
- **Exact Shapley & LOO vs. one-round exclusion preview (RQ3, 50 rounds):** Retraining all 63 non-empty coalitions (64 including `∅`) across 20 seeds yields exact class-wise Shapley and LOO ground truth (`max |engine − V[63]| = 0.00e+00`). Re-aggregating saved round updates without retraining (`preview.py`, warm median **7.4 ms**, cold **~0.3–0.6 s** on arm64 CPU via `scripts/bench_preview.py`) reaches `r = 0.713 ± 0.153` single-run (`r = 0.943` 20-seed mean; balanced-accuracy ranking `r = 0.959`), beating center-size share `N3` overall (`+0.098 r`, `p = 0.0089`). However, it understates magnitude by median `1.95×`, and **on rare `DF` and `VASC`, simple center-size share `N3` outperforms the preview** (`r = 0.567 vs. 0.187` for `DF`; `0.645 vs. 0.316` over 19/20 valid seeds for `VASC`).
- **Decision lifecycle (RQ3-Ext, 15-round early-training regime):** Under isolated-RNG shadow mode with 30% → 100% data growth (120 decisions, 15% held-out validation split), the operator rule yields `0/100` false exclusions at decision time (matching a trivial "protect `c0`" size rule in `120/120` decisions), while one-round shadow preview detects `0/11` staleness events when only the quarantined hospital grows.

---

## Technical Highlights

- **From-scratch Record-Level DP-SGD & RDP Accountant (`engine.py`):** Rather than depending on Opacus, per-sample gradient clipping exploits the exact rank-1 structure of linear-head gradients (`‖gᵢ‖₂ = √((‖xᵢ‖₂² + 1)‖eᵢ‖₂²)`) in pure NumPy, paired with a SciPy Brent root-finder calibrating per-center noise multipliers `σₖ` under subsampled-Gaussian Rényi DP accounting (Mironov et al., 2019; Balle et al., 2020; `α ∈ {2..128}`, `δ = 10⁻⁵ < 1/Nₖ`). Because local training uses standard mini-batch shuffling rather than independent Poisson subsampling (Chua et al., 2024), `ε ∈ {8, 3}` are explicitly reported as **nominal Poisson-RDP budgets**.
- **Flower 1.39 Message API (`fedcost_flwr/`):** Custom `FedCostStrategy` (`ServerApp` / `ClientApp`) delegates aggregation to `engine.AGG` so per-client exclusion flags and reasons are preserved, and computes pooled test recall from hospital-side integer `(correct, count)` summaries without moving test features to the server (`test_global_recall_equals_pooled_test_recall`).
- **Contract-Decoupled Federation Health Console (`app.py`, `preview.py`, `console_utils.py`, `audit_log.py`):** Five-tab Streamlit UI (class progress, client telemetry with deviation card & `ε` gauge, exclusion/re-admission preview, defense constraint filter, append-only JSON/CSV audit log) communicating exclusively through `contract.py`.
- **C4 Architecture (`architecture/`):** Context, Container, Component, Dynamic ([`workspace.dsl`](architecture/workspace.dsl)), and Code-level ([`fedcostCodeLevel.png`](architecture/fedcostCodeLevel.png)) diagrams.

---

## Repository Structure

```text
├── engine.py                    # Core NumPy federation engine, FedAvg/Trimmed/Krum, rank-1 DP-SGD & RDP
├── contract.py                  # Shared round-log JSON & float32 update schema across all subsystems
├── fedcost_flwr/                # Flower 1.39 Message API wrapper (server_app, client_app, strategy)
├── preview.py                   # One-round counterfactual exclusion & re-admission preview (reuses engine.AGG)
├── app.py                       # 5-tab Streamlit Federation Health Console
├── console_utils.py             # Run classification, deviation card, defense constraint filter
├── audit_log.py                 # Append-only operator decision log (JSON + CSV export)
├── scripts/                     # Sweeps, baselines, PR-AUC, bootstrap CIs, naive RQ3, lifecycle, bench_preview
├── reference/                   # 64-coalition × 20-seed exact Shapley/LOO tables & class_distribution.csv
├── architecture/                # Structurizr C4 workspace.dsl + rendered C4 Level 1–4 PNGs
├── docs/experiments/            # Reproducible experiment reports & summary CSVs (50-round & 15-round)
└── tests/                       # 53 automated pytest unit tests (engine, Flower, preview, console, audit)
```

---

## Quickstart & Verification

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Verify all 53 unit tests (works without downloading Fed-ISIC2019)
pytest -q

# 2. Run a single 50-round federation (requires extracted features under features/)
python engine.py --agg fedavg --rounds 50 --attack 0 --seed 0

# 3. Run via Flower 1.39 simulation (Message API)
bash scripts/flwr_run.sh trimmed 50 0 0

# 4. Benchmark one-round preview latency (cold + warm)
PYTHONPATH=. python scripts/bench_preview.py

# 5. Launch the Federation Health Console
streamlit run app.py
```

For full 50-round reproduction commands (`300` attack runs, `180` DP runs, baselines, PR-AUC, bootstrap CIs, and RQ3 coalition sweeps), see [`docs/experiments/README.md`](docs/experiments/README.md).

---

## Dataset & License

Experiments use [`flwrlabs/fed-isic2019`](https://huggingface.co/datasets/flwrlabs/fed-isic2019) (derived from FLamby, revision `d1457ca`), released under **CC BY-NC 4.0** (non-commercial research only). In compliance with the dataset license, extracted `features/` and raw `runs/` artifacts are excluded from Git.

---

## Authors

**Umut Kızıltoprak**, **Şevval Gürler**, **Ömer Bülent Gürer**  
Department of Computer Engineering, Eskişehir Technical University (Senior Thesis Project, 2026–2027)
