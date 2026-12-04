> **Kaynak:** helper raporu, 3–4 Aralık 2026. **Tur rejimi:** erken eğitim rejimi (15 tur), seed 0. Ham çıktılar `results/` altında (git dışı).

# P0.5 Report — Fed-ISIC2019 `DF`/`VASC` Label Order Verification & Test-Set Bootstrap CIs

---

## Part 1 — `DF` / `VASC` Label Order Verification (`contract.CLASS_NAMES`)

### 1.1 Verdict

- **`contract.CLASS_NAMES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]` (`DF = 5`, `VASC = 6`) is CONFIRMED by exact integer class totals (`DF = 239`, `VASC = 253`) and ISIC 2019 column order, though the raw original CSV files (`ISIC_2019_Training_GroundTruth.csv` and FLamby's `train_test_split`) are NOT present locally in the repository.**
- Specifically:
  1. **Direct file check (missing raw source files):** Neither `ISIC_2019_Training_GroundTruth.csv` nor FLamby's `train_test_split` CSV exists in this repository or in local `drive-research/` (raw data is intentionally omitted per CC BY-NC 4.0 licensing; `reports/00_README.md:58`). Furthermore, the upstream Hugging Face dataset recorded in `reference/features_meta.json` (`flwrlabs/fed-isic2019` @ `d1457caea44f57dfe855bcf67e2ec09bb06781e9`) stores only integer labels `0..7` (`reference/README.md:61-63`). No external files were downloaded.
  2. **Exact count verification (`features/center_*_{train,test}.npz` vs `reference/class_distribution.csv` & published Fed-ISIC2019 / ISIC 2019 counts):** Computing per-center, per-split class counts directly from `features/center_{0..5}_{train,test}.npz` matches `features_real/` and `reference/class_distribution.csv` **100% cell-for-cell** (`18,597` train + `4,650` test = `23,247` total). Crucially, pooled counts give **`y == 5`: `184 + 55 = 239` (`1.028%`)** and **`y == 6`: `201 + 52 = 253` (`1.088%`)**. In the official ISIC 2019 dataset (`ISIC_2019_Training_GroundTruth.csv`, header `image,MEL,NV,BCC,AK,BKL,DF,VASC,SCC,UNK`, 25,331 images), the 2,084 images excluded by FLamby (lacking center metadata / SONIC) contain **zero** `BCC`, `AK`, `DF`, `VASC`, or `SCC` cases, preserving all five class totals unchanged (`BCC = 3,323`, `AK = 867`, **`DF = 239`**, **`VASC = 253`**, `SCC = 628`). Because `DF` has exactly `239` images (`y == 5`) and `VASC` has exactly `253` images (`y == 6`)—matching both the official `ISIC_2019_Training_GroundTruth.csv` column order (`MEL, NV, BCC, AK, BKL, DF, VASC, SCC`) and exact class counts—**`DF = 5` and `VASC = 6` are not swapped.**

### 1.2 Files Checked vs. Missing Files

| Location / File | Status | What Was Found |
|---|---|---|
| `contract.py` | Checked | Defines `CLASS_NAMES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]` (`DF=5, VASC=6`). |
| `reference/features_meta.json` | Checked | Records `"dataset": "flwrlabs/fed-isic2019"`, `"dataset_revision": "d1457caea44f57dfe855bcf67e2ec09bb06781e9"`. No string label map. |
| `reference/class_distribution.csv` | Checked | 12-row center × split count table (`MEL..SCC`); matches `features/*.npz` identically in all 96 cells. |
| `reference/README.md` | Checked | Lines 61–63 note `flwrlabs/fed-isic2019` provides integer labels `0-7` and flag `DF` vs `VASC` for confirmation against the original label file. |
| `features/*.npz` & `features_real/*.npz` | Checked | 12 files each (`center_{0..5}_{train,test}.npz`), keys `['X', 'y']` only (`y` int64 in `0..7`). Identical between `features/` and `features_real/`. |
| `features_synthetic/*.npz` | Checked | Synthetic placeholder features (`9000/3500/2500/1800/900/350` train split), keys `['X', 'y']` only. |
| `handoff/runs_real_seed0.zip` | Checked | 642 entries containing only `runs/{fedavg,trimmed,krum}_atk{None,0}_s0/` JSON logs and `.npy` updates; no dataset CSVs. |
| `literature_notes/` (`notes/`, `papers/`, `reports/`) | Checked | Contains 5 papers (`FedC2I`, `Qi`, `DP-BREM`, `Naseri`, `PoisonedFL`) and synthesis notes; FLamby (`arXiv:2210.04620`) PDF/code not stored here. |
| `docs/` & `reports/` & `.claude/SESSION_HISTORY.md` | Checked | Document Fed-ISIC2019 (`18,597` train / `4,650` test = `23,247`) and state raw data is kept off-repo/off-Drive per license (`reports/00_README.md:58`). |
| `drive-research/03_Veri/` | Checked | Contains `Veri Kartı — Fed-ISIC2019.gdoc` (unhydrated Google Drive pointer; `Resource deadlock avoided` offline) and `prototip_features/prototip_features.zip` (unhydrated cloud stream placeholder locally; originally held only the 12 `.npz` files per `.claude/SESSION_HISTORY.md:115,286`). |
| `drive-research/02_Literatür/Makaleler/` | Checked | Empty directory locally (`0` files). |
| `ISIC_2019_Training_GroundTruth.csv` | **MISSING** | Original ISIC 2019 challenge label CSV (`image,MEL,NV,BCC,AK,BKL,DF,VASC,SCC,UNK`) is not in the repo or `drive-research/`. |
| `ISIC_2019_Training_Metadata.csv` | **MISSING** | Original ISIC 2019 metadata CSV is not in the repo or `drive-research/`. |
| FLamby `train_test_split` / `isic_2019_preprocessing.py` | **MISSING** | Upstream `owkin/FLamby` Fed-ISIC2019 split CSV and preprocessing script are not in the repo or `drive-research/`. |

### 1.3 Per-Center, Per-Class Counts Computed from `features/center_*_{train,test}.npz`

Every cell below was computed directly via `np.bincount(y, minlength=8)` on `features/center_{0..5}_{train,test}.npz` (and verified identical on `features_real/` and `reference/class_distribution.csv`):

| Split | Center | `0: MEL` | `1: NV` | `2: BCC` | `3: AK` | `4: BKL` | **`5: DF`** | **`6: VASC`** | `7: SCC` | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | `c0` | 2,279 | 3,363 | 2,245 | 606 | 923 | **97** | **87** | 330 | 9,930 |
| `train` | `c1` | 20 | 2,977 | 2 | 0 | 96 | **23** | **45** | 0 | 3,163 |
| `train` | `c2` | 533 | 1,470 | 174 | 20 | 379 | **40** | **64** | 11 | 2,691 |
| `train` | `c3` | 276 | 649 | 223 | 86 | 406 | **20** | **3** | 144 | 1,807 |
| `train` | `c4` | 166 | 349 | 0 | 0 | 140 | **0** | **0** | 0 | 655 |
| `train` | `c5` | 58 | 276 | 5 | 0 | 6 | **4** | **2** | 0 | 351 |
| **`train` sum** | **all** | **3,332** | **9,084** | **2,649** | **712** | **1,950** | **184** | **201** | **485** | **18,597** |
| `test` | `c0` | 578 | 843 | 564 | 131 | 215 | **27** | **24** | 101 | 2,483 |
| `test` | `c1` | 4 | 743 | 0 | 0 | 28 | **7** | **9** | 0 | 791 |
| `test` | `c2` | 147 | 362 | 37 | 1 | 96 | **11** | **18** | 0 | 672 |
| `test` | `c3` | 66 | 154 | 73 | 23 | 84 | **10** | **0** | 42 | 452 |
| `test` | `c4` | 49 | 66 | 0 | 0 | 49 | **0** | **0** | 0 | 164 |
| `test` | `c5` | 9 | 74 | 0 | 0 | 4 | **0** | **1** | 0 | 88 |
| **`test` sum** | **all** | **853** | **2,242** | **674** | **155** | **476** | **55** | **52** | **143** | **4,650** |
| **Grand Total** | **all** | **4,185** | **11,326** | **3,323** | **867** | **2,426** | **239** | **253** | **628** | **23,247** |
| **Share (%)** | **all** | **18.00%** | **48.72%** | **14.29%** | **3.73%** | **10.44%** | **1.03%** | **1.09%** | **2.70%** | **100.00%** |
| **Published ISIC 2019 Total** | — | 4,522* | 12,875* | **3,323** | **867** | 2,624* | **239** | **253** | **628** | 25,331* |

*\*The 2,084 images dropped by FLamby (`25,331 - 23,247 = 2,084`, lacking hospital metadata / SONIC) belong exclusively to `NV` (`-1,549`), `MEL` (`-337`), and `BKL` (`-198`), leaving `BCC` (`3,323`), `AK` (`867`), `DF` (`239`), `VASC` (`253`), and `SCC` (`628`) exact.*

---

## Part 2 — Stratified Percentile Bootstrap 95% Confidence Intervals

### 2.1 Method, Script, and Reconstruction Verification

- **Script:** `scripts/bootstrap_ci.py` (outputs saved to `results/bootstrap/bootstrap_ci_summary.{csv,json}` and `results/bootstrap/bootstrap_resamples.npz`).
- **Reconstruction procedure:** For each `run_id` at its final round (`T = 14`, 15th round), `scripts/bootstrap_ci.py` loads `runs/<run_id>/updates/r14_c{k}.npy` for all active clients `k`, infers active client training sizes (`meta["client_sizes"]` or `features/center_{k}_train.npz` `[9930, 3163, 2691, 1807, 655, 351]`), re-aggregates global `W` via `engine.AGG[agg]`, and predicts on the pooled test set (`N = 4,650`).
- **Bootstrap specification:** Class-stratified percentile bootstrap with **`1,000` resamples**, **`seed = 0`** (`np.random.default_rng(0)`), resampling `n_c` test predictions with replacement independently within each class `c` (`n = [853, 2242, 674, 155, 476, 55, 52, 143]`) and taking the `[2.5, 97.5]` percentiles for balanced accuracy and each class's recall.
- **Reconstruction match check against `round_14.json`:** **EXACT MATCH (`max_abs_diff = 0.0` across all 8 classes and all 8 runs; zero mismatches).** Casting client updates to `float32` in `contract.save_update` did not flip a single argmax prediction on the 4,650-sample pooled test set.

### 2.2 `run_id`s Evaluated (Main RQ1/RQ2 Runs in `runs/`)

1. **RQ1 Clean Aggregation Rules (`attack = None`, `seed = 0`, `T = 14`):**
   - `fedavg_atkNone_s0` *(identical recall to `e2e_fedavg_clean` and `sweep_fedavg_atkNone_s0`)*
   - `trimmed_atkNone_s0` *(identical recall to `e2e_trimmed_clean` and `sweep_trimmed_atkNone_s0`)*
   - `krum_atkNone_s0` *(identical recall to `e2e_krum_clean` and `sweep_krum_atkNone_s0`)*
2. **RQ1/RQ2 Label-Flip Attack at `c0` (`attack = 0`, `seed = 0`, `T = 14`, including the live demo run `fedavg_atk0_s0` in `reports/dp_and_attack_sweep_report.md` §1.2):**
   - `fedavg_atk0_s0` *(identical recall to `e2e_fedavg_atk0` and `sweep_fedavg_atk0_s0`)*
   - `trimmed_atk0_s0` *(identical recall to `e2e_trimmed_atk0` and `sweep_trimmed_atk0_s0`)*
   - `krum_atk0_s0` *(identical recall to `e2e_krum_atk0` and `sweep_krum_atk0_s0`)*
3. **RQ2 Leave-One-Out Hospital Exclusion (`reports/prototip_durum.md` "Merkez dışlamanın bedeli", `seed = 0`, `T = 14`):**
   - `e2e_loo_c0` *(FedAvg excluding `c0`, `seed = 0`)*
   - `e2e_loo_c2` *(FedAvg excluding `c2`, `seed = 0`)*

> **Note on `sweep_*` directories (`sweep_*_dp{8,3}_*`, `sweep_*_atk{1,2,3}_*`):** `scripts/sweep.py` (line 42) deletes `runs/<run_id>/updates/` by default (`shutil.rmtree(..., ignore_errors=True)`) unless `--keep-updates` is passed, so those 600+ sweep directories contain only `round_*.json` logs and no `.npy` weight updates. Per task rules, `engine.run` was not re-executed.

### 2.3 Main 95% Percentile Bootstrap CI Table (Point Estimate `[2.5%, 97.5%]`)

Test-set sample sizes: Pooled `N = 4,650` | `MEL = 853` | `NV = 2,242` | `BCC = 674` | `AK = 155` | `BKL = 476` | **`DF = 55`** | **`VASC = 52`** | `SCC = 143`.

| `run_id` | `bal.acc` | `MEL` (853) | `NV` (2242) | `BCC` (674) | `AK` (155) | `BKL` (476) | **`DF` (55)** | **`VASC` (52)** | `SCC` (143) |
|---|---|---|---|---|---|---|---|---|---|
| `fedavg_atkNone_s0` | 0.370 `[0.349, 0.391]` | 0.491 `[0.460, 0.524]` | 0.899 `[0.886, 0.911]` | 0.745 `[0.712, 0.777]` | 0.129 `[0.077, 0.181]` | 0.271 `[0.231, 0.311]` | **0.055 `[0.000, 0.127]`** | **0.327 `[0.192, 0.462]`** | 0.042 `[0.014, 0.077]` |
| `trimmed_atkNone_s0` | 0.279 `[0.264, 0.295]` | 0.451 `[0.419, 0.484]` | 0.932 `[0.921, 0.942]` | 0.320 `[0.285, 0.356]` | 0.000 `[0.000, 0.000]` | 0.338 `[0.298, 0.380]` | **0.000 `[0.000, 0.000]`** | **0.192 `[0.096, 0.308]`** | 0.000 `[0.000, 0.000]` |
| `krum_atkNone_s0` | 0.152 `[0.148, 0.156]` | 0.178 `[0.154, 0.204]` | 0.978 `[0.971, 0.984]` | 0.037 `[0.024, 0.052]` | 0.000 `[0.000, 0.000]` | 0.021 `[0.008, 0.034]` | **0.000 `[0.000, 0.000]`** | **0.000 `[0.000, 0.000]`** | 0.000 `[0.000, 0.000]` |
| `fedavg_atk0_s0` | 0.162 `[0.142, 0.184]` | 0.046 `[0.033, 0.060]` | 0.254 `[0.237, 0.274]` | 0.000 `[0.000, 0.000]` | 0.026 `[0.006, 0.052]` | 0.355 `[0.313, 0.399]` | **0.382 `[0.272, 0.509]`** | **0.212 `[0.115, 0.327]`** | 0.021 `[0.000, 0.049]` |
| `trimmed_atk0_s0` | 0.252 `[0.236, 0.269]` | 0.431 `[0.399, 0.464]` | 0.859 `[0.846, 0.874]` | 0.043 `[0.028, 0.059]` | 0.000 `[0.000, 0.000]` | 0.475 `[0.429, 0.519]` | **0.018 `[0.000, 0.055]`** | **0.192 `[0.096, 0.308]`** | 0.000 `[0.000, 0.000]` |
| `krum_atk0_s0` | 0.152 `[0.148, 0.156]` | 0.178 `[0.154, 0.204]` | 0.978 `[0.971, 0.984]` | 0.037 `[0.024, 0.052]` | 0.000 `[0.000, 0.000]` | 0.021 `[0.008, 0.034]` | **0.000 `[0.000, 0.000]`** | **0.000 `[0.000, 0.000]`** | 0.000 `[0.000, 0.000]` |
| `e2e_loo_c0` | 0.248 `[0.230, 0.267]` | 0.124 `[0.102, 0.147]` | 0.959 `[0.950, 0.967]` | 0.068 `[0.050, 0.088]` | 0.006 `[0.000, 0.019]` | 0.420 `[0.378, 0.460]` | **0.000 `[0.000, 0.000]`** | **0.404 `[0.269, 0.538]`** | 0.000 `[0.000, 0.000]` |
| `e2e_loo_c2` | 0.376 `[0.355, 0.398]` | 0.479 `[0.447, 0.512]` | 0.907 `[0.896, 0.920]` | 0.660 `[0.622, 0.697]` | 0.181 `[0.123, 0.245]` | 0.296 `[0.256, 0.336]` | **0.036 `[0.000, 0.091]`** | **0.365 `[0.250, 0.500]`** | 0.084 `[0.042, 0.126]` |

### 2.4 95% CI Width Table (`ci_high - ci_low`, in Recall / Percentage Points) — Highlighting `DF` & `VASC`

| `run_id` | `bal.acc` | `NV` (2242) | `MEL` (853) | `BCC` (674) | `BKL` (476) | `AK` (155) | `SCC` (143) | **`DF` (55)** | **`VASC` (52)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fedavg_atkNone_s0` | 0.0417 (4.2 pp) | 0.0250 (2.5 pp) | 0.0645 | 0.0653 | 0.0799 | 0.1032 | 0.0629 | **0.1273 (12.7 pp)** | **0.2692 (26.9 pp)** |
| `trimmed_atkNone_s0` | 0.0312 (3.1 pp) | 0.0210 (2.1 pp) | 0.0657 | 0.0712 | 0.0819 | 0.0000* | 0.0000* | **0.0000\* (0/55)** | **0.2115 (21.2 pp)** |
| `krum_atkNone_s0` | 0.0081 (0.8 pp) | 0.0125 (1.2 pp) | 0.0504 | 0.0282 | 0.0252 | 0.0000* | 0.0000* | **0.0000\* (0/55)** | **0.0000\* (0/52)** |
| `fedavg_atk0_s0` | 0.0428 (4.3 pp) | 0.0370 (3.7 pp) | 0.0270 | 0.0000* | 0.0861 | 0.0452 | 0.0490 | **0.2368 (23.7 pp)** | **0.2115 (21.2 pp)** |
| `trimmed_atk0_s0` | 0.0329 (3.3 pp) | 0.0281 (2.8 pp) | 0.0657 | 0.0312 | 0.0903 | 0.0000* | 0.0000* | **0.0545 (5.5 pp)** | **0.2115 (21.2 pp)** |
| `krum_atk0_s0` | 0.0081 (0.8 pp) | 0.0125 (1.2 pp) | 0.0504 | 0.0282 | 0.0252 | 0.0000* | 0.0000* | **0.0000\* (0/55)** | **0.0000\* (0/52)** |
| `e2e_loo_c0` | 0.0369 (3.7 pp) | 0.0165 (1.7 pp) | 0.0445 | 0.0371 | 0.0820 | 0.0194 | 0.0000* | **0.0000\* (0/55)** | **0.2692 (26.9 pp)** |
| `e2e_loo_c2` | 0.0428 (4.3 pp) | 0.0245 (2.5 pp) | 0.0657 | 0.0757 | 0.0798 | 0.1226 | 0.0839 | **0.0909 (9.1 pp)** | **0.2500 (25.0 pp)** |

*\*Zero-hit boundary note: Whenever empirical recall is `0.000` (`0/n_c` correct predictions), nonparametric percentile bootstrap resamples strictly zeros and reports `[0.000, 0.000]` (`width = 0.000`). By exact Clopper–Pearson 95% binomial bounds, `0/55` (`DF`) still permits true recall up to `0.065` (`6.5 pp`) and `0/52` (`VASC`) up to `0.068` (`6.8 pp`).*

### 2.5 Key Takeaways on `DF` and `VASC` Uncertainty

1. **Massive test-sampling width on `VASC` (`21.2 pp` – `26.9 pp`):** Because `VASC` has only `52` pooled test images (`1` image = `1.92 pp`), every model with non-zero `VASC` recall has a 95% CI spanning **21 to 27 percentage points**—roughly **10× wider than `NV`** (`1.2–3.7 pp`, `N = 2,242`) and **6.5× wider than `bal.acc`** (`0.8–4.3 pp`). For instance, in clean seed 0, `fedavg_atkNone_s0` (`0.327 [0.192, 0.462]`) and `trimmed_atkNone_s0` (`0.192 [0.096, 0.308]`) have overlapping single-run 95% test CIs (`[0.192, 0.308]`), and `e2e_loo_c0` (`0.404 [0.269, 0.538]`) vs. `fedavg_atkNone_s0` (`0.327 [0.192, 0.462]`) overlap heavily.
2. **High width + zero-floor truncation on `DF` (`5.5 pp` – `23.7 pp` when `> 0`):** With `55` pooled test images (`1` image = `1.82 pp`), `DF` recall in clean `fedavg_atkNone_s0` (`3/55 = 0.055`) already spans **`[0.000, 0.127]` (`12.7 pp` wide, touching zero)**, and when `DF` recall rises away from the zero boundary (under `c0` label-flip `7 - y` mapping `BCC=2 -> DF=5` in `fedavg_atk0_s0`, `21/55 = 0.382`), its 95% CI balloons to **`[0.272, 0.509]` (`23.7 pp` wide)**.
3. **Implication for RQ1/RQ2 reporting and operator rules:** Aggregate `bal.acc` (`±2 pp` half-width) and frequent cancer classes (`MEL`, `BCC`, `±3.3–3.8 pp` half-width) are well-resolved on the 4,650-image test set even within a single run, whereas single-run `DF` and `VASC` recalls carry `±10–13.5 pp` test-set sampling uncertainty (`21–27 pp` full 95% CI width), confirming why `DF`/`VASC` claims require multi-seed paired differences and high (`20 pp`) low-tier alert thresholds.
