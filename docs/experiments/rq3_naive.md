> **Kaynak:** helper raporu, 3–4 Aralık 2026. **Tur rejimi:** erken eğitim rejimi (15 tur); 50 tur sonucu `rq3_report.md` 3. bölümünde. Ham çıktılar `results/` altında (git dışı).

# RQ3 Naive Predictor Benchmark (`preview` vs. `N1`–`N4`)

## Verdict: Does the Exclusion Preview Beat the Center-Size Predictor (`N3`), and by How Much?

**Yes — overall and on learned rare classes (`VASC`), the final-round exclusion preview (`N4_preview_r15`) decisively beats the leave-one-seed-out center-size predictor (`N3_center_size`), though it adds no signal on unconverged `DF` at 15 rounds.** Across all 48 `(center, class)` pairs (`20` seeds), `N4_preview_r15` raises per-seed Pearson $r$ from `0.5488 ± 0.0671` to **`0.6839 ± 0.1414`** (`Δr = +0.1350`, 95% bootstrap CI `[+0.0765, +0.1932]`, winning `16/20` seeds, paired $p = 3.1 \times 10^{-4}$; 20-seed mean $r$: **`0.9031` vs. `0.6692`**, `+0.2339`), raises Spearman $\rho$ from `0.3529 ± 0.0953` to **`0.4023 ± 0.1124`** (`Δρ = +0.0494`; 20-seed mean $\rho$: **`0.7095` vs. `0.4818`**), lowers MAE by **`15.4%`** from `0.0698 ± 0.0087` to **`0.0590 ± 0.0116`** (`ΔMAE = -0.0107`, winning `19/20` seeds, $p = 9.4 \times 10^{-6}$; also beating L1-calibrated `N3`'s `0.0670`), and improves exact sign agreement by **`+5.83 pp`** (`0.5146` vs. `0.4562`, winning `15/20` seeds, $p = 0.016$; **`19/20` (`95%`) vs. `12/20` (`60%`)** on 20-seed mean cells with `|retrain| > 0.02`, because `N3` is strictly non-negative and misses all `8/8` negative exclusion-cost cells caused by cross-class logit competition). On **`VASC` (class 6)**, `N4_preview_r15` more than doubles `N3`'s correlation (`r = 0.5719 ± 0.2793` vs. `0.2443 ± 0.1587`, `Δr = +0.3276`, `16/20` seeds, $p = 1.7 \times 10^{-4}$; 20-seed mean `r = 0.9449` vs. `0.2717`; Spearman `0.4767` vs. `0.2702`; MAE `0.0540` vs. `0.0633`), because `c0` holds the largest share of `VASC` training images (`43.3%`, vs. `22.4%` at `c1`) yet excluding NV/MEL/BCC-heavy `c0` slightly *helps* `VASC` (`retrain = -0.0173`) whereas excluding `c1` causes the largest collapse (`+0.1635`)—an inversion that sample counts get backwards (`c0 > c2 > c1`) while weight re-aggregation captures (`c1 > c2 > c0`). Conversely, on **`DF` (class 5)**, 15-round FedAvg barely learns the class (`full recall` mean `0.0282`, per-seed `0.000–0.091`, true mean LOO costs within `±0.013` vs. seed noise `0.024–0.043`), so `N4_preview_r15` has near-zero correlation (`r = 0.0429 ± 0.4697` vs. `N3`'s `0.3029 ± 0.2645`), `N3` severely overpredicts `DF` MAE (`0.0446` vs. preview's `0.0242`), and the zero predictor `N1` achieves the lowest `DF` MAE (`0.0209`).

---

## 1. Data & Sign Convention Verification

- **Script:** `scripts/rq3_naive.py` (pure `numpy`/`scipy`, deterministic, verified byte-identical across repeated runs with `--seed 42`).
- **Saved Artifacts:** `results/rq3_naive/` (`summary_metrics.csv`, `per_seed_metrics.csv`, `per_class_metrics.csv`, `round_trajectory.csv`, `rq3_naive.json`).
- **Arrays Checked (`results/rq3_preview_vs_retrain.npz`):**
  - `preview`: shape `(20, 15, 6, 8)` (`float64`) — 20 clean FedAvg seeds (`0..19`), 15 rounds (`index 0 = round 1`, `index 14 = round 15`), 6 excluded centers (`0..5`), 8 classes (`MEL, NV, BCC, AK, BKL, DF, VASC, SCC`).
  - `retrain`: shape `(20, 6, 8)` (`float64`) — exact leave-one-out retraining cost from `reference/coalition_recall_seeds.npy`.
- **Verified Sign Definition (Positive Exclusion Cost):**
  $$\text{cost}_{k,c} = \text{Recall}_{\text{full}}(c) - \text{Recall}_{\setminus \{k\}}(c)$$
  - `retrain` matches `V[63] - V[63 ^ (1 << k)]` (`rq3_correlation.py:9`, `reference/README.md:46`) with **`max_abs_diff = 0.0`**.
  - `preview[0, 14, 0]` and `preview[0, 0, 0]` match `preview_exclusion("fedavg_atkNone_s0", t, 0)["class_costs"]` (`preview.py:205–206`, `-delta_recalls`) with **`max_abs_diff = 0.0`**.
  - Positive values mean excluding center $k$ **hurts** class $c$ (recall drops); negative values mean excluding center $k$ **helps** class $c$ (recall rises).

---

## 2. Predictor Definitions

All leave-one-seed-out (LOSO) parameters for held-out seed $s \in \{0,\dots,19\}$ are fitted strictly on the remaining 19 seeds $s' \neq s$:

1. **`N1_zero`:** $\hat{y}^{(s)}_{k,c} = 0$. (Constant vector $\implies$ Pearson $r$ and Spearman $\rho$ are mathematically undefined / `NaN`).
2. **`N2_class_mean` (LOSO per-class mean):** $\hat{y}^{(s)}_{k,c} = \frac{1}{19 \times 6}\sum_{s' \neq s}\sum_{j=0}^{5} y^{(s')}_{j,c}$. Varies across the 8 classes (`all_48`), but is constant across the 6 centers within any single class (`NaN` correlation on `DF_5` and `VASC_6`).
3. **`N3_center_size` (LOSO center-size share predictor):** $\hat{y}^{(s)}_{k,c} = \alpha^{(-s)} \cdot p_{k,c}$, where $p_{k,c} = \frac{n_{k,c}}{\sum_{j=0}^{5} n_{j,c}}$ is center $k$'s share of class-$c$ training images loaded directly from `features/center_{0..5}_train.npz`, and $\alpha^{(-s)} = \frac{\sum_{s' \neq s, k, c} p_{k,c}\, y^{(s')}_{k,c}}{\sum_{s' \neq s, k, c} p_{k,c}^2}$ is fitted LOSO via OLS through the origin ($\bar{\alpha} = 0.2283 \pm 0.0019$).
   - *Sensitivity checks also saved:* `N3_center_size_l1` (LOSO MAE-optimal scalar $\bar{\alpha}_{\text{L1}} = 0.1099 \pm 0.0041$) and `N3_center_size_perclass` (oracle per-class LOSO scales $\alpha_c^{(-s)} p_{k,c}$, which leak 19-seed class-level `retrain` outcomes on the same 6-center split). Note that for any positive scalar $\alpha > 0$, `N3`'s Pearson $r$, Spearman $\rho$, and sign agreement are invariant to $\alpha$; within any single class (`DF_5`, `VASC_6`), `N3_center_size_perclass` also has identical correlations and sign agreement to `N3_center_size`.
4. **`N4_preview_r1` vs. `N4_preview_r15`:** One-round exclusion preview at **Round 1** (`preview[:, 0, :, :]`) vs. **Round 15** (`preview[:, 14, :, :]`). (`N4_preview_r15_scaled` additionally applies a LOSO scalar $\bar{\beta} = 1.2352 \pm 0.0184$).

### Training Sample Shares $p_{k,c} = n_{k,c} / N_c$ (`features/center_k_train.npz`)

| Center | `MEL (0)` | `NV (1)` | `BCC (2)` | `AK (3)` | `BKL (4)` | **`DF (5)`** | **`VASC (6)`** | `SCC (7)` | Total $N_k$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c0` | `0.6840` (2279) | `0.3702` (3363) | `0.8475` (2245) | `0.8511` (606) | `0.4733` (923) | **`0.5272` (97)** | **`0.4328` (87)** | `0.6804` (330) | `9,930` |
| `c1` | `0.0060` (20) | `0.3277` (2977) | `0.0008` (2) | `0.0000` (0) | `0.0492` (96) | **`0.1250` (23)** | **`0.2239` (45)** | `0.0000` (0) | `3,163` |
| `c2` | `0.1600` (533) | `0.1618` (1470) | `0.0657` (174) | `0.0281` (20) | `0.1944` (379) | **`0.2174` (40)** | **`0.3184` (64)** | `0.0227` (11) | `2,691` |
| `c3` | `0.0828` (276) | `0.0714` (649) | `0.0842` (223) | `0.1208` (86) | `0.2082` (406) | **`0.1087` (20)** | **`0.0149` (3)** | `0.2969` (144) | `1,807` |
| `c4` | `0.0498` (166) | `0.0384` (349) | `0.0000` (0) | `0.0000` (0) | `0.0718` (140) | **`0.0000` (0)** | **`0.0000` (0)** | `0.0000` (0) | `655` |
| `c5` | `0.0174` (58) | `0.0304` (276) | `0.0019` (5) | `0.0000` (0) | `0.0031` (6) | **`0.0217` (4)** | **`0.0100` (2)** | `0.0000` (0) | `351` |
| **Sum** | `3,332` | `9,084` | `2,649` | `712` | `1,950` | **`184`** | **`201`** | `485` | `18,597` |

---

## 3. Main Benchmark Results (`mean ± std` over 20 seeds, `ddof=0`)

*Sign-agreement columns report: **`Sign (all)`** = exact 3-way `np.sign(pred) == np.sign(retrain)` over all cells (`{-1, 0, +1}`, where `N1_zero` scores `0.0896` only because `86/960` retrain cells are exact `0.0`); **`Sign (y≠0)`** = sign match on non-zero `retrain` cells; **`Sign (|y|>0.02)`** = per-seed sign match on cells exceeding 2 recall points (`~1` rare-class test image). **`20s r`** is Pearson $r$ of the 20-seed mean matrix.*

### 3.1 All 48 `(Center, Class)` Pairs (`6 × 8 = 48` cells per seed)

| Predictor | Valid Seeds | Pearson $r$ | Spearman $\rho$ | MAE | Sign (`all`) | Sign (`y≠0`) | Sign (`\|y\|>0.02`) | `20s` $r$ (`20s` Sign `\|y\|>0.02`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`N1_zero`** | `0/20` | `NaN` (const) | `NaN` (const) | `0.0713 ± 0.0099` | `0.0896 ± 0.0303` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` | `NaN` (`0/20 = 0%`) |
| **`N2_class_mean`** | `20/20` | `0.1288 ± 0.1155` | `0.0166 ± 0.1602` | `0.0742 ± 0.0098` | `0.4667 ± 0.0958` | `0.5136 ± 0.1090` | `0.5310 ± 0.1115` | `0.2229` (`11/20 = 55%`) |
| **`N3_center_size`** | `20/20` | `0.5488 ± 0.0671` | `0.3529 ± 0.0953` | `0.0698 ± 0.0087` | `0.4562 ± 0.0736` | `0.4688 ± 0.0757` | `0.4987 ± 0.0700` | `0.6692` (`12/20 = 60%`) |
| **`N4_preview_r1`** | `20/20` | `0.5668 ± 0.1679` | `0.2952 ± 0.1985` | `0.0658 ± 0.0118` | `0.4219 ± 0.0886` | `0.3716 ± 0.0868` | `0.4447 ± 0.1077` | `0.7849` (`15/20 = 75%`) |
| **`N4_preview_r15`** | `20/20` | **`0.6839 ± 0.1414`** | **`0.4023 ± 0.1124`** | **`0.0590 ± 0.0116`** | **`0.5146 ± 0.0556`** | `0.4983 ± 0.0515` | **`0.5729 ± 0.0712`** | **`0.9031`** (**`19/20 = 95%`**) |
| *`N3_center_size_l1` (diag)* | `20/20` | `0.5488 ± 0.0671` | `0.3529 ± 0.0953` | `0.0670 ± 0.0090` | `0.4562 ± 0.0736` | `0.4688 ± 0.0757` | `0.4987 ± 0.0700` | `0.6692` (`12/20 = 60%`) |
| *`N3_center_size_perclass` (oracle diag)* | `20/20` | `0.7273 ± 0.1037` | `0.2585 ± 0.1817` | `0.0561 ± 0.0111` | `0.4375 ± 0.0748` | `0.4479 ± 0.0784` | `0.4730 ± 0.0873` | `0.8963` (`12/20 = 60%`) |
| *`N4_preview_r15_scaled` (diag)* | `20/20` | `0.6839 ± 0.1414` | `0.4023 ± 0.1124` | `0.0583 ± 0.0129` | `0.5146 ± 0.0556` | `0.4983 ± 0.0515` | `0.5729 ± 0.0712` | `0.9021` (`19/20 = 95%`) |

### 3.2 Rare Class `DF` (`class 5`, `6` centers per seed; `184` train / `55` test images)

| Predictor | Valid Seeds | Pearson $r$ | Spearman $\rho$ | MAE | Sign (`all`) | Sign (`y≠0`) | `20s` $r$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`N1_zero`** | `0/20` | `NaN` (const) | `NaN` (const) | **`0.0209 ± 0.0129`** | `0.3167 ± 0.2034` | `0.0000 ± 0.0000` | `NaN` |
| **`N2_class_mean`** | `0/20` | `NaN` (const) | `NaN` (const) | `0.0218 ± 0.0134` | `0.1667 ± 0.1667` | `0.2767 ± 0.2772` | `NaN` |
| **`N3_center_size`** | `20/20` | **`0.3029 ± 0.2645`** | **`0.2434 ± 0.3351`** | `0.0446 ± 0.0123` | **`0.3833 ± 0.2744`** | **`0.4225 ± 0.3111`** | **`0.6679`** |
| **`N4_preview_r1`** | `0/20` | `NaN` (`0` on `20/20` seeds) | `NaN` (`0` on `20/20` seeds) | **`0.0209 ± 0.0129`** | `0.3167 ± 0.2034` | `0.0000 ± 0.0000` | `NaN` |
| **`N4_preview_r15`** | `18/20`* | `0.0429 ± 0.4697` | `0.0098 ± 0.4605` | `0.0242 ± 0.0202` | **`0.3833 ± 0.1979`** | `0.1717 ± 0.1747` | `-0.0227` |
| *`N3_center_size_l1` (diag)* | `20/20` | `0.3029 ± 0.2645` | `0.2434 ± 0.3351` | `0.0286 ± 0.0106` | `0.3833 ± 0.2744` | `0.4225 ± 0.3111` | `0.6679` |
| *`N3_center_size_perclass` (oracle diag)* | `20/20` | `0.3029 ± 0.2645` | `0.2434 ± 0.3351` | `0.0215 ± 0.0125` | `0.3833 ± 0.2744` | `0.4225 ± 0.3111` | `0.6679` |

*\*At Round 1, `DF` recall is `0.0000` across all coalitions (not stored in raw outputs; only the zero preview change is) on `20/20` seeds (`120/120` zero preview entries); at Round 15, `2/20` seeds still have all-zero `DF` preview vectors across the 6 centers.*

### 3.3 Rare Class `VASC` (`class 6`, `6` centers per seed; `201` train / `52` test images)

| Predictor | Valid Seeds | Pearson $r$ | Spearman $\rho$ | MAE | Sign (`all`) | Sign (`y≠0`) | `20s` $r$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`N1_zero`** | `0/20` | `NaN` (const) | `NaN` (const) | `0.0644 ± 0.0181` | `0.1833 ± 0.1384` | `0.0000 ± 0.0000` | `NaN` |
| **`N2_class_mean`** | `0/20` | `NaN` (const) | `NaN` (const) | `0.0641 ± 0.0208` | **`0.5833 ± 0.2205`** | **`0.7350 ± 0.2743`** | `NaN` |
| **`N3_center_size`** | `20/20` | `0.2443 ± 0.1587` | `0.2702 ± 0.3046` | `0.0633 ± 0.0192` | `0.5417 ± 0.1891` | `0.6558 ± 0.2291` | `0.2717` |
| **`N4_preview_r1`** | `1/20`* | `0.1328 ± 0.0000` | `-0.1328 ± 0.0000` | `0.0646 ± 0.0179` | `0.1833 ± 0.1384` | `0.0000 ± 0.0000` | `0.3636` |
| **`N4_preview_r15`** | `20/20` | **`0.5719 ± 0.2793`** | **`0.4767 ± 0.3047`** | **`0.0540 ± 0.0204`** | `0.4917 ± 0.1706` | `0.4408 ± 0.1682` | **`0.9449`** |
| *`N3_center_size_l1` (diag)* | `20/20` | `0.2443 ± 0.1587` | `0.2702 ± 0.3046` | `0.0607 ± 0.0181` | `0.5417 ± 0.1891` | `0.6558 ± 0.2291` | `0.2717` |
| *`N3_center_size_perclass` (oracle diag)* | `20/20` | `0.2443 ± 0.1587` | `0.2702 ± 0.3046` | `0.0614 ± 0.0186` | `0.5417 ± 0.1891` | `0.6558 ± 0.2291` | `0.2717` |

*\*At Round 1, `19/20` seeds have all-zero `VASC` preview vectors (`119/120` zero entries); only 1 seed has a single 1-image (`-0.0192`) change at `c0`.*

---

## 4. Mechanistic Diagnosis: Why & Where Preview Beats `N3` (and Round 1)

1. **Cross-class softmax competition (`8/8` negative exclusion costs missed by `N3`):**
   - Among the `20/48` cells where the 20-seed mean true LOO cost exceeds `2` recall points (`|mean_retrain| > 0.02`), **8 cells are negative** (excluding a majority-skewed center *increases* recall on competing classes): e.g., `(c0, BKL)` has `retrain = -0.0583` (`N3 = +0.1081` because `c0` holds `47.3%` of BKL images, whereas `N4_preview_r15 = -0.1545`), and NV-dominated `c1` (`94.1%` NV) has negative `retrain` on `MEL (-0.0568)`, `BCC (-0.0872)`, and `AK (-0.0297)` (`N4_preview_r15`: `-0.0690`, `-0.0815`, `-0.0010`; `N3`: `+0.0014`, `+0.0002`, `0.0000`).
   - Because $p_{k,c} \ge 0$, `N3` (under *any* positive global or per-class scaling) can never predict negative costs, scoring `0/8` on negative cells (`12/20 = 60%` overall on `|mean_retrain| > 0.02`), whereas `N4_preview_r15` scores **`8/8` on negative cells and `19/20 = 95%` overall**.
2. **`VASC` center-ranking inversion (`c1 > c2 >> c0` vs. count order `c0 > c2 > c1`):**
   - On `VASC` (`class 6`), `20`-seed mean `retrain` across `c0..c5` is `[-0.0173, +0.1635, +0.0769, -0.0019, -0.0067, -0.0010]`. `N3` predicts `[+0.0988, +0.0511, +0.0727, +0.0034, 0.0000, +0.0023]`, falsely ranking `c0` #1 (`87` VASC images diluted inside `9,930` total images at `c0`). `N4_preview_r15` predicts `[+0.0096, +0.0702, +0.0183, 0.0000, +0.0010, 0.0000]`, nailing `c1` (`+0.1635`) and `c2` (`+0.0769`) in rank order only (`c1 > c2 > c0`; the preview magnitudes `+0.0702` and `+0.0183` are `43%` and `24%` of the true values) (`20s r = 0.9449` vs. `0.2717`).
   - *Why `Sign(y≠0)` looks higher for `N2`/`N3` on `VASC`:* On tiny centers `c3, c4, c5`, true mean `retrain` is `~0` (`-0.001` to `-0.007`), but per-seed `retrain` fluctuates by `±1` test image (`±0.0192`). `N4_preview_r15` outputs `0.0000` on `12–20/20` seeds for `c3..c5` (`np.sign(0) = 0`, never matching `±1`), whereas `N2`/`N3` output small non-negative numbers (`N3`: `+0.0034, 0.0000, +0.0023`; `N2`: `+0.0314..+0.0412` per seed) that collect `~50%` coin-flip sign matches on zero-mean quantization noise while still losing on Pearson $r$ (`p = 1.7 \times 10^{-4}`), Spearman $\rho$ (`p = 0.030`), and MAE (`p = 0.032`).
3. **`DF` (`class 5`) under-convergence at `R = 15`:**
   - Plain 15-round FedAvg barely learns `DF` (`mean_retrain` across `c0..c5`: `[+0.0127, -0.0127, +0.0027, +0.0018, -0.0027, +0.0018]`, smaller than 1 test image `1/55 = 0.0182` and swamped by per-seed std `0.024–0.043`). Global `N3` assumes `DF` scales like learned classes (`+0.1204` for `c0`), doubling MAE (`0.0446` vs. `N1_zero`'s `0.0209`). Consistent with the console's low-confidence hatching (`preview.py:32`), `DF` preview at `R = 15` should not be used for decisions.
4. **Final Round (`N4_preview_r15`) vs. Round 1 (`N4_preview_r1`):**
   - `N4_preview_r15` beats `N4_preview_r1` across all 48 pairs on Pearson $r$ (`+0.1170`, `15/20` seeds, $p = 0.012$), Spearman $\rho$ (`+0.1071`, `14/20` seeds, $p = 0.016$), MAE (`-0.0067`, `17/20` seeds, $p = 7.8 \times 10^{-4}$), and sign agreement (`+0.0927` all / `+0.1268` non-zero, `18–19/20` seeds, $p < 3 \times 10^{-5}$). At Round 1, rare classes (`DF`, `VASC`, `SCC`) have not yet crossed the argmax boundary (`426/960` total preview cells are `0.0`, vs. `246/960` at Round 15), leaving Round-1 preview no better than `N3` (`r = 0.5668` vs. `0.5488`).
5. **Note on Oracle `N3_center_size_perclass`:**
   - Fitting 8 separate class scales $\alpha_c^{(-s)}$ on 19 `retrain` seeds of the *same* 6-center split yields `r = 0.7273 ± 0.1037` (`MAE = 0.0561`) on `all_48` only because it memorizes which classes (`BCC = 0.582`, `MEL = 0.376` vs. `NV = 0.007`, `DF = 0.017`) have large true LOO costs—information unavailable without already running 64-coalition retraining. Even with that oracle class-scale advantage, `N4_preview_r15` still beats `N3_center_size_perclass` on Spearman rank correlation (`0.4023` vs. `0.2585`, `15/20` seeds, $p = 0.011$), sign agreement (`0.5146` vs. `0.4375`, `16/20` seeds, $p = 0.0035`), and `VASC` correlation (`0.5719` vs. `0.2443`, $p = 1.7 \times 10^{-4}$).
