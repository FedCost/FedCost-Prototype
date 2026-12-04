> **Kaynak:** helper raporu, 3–4 Aralık 2026. **Tur rejimi:** 15, 50 ve 100 tur (tur kararının dayanağı). Ham çıktılar `results/` altında (git dışı).

# Baselines & Round-Budget Evaluation (`R ∈ {15, 50, 100}`) — Task P0.1

## 1. Experimental Setup

- **Script:** `scripts/baselines.py` (no existing files modified; unweighted aggregator registered at runtime via `engine.AGG["fedavg_unweighted"]`).
- **Dataset:** Real EfficientNet-B0 features in `features/` (`18,597` train / `4,650` test across 6 Fed-ISIC2019 centers; train sizes `[9930, 3163, 2691, 1807, 655, 351]`, test sizes `[2483, 791, 672, 452, 164, 88]`).
- **Model & Optimizer:** Linear softmax head `(1281, 8)` initialized at zeros, mini-batch SGD with `lr=0.05`, `bs=128`, `l2=1e-4` (weights only), `2` local epochs per round.
- **Baselines:**
  1. **`centralized`**: Pooled training set of all 6 centers (`N=18,597`) trained with `engine.local_train` SGD for `2 × R` epochs (`30`, `100`, `200` epochs), evaluated on the pooled 6-center test set (`N=4,650`).
  2. **`fedavg` (weighted reference)**: Standard size-weighted FedAvg (`w_k = N_k / N`, where center 0 holds `53.4%` of data and centers 4–5 hold `3.5%` and `1.9%`), `attack=None`.
  3. **`unweighted`**: Equal-weight FedAvg (`w_k = 1/6` per center), `attack=None`.
- **Seeds & Runtime:** All **5 seeds (`0..4`)** completed in **220.2 s** (`~3.7 min` total). Run logs are preserved in `runs/baseline_{fedavg,unweighted}_r{15,50,100}_s{0..4}/round_<t>.json`; tabular outputs are in `results/baselines/` (`baselines_summary.csv`, `baselines_per_seed.csv`, `convergence_curves.csv`, `baselines.json`). Standard deviations below use population `std` (`ddof=0`, matching `scripts/sweep.py`; `ddof=1` is also stored in `baselines_summary.csv` and `baselines.json`).

---

## 2. Global Balanced Accuracy & Paired Gaps Across Round Budgets

| Round Budget `R` (Centralized Epochs) | Centralized | Weighted FedAvg | Unweighted FedAvg (`1/6`) | Gap: `Centralized − FedAvg` | Gap: `Unweighted − FedAvg` |
|---|---:|---:|---:|---:|---:|
| **`R = 15`** (`30` ep) | `0.4393 ± 0.0172` | `0.3835 ± 0.0102` | `0.3243 ± 0.0182` | `+0.0558 ± 0.0171` | `-0.0592 ± 0.0191` |
| **`R = 50`** (`100` ep) | `0.4822 ± 0.0156` | `0.4303 ± 0.0075` | `0.3784 ± 0.0030` | `+0.0519 ± 0.0127` | `-0.0519 ± 0.0065` |
| **`R = 100`** (`200` ep) | `0.4877 ± 0.0104` | `0.4526 ± 0.0092` | `0.4102 ± 0.0095` | `+0.0351 ± 0.0049` | `-0.0424 ± 0.0086` |

- **Strict, seed-consistent ordering:** `Centralized > Weighted FedAvg > Unweighted FedAvg` holds at **every round budget (`R = 15, 50, 100`) and on 5/5 individual seeds** at each `R`.
- **Federation cost (`Centralized − FedAvg`):** Pooling data adds `+5.58 pp` balanced accuracy at `R=15`, `+5.19 pp` at `R=50`, and `+3.51 pp` at `R=100` (client drift narrows slowly as rounds increase, though non-IID local steps keep a `3.51 pp` gap even at `R=100`).
- **Equal-weighting penalty (`Unweighted − FedAvg`):** Weighting all 6 hospitals `1/6` costs `-5.92 pp` at `R=15`, `-5.19 pp` at `R=50`, and `-4.24 pp` at `R=100`. Centers 4 (`n=655`, `0` BCC/AK/DF/VASC/SCC) and 5 (`n=351`, `0` AK/SCC, `4` DF, `2` VASC) comprise only `5.4%` of training images (and run only `6` and `3` mini-batch steps/round) yet receive `33.3%` of the model weight under unweighted averaging, diluting center 0 (`53.4%` of total images, `84.7%` of BCC, `85.1%` of AK, `68.0%` of SCC, `52.7%` of DF).

---

## 3. Per-Class Recall (`mean ± std` over 5 seeds)

### `R = 15`
| Method / Paired Gap | Bal. Acc | MEL (0) | NV (1) | BCC (2) | AK (3) | BKL (4) | **DF (5)** | **VASC (6)** | SCC (7) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `centralized` | `0.4393±0.0172` | `0.5360±0.0912` | `0.9047±0.0241` | `0.7329±0.0355` | `0.2439±0.0547` | `0.3693±0.0272` | **`0.0909±0.0000`** | **`0.5346±0.0428`** | `0.1021±0.0404` |
| `fedavg` (weighted) | `0.3835±0.0102` | `0.4856±0.0543` | `0.8995±0.0203` | `0.6113±0.0683` | `0.1523±0.0284` | `0.4126±0.0763` | **`0.0473±0.0247`** | **`0.4038±0.0385`** | `0.0559±0.0099` |
| `unweighted` (`1/6`) | `0.3243±0.0182` | `0.4450±0.0937` | `0.9195±0.0288` | `0.3721±0.0722` | `0.1019±0.0232` | `0.4319±0.0470` | **`0.0109±0.0145`** | **`0.2962±0.0261`** | `0.0168±0.0122` |
| `centralized − fedavg` | `+0.0558±0.0171` | `+0.0504±0.0463` | `+0.0053±0.0194` | `+0.1217±0.0810` | `+0.0916±0.0756` | `-0.0433±0.0593` | **`+0.0436±0.0247`** | **`+0.1308±0.0445`** | `+0.0462±0.0366` |
| `unweighted − fedavg` | `-0.0592±0.0191` | `-0.0406±0.0558` | `+0.0201±0.0139` | `-0.2392±0.0121` | `-0.0503±0.0206` | `+0.0193±0.0503` | **`-0.0364±0.0199`** | **`-0.1077±0.0578`** | `-0.0392±0.0095` |

### `R = 50`
| Method / Paired Gap | Bal. Acc | MEL (0) | NV (1) | BCC (2) | AK (3) | BKL (4) | **DF (5)** | **VASC (6)** | SCC (7) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `centralized` | `0.4822±0.0156` | `0.5925±0.0694` | `0.8575±0.0592` | `0.7107±0.0368` | `0.3058±0.0296` | `0.4660±0.1292` | **`0.2182±0.0488`** | **`0.5769±0.0272`** | `0.1301±0.0519` |
| `fedavg` (weighted) | `0.4303±0.0075` | `0.4973±0.0247` | `0.9202±0.0029` | `0.6285±0.0297` | `0.2632±0.0253` | `0.3651±0.0526` | **`0.1345±0.0356`** | **`0.5423±0.0077`** | `0.0909±0.0099` |
| `unweighted` (`1/6`) | `0.3784±0.0030` | `0.4532±0.0407` | `0.9356±0.0098` | `0.4315±0.0085` | `0.1729±0.0229` | `0.4374±0.0837` | **`0.0545±0.0000`** | **`0.4846±0.0144`** | `0.0573±0.0162` |
| `centralized − fedavg` | `+0.0519±0.0127` | `+0.0952±0.0895` | `-0.0627±0.0606` | `+0.0822±0.0542` | `+0.0426±0.0448` | `+0.1008±0.1252` | **`+0.0836±0.0496`** | **`+0.0346±0.0331`** | `+0.0392±0.0528` |
| `unweighted − fedavg` | `-0.0519±0.0065` | `-0.0441±0.0261` | `+0.0153±0.0110` | `-0.1970±0.0306` | `-0.0903±0.0227` | `+0.0723±0.0578` | **`-0.0800±0.0356`** | **`-0.0577±0.0122`** | `-0.0336±0.0168` |

### `R = 100`
| Method / Paired Gap | Bal. Acc | MEL (0) | NV (1) | BCC (2) | AK (3) | BKL (4) | **DF (5)** | **VASC (6)** | SCC (7) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `centralized` | `0.4877±0.0104` | `0.5604±0.0700` | `0.8592±0.0533` | `0.7095±0.0338` | `0.2877±0.0551` | `0.4950±0.1207` | **`0.2436±0.0469`** | **`0.5654±0.0261`** | `0.1804±0.0517` |
| `fedavg` (weighted) | `0.4526±0.0092` | `0.5062±0.0535` | `0.9008±0.0226` | `0.6380±0.0537` | `0.2942±0.0194` | `0.4092±0.0778` | **`0.2182±0.0199`** | **`0.5423±0.0077`** | `0.1119±0.0099` |
| `unweighted` (`1/6`) | `0.4102±0.0095` | `0.4556±0.0701` | `0.9303±0.0184` | `0.4721±0.0577` | `0.2077±0.0180` | `0.4592±0.0814` | **`0.1345±0.0089`** | **`0.5538±0.0188`** | `0.0685±0.0156` |
| `centralized − fedavg` | `+0.0351±0.0049` | `+0.0542±0.0477` | `-0.0416±0.0460` | `+0.0715±0.0575` | `-0.0065±0.0628` | `+0.0857±0.1639` | **`+0.0255±0.0317`** | **`+0.0231±0.0224`** | `+0.0685±0.0602` |
| `unweighted − fedavg` | `-0.0424±0.0086` | `-0.0506±0.0257` | `+0.0295±0.0135` | `-0.1659±0.0224` | `-0.0865±0.0120` | `+0.0500±0.0257` | **`-0.0836±0.0247`** | **`+0.0115±0.0231`** | `-0.0434±0.0120` |

### Rare-Class Spotlight: `DF` (class 5, `184` train / `55` test) and `VASC` (class 6, `201` train / `52` test)
- **`DF` (class 5) is severely under-converged at `R=15`:** Weighted FedAvg DF recall climbs `4.6×` from `0.0473 ± 0.0247` (`R=15`) → `0.1345 ± 0.0356` (`R=50`) → `0.2182 ± 0.0199` (`R=100`), nearly catching Centralized (`0.2436 ± 0.0469` at `R=100`, gap `+0.0255`). Meanwhile, Unweighted FedAvg is near-zero on DF at `R=15` (`0.0109 ± 0.0145`) and stays `-8.00 pp` to `-8.36 pp` behind Weighted FedAvg at `R=50` (`0.0545`) and `R=100` (`0.1345`).
- **`VASC` (class 6) climbs rapidly until `R=40–50` and then plateaus:** Weighted FedAvg VASC recall jumps from `0.4038 ± 0.0385` (`R=15`) to `0.5423 ± 0.0077` (`R=50`) and remains **unchanged** at `0.5423 ± 0.0077` at `R=100` (within `2.31 pp` of Centralized's `0.5654`). Interestingly, Unweighted FedAvg lags on VASC at `R=15` (`0.2962`, `-10.77 pp`) and `R=50` (`0.4846`, `-5.77 pp`), **but catches up at `R=75–100`** (`0.5538 ± 0.0188`, `+1.15 pp` vs FedAvg) because medium centers `c1` (`45` VASC) and `c2` (`64` VASC) together hold `54.2%` of all VASC training examples and eventually accumulate sufficient rare-class signal under `1/6` weighting.

---

## 4. Per-Round Convergence Trajectory (from `runs/baseline_*_r100_s*/round_<t>.json`)

| Round `t` | Centralized Bal. Acc | Weighted FedAvg Bal. Acc | Unweighted Bal. Acc | FedAvg `DF` | Unw `DF` | FedAvg `VASC` | Unw `VASC` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `0.3049 ± 0.0177` | `0.2096 ± 0.0203` | `0.1433 ± 0.0189` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `5` | `0.3856 ± 0.0124` | `0.3139 ± 0.0086` | `0.2311 ± 0.0080` | `0.0000` | `0.0000` | `0.1154` | `0.0192` |
| `10` | `0.4358 ± 0.0123` | `0.3453 ± 0.0103` | `0.2806 ± 0.0154` | `0.0145` | `0.0000` | `0.2385` | `0.1538` |
| **`15`** | **`0.4393 ± 0.0172`** | **`0.3835 ± 0.0102`** | **`0.3243 ± 0.0182`** | **`0.0473`** | **`0.0109`** | **`0.4038`** | **`0.2962`** |
| `20` | `0.4548 ± 0.0148` | `0.3971 ± 0.0154` | `0.3458 ± 0.0185` | `0.0473` | `0.0182` | `0.4846` | `0.3846` |
| `30` | `0.4705 ± 0.0108` | `0.4114 ± 0.0103` | `0.3574 ± 0.0139` | `0.0836` | `0.0400` | `0.5308` | `0.4538` |
| `40` | `0.4656 ± 0.0085` | `0.4347 ± 0.0127` | `0.3789 ± 0.0070` | `0.1455` | `0.0545` | `0.5423` | `0.4769` |
| **`50`** | **`0.4822 ± 0.0156`** | **`0.4303 ± 0.0075`** | **`0.3784 ± 0.0030`** | **`0.1345`** | **`0.0545`** | **`0.5423`** | **`0.4846`** |
| `60` | `0.4877 ± 0.0102` | `0.4492 ± 0.0079` | `0.4054 ± 0.0189` | `0.2073` | `0.1164` | `0.5462` | `0.5346` |
| `75` | `0.4971 ± 0.0168` | `0.4435 ± 0.0067` | `0.4080 ± 0.0112` | `0.1891` | `0.0909` | `0.5423` | `0.5500` |
| `90` | `0.4944 ± 0.0160` | `0.4514 ± 0.0047` | `0.4180 ± 0.0057` | `0.2036` | `0.1418` | `0.5462` | `0.5615` |
| **`100`** | **`0.4877 ± 0.0104`** | **`0.4526 ± 0.0092`** | **`0.4102 ± 0.0095`** | **`0.2182`** | **`0.1345`** | **`0.5423`** | **`0.5538`** |

---

## 5. Recommendation: `15` vs `50` vs `100` Rounds

1. **Balanced accuracy does NOT plateau by round 15.** At `R=15`, Weighted FedAvg (`0.3835`) has reached only `84.7%` of its `R=100` balanced accuracy (`0.4526`, `-6.91 pp`), Unweighted FedAvg (`0.3243`) is `-8.59 pp` below `R=100` (`0.4102`), and Centralized (`0.4393`) is `-4.84 pp` below `R=100` (`0.4877`). More importantly for FedCost's thesis claim, rare classes are still climbing steeply at `R=15`: FedAvg `DF` is only `0.0473` (vs `0.1345` at `R=50` and `0.2182` at `R=100`), and `VASC` is `0.4038` (vs its `0.5423` plateau reached by `R=40–50`). Floor effects on `DF` at `R=15` compress measurable recall loss under robust aggregation or client exclusion.
2. **Global baseline ordering does NOT change at `50` or `100`, but per-class dynamics mature by `R=50–60`.** Across all three round budgets (`15, 50, 100`), `Centralized > Weighted FedAvg > Unweighted FedAvg` holds by `3.5–5.9 pp` at every step. However, rare-class behavior shifts in two ways at longer horizons: (a) `DF` develops meaningful recall (`0.1345` at `R=50`, `0.2073–0.2182` at `R=60–100`) where equal-weighting hurts by `-8.00` to `-8.36 pp`, and (b) `VASC` plateaus at `0.5423` by `R=40–50` for Weighted FedAvg while Unweighted FedAvg closes its early `-10.77 pp` VASC deficit by `R=75–100` (`+1.15 pp`).
3. **Practical choice:**
   - **Keep `R = 15` only where backward compatibility with existing artifacts is locked** (e.g., `reference/coalition_meta.json` 64-coalition Shapley tables computed at `rounds=15`), while explicitly noting that `R=15` captures early-stage training where `DF` (`0.0473`) has not yet converged.
   - **Adopt `R = 50` (or `R = 60`) rather than `R = 100` for round-horizon validation / upgraded sweeps:** `R=50` captures almost all centralized gain (`0.4822` vs `0.4877` at `R=100`), hits the exact FedAvg `VASC` plateau (`0.5423`), nearly triples FedAvg `DF` recall (`0.1345`, or `0.2073` by `R=60`), cuts FedAvg seed `std` to `0.0075`, and runs in `~4.3 s` per run (`2×` faster than `R=100`, since rounds `60→100` add only `+0.34 pp` to FedAvg balanced accuracy: `0.4492 → 0.4526`).
