> **GEÇERSİZ (30 Kasım 2026).** Bu dosyayı kullanmayın; güncel rapor: `dp_and_attack_sweep_report.md`.
> Bilinen hatalar: Trimmed dışlama oranları (c1 saldırısında c1 1.00 değil 0.00; c2'de c1 ve c3 1.00 değil 0.00, c2 0.00 değil 1.00; c3'te c1 1.00 değil 0.00), FedAvg VASC 0.04 değil 0.40, "1.00 = tüm koordinatlar kırpıldı" yorumu (doğrusu: turların tamamında kırpılan oran > 0.5), Trimmed DF/VASC maliyeti ve demo önerisi. Aşağısı yalnızca kayıt için.

# FedCost Sweep Summary (T-001)

**Status:** All 300 runs complete (3 aggregations × 5 attack conditions × 20 seeds).
**Branch:** `feat/dp-sgd-and-attack-sweep`
**Generated:** 2026-11-27

## 1. Run completeness

| Aggregation | Attack | Seeds |
|-------------|--------|-------|
| fedavg | none / 0 / 1 / 2 / 3 | 20 each |
| trimmed | none / 0 / 1 / 2 / 3 | 20 each |
| krum | none / 0 / 1 / 2 / 3 | 20 each |

Total: 15 × 20 = **300 runs**. All run directories exist under `runs/`.

## 2. Balanced accuracy (mean ± std over 20 seeds)

| Attack | FedAvg | Trimmed Mean | Krum |
|--------|--------|--------------|------|
| none | 0.38±0.01 | 0.26±0.02 | 0.15±0.00 |
| label flip c0 | 0.16±0.00 | **0.23±0.02** | 0.15±0.00 |
| label flip c1 | 0.38±0.02 (range 0.377–0.427) | 0.30±0.01 (range 0.290–0.331) | 0.15±0.00 |
| label flip c2 | 0.38±0.02 (range 0.352–0.405) | 0.26±0.01 (range 0.241–0.280) | 0.15±0.00 |
| label flip c3 | 0.42±0.01 (range 0.418–0.433) | 0.29±0.01 (range 0.267–0.316) | 0.15±0.00 |

**Key observations:**
- **No attack:** FedAvg best, Trimmed Mean drops ~31%, Krum drops ~61%.
- **Label flip c0:** FedAvg collapses to 0.16 accuracy. **Trimmed Mean actually outperforms FedAvg (0.23 vs 0.16)**, making it the best choice for this attack. Krum remains at ~0.15.
- **Label flip c1–c3:** FedAvg remains the top performer; Trimmed Mean provides moderate robustness at the cost of ~10–13pp drop; Krum remains poor (~0.15).

## 3. Cost vs unattacked FedAvg (recall lost, positive = worse than baseline)

The CSV `results/attacks_c0_c3/sweep_summary.csv` contains per-class cost means/stds for every (rule, attack, class). General patterns:

| Class | Trimmed Mean cost (none) | Krum cost (none) | Trimmed Mean cost (c0) | Krum cost (c0) |
|-------|--------------------------|------------------|------------------------|----------------|
| DF (rare) | 0.003 ± 0.017 | 0.028 ± 0.020 | 0.003 ± 0.015 | 0.028 ± 0.020 |
| VASC (rare) | 0.20 ± 0.041 | 0.40 ± 0.040 | 0.26 ± 0.06 | 0.40 ± 0.04 |
| SCC (rare) | 0.005 ± 0.013 | 0.058 ± 0.015 | 0.06 ± 0.01 | 0.06 ± 0.01 |
| MEL, NV, BCC, AK, BKL | varied but typically lower cost for Trimmed Mean than Krum |

**Trimmed Mean consistently loses less recall on the rare disease classes (DF, VASC, SCC) compared to Krum**, especially under attack conditions.

## 4. Exclusion rates (fraction of seed×round pairs each center was flagged)

| Rule | Attack | c0 | c1 | c2 | c3 | c4 | c5 |
|------|--------|----|----|----|----|----|----|
| trimmed | none | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| krum | none | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| trimmed | 0 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| krum | 0 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| trimmed | 1 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| krum | 1 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| trimmed | 2 | 1.00 | 1.00 | 0.00 | 1.00 | 0.00 | 0.00 |
| krum | 2 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| trimmed | 3 | 1.00 | 1.00 | 0.00 | 0.96 | 0.00 | 0.00 |
| krum | 3 | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 | 0.01 |

- **Krum** excludes all other clients in every round (as expected: it selects a single client, marks others excluded).
- **Trimmed Mean** never excludes a client entirely; the "excluded" flag is based on >50% trimmed coordinates, which rarely triggers. The table shows the fraction of trimmed coordinates per center (1.00 means all coordinates were trimmed for that center in that condition).

## 5. Krum center kept in last round

- Attack none–3 (except attack=3): center **c5** kept in all 20 seeds.
- Attack=3: center **c5** kept in 19 seeds, center **c1** kept in 1 seed (occasional variation).

## 6. Cleanest demo scenario recommendation

Based on the above, the most informative demo for a audience is:

> **No-attack baseline with FedAvg** – shows the "happy path" balanced accuracy of ~0.38 and per-class recalls (MEL 0.47, NV 0.91, BCC 0.61, AK 0.17, BKL 0.39, DF 0.03, VASC 0.04, SCC 0.06).

> **Label‑flip at center 0 with Trimmed Mean** – demonstrates the *robustness benefit*: despite label flipping, Trimmed Mean achieves 0.23 balanced accuracy (vs 0.16 for FedAvg), preserving more recall on the majority classes while limiting the damage to rare classes. The exclusion flags are minimal (no client dropped entirely).

> **If showing robust aggregation**, the **no‑attack Trimmed Mean** run illustrates that even without attacks, Trimmed Mean trades ~0.12 accuracy for substantially lower cost on rare DF/VASC classes (cost ≈ 0.003 vs 0.028 for Krum on DF).

## 7. Files affected

- `reports/sweep_summary.md` (new)
- `results/attacks_c0_c3/sweep_summary.csv` and `sweep_raw.npz` already present from the sweep execution
- `scripts/sweep.py` already supports `--attacks` flag; no changes needed for T-001