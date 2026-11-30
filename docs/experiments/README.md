# Deney sonuçları (27–30 Kasım 2026, main `5c57359`)

Gerçek Fed-ISIC2019 öznitelikleri, 20 seed, 15 tur. Veri ve ağırlıklar depoda değildir (CC BY-NC 4.0).

- [RQ1/RQ2: saldırı ve DP taraması](dp_and_attack_sweep_report.md), canlı demo: FedAvg + `--attack 0`
- [Karar ömrü ve gölge mod](lifecycle_shadow_report.md)

## Yeniden üretme

```
python scripts/sweep.py --seeds 20 --attacks 0 1 2 3 --out results/attacks_c0_c3
python scripts/sweep.py --seeds 20 --no-attack-only --dp-eps inf 8 3 --out results/dp_20seeds
python scripts/lifecycle_sim.py --seeds 20
```

Konsol (geri alma önizlemesi) için gölge koşular, yalnız seed 0:

```
python scripts/lifecycle_sim.py --centers 0 1 2 --seeds 1 --out results/lifecycle_demo
```

Bu komut `runs/lifecycle_p{1_f30,2_f100}_shadow_c{0,1,2}_s0` klasörlerini `updates/` ile birlikte üretir.
Canlı demo koşusu: `python engine.py --agg fedavg --rounds 15 --attack 0 --seed 0`
%30 alt kümesi: `engine.subsample_client(X, y, frac=0.30, split_seed=42, client_id=k)`
