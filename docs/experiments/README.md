# Deney sonuçları (27 Kasım – 4 Aralık 2026)

Gerçek Fed-ISIC2019 öznitelikleri, 20 seed, **50 tur** (ana RQ1/RQ2/RQ3 çıktıları `r50/` altında; 15 tur çıktıları erken eğitim rejimi referansı olarak korunmuştur). Veri ve ağırlıklar depoda değildir (CC BY-NC 4.0).

- [RQ1/RQ2: saldırı ve DP taraması (50 tur ana sonuçlar + 15 tur erken eğitim karşılaştırması)](dp_and_attack_sweep_report.md), özet tablolar: `r50/attacks_c0_c3_summary.csv`, `r50/dp_20seeds_summary.csv`, `r50/compare_15_vs_50.txt`; canlı demo: FedAvg + `--attack 0`
- [RQ3: dışlama önizlemesi, yeniden eğitim referansı ve naif tahminciler (50 tur ana sonuçlar + 15 tur erken eğitim karşılaştırması)](rq3_report.md), özet çıktılar: `r50/rq3/correlation.txt`, `r50/rq3/summary_metrics.csv`
- [Karar ömrü ve gölge mod (15 tur)](lifecycle_shadow_report.md)

## Yeniden üretme (50 tur — ana rejim)

```
python scripts/sweep.py --seeds 20 --rounds 50 --attacks 0 1 2 3 --out results/r50/attacks_c0_c3
python scripts/sweep.py --seeds 20 --rounds 50 --no-attack-only --dp-eps inf 8 3 --out results/r50/dp_20seeds
python rq3_preview_vs_retrain.py --rounds 50
python rq3_correlation.py
python scripts/rq3_naive.py --outdir results/r50/rq3/naive
```

Canlı demo koşusu (50 tur): `python engine.py --agg fedavg --rounds 50 --attack 0 --seed 0`

## Erken eğitim rejimi (15 tur) referansı ve karar ömrü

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
Erken rejim canlı demo referansı (15 tur): `python engine.py --agg fedavg --rounds 15 --attack 0 --seed 0`
%30 alt kümesi: `engine.subsample_client(X, y, frac=0.30, split_seed=42, client_id=k)`
