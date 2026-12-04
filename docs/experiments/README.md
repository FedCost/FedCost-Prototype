# Deney sonuçları (27 Kasım – 4 Aralık 2026)

Gerçek Fed-ISIC2019 öznitelikleri. **Ana rejim 50 tur** (3 Aralık 2026 kararı). 15 turluk sonuçlar "erken eğitim rejimi" olarak korunur ve tezde yalnızca bu adla anılır. Veri ve ağırlıklar depoda değildir (CC BY-NC 4.0); ham çıktılar `results/` altındadır (git dışı).

**Durum etiketleri:** **Güncel** = tezde doğrudan kullanılır · **Erken rejim (15 tur)** = yalnızca karşılaştırma ya da kendi tasarımı gereği 15 tur · **Ek** = ek tablo, ana sonuç değil.

| Rapor | Soru | Tur | Durum | Script | Ham çıktı |
|---|---|---|---|---|---|
| [Saldırı ve DP taraması](dp_and_attack_sweep_report.md) | RQ1, RQ2 | 50 (+15 kıyas) | Güncel | `scripts/sweep.py` | `results/r50/`; özetler `r50/` |
| [Baseline'lar ve tur kararı](baselines.md) | Tur kararı | 15/50/100 | Güncel | `scripts/baselines.py` | `results/baselines/` |
| [PR-AUC (DF, VASC)](prauc.md) | RQ1 | 50 | Ek | `scripts/prauc.py` | `results/prauc/` |
| [Bootstrap güven aralıkları ve DF/VASC etiket sırası](bootstrap_ci.md) | RQ1, RQ2 | 15 | Erken rejim (etiket doğrulaması tur sayısından bağımsız) | `scripts/bootstrap_ci.py` | `results/bootstrap/` |
| [RQ3 naif tahmin kıyası (15 tur)](rq3_naive.md) | RQ3 | 15 | Erken rejim; 50 tur sonucu RQ3 raporunun 3. bölümünde | `scripts/rq3_naive.py` | `results/rq3_naive/` |
| [Flower–numpy farkı ve nominal ε](flower_vs_numpy_dp.md) | Yöntem | 15 | Güncel (açıklama tur sayısından bağımsız) | — | `runs/flwr_*` |
| [RQ3: önizleme, 64 koalisyon referansı ve naif tahminciler](rq3_report.md) | RQ3 | 50 (+15 kıyas) | Güncel | `scripts/rq3_naive.py`; koalisyonlar `reference/` | `results/r50/rq3/`; özetler `r50/rq3/` |
| [Karar ömrü ve gölge mod](lifecycle_shadow_report.md) | RQ3-Ek | 15 (tasarım gereği) | Güncel | `scripts/lifecycle_sim.py` | `results/lifecycle/` |
| [Operatör kuralı ve karar ömrü](operator_rule_report.md) | RQ3-Ek | 15 (tasarım gereği) | Güncel (yalnız en alttaki ayrı doğrulama bölümü alıntılanır) | `scripts/operator_rule_*.py` | `results/operator_rule*/` |

Geçersiz eski özet: [`../archive/sweep_summary_gecersiz.md`](../archive/sweep_summary_gecersiz.md) (kullanmayın).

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
