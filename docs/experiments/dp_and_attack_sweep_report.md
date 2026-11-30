# FedCost — RQ1/RQ2 Deney Raporu: Etiket Çevirme (c0–c3) ve Record-Level DP-SGD (ε ∈ {∞, 8, 3})

*Tarih: 27 Kasım 2026 · Veri: Gerçek `Fed-ISIC2019` (`features/`, 18.597 eğitim / 4.650 test) · 20 seed × 15 tur · Branch: `feat/dp-sgd-and-attack-sweep`*

---

## 1. Etiket Çevirme Saldırısı Taraması (`c0, c1, c2, c3` — 300 Koşu)

Kaynak ham çıktı: `sweep_attacks_c0_c3.txt` ve `attacks_c0_c3_summary.csv`.

### 1.1 Dışlama Oranları (20 seed × 15 tur = 300 tur üzerinden oran)

| Kural | Saldırgan | c0 | c1 | c2 | c3 | c4 | c5 |
|---|---|---|---|---|---|---|---|
| trimmed | yok | **1.00** | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| trimmed | c0 | **1.00** | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| trimmed | c1 | **1.00** | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| trimmed | **c2** | **1.00** | 0.00 | **1.00** | 0.00 | 0.00 | 0.00 |
| trimmed | **c3** | **1.00** | 0.00 | 0.00 | **0.96** | 0.00 | 0.00 |
| krum | yok / c0 / c1 / c2 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | **0.00** |
| krum | c3 | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 | **0.01** |

> **Krum okuması:** Krum 6 merkezden tam 1'ini seçtiği için 5/6 (%83) "dışlama oranı" yapısaldır, bulgu değildir. Bulgu, hangi merkezin seçildiğidir: saldırısız koşuda 20/20 seed'de en küçük merkez `c5`.

### 1.2 Canlı Demo Senaryosu (30 Kasım 2026'da düzeltildi): **FedAvg + `--attack 0`**

Önceki öneri (Trimmed Mean + `--attack 2`) geri çekildi. Trimmed Mean orada `c0` ve `c2`'yi işaretliyor, ama önizleme "`c0` dışlanırsa çöküş, `c2` dışlanırsa iyileşme" göstermiyor. Son tur, 20 seed ortalaması, dengeli doğruluk değişimi (`+` = merkez çıkınca artış):

| Koşu | Çıkarılan | Önizleme | Yeniden eğitim | Sonuç |
|---|---|---|---|---|
| **FedAvg, saldırgan c0** (taban 0.163) | **c0** | **+0.027** | **+0.101** | 20/20 seed'de önizlemeye göre de yeniden eğitime göre de çıkarılacak en iyi merkez |
| FedAvg, saldırgan c0 | c1 / c2 (dürüst) | −0.016 / −0.014 | −0.043 / −0.032 | Dürüst merkezi çıkarmak zarar |
| Trimmed, saldırgan c0 (taban 0.229) | c0 | −0.017 | −0.022 | Uygun değil |
| Trimmed, saldırgan c2 (taban 0.260) | c0 | −0.016 | −0.089 | Uygun değil |
| Trimmed, saldırgan c2 | c2 | −0.026 | −0.042 | Uygun değil: saldırganı çıkarmak da düşürüyor |
| FedAvg, saldırgan c1 (taban 0.384) | c0 (dürüst) | **+0.039** | **−0.113** | **Önizleme yanıltıyor** |

* **Demo akışı:** FedAvg + `--attack 0`; `c0` EXCLUDED, `c1`/`c2` RETAINED.
* **Sınıf düzeyinde sınır:** aynı demoda `c0` çıkınca VASC önizlemede −0.14, yeniden eğitimde +0.27; BKL +0.12'ye karşı −0.02. Yalnız dengeli doğruluk yönü ve merkez sıralaması gösterilmeli, sınıf bazlı miktar vaat edilmemeli.
* **RQ3 sınırı:** FedAvg + c1 saldırısında önizleme dürüst `c0`'ı çıkarmayı önerir, yeniden eğitim bunun 11 puan kaybettirdiğini gösterir. Önizleme tek başına karar ölçütü değildir.
* c1, c2, c3 saldırıları FedAvg'i düşürmüyor (0.384 / 0.389 / 0.412; saldırısız 0.380).
* Kaynak: `demo_candidates_20seeds.txt`.

---

## 2. Record-Level DP-SGD × Savunma Taraması (`ε ∈ {∞, 8, 3}` — 180 Koşu)

Kaynak ham çıktı: `sweep_dp_20seeds.txt` ve `dp_20seeds_summary.csv`.
Kurulum: Pure-NumPy kayıt-düzeyi DP-SGD (`dp_clip=10.0`, `dp_delta=1e-5`, Mironov 2019 / Balle 2020 alt-örneklemeli Gauss RDP muhasebesi; merkez başına gürültü çarpanı `σ`: `ε=8 → [0.756, 1.019, 1.080, 1.237, 1.895, 2.399]`, `ε=3 → [1.185, 1.858, 2.020, 2.430, 4.087, 5.334]`).

### 2.1 Sınıf Bazlı Recall (Saldırısız, 20 seed ort. ± std)

| Kural | `ε` | bal.acc | MEL | NV (%49) | BCC | AK | BKL | DF (%1) | VASC (%1) | SCC |
|---|---|---|---|---|---|---|---|---|---|---|
| FedAvg | ∞ | **0.38±0.01** | 0.47±0.07 | 0.91±0.02 | 0.61±0.05 | 0.17±0.04 | 0.39±0.09 | 0.03±0.02 | **0.40±0.04** | 0.06±0.01 |
| FedAvg | 8 | **0.31±0.02** | 0.43±0.08 | 0.88±0.04 | 0.55±0.08 | 0.14±0.06 | 0.29±0.07 | 0.01±0.02 | **0.13±0.04** | 0.05±0.02 |
| FedAvg | 3 | **0.28±0.02** | 0.39±0.09 | 0.83±0.06 | 0.45±0.12 | 0.13±0.06 | 0.26±0.09 | 0.02±0.03 | **0.07±0.05** | 0.05±0.03 |
| Trimmed | ∞ | 0.26±0.02 | 0.34±0.08 | 0.95±0.02 | 0.20±0.04 | 0.00±0.00 | 0.40±0.08 | 0.00±0.01 | 0.20±0.03 | 0.01±0.01 |
| Trimmed | 8 | 0.26±0.01 | 0.35±0.06 | 0.94±0.02 | 0.39±0.07 | 0.10±0.04 | 0.25±0.05 | 0.00±0.00 | **0.05±0.03** | 0.03±0.03 |
| Trimmed | 3 | 0.25±0.02 | 0.32±0.08 | 0.90±0.03 | 0.32±0.11 | 0.09±0.05 | 0.23±0.07 | 0.00±0.01 | **0.04±0.04** | 0.05±0.05 |
| Krum | ∞ | 0.15±0.00 | 0.15±0.03 | 0.98±0.00 | 0.04±0.00 | 0.00±0.00 | 0.02±0.00 | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 |
| Krum | 8 | 0.15±0.01 | 0.13±0.06 | 0.95±0.03 | 0.04±0.03 | 0.00±0.01 | 0.02±0.04 | 0.02±0.02 | 0.01±0.02 | 0.00±0.00 |
| Krum | 3 | 0.18±0.01 | **0.06±0.05** | 0.83±0.04 | 0.01±0.01 | 0.01±0.03 | 0.27±0.08 | 0.04±0.04 | 0.20±0.07 | 0.01±0.03 |

### 2.2 DP Açılınca Dışlama Deseni Tamamen Değişiyor (20/20 Seed!)

| Kural | `dp_eps` | c0 | c1 | c2 | c3 | c4 | c5 | Krum'un Seçtiği (20 seed) |
|---|---|---|---|---|---|---|---|---|
| trimmed | ∞ | **1.00** | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | — |
| trimmed | **8** | 0.00 | 0.00 | **1.00** | 0.00 | 0.00 | 0.00 | — |
| trimmed | **3** | 0.00 | 0.00 | **1.00** | 0.00 | 0.00 | 0.00 | — |
| krum | ∞ | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | **0.00** | `{5: 20}` |
| krum | 8 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | **0.00** | `{5: 20}` |
| krum | **3** | 1.00 | **0.00** | 1.00 | 1.00 | 1.00 | 1.00 | **`{1: 20}`** |

### 2.3 Öne Çıkan Bilimsel Bulgular
1. **RQ1 — Nadir sınıf faturası:** FedAvg'de DP açıldığında (`ε=∞→3`) yaygın `NV` yalnızca **8 puan** (`0.91→0.83`) kaybederken, nadir `VASC` **33 puan** (`0.40→0.07`, %83 çöküş) kaybediyor. Trimmed + DP (`ε=3`) altında `NV` hiç düşmezken (`0.90`, kayıp `0.00`), `VASC` **`0.04`'e** iniyor (−36 puan).
2. **RQ2 — DP gürültüsü savunmanın kimi dışladığını değiştiriyor:**
   * Trimmed Mean DP yokken `c0`'ı işaretlerken, `ε=8` ve `ε=3`'te 20 seed'in tamamında nadir sınıfça zengin `c2`'yi (`1.00`) işaretlemeye geçiyor.
   * Krum `ε=∞` ve `ε=8`'de 20/20 seed'de en küçük merkez `c5`'i (`N=351`) seçerken, `ε=3`'te küçük merkezin 4.5 kat büyük DP gürültüsü (`σ=5.33`) ile uyumlu biçimde (neden-sonuç ayrıca sınanmadı) `c5`'i dışlayıp 20/20 seed'de `c1`'i seçiyor — `c1`'de sadece 20 `MEL` örneği olduğu için **melanom tespiti %47'den %6'ya çöküyor**.

### 2.4 DP sınırlılığı
RDP muhasebesi rastgele (Poisson) alt örnekleme varsayar; `engine.local_train` ise her epoch'ta veriyi karıştırıp sırayla batch'lere böler. Bu nedenle bildirilen ε değerleri kesin garanti değil, bu varsayım altındaki nominal değerlerdir.
