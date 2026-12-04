# FedCost — RQ1/RQ2 Deney Raporu: Etiket Çevirme (c0–c3) ve Record-Level DP-SGD (ε ∈ {∞, 8, 3})

*Tarih: 4 Aralık 2026 (ilk sürüm: 27 Kasım 2026) · Veri: Gerçek `Fed-ISIC2019` (`features/`, 18.597 eğitim / 4.650 test) · Ana rejim: **20 seed × 50 tur** (karşılaştırma: erken eğitim rejimi, 15 tur)*

---

## 1. Etiket Çevirme Saldırısı Taraması (`c0, c1, c2, c3` — 300 Koşu, 50 Tur)

Kaynak ham çıktı: `results/r50/attacks_log.txt`, `results/r50/attacks_c0_c3/sweep_summary.csv` ve 15→50 tur karşılaştırması `results/r50/compare_15_vs_50.txt` (erken eğitim rejimi 15 tur: `results/sweep_attacks_c0_c3.txt`, `results/attacks_c0_c3/sweep_summary.csv`).

### 1.1 Dengeli Doğruluk ve Nadir Sınıf (`DF`, `VASC`) Maliyeti (50 Tur, 20 seed ort. ± std)

Maliyet (`cost`), aynı seed'deki **saldırısız ve DP'siz FedAvg** tabanına (`bal.acc = 0.435±0.010`, `DF = 0.156±0.038`, `VASC = 0.543±0.008`) göre kaybedilen recall miktarıdır (`+` = kayıp, `−` = artış):

| Saldırgan | Kural | `bal.acc` | `cost(bal)` | `DF` (%1) recall | `cost(DF)` | `VASC` (%1) recall | `cost(VASC)` |
|---|---|---|---|---|---|---|---|
| yok | FedAvg | **0.435±0.010** | +0.000±0.000 | **0.156±0.038** | +0.000±0.000 | **0.543±0.008** | +0.000±0.000 |
| yok | Trimmed | 0.339±0.011 | +0.096±0.010 | **0.051±0.007** | **+0.105±0.038** | 0.481±0.024 | +0.062±0.023 |
| yok | Krum | 0.168±0.007 | +0.267±0.012 | 0.000±0.000 | +0.156±0.038 | 0.072±0.065 | +0.471±0.066 |
| **c0** | FedAvg | 0.175±0.005 | +0.261±0.012 | 0.165±0.031 | **−0.008±0.040** | 0.214±0.044 | +0.329±0.042 |
| **c0** | **Trimmed** | **0.273±0.015** | **+0.162±0.011** | 0.033±0.019 | +0.124±0.035 | 0.350±0.060 | +0.193±0.058 |
| **c0** | Krum | 0.168±0.007 | +0.267±0.012 | 0.000±0.000 | +0.156±0.038 | 0.072±0.065 | +0.471±0.066 |
| c1 | FedAvg | 0.435±0.007 | +0.000±0.006 | 0.190±0.027 | −0.034±0.026 | 0.413±0.030 | +0.130±0.026 |
| c1 | Trimmed | 0.373±0.014 | +0.063±0.011 | 0.052±0.006 | +0.105±0.039 | 0.325±0.079 | +0.218±0.075 |
| c1 | Krum | 0.165±0.009 | +0.270±0.014 | 0.000±0.000 | +0.156±0.038 | 0.011±0.010 | +0.533±0.014 |
| c2 | FedAvg | 0.441±0.016 | −0.006±0.021 | 0.175±0.046 | −0.018±0.056 | 0.456±0.067 | +0.087±0.071 |
| c2 | Trimmed | 0.349±0.015 | +0.086±0.017 | 0.045±0.012 | +0.112±0.040 | 0.306±0.037 | +0.237±0.041 |
| c2 | Krum | 0.167±0.003 | +0.268±0.011 | 0.000±0.000 | +0.156±0.038 | 0.026±0.011 | +0.517±0.015 |
| c3 | FedAvg | 0.453±0.008 | −0.018±0.006 | 0.213±0.033 | −0.056±0.026 | 0.606±0.018 | −0.063±0.015 |
| c3 | Trimmed | 0.366±0.017 | +0.069±0.013 | 0.127±0.039 | +0.029±0.033 | 0.584±0.048 | −0.040±0.045 |
| c3 | Krum | 0.175±0.011 | +0.260±0.013 | 0.001±0.004 | +0.155±0.038 | 0.173±0.067 | +0.370±0.066 |

* **Sıralama korunuyor:** Saldırısız koşuda `FedAvg (0.435) > Trimmed Mean (0.339) > Krum (0.168)` sıralaması 50 turda da geçerlidir; en büyük merkez `c0` etiket çevirdiğinde FedAvg `0.175`'e çökerken Trimmed Mean `0.273` ile kısmi koruma sağlar.
* **Trimmed Mean maliyetinin çoğu kırpmadan değil, ağırlıksız ortalamadan gelir:** FedAvg merkezleri örneklem büyüklüğüyle ağırlıklandırır (`c0` eğitim verisinin %53,4'ü), Trimmed Mean ise kırpmadan sonra eşit ağırlıklı ortalama alır. Ağırlıksız FedAvg temel çizgisi (`scripts/baselines.py`, 5 seed, 50 tur) dengeli doğrulukta tek başına `5.2` puan kaybettirir (`0.430 → 0.378`); aynı 5 seed'de `FedAvg → Trimmed` toplam kaybı `9.0` puandır (`0.430 → 0.341`), yani kaybın **%57,9'u ağırlıksızlıktan**, %42,1'i koordinat kırpmadan gelir. `VASC` kaybının %93,8'ini (`6.2` puanın `5.8`'i) ve `DF` kaybının çoğunu (`10.5` puanın `8.0`'i) eşit ağırlıklandırma açıklar; kırpmanın belirgin ek kaybı `BCC` (`0.431 → 0.295`) ve `AK` (`0.173 → 0.086`) sınıflarındadır. RQ1 yorumunda "Trimmed Mean'in faturası" bu iki bileşene ayrılarak verilmelidir (ayrıntı: `reports/tez_sinirlar.md`).
* **Tek koşunun belirsizliği büyüktür:** 50 tur, seed 0 koşularının sınıf-tabakalı bootstrap %95 güven aralıkları (`results/r50/bootstrap/`, 1.000 yeniden örnekleme) `VASC` için `17.3–26.9` puan, `DF` için `9.1–20.0` puan genişliğindedir (dengeli doğruluk `2.6–5.0` puan). Recall'ı sıfır olan sınıflarda bootstrap `[0, 0]` verir; Clopper–Pearson üst sınırı yaklaşık %6,5'tir. Bu nedenle sınıf farkları tek koşudan değil, bu rapordaki **20 seed ortalamalarından** iddia edilmelidir.
* **Nadir sınıf faturası `VASC`'den `DF`'ye dönüyor (kritik 50 tur düzeltmesi):** Erken eğitim rejiminde (15 tur) FedAvg henüz `DF`'yi öğrenemediği için (`0.028`) saldırısız Trimmed Mean'in nadir `%1` sınıfları (`DF`, `VASC`, `SCC`) arasında en çok `VASC`'yi cezalandırdığı görünüyordu (`cost_VASC = +0.205`, `cost_DF = +0.025`). **50 turda bu sıralama tersine döner:** `VASC` büyük ölçüde toparlanır (`0.481`, `cost_VASC = +0.062±0.023`), asıl kalıcı nadir-sınıf kaybı **`DF`'de ortaya çıkar** (`0.051`, **`cost_DF = +0.105±0.038`**, `%67.4` bağıl kayıp; `SCC` maliyeti `+0.064±0.013`). Tüm 8 sınıf genelinde ise `c0`'ın her tur kırpılması nedeniyle mutlak recall kaybı en yüksek sınıflar `BCC` (`+0.349±0.034`) ve `AK` (`+0.186±0.032`) olmaya devam eder.
* **`c0` saldırısında FedAvg `DF` "kazancı" erken eğitim artefaktıdır:** 15 turda `c0` saldırısı altında FedAvg `DF` recall'ı `0.028 → 0.212` (`cost_DF = −0.184`) ile yapay bir kazanç gibi görünüyordu; 50 turda saldırısız FedAvg `DF`'yi öğrendiğinde (`0.156` vs saldırılı `0.165`) fark **`cost_DF = −0.008±0.040`** ile sıfırdan ayırt edilemez hale gelir.
* **`c1, c2, c3` saldırıları:** Genel FedAvg dengeli doğruluğunu 50 turda da düşürmez (`0.435 / 0.441 / 0.453`; saldırısız `0.435`), ancak `c1` ve `c2` saldırıları `VASC` recall'ını aşağı çeker (`cost_VASC = +0.130` ve `+0.087`).

### 1.2 Dışlama Oranları (20 seed × 50 tur = 1.000 tur üzerinden oran)

| Kural | Saldırgan | c0 | c1 | c2 | c3 | c4 | c5 | Krum Son Tur Seçimi (20 seed) |
|---|---|---|---|---|---|---|---|---|
| trimmed | yok | **1.00** | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | — |
| trimmed | c0 | **1.00** | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | — |
| trimmed | c1 | **1.00** | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | — |
| trimmed | **c2** | **1.00** | 0.00 | **1.00** | 0.00 | 0.00 | 0.00 | — |
| trimmed | **c3** | **1.00** | 0.00 | 0.00 | **0.99** | 0.00 | 0.00 | — |
| krum | yok | 1.00 | 0.98 | 1.00 | 1.00 | 1.00 | **0.02** | `{1: 5, 5: 15}` |
| krum | c0 | 1.00 | 0.98 | 1.00 | 1.00 | 1.00 | **0.02** | `{1: 5, 5: 15}` |
| krum | c1 | 1.00 | 1.00 | 1.00 | 1.00 | 0.94 | **0.06** | `{4: 2, 5: 18}` |
| krum | c2 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | **0.00** | `{5: 20}` |
| krum | c3 | 1.00 | 0.91 | 1.00 | 1.00 | 1.00 | **0.09** | `{1: 4, 5: 16}` |

> **Krum okuması:** Krum 6 merkezden tam 1'ini seçtiği için 5/6 (%83) "dışlama oranı" yapısaldır, bulgu değildir. Bulgu, hangi merkezin seçildiğidir: erken eğitim rejiminde (15 tur) saldırısız koşuda 20/20 seed'de en küçük merkez `c5` seçilirken, **50 turda** tüm `(seed, tur)` çiftlerinin `%98`'inde `c5`, `%2`'sinde `c1` seçilir; son turda (`t=49`) 15/20 seed `c5`'i, 5/20 seed `c1`'i tutar (`{1: 5, 5: 15}`). Trimmed Mean'de `c3` saldırısında saldırganı işaretleme oranı 15 turdaki `0.96`'dan 50 turda `0.99`'a çıkar.

### 1.3 Canlı Demo Senaryosu: **FedAvg + `--attack 0`** *(önizleme-yeniden eğitim doğrulaması: erken eğitim rejimi, 15 tur)*

Önceki öneri (Trimmed Mean + `--attack 2`) 30 Kasım 2026'da geri çekildi: Trimmed Mean orada `c0` ve `c2`'yi işaretliyor, ancak önizleme "`c0` dışlanırsa çöküş, `c2` dışlanırsa iyileşme" göstermiyor. Aşağıdaki önizleme–yeniden eğitim aday karşılaştırması **erken eğitim rejiminde (15 tur, `t=14`, 20 seed ortalaması; kaynak: `results/demo_check/demo_candidates_20seeds.txt`)** ölçülmüştür (`+` = merkez çıkınca dengeli doğruluk artışı; parantez içinde 50 tur tabanları verilmiştir):

| Koşu (erken eğitim rejimi: 15 tur LOO doğrulaması) | Çıkarılan | Önizleme (15t) | Yeniden eğitim (15t) | Sonuç |
|---|---|---|---|---|
| **FedAvg, saldırgan c0** (15t taban 0.163; 50t taban **0.175**) | **c0** | **+0.027** | **+0.101** | 20/20 seed'de önizlemeye göre de yeniden eğitime göre de çıkarılacak en iyi merkez |
| FedAvg, saldırgan c0 | c1 / c2 (dürüst) | −0.016 / −0.014 | −0.043 / −0.032 | Dürüst merkezi çıkarmak zarar |
| Trimmed, saldırgan c0 (15t taban 0.229; 50t taban **0.273**) | c0 | −0.017 | −0.022 | Uygun değil |
| Trimmed, saldırgan c2 (15t taban 0.260; 50t taban **0.349**) | c0 | −0.016 | −0.089 | Uygun değil |
| Trimmed, saldırgan c2 | c2 | −0.026 | −0.042 | Uygun değil: saldırganı çıkarmak da düşürüyor |
| FedAvg, saldırgan c1 (15t taban 0.384; 50t taban **0.435**) | c0 (dürüst) | **+0.039** | **−0.113** | **Önizleme yanıltıyor** |

* **Demo akışı:** FedAvg + `--attack 0`; `c0` EXCLUDED, `c1`/`c2` RETAINED.
* **Sınıf düzeyinde sınır (15 tur doğrulamasından):** aynı demoda `c0` çıkınca VASC önizlemede −0.14, yeniden eğitimde +0.27; BKL +0.12'ye karşı −0.02. Yalnız dengeli doğruluk yönü ve merkez sıralaması gösterilmeli, sınıf bazlı miktar vaat edilmemeli.
* **RQ3 sınırı:** FedAvg + `c1` saldırısında (15 tur) önizleme dürüst `c0`'ı çıkarmayı önerir, yeniden eğitim bunun 11 puan kaybettirdiğini gösterir. Önizleme tek başına karar ölçütü değildir.

---

## 2. Record-Level DP-SGD × Savunma Taraması (`ε ∈ {∞, 8, 3}` — 180 Koşu, 50 Tur)

Kaynak ham çıktı: `results/r50/dp_log.txt` ve `results/r50/dp_20seeds/sweep_summary.csv` (erken eğitim rejimi 15 tur: `results/sweep_dp_20seeds.txt`, `results/dp_20seeds/sweep_summary.csv`).
Kurulum: Pure-NumPy kayıt-düzeyi DP-SGD (`dp_clip=10.0`, `dp_delta=1e-5`, Mironov 2019 / Balle 2020 alt-örneklemeli Gauss RDP muhasebesi). **50 turda** merkez başına (`c0..c5`, `N = [9930, 3163, 2691, 1807, 655, 351]`) gürültü çarpanı `σ`:
* `ε=8 → [0.992, 1.490, 1.612, 1.919, 3.182, 4.140]` *(erken eğitim rejimi 15 turda: `[0.756, 1.019, 1.080, 1.237, 1.895, 2.399]`)*
* `ε=3 → [1.859, 3.143, 3.449, 4.209, 7.259, 9.546]` *(erken eğitim rejimi 15 turda: `[1.185, 1.858, 2.020, 2.430, 4.087, 5.334]`)*

### 2.1 Sınıf Bazlı Recall ve Nadir Sınıf Maliyeti (Saldırısız, 50 Tur, 20 seed ort. ± std)

| Kural | `ε` | bal.acc | MEL | NV (%49) | BCC | AK | BKL | DF (%1) | VASC (%1) | SCC | `cost(DF)` | `cost(VASC)` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FedAvg | ∞ | **0.44±0.01** | 0.48±0.05 | 0.92±0.02 | 0.63±0.03 | 0.27±0.04 | 0.38±0.06 | **0.16±0.04** | **0.54±0.01** | 0.09±0.01 | +0.000±0.000 | +0.000±0.000 |
| FedAvg | 8 | **0.32±0.02** | 0.45±0.06 | 0.82±0.04 | 0.49±0.07 | 0.18±0.07 | 0.30±0.06 | **0.05±0.05** | **0.22±0.09** | 0.08±0.03 | +0.107±0.051 | +0.324±0.091 |
| FedAvg | 3 | **0.28±0.01** | 0.42±0.06 | 0.76±0.05 | 0.41±0.07 | 0.17±0.07 | 0.25±0.06 | **0.03±0.03** | **0.10±0.06** | 0.08±0.03 | +0.122±0.043 | +0.443±0.056 |
| Trimmed | ∞ | 0.34±0.01 | 0.40±0.06 | 0.94±0.01 | 0.28±0.03 | 0.09±0.01 | 0.44±0.06 | **0.05±0.01** | 0.48±0.02 | 0.03±0.01 | **+0.105±0.038** | +0.062±0.023 |
| Trimmed | 8 | 0.31±0.02 | 0.38±0.04 | 0.88±0.03 | 0.40±0.06 | 0.17±0.06 | 0.32±0.07 | **0.03±0.03** | **0.21±0.09** | 0.08±0.04 | +0.131±0.048 | +0.332±0.091 |
| Trimmed | 3 | 0.27±0.01 | 0.34±0.05 | 0.82±0.04 | 0.33±0.08 | 0.15±0.06 | 0.27±0.07 | **0.02±0.03** | **0.12±0.06** | 0.08±0.05 | +0.139±0.047 | +0.424±0.060 |
| Krum | ∞ | 0.17±0.01 | 0.15±0.03 | 0.95±0.02 | 0.05±0.04 | 0.00±0.00 | 0.12±0.05 | 0.00±0.00 | 0.07±0.07 | 0.00±0.00 | +0.156±0.038 | +0.471±0.066 |
| Krum | 8 | 0.20±0.01 | **0.11±0.07** | 0.78±0.04 | 0.02±0.03 | 0.01±0.02 | 0.30±0.10 | 0.09±0.04 | 0.27±0.07 | 0.01±0.01 | +0.070±0.055 | +0.276±0.075 |
| Krum | 3 | 0.19±0.01 | **0.10±0.06** | 0.75±0.05 | 0.03±0.06 | 0.02±0.04 | 0.29±0.11 | 0.08±0.05 | 0.21±0.07 | 0.02±0.02 | +0.079±0.059 | +0.333±0.067 |

### 2.2 DP Açılınca Dışlama Deseni Tamamen Değişiyor (50 Tur: Daha `ε=8`'de Tam Geçiş!)

| Kural | `dp_eps` | c0 | c1 | c2 | c3 | c4 | c5 | Krum Son Tur Seçimi (50 tur) | Erken Eğitim (15 tur) Krum Seçimi |
|---|---|---|---|---|---|---|---|---|---|
| trimmed | ∞ | **1.00** | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | — | — |
| trimmed | **8** | 0.00 | 0.00 | **1.00** | 0.00 | 0.00 | 0.00 | — | — |
| trimmed | **3** | 0.00 | 0.00 | **1.00** | 0.00 | 0.00 | 0.00 | — | — |
| krum | ∞ | 1.00 | 0.98 | 1.00 | 1.00 | 1.00 | **0.02** | `{1: 5, 5: 15}` | `{5: 20}` |
| krum | **8** | 1.00 | **0.00** | 1.00 | 1.00 | 1.00 | 1.00 | **`{1: 20}`** | `{5: 20}` |
| krum | **3** | 0.99 | **0.01** | 1.00 | 1.00 | 1.00 | 1.00 | **`{1: 20}`** | `{1: 20}` |

### 2.3 Öne Çıkan Bilimsel Bulgular (50 Tur)

1. **RQ1 — Nadir sınıf faturası (hem savunmada hem DP'de):**
   * **Savunma maliyeti (`ε=∞`):** Saldırısız Trimmed Mean'de `%1`'lik nadir sınıflar arasında en ağır bedeli `VASC` değil **`DF` öder** (`0.156 → 0.051`, `cost_DF = +0.105`, `%67.4` bağıl kayıp; `VASC`: `0.543 → 0.481`, `cost_VASC = +0.062`). 15 turdaki ters görünüm (`cost_VASC = +0.205` > `cost_DF = +0.025`), FedAvg'in `DF`'yi 15 turda henüz öğrenememiş olmasından (`0.028` taban etkisi) kaynaklanıyordu.
   * **DP maliyeti (`ε=∞→3`):** FedAvg'de DP açıldığında yaygın `NV` **16.0 puan** (`0.917 → 0.757`, `%17.5` bağıl kayıp) ve `MEL` **6.1 puan** (`0.485 → 0.424`, `%12.6`) kaybederken, nadir `VASC` **44.3 puan** (`0.543 → 0.100`, **`%81.6` çöküş**) ve nadir `DF` **12.2 puan** (`0.156 → 0.035`, **`%77.9` çöküş**) kaybeder. Trimmed + DP (`ε=3`) altında 15 turdaki *"NV hiç düşmüyor"* görünümü 50 turda geçerli değildir (`NV` de FedAvg tabanına göre `0.917 → 0.820`, `cost_NV = +0.097` düşer), ancak nadir sınıf yıkımı çok daha derindir: `VASC` `0.119`'a (`cost_VASC = +0.424`) ve `DF` `0.017`'ye (`cost_DF = +0.139`, `%89.1` toplam kayıp) iner.
2. **RQ2 — DP gürültüsü savunmanın kimi dışladığını değiştiriyor:**
   * **Trimmed Mean:** DP yokken tüm turlarda en büyük merkez `c0`'ı (`1.00`) işaretlerken, `ε=8` ve `ε=3`'te 20 seed × 50 turun tamamında (`1.00`) nadir sınıfça zengin `c2`'yi (`DF=40`, `VASC=64`) işaretlemeye geçer.
   * **Krum:** `ε=∞`'da turların `%98`'inde en küçük merkez `c5`'i (`N=351`, son tur `{1: 5, 5: 15}`) seçerken, 50 tur bütçesinde küçük merkezin 4.2–5.1 kat büyük DP gürültüsü (`c5` için `ε=8`'de `σ=4.140` vs `c0` `0.992`; `ε=3`'te `σ=9.546` vs `1.859`) ile uyumlu biçimde (neden-sonuç ayrıca sınanmadı) **15 turdan farklı olarak daha `ε=8`'de** `c5`'i tamamen bırakıp 20/20 seed'de `c1`'i seçer (`ε=3`'te de `{1: 20}`). `c1` eğitim setinde yalnızca 20 `MEL` örneği bulunduğu için **melanom recall'ı FedAvg tabanındaki `%48.5`'ten (ve Krum `ε=∞`'daki `%15.5`'ten) `ε=8`'de `%11.0`'a, `ε=3`'te `%10.1`'e iner**; buna karşılık `c1`'de `c5`'ten daha fazla `DF`/`VASC` örneği (`23`/`45` vs `4`/`2`) bulunduğundan Krum'un `DF` (`0.000 → 0.086 / 0.077`) ve `VASC` (`0.072 → 0.267 / 0.211`) recall'ı yükselir.

### 2.4 DP Sınırlılığı
RDP muhasebesi rastgele (Poisson) alt örnekleme varsayar; `engine.local_train` ise her epoch'ta veriyi karıştırıp sırayla batch'lere böler. Bu nedenle bildirilen `ε` değerleri kesin garanti değil, bu varsayım altındaki nominal değerlerdir.

---

## 3. Erken Eğitim Rejimi (15 Tur) → Ana Rejim (50 Tur) Karşılaştırma Özeti

Kaynak: `results/r50/compare_15_vs_50.txt` (20 seed ortalaması, `15 tur → 50 tur`):

| Koşul (`kural / saldırı / ε`) | `bal.acc` (`15t → 50t`) | `DF` recall (`15t → 50t`) | `VASC` recall (`15t → 50t`) | `cost(DF)` (`15t → 50t`) | `cost(VASC)` (`15t → 50t`) |
|---|---|---|---|---|---|
| `fedavg / yok / ∞` | `0.380 → 0.435` | `0.028 → 0.156` | `0.402 → 0.543` | `+0.000 → +0.000` | `+0.000 → +0.000` |
| `trimmed / yok / ∞` | `0.262 → 0.339` | `0.003 → 0.051` | `0.197 → 0.481` | **`+0.025 → +0.105`** | **`+0.205 → +0.062`** |
| `krum / yok / ∞` | `0.149 → 0.168` | `0.000 → 0.000` | `0.000 → 0.072` | `+0.028 → +0.156` | `+0.402 → +0.471` |
| `fedavg / c0 / ∞` | `0.163 → 0.175` | `0.212 → 0.165` | `0.145 → 0.214` | **`−0.184 → −0.008`** | `+0.257 → +0.329` |
| `trimmed / c0 / ∞` | `0.229 → 0.273` | `0.003 → 0.033` | `0.138 → 0.350` | `+0.025 → +0.124` | `+0.263 → +0.193` |
| `fedavg / yok / 8` | `0.309 → 0.325` | `0.011 → 0.049` | `0.126 → 0.219` | `+0.017 → +0.107` | `+0.276 → +0.324` |
| `trimmed / yok / 8` | `0.263 → 0.308` | `0.001 → 0.025` | `0.047 → 0.212` | `+0.027 → +0.131` | `+0.355 → +0.332` |
| `krum / yok / 8` | `0.146 → 0.197` | `0.019 → 0.086` | `0.008 → 0.267` | `+0.009 → +0.070` | `+0.394 → +0.276` |
| `fedavg / yok / 3` | `0.276 → 0.278` | `0.022 → 0.035` | `0.068 → 0.100` | `+0.006 → +0.122` | `+0.334 → +0.443` |
| `trimmed / yok / 3` | `0.246 → 0.267` | `0.005 → 0.017` | `0.038 → 0.119` | `+0.024 → +0.139` | `+0.363 → +0.424` |
| `krum / yok / 3` | `0.179 → 0.187` | `0.039 → 0.077` | `0.198 → 0.211` | `−0.011 → +0.079` | `+0.204 → +0.333` |
