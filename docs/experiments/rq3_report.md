# FedCost — RQ3 Deney Raporu: Hızlı Dışlama Önizlemesi, 64 Koalisyon Yeniden Eğitim Referansı ve Naif Tahminciler (50 Tur)

*Tarih: 4 Aralık 2026 · Veri: Gerçek `Fed-ISIC2019` (`features/`, 6 merkez, 8 sınıf, 18.597 eğitim / 4.650 test görüntüsü) · Ana rejim: **20 seed × 50 tur** (karşılaştırma: erken eğitim rejimi, 15 tur)*

Kaynak çıktılar: `results/rq3_preview_vs_retrain.npz` (50 tur; erken eğitim 15 tur kopyası: `results/rq3_preview_vs_retrain_r15.npz`), `results/r50/rq3/correlation.txt`, `results/r50/rq3/gen_log.txt`, `results/r50/rq3/naive/` (`summary_metrics.csv`, `per_seed_metrics.csv`, `per_class_metrics.csv`, `round_trajectory.csv`, `rq3_naive.json`; 15 tur karşılığı: `results/rq3_naive/`) ve 50 turluk 64 koalisyon/Shapley referansı (`origin/feat/rounds-50:reference/`).

---

## Jüri Savunma Özeti (Kısa Hüküm)

Yakınsamış **50 turluk** saldırısız FedAvg rejiminde, kaydedilmiş son tur istemci ağırlıklarını yeniden toplayan **hızlı dışlama önizlemesi** (`~0,2 sn`; ölçülmedi), tüm `48` `(merkez, sınıf)` çifti genelinde yeniden eğitimle ölçülen gerçek merkez dışlama bedelini tahmin etmede sınıf bazlı eğitim verisi payına dayalı **merkez büyüklüğü tahmincisini (`N3_center_size`) anlamlı biçimde geçer**: tek koşu Pearson korelasyonu `0.615 ± 0.071`'den **`0.713 ± 0.153`**'e yükselir (`17/20` seed'de üstün, eşleştirilmiş $p = 0.0089$; 20 seed ortalamasında **`0.943`** vs **`0.734`**), ortalama mutlak hata (MAE) `0.0577 ± 0.0080`'den **`0.0533 ± 0.0106`**'ya düşer (`18/20` seed'de üstün, $p = 1.5 \times 10^{-4}$) ve tam işaret uyumu `0.458`'den **`0.514`**'e çıkar ($p = 0.010$; bu anlamlılık yalnızca tam sıfır eşleşmelerini de ödüllendiren `tümü` ölçütünde geçerlidir, önizlemenin `960` hücresinin `227`'si tam sıfırdır; sıfır-dışı gerçek etki hücrelerinde fark `+0.0257` ($p = 0.21$), `|y| > 0.02` hücrelerinde `+0.0173` ($p = 0.405$) olup anlamlı değildir; `|gerçek etki| > 0.02` olan 22 hücrenin **`19`'unda [%86.4]** doğru yön, `N3`'te `14/22` [%63.6]). Önizlemenin genel üstünlüğü, `N3`'ün örneklem payları negatif olamadığı için ilkece yakalayamadığı **sınıflar arası softmax rekabetinden doğan negatif dışlama bedellerini** (`(c0, BKL): −0.112`, `(c1, MEL): −0.067`, `(c1, BCC): −0.064` vb.) doğru yönde yakalamasından kaynaklanır (`|y| > 0.02` olan `8` negatif ortalama hücrenin `6/8`'inde önizleme, `0/8`'inde `N3` doğru işaret verir; önizleme `(c4, MEL)` ve `(c5, MEL)`'i kaçırır; bu nedensel atıf ayrıca test edilmemiştir). **Buna karşılık `%1` sıklıktaki nadir sınıflarda (`DF`, `VASC`) tablo 50 turda tersine döner:** tek turluk önizleme hem `DF`'de (`r = 0.187 ± 0.521` vs `N3` **`0.567 ± 0.306`**, $p = 0.011$) hem de `VASC`'ta (`r = 0.316 ± 0.504` vs `N3` **`0.645 ± 0.277`**, $p = 0.012$; MAE `0.0298` vs **`0.0230`**, $p = 0.0017$) basit merkez büyüklüğü tahmincisinin gerisinde kalır (15 turluk erken eğitim rejiminde önizleme `VASC`'ta `0.572` vs `0.244` ile öndeydi). Jüri karşısında savunulabilir net çerçeve şudur: **tek turluk önizleme, 64 koalisyonluk yeniden eğitimin ikamesi değil; büyük merkezlerin dengeli doğruluk sıralamasını (`20s r = 0.959`) ve baskın/orta sıklıktaki sınıflarda yön değişimlerini anında gösteren bir operatör tarama aracıdır; yakınsamış federasyonda nadir sınıfların (`DF`, `VASC`) dışlama faturası için ise merkezlerin sınıf bazlı veri paylarına ve koalisyon/Shapley referansına başvurulmalıdır.**

---

## 1. Veri, İşaret Sözleşmesi ve 50 Tur Doğrulaması

* **Deney kurgusu:** Saldırısız ve DP'siz FedAvg (`rounds=50`, `local_epochs=2`, `lr=0.05`, `batch=128`, `l2=1e-4`), `20` seed (`0..19`), `6` merkez (`c0..c5`) ve `8` sınıf (`MEL, NV, BCC, AK, BKL, DF, VASC, SCC`).
* **İşaret sözleşmesi (pozitif dışlama maliyeti):**
  $$\text{cost}_{k,c} = \text{Recall}_{\text{tam}}(c) - \text{Recall}_{\setminus \{k\}}(c)$$
  Pozitif değer merkez $k$ dışlandığında sınıf $c$ recall'unun **düştüğünü** (zararlı dışlama), negatif değer ise merkez $k$ dışlandığında sınıf $c$ recall'unun **yükseldiğini** (çoğunluk yanlısı bir merkezin kalkmasıyla rakip sınıf sınırının rahatlaması) gösterir.
* **Birebir tutarlılık kontrolleri (`results/r50/rq3/gen_log.txt` ve `rq3_naive.json`):**
  * Motorun 50. tur küresel recall vektörü ile Şevval'in 64 koalisyon tablosundaki tam koalisyon (`V[63]`) arasındaki en büyük mutlak fark 20 seed'in tamamında **`0.00e+00`** düzeyindedir (`tam federasyon bal.acc = 0.435 ± 0.010`).
  * `retrain` dizisi (`(20, 6, 8)`), `origin/feat/rounds-50:reference/coalition_recall_seeds.npy` üzerinden hesaplanan kesin LOO farkı `V[63] - V[63 ^ (1 << k)]` ile **`max_abs_diff = 0.0`** ile eşleşir.
  * **İsimlendirme notu:** `scripts/rq3_naive.py` çıktılarındaki **`N4_preview_r15`** etiketi kodda `preview[:, -1, :, :]` dilimini, yani **koşunun son turundaki önizlemeyi** ifade eder; 50 turluk ana deneyde bu tahminci **50. tur (`t=49`) önizlemesidir** (15 turluk erken eğitim karşılaştırmasında ise 15. tur önizlemesidir). Rapor metninde karışıklığı önlemek için CSV anahtar adı parantez içinde belirtilerek **"Son Tur Önizlemesi (`N4_preview_r15`, Tur 50)"** olarak adlandırılmıştır.

### 1.1 50 Turda Sınıf Bazlı Kesin Shapley Referansı (`20` seed ort. ± std)

64 koalisyonun tamamı 50 tur eğitilerek hesaplanan sınıf bazlı Shapley katkıları (`origin/feat/rounds-50:reference/shapley_class.npy`; sütun toplamları tam federasyon 50. tur recall değerine eşittir):

| Merkez | Eğitim $N_k$ | `MEL` | `NV` | `BCC` | `AK` | `BKL` | **`DF` (%1)** | **`VASC` (%1)** | `SCC` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **c0** | 9.930 | `+0.306±0.030` | `+0.169±0.021` | **`+0.576±0.015`** | **`+0.237±0.014`** | `−0.043±0.026` | **`+0.077±0.010`** | **`+0.160±0.009`** | `+0.095±0.004` |
| **c1** | 3.163 | `−0.049±0.019` | `+0.226±0.017` | `−0.064±0.010` | `−0.012±0.011` | `+0.052±0.017` | `+0.004±0.010` | **`+0.187±0.008`** | `−0.022±0.004` |
| **c2** | 2.691 | `+0.125±0.051` | `+0.120±0.052` | `+0.067±0.012` | `−0.011±0.008` | `+0.131±0.032` | **`+0.076±0.014`** | **`+0.197±0.016`** | `−0.026±0.005` |
| **c3** | 1.807 | `+0.010±0.030` | `+0.106±0.028` | `+0.061±0.012` | `+0.062±0.008` | `+0.161±0.024` | `+0.012±0.009` | `+0.002±0.006` | `+0.050±0.009` |
| **c4** | 655 | `+0.076±0.024` | `+0.111±0.023` | `−0.022±0.012` | `−0.004±0.009` | `+0.086±0.023` | `−0.011±0.011` | `−0.008±0.006` | `−0.002±0.006` |
| **c5** | 351 | `+0.016±0.025` | `+0.186±0.016` | `+0.015±0.008` | `+0.001±0.008` | `−0.007±0.025` | `−0.001±0.010` | `+0.005±0.006` | `−0.001±0.004` |
| **Toplam** | **18.597** | **`0.4849`** | **`0.9171`** | **`0.6336`** | **`0.2723`** | **`0.3808`** | **`0.1564`** | **`0.5433`** | **`0.0927`** |

15 turluk erken eğitim rejimine kıyasla 50 turda en kritik değişim, tam federasyon `DF` recall'unun `0.0282`'den **`0.1564`**'e (`c0` ve `c2` Shapley katkıları `+0.026/+0.023`'ten **`+0.077/+0.076`**'ya) ve `VASC` recall'unun `0.4019`'dan **`0.5433`**'e (`c0` `VASC` Shapley katkısı `+0.080`'den **`+0.160`**'a, yani iki katına) çıkmasıdır.

---

## 2. Ana RQ3 Korelasyon ve Büyüklük Sonuçları (50 Tur vs. Erken Eğitim 15 Tur)

Her seed için `6 merkez × 8 sınıf = 48` hücre üzerinden son tur dışlama önizlemesi ile kesin LOO yeniden eğitim maliyeti karşılaştırılmıştır (`results/r50/rq3/correlation.txt`):

| Ölçüt | **50 Tur (Ana Rejim)** | 15 Tur (Erken Eğitim Rejimi) |
|---|---|---|
| Tek koşu (single-seed) Pearson $r$ (ort. ± std) | **`0.713 ± 0.153`** (`min=0.31`, `max=0.88`) | `0.684 ± 0.141` (`min=0.41`, `max=0.87`) |
| Tek koşu (single-seed) Spearman $\rho$ (ort. ± std) | **`0.382 ± 0.145`** (`min=0.10`, `max=0.60`) | `0.402 ± 0.112` (`min=0.18`, `max=0.57`) |
| 20 seed ortalaması matrisi Pearson $r$ | **`0.943`** ($p = 1.45 \times 10^{-23}$) | `0.903` ($p = 1.68 \times 10^{-18}$) |
| 20 seed ortalaması matrisi Spearman $\rho$ | **`0.769`** ($p = 1.78 \times 10^{-10}$) | `0.710` ($p = 1.65 \times 10^{-8}$) |
| En büyük hücre hariç 20s Pearson $r$ (`c0 BCC`: 50t `+0.473`, 15t `+0.504`) | **`0.874`** | `0.781` |
| Merkez 0 (`c0`) hariç 40 hücrede 20s Pearson $r$ | **`0.751`** | `0.858` |
| Büyüklük oranı `medyan(\|retrain\| / \|preview\|)` (20s ort. matrisi) | **`1.95×`** (LOSO OLS eğimi `β = 1.39 ± 0.03`) | `2.00×` (LOSO OLS eğimi `β = 1.24 ± 0.02`) |
| Ortalama mutlak etki `önizleme / yeniden eğitim` (20s ort. matrisi) | **`0.022 / 0.042`** (tüm hücrelerde `0.026 / 0.063`) | `0.026 / 0.045` (tüm hücrelerde `0.032 / 0.071`) |
| `\|gerçek ort. etki\| > 0.02` hücrelerde yön tutarlılığı | **`19 / 22` (`%86.4`)** | `19 / 20` (`%95.0`) |
| Merkezlerin dengeli doğruluk bedeli sıralaması (20s Pearson / Spearman) | **`0.959` / `0.829`** (tek koşu $r$: `0.827 ± 0.247`) | `0.992` / `0.771` (tek koşu $r$: `0.778 ± 0.420`) |

* **Korelasyon tek bir uç hücreden gelmiyor:** En büyük etkiye sahip `(c0, BCC)` hücresi (`+0.473`) çıkarıldığında da 20 seed ortalama korelasyonu **`0.874`**, `c0`'ın tüm 8 sınıfı tamamen çıkarıldığında ise kalan 5 merkez (`40` hücre) üzerinde **`0.751`** olarak korunur.
* **Sistematik küçük tahmin (`1.95×`):** Son turda bir merkezin ağırlığını toplamadan çıkarmak, o merkezin önceki `49` tur boyunca küresel başlangıç ağırlığı $W^{(49)}$ içine işlenmiş kümülatif katkısını geri almaz. Bu nedenle 20 seed ortalama matrisinde gerçek yeniden eğitim etkisi önizlemenin hücre bazında medyan **`1.95` katıdır** (ortalama mutlak etki `0.0418` vs `0.0220`, oran `1.90`; medyanlar `0.0175` vs `0.0093`).
* **Yön tutarlılığı (`19/22`):** 20 seed ortalamasında gerçek mutlak etkinin `2` recall puanını aştığı `22` hücrenin `19`'unda önizleme işareti doğru verir; kaçan `3` hücrenin tamamı küçük merkezlerdeki sınırda kalan etkilerdir (`(c4, MEL)`: önizleme `+0.005` vs gerçek `−0.032`; `(c4, NV)`: `−0.001` vs `+0.021`; `(c5, MEL)`: `0.000` vs `−0.035`).

### 2.1 Merkez Bazında 8-Sınıf Korelasyonu (`c0..c5`)

| Merkez | Eğitim Payı (`N_k`) | **50 Tur 20s Ort. Pearson $r$** | **50 Tur Tek Koşu $r$ (ort. ± std)** | 15 Tur 20s Ort. Pearson $r$ | 15 Tur Tek Koşu $r$ (ort. ± std) |
|---|---:|---:|---:|---:|---:|
| **c0** | `%53.4` (`9.930`) | **`0.987`** | **`0.829 ± 0.150`** | `0.924` | `0.815 ± 0.155` |
| **c1** | `%17.0` (`3.163`) | **`0.891`** | **`0.520 ± 0.319`** | `0.908` | `0.580 ± 0.325` |
| **c2** | `%14.5` (`2.691`) | **`0.725`** | **`0.407 ± 0.351`** | `0.905` | `0.625 ± 0.259` |
| **c3** | `%9.7` (`1.807`) | **`0.404`** | `0.040 ± 0.422` | `0.349` | `0.075 ± 0.474` |
| **c4** | `%3.5` (`655`) | **`0.171`** | `−0.092 ± 0.346` | `0.631` | `0.139 ± 0.445` |
| **c5** | `%1.9` (`351`) | **`0.054`** | `−0.060 ± 0.440` | `−0.643` | `−0.171 ± 0.522` |

Büyük merkezlerde (`c0`, `c1`, `c2`) 20 seed ortalama korelasyonu yüksek kalırken (`0.987`, `0.891`, `0.725`), `c2` korelasyonunun 15 turdaki `0.905`'ten 50 turda `0.725`'e gerilemesi, `c2`'nin öne çıktığı nadir `VASC` sınıfında son tur önizleme genliğinin 50 turda küçülmesinden (`+0.018`'den `+0.005`'e) kaynaklanır. Küçük merkezlerde (`c3, c4, c5`) gerçek LOO etkileri çoğunlukla seed gürültüsü içinde kaldığından tek koşu korelasyonu sıfır civarındadır.

---

## 3. Naif Tahminciler Kıyaslaması (`N1`–`N4`, 50 Tur)

Önizlemenin basit istatistiksel tahmincilerden ne kadar ek bilgi ürettiğini sınamak üzere `scripts/rq3_naive.py` ile tüm parametreleri **seed-dışarıda-bırakarak (leave-one-seed-out, LOSO: her $s$ seed'i için kalan 19 seed üzerinde)** kurulan dört temel model ve üç tanısal varyant değerlendirilmiştir:

1. **`N1_zero`:** Tüm hücrelerde $\hat{y}^{(s)}_{k,c} = 0$ (sabit vektör olduğu için korelasyon tanımsızdır / `NaN`).
2. **`N2_class_mean` (LOSO sınıf ortalaması):** Kalan 19 seed'de sınıf $c$'nin 6 merkez üzerindeki ortalama LOO maliyeti; sınıflar arasında değişir ancak tek bir sınıf içinde 6 merkez boyunca sabittir (`DF` ve `VASC` dilimlerinde `NaN` korelasyon).
3. **`N3_center_size` (LOSO merkez büyüklüğü / örneklem payı tahmincisi):** $\hat{y}^{(s)}_{k,c} = \alpha^{(-s)} p_{k,c}$; burada $p_{k,c} = n_{k,c} / \sum_{j=0}^{5} n_{j,c}$ merkez $k$'nin `features/center_k_train.npz` içindeki sınıf-$c$ eğitim görüntüsü payıdır ve $\alpha^{(-s)}$ kalan 19 seed üzerinde orijinden geçen en küçük kareler (OLS) ile bulunur (`50` turda $\bar{\alpha} = 0.2260 \pm 0.0018$).
   * *Tanısal varyantlar:* `N3_center_size_l1` (LOSO MAE-optimal ölçek $\bar{\alpha}_{\text{L1}} = 0.1336 \pm 0.00005$) ve `N3_center_size_perclass` (her sınıfa ayrı $\alpha_c^{(-s)}$ uyduran ve aynı 6 merkez bölünmesinin 19 seed'lik gerçek yeniden eğitim sınıf ölçeklerini kullanan *oracle* tanı çizgisi). Pozitif tekil ölçek altında `N3` ve `N3_l1` korelasyonları ile işaret uyumları özdeştir; tek bir sınıf (`DF`, `VASC`) içinde `N3_perclass` da aynı korelasyonu verir.
4. **`N4_preview_r1` (Tur 1 önizlemesi)** ve **Son Tur Önizlemesi (`N4_preview_r15`, Tur 50):** Yeniden eğitim yapmadan sırasıyla 1. ve 50. tur ağırlıklarının yeniden toplanmasıyla elde edilen önizleme (`N4_preview_r15_scaled` ek olarak LOSO OLS çarpanı $\bar{\beta} = 1.3881 \pm 0.0278$ uygular).

### 3.1 Tüm 48 `(Merkez, Sınıf)` Çifti Genelinde Sonuçlar (`all_48`, 50 Tur)

| Tahminci | Geçerli Seed | Tek Koşu Pearson $r$ | Tek Koşu Spearman $\rho$ | MAE | İşaret (`tümü`) | İşaret (`y≠0`) | `20s` $r$ (`20s` İşaret `\|y\|>0.02`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`N1_zero`** | `0/20` | `NaN` (sabit) | `NaN` (sabit) | `0.0631 ± 0.0087` | `0.0917 ± 0.0458` | `0.0000 ± 0.0000` | `NaN` (`0/22 = %0.0`) |
| **`N2_class_mean`** | `20/20` | `0.1517 ± 0.1520` | `0.0220 ± 0.1747` | `0.0669 ± 0.0098` | `0.4760 ± 0.0650` | **`0.5242 ± 0.0676`** | `0.2195` (`14/22 = %63.6`) |
| **`N3_center_size`** | `20/20` | `0.6151 ± 0.0715` | **`0.4188 ± 0.0927`** | `0.0577 ± 0.0080` | `0.4583 ± 0.0547` | `0.4772 ± 0.0605` | `0.7341` (`14/22 = %63.6`) |
| **`N4_preview_r1` (Tur 1)** | `20/20` | `0.5581 ± 0.1159` | `0.2793 ± 0.1484` | `0.0612 ± 0.0080` | `0.4344 ± 0.0673` | `0.3822 ± 0.0664` | `0.7425` (`14/22 = %63.6`) |
| **Son Tur Önizleme (`N4_preview_r15`, Tur 50)** | `20/20` | **`0.7130 ± 0.1528`** | `0.3817 ± 0.1448` | **`0.0533 ± 0.0106`** | **`0.5135 ± 0.0689`** | `0.5028 ± 0.0751` | **`0.9427`** (**`19/22 = %86.4`**) |
| *`N3_center_size_l1` (tanısal)* | `20/20` | `0.6151 ± 0.0715` | `0.4188 ± 0.0927` | `0.0557 ± 0.0083` | `0.4583 ± 0.0547` | `0.4772 ± 0.0605` | `0.7341` (`14/22 = %63.6`) |
| *`N3_center_size_perclass` (oracle tanısal)* | `20/20` | `0.7814 ± 0.1039` | `0.3429 ± 0.1499` | `0.0467 ± 0.0104` | `0.4417 ± 0.0580` | `0.4594 ± 0.0627` | `0.9414` (`12/22 = %54.5`) |
| *`N4_preview_r15_scaled` (tanısal)* | `20/20` | `0.7130 ± 0.1528` | `0.3817 ± 0.1448` | `0.0530 ± 0.0124` | `0.5135 ± 0.0689` | `0.5028 ± 0.0751` | `0.9424` (`19/22 = %86.4`) |

* **Eşleştirilmiş istatistiksel karşılaştırma (`Tur 50 önizleme` vs `N3_center_size`, 20 seed):**
  * **Pearson $r$:** `Δr = +0.0979 ± 0.1463`, %95 bootstrap GA `[+0.0291, +0.1580]`, `17/20` seed'de önizleme üstün (`t`-testi $p = 0.0089$, Wilcoxon $p = 0.0107$).
  * **MAE:** `ΔMAE = −0.0044 ± 0.0041` (`%7.7` düşüş), %95 GA `[−0.0061, −0.0025]`, `18/20` seed'de üstün ($p = 1.49 \times 10^{-4}$); MAE için kalibre edilmiş `N3_center_size_l1`'i de geçer (`0.0533` vs `0.0557`, `17/20` seed, $p = 0.0067$).
  * **İşaret uyumu (`tümü`):** `Δ = +0.0552 ± 0.0844`, %95 GA `[+0.0167, +0.0906]`, `13` galibiyet / `2` beraberlik / `5` mağlubiyet ($p = 0.0102$); bu fark yalnızca tam sıfır eşleşmelerini de sayan `tümü` ölçütünde anlamlıdır (sıfır-dışı hücrelerde `+0.0257`, $p = 0.21$; `|y| > 0.02` hücrelerinde `+0.0173`, $p = 0.405$).
  * **Spearman $\rho$:** Tek koşuda önizleme (`0.3817`) ile `N3` (`0.4188`) arasındaki fark istatistiksel olarak anlamlı değildir (`Δρ = −0.0371`, $p = 0.294$; tek koşuda `960` önizleme hücresinin `227`'si tam `0.0` olduğu için sıra bağları oluşur). Seed gürültüsü elendiğinde (`20s` ortalama matrisi) önizleme Spearman sıralamasında da belirgin biçimde öne geçer (**`0.7686`** vs **`0.6384`**).
  * **Tur 50 vs Tur 1 (`N4_preview_r1`):** Son tur önizlemesi 1. tur önizlemesini Pearson $r$'de `+0.1549` (`17/20` seed, $p = 0.0025$), MAE'de `−0.0079` (`18/20` seed, $p = 1.22 \times 10^{-4}$) ve sıfır-dışı işaret uyumunda `+0.1206` (`16/20` seed, $p = 6.1 \times 10^{-5}$) farkla geçer; Tur 1'de `960` hücrenin `426`'sı henüz sıfırdır ve `N4_preview_r1` `N3`'ün gerisindedir (`0.5581` vs `0.6151`, $p = 0.018$).

### 3.2 Sekiz Sınıfın Tamamında Önizleme vs. `N3_center_size` (50 Tur, `per_class_metrics.csv`)

| Sınıf (Eğitim / Test) | **Tur 50 Önizleme Tek Koşu $r$** | **`N3` Tek Koşu $r$** | **Tur 50 Önizleme MAE** | **`N3` MAE** | **Tur 50 `20s` $r$** | **`N3` `20s` $r$** | Baskın Mekanizma |
|---|---:|---:|---:|---:|---:|---:|---|
| **`MEL`** (`3.332 / 853`) | `0.656 ± 0.294` | **`0.773 ± 0.353`** | `0.0909` | **`0.0890`** | `0.937` | **`0.992`** | `c0` (`%68.4` pay) tek başına baskın (`+0.237`); `c1` negatif (`−0.067`, önizleme `−0.059`) |
| **`NV`** (`9.084 / 2.242`) | **`0.362 ± 0.449`** | `0.110 ± 0.474` | **`0.0353`** | `0.0424` | **`0.921`** | `0.385` | `c0` `%37.0` NV tutsa da dışlanması NV'yi neredeyse düşürmez (`+0.008`), asıl kayıp `c1`'dedir (`+0.054`) |
| **`BCC`** (`2.649 / 674`) | `0.960 ± 0.057` | **`0.980 ± 0.011`** | **`0.0724`** | `0.0854` | `0.994` | **`0.995`** | Her ikisi de `c0`'ı (`%84.8` pay, `+0.473`) yakalar; önizleme ek olarak `c1` negatifliğini (`−0.064`) bilir |
| **`AK`** (`712 / 155`) | `0.891 ± 0.122` | **`0.950 ± 0.030`** | `0.0537` | **`0.0403`** | `0.993` | **`0.997`** | `c0` (`%85.1` pay, `+0.216`) ve `c3` (`%12.1` pay, `+0.024`) doğrudan örneklem payını izler |
| **`BKL`** (`1.950 / 476`) | **`0.471 ± 0.446`** | `−0.421 ± 0.456` | **`0.0735`** | `0.0888` | **`0.965`** | `−0.767` | **`N3` ters işaretli:** `c0` BKL'nin `%47.3`'ünü tutar (`N3 = +0.107`), ama `c0` çıkınca BKL artar (`retrain = −0.112`, önizleme `−0.118`) |
| **`DF`** (`184 / 55`) | `0.187 ± 0.521` | **`0.567 ± 0.306`** | **`0.0456`** | `0.0551` | `0.666` | **`0.926`** | **50 turda `N3` korelasyonda önde** (`p = 0.011`); `N3` genel OLS ölçeği büyük kaldığı için MAE'de `N1_zero` (`0.0426`) en düşük |
| **`VASC`** (`201 / 52`) | `0.316 ± 0.504`* | **`0.645 ± 0.277`** | `0.0298` | **`0.0230`** | `0.427` | **`0.766`** | **50 turda `N3` hem korelasyonda hem MAE'de önde** (15 turdaki `0.572` vs `0.244` üstünlüğü tersine döndü) |
| **`SCC`** (`485 / 143`) | `0.418 ± 0.356` | **`0.890 ± 0.053`** | **`0.0251`** | `0.0375` | `0.700` | **`0.931`** | `c0` gerçek LOO `+0.078` iken son tur önizleme `+0.009` üretir (`c1/c2` negatifliğini `−0.009/−0.012` ile yakalar) |

*\*`VASC` için 50. turda `1/20` seed'de 6 merkezin tümünde önizleme değişimi `0.0` olduğundan geçerli korelasyon `19/20` seed üzerinden hesaplanmıştır.*

### 3.3 Nadir Sınıf `DF` (`sınıf 5`: 184 Eğitim / 55 Test Görüntüsü, 50 Tur)

| Tahminci | Geçerli Seed | Tek Koşu Pearson $r$ | Tek Koşu Spearman $\rho$ | MAE | İşaret (`tümü`) | İşaret (`y≠0`) | `20s` $r$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`N1_zero`** | `0/20` | `NaN` (sabit) | `NaN` (sabit) | **`0.0426 ± 0.0260`** | `0.1917 ± 0.1920` | `0.0000 ± 0.0000` | `NaN` |
| **`N2_class_mean`** | `0/20` | `NaN` (sabit) | `NaN` (sabit) | `0.0442 ± 0.0269` | `0.2667 ± 0.2261` | `0.3483 ± 0.2668` | `NaN` |
| **`N3_center_size`** | `20/20` | **`0.5668 ± 0.3064`** | **`0.5243 ± 0.2894`** | `0.0551 ± 0.0212` | **`0.3500 ± 0.2409`** | **`0.4133 ± 0.2730`** | **`0.9264`** |
| **`N4_preview_r1` (Tur 1)** | `0/20`* | `NaN` (`20/20` sıfır) | `NaN` (`20/20` sıfır) | **`0.0426 ± 0.0260`** | `0.1917 ± 0.1920` | `0.0000 ± 0.0000` | `NaN` |
| **Son Tur Önizleme (`N4_preview_r15`, Tur 50)** | `20/20` | `0.1866 ± 0.5211` | `0.1700 ± 0.4669` | `0.0456 ± 0.0280` | `0.3417 ± 0.1785` | `0.3567 ± 0.1791` | `0.6655` |
| *`N3_center_size_l1` (tanısal)* | `20/20` | `0.5668 ± 0.3064` | `0.5243 ± 0.2894` | `0.0453 ± 0.0225` | `0.3500 ± 0.2409` | `0.4133 ± 0.2730` | `0.9264` |
| *`N3_center_size_perclass` (oracle tanısal)* | `20/20` | `0.5668 ± 0.3064` | `0.5243 ± 0.2894` | `0.0428 ± 0.0246` | `0.3500 ± 0.2409` | `0.4133 ± 0.2730` | `0.9264` |

*\*Tur 1'de `DF` önizleme vektörü 20 seed'in tamamında sıfırdır (`0/20`).*

* **Eşleştirilmiş fark (`Tur 50 önizleme − N3_center_size`):** Pearson `Δr = −0.3802 ± 0.5913` (%95 GA `[−0.6464, −0.1324]`, önizleme yalnızca `6/20` seed kazanır, $p = 0.0114$); Spearman `Δρ = −0.3544` ($p = 0.0111$). Ham MAE'de `N3` genel OLS katsayısı (`α = 0.226`) `DF` için büyük kaldığından (`c0` için `+0.1191` tahmin vs `+0.0464` gerçek) önizleme `0.0456` vs `0.0551` ($p = 0.047$) ile daha düşük hata verir; ancak L1 ölçekli `N3` (`0.0453`) ve sıfır tahmincisi `N1_zero` (`0.0426`) bu farkı kapatır.

### 3.4 Nadir Sınıf `VASC` (`sınıf 6`: 201 Eğitim / 52 Test Görüntüsü, 50 Tur)

| Tahminci | Geçerli Seed | Tek Koşu Pearson $r$ | Tek Koşu Spearman $\rho$ | MAE | İşaret (`tümü`) | İşaret (`y≠0`) | `20s` $r$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`N1_zero`** | `0/20` | `NaN` (sabit) | `NaN` (sabit) | `0.0321 ± 0.0080` | `0.3500 ± 0.1965` | `0.0000 ± 0.0000` | `NaN` |
| **`N2_class_mean`** | `0/20` | `NaN` (sabit) | `NaN` (sabit) | `0.0308 ± 0.0060` | `0.5583 ± 0.1920` | **`0.8725 ± 0.1545`** | `NaN` |
| **`N3_center_size`** | `20/20` | **`0.6454 ± 0.2766`** | **`0.6473 ± 0.2578`** | **`0.0230 ± 0.0074`** | **`0.6167 ± 0.1190`** | `0.8333 ± 0.1423` | **`0.7656`** |
| **`N4_preview_r1` (Tur 1)** | `1/20`* | `0.0933 ± 0.0000` | `−0.1391 ± 0.0000` | `0.0322 ± 0.0083` | `0.3500 ± 0.1965` | `0.0000 ± 0.0000` | `−0.2862` |
| **Son Tur Önizleme (`N4_preview_r15`, Tur 50)** | `19/20`* | `0.3162 ± 0.5044` | `0.3174 ± 0.4994` | `0.0298 ± 0.0092` | `0.5500 ± 0.1908` | `0.3217 ± 0.2366` | `0.4266` |
| *`N3_center_size_l1` (tanısal)* | `20/20` | `0.6454 ± 0.2766` | `0.6473 ± 0.2578` | `0.0187 ± 0.0061` | `0.6167 ± 0.1190` | `0.8333 ± 0.1423` | `0.7656` |
| *`N3_center_size_perclass` (oracle tanısal)* | `20/20` | `0.6454 ± 0.2766` | `0.6473 ± 0.2578` | `0.0189 ± 0.0063` | `0.6167 ± 0.1190` | `0.8333 ± 0.1423` | `0.7656` |

*\*Tur 1'de yalnızca `1/20` seed, Tur 50'de ise `19/20` seed sıfırdan farklı varyansa sahiptir.*

* **Eşleştirilmiş fark (`Tur 50 önizleme − N3_center_size`):** Geçerli `19` seed üzerinde Pearson `Δr = −0.3348 ± 0.5085` (%95 GA `[−0.5664, −0.1090]`, önizleme yalnızca `4/19` seed kazanır, $p = 0.0120$) ve Spearman `Δρ = −0.3355` (`5/19` seed, $p = 0.0098$); tüm `20` seed üzerinde `ΔMAE = +0.0068 ± 0.0081` (%95 GA `[+0.0033, +0.0103]`, önizleme yalnızca `5/20` seed kazanır, $p = 0.0017$).

### 3.5 Mekanistik Tanı: Nadir Sınıflarda Sıralama Neden 15 Turdan 50 Tura Tersine Döndü?

20 seed ortalama `c0..c5` vektörleri yan yana incelendiğinde (`rq3_naive.json`), tersine dönüşün iki eşzamanlı mekanizmadan kaynaklandığı kesin olarak görülür:

| Sınıf ve Rejim | Vektör (`[c0, c1, c2, c3, c4, c5]`) | Açıklama |
|---|---|---|
| **`VASC` eğitim payı $p_{k,6}$** | `[0.433, 0.224, 0.318, 0.015, 0.000, 0.010]` | `87, 45, 64, 3, 0, 2` görüntü (`toplam = 201`) |
| **`VASC` 15 tur gerçek LOO** | `[−0.017, +0.164, +0.077, −0.002, −0.007, −0.001]` | Erken eğitimde `c0` çıkınca `VASC` düşmez (`−0.017`); `N3` `c0`'ı 1. sıraya koyduğu için yanılır (`r = 0.244`) |
| **`VASC` 15 tur önizleme** | `[+0.010, +0.070, +0.018, +0.000, +0.001, +0.000]` | 15. turda sınır aktif hareket ederken `c1 > c2 > c0` sırasını yakalar (`r = 0.572`, `20s r = 0.945`) |
| **`VASC` 50 tur gerçek LOO** | **`[+0.046, +0.076, +0.041, +0.001, −0.002, +0.003]`** | **50 turda `c0`'daki 87 `VASC` örneği de öğrenilir (`+0.046`); üç büyük `VASC` merkezi de pozitifleşince `N3` güçlenir (`r = 0.645`)** |
| **`VASC` 50 tur önizleme** | **`[+0.020, +0.002, +0.005, +0.000, −0.001, +0.001]`** | **49. tur ağırlığı $W^{(49)}$ `c1` ve `c2`'nin bilgisini zaten taşıdığı için 50. turda tek adımlık fark sönümlenir (`c1` `7/20`, `c2` `15/20` seed sıfır; `r = 0.316`)** |
| **`DF` eğitim payı $p_{k,5}$** | `[0.527, 0.125, 0.217, 0.109, 0.000, 0.022]` | `97, 23, 40, 20, 0, 4` görüntü (`toplam = 184`) |
| **`DF` 50 tur gerçek LOO** | **`[+0.046, −0.015, +0.018, −0.008, −0.026, −0.003]`** | 15 turda öğrenilmeyen `DF` (`recall 0.028`), 50 turda (`0.156`) en çok `DF` tutan `c0` ve `c2`'de pozitif LOO üretir (`N3 r = 0.567`, `20s r = 0.926`) |
| **`DF` 50 tur önizleme** | **`[+0.019, −0.024, +0.021, +0.016, −0.002, +0.001]`** | `55` test görüntüsünde (`1` görüntü `= 0.0182`) tek turluk değişim seed gürültüsüne (`c0 std = 0.062`) boğulur (`r = 0.187`) |

Özetle: (1) **50 turda yakınsama gerçekleştiğinde** gerçek nadir sınıf LOO maliyetleri (`c0, c1, c2` pozitif, `c3, c4, c5 ≈ 0`; bu desen yalnızca `VASC` için geçerlidir, `DF`'de `c1 = −0.0155` ve `c4 = −0.0264`) merkezlerin sınıf bazlı veri paylarıyla (`N3`) uyumlu hale gelir; (2) buna karşılık **son turdaki tek adımlık önizleme**, paylaşılan küresel başlangıç ağırlığı $W^{(49)}$ önceki 49 turun nadir sınıf bilgisini zaten içerdiği için `52–55` görüntülük küçük test kümelerinde karar sınırını nadiren (`0–1` görüntü) aşabilir (yine de 50. turda tek seed önizleme girdileri `DF` ve `VASC`'ta `7` görüntüye kadar çıkar; `≥ 2` görüntülük girdi sayısı `DF`'de `39/120`, `VASC`'ta `11/120`).

---

## 4. Tur Bazlı Önizleme Seyri (`round_trajectory.csv`, Tur 1 → 50)

50 turluk koşunun her turunda (`t = 1..50`) o turdaki önizleme `preview[:, t-1]` ile 50. tur sonundaki kesin LOO yeniden eğitim hedefi `retrain` karşılaştırılmıştır:

| Tur | `all_48` Tek Koşu $r$ | `all_48` MAE | `all_48` `20s` $r$ | `DF` Geçerli Seed | `DF` Tek Koşu $r$ (`20s` $r$) | `VASC` Geçerli Seed | `VASC` Tek Koşu $r$ (`20s` $r$) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | `0.558 ± 0.116` | `0.0612` | `0.743` | `0/20` | `NaN` (`NaN`) | `1/20` | `0.093 ± 0.000` (`−0.286`) |
| **2** | `0.713 ± 0.090` | `0.0532` | `0.901` | `0/20` | `NaN` (`NaN`) | `6/20` | `0.411 ± 0.415` (`+0.460`) |
| **3** | **`0.746 ± 0.062`** | **`0.0511`** | `0.933` | `0/20` | `NaN` (`NaN`) | `20/20` | `0.509 ± 0.431` (`+0.941`) |
| **5** | `0.651 ± 0.127` | `0.0566` | `0.916` | `1/20` | `−0.269 ± 0.000` (`−0.018`) | `20/20` | `0.303 ± 0.459` (`+0.856`) |
| **10** | `0.667 ± 0.115` | `0.0549` | `0.888` | `15/20` | `−0.108 ± 0.464` (`−0.131`) | `20/20` | `0.200 ± 0.463` (`+0.357`) |
| **15** | `0.682 ± 0.124` | `0.0548` | `0.903` | `18/20` | `+0.072 ± 0.448` (`−0.221`) | `20/20` | `0.399 ± 0.509` (`+0.875`) |
| **16** | `0.667 ± 0.109` | `0.0545` | `0.878` | `19/20` | `−0.038 ± 0.436` (`−0.000`) | `20/20` | **`0.559 ± 0.248`** (`+0.758`) |
| **20** | `0.675 ± 0.152` | `0.0552` | `0.920` | `19/20` | `+0.229 ± 0.481` (`+0.675`) | `20/20` | `0.275 ± 0.421` (`+0.957`) |
| **25** | `0.695 ± 0.113` | `0.0540` | `0.924` | `20/20` | `+0.151 ± 0.474` (`+0.588`) | `20/20` | `0.260 ± 0.502` (`+0.536`) |
| **30** | `0.646 ± 0.142` | `0.0555` | `0.895` | `20/20` | `+0.383 ± 0.389` (`+0.607`) | `20/20` | `0.342 ± 0.425` (`+0.579`) |
| **35** | `0.679 ± 0.122` | `0.0545` | `0.921` | `20/20` | `+0.286 ± 0.448` (`+0.690`) | `20/20` | `0.252 ± 0.543` (`+0.492`) |
| **40** | `0.721 ± 0.121` | `0.0536` | `0.930` | `20/20` | `+0.267 ± 0.436` (`+0.745`) | `19/20` | `0.362 ± 0.405` (`+0.486`) |
| **45** | `0.719 ± 0.114` | `0.0528` | `0.937` | `20/20` | **`+0.392 ± 0.352`** (`+0.745`) | `18/20` | `0.228 ± 0.529` (`+0.546`) |
| **50** | **`0.713 ± 0.153`** | **`0.0533`** | **`0.943`** | `20/20` | `+0.187 ± 0.521` (`+0.666`) | `19/20` | `0.316 ± 0.504` (`+0.427`) |

* **Genel (`all_48`) kararlılığı:** 1. turdan 2.–3. tura geçildiğinde `MEL`, `BCC` ve `AK` karar sınırlarının oluşmasıyla tek koşu korelasyonu hızla `0.71–0.75` bandına çıkar ve 50. tura kadar `0.619–0.721` aralığında seyreder (`6` turda `0.65`'in altına iner: Tur 13, 22, 30, 34, 36, 44) (`20s` ortalama korelasyonu 50. turda **`0.943`** ile en yüksek düzeylerindedir).
* **Nadir sınıfların zamansal penceresi:** `VASC` tek turluk önizleme korelasyonu, `VASC` karar sınırının aktif olarak şekillendiği ara turlarda zirve yapar (Tur 16: **`0.559 ± 0.248`**), model yakınsadıkça tek turluk güncelleme farkları küçüldüğü için son turlarda `~0.32`'ye iner. `DF` ise ilk 4 tur tamamen sıfır kaldıktan ve 15. tura kadar gürültü ürettikten sonra ancak 20. turdan itibaren pozitif korelasyon verir (Tur 32 zirvesi `0.445 ± 0.308`, Tur 45 `0.392 ± 0.352`, Tur 50 `0.187 ± 0.521`), fakat hiçbir turda `N3_center_size`'ın `0.567` düzeyine ulaşamaz.

---

## 5. Erken Eğitim Rejimi (15 Tur) → Ana Rejim (50 Tur) Özet Karşılaştırma Tablosu

Önceki aşamada üretilen 15 turluk erken eğitim rejimi sayıları (`results/rq3_preview_vs_retrain_r15.npz`, `results/rq3_naive/`) ile 50 turluk ana rejim sonuçlarının (`results/rq3_preview_vs_retrain.npz`, `results/r50/rq3/`) birebir özeti:

| Kapsam ve Ölçüt | Erken Eğitim Rejimi (`15 Tur`) | **Ana Rejim (`50 Tur`)** | Yorum |
|---|---|---|---|
| `all_48` — Önizleme tek koşu Pearson $r$ | `0.684 ± 0.141` | **`0.713 ± 0.153`** | Genel tek koşu korelasyonu güçlendi |
| `all_48` — `N3_center_size` tek koşu Pearson $r$ | `0.549 ± 0.067` | **`0.615 ± 0.071`** | Önizleme her iki rejimde de `N3`'ü anlamlı geçer (`p < 0.01`) |
| `all_48` — `20s` ortalama Pearson $r$ (Önizleme vs `N3`) | `0.903` vs `0.669` | **`0.943` vs `0.734`** | 20 seed ortalamasında `+0.209` korelasyon farkı |
| `all_48` — MAE (Önizleme vs `N3_center_size`) | `0.0590` vs `0.0698` | **`0.0533` vs `0.0577`** | Her iki rejimde de önizleme MAE'si daha düşük (15 turda `19/20`, 50 turda `18/20` seed) |
| `DF` (`sınıf 5`) — Tek koşu Pearson $r$ (Önizleme vs `N3`) | `0.043` vs `0.303` | **`0.187` vs `0.567`** | 50 turda `DF` öğrenilince `N3` korelasyonu güçlü biçimde öne geçer |
| `DF` (`sınıf 5`) — MAE (Önizleme vs `N3` / `N1_zero`) | `0.0242` vs `0.0446` / `0.0209` | **`0.0456` vs `0.0551` / `0.0426`** | Sıfır tahmincisi `N1` en düşük MAE'de kalır |
| **`VASC` (`sınıf 6`) — Tek koşu Pearson $r$ (Önizleme vs `N3`)** | **`0.572` vs `0.244`** *(önizleme önde)* | **`0.316` vs `0.645`** *(`N3` önde)* | **Ana yön değişimi: 50 turda `VASC`'ta `N3` öne geçer** |
| **`VASC` (`sınıf 6`) — MAE (Önizleme vs `N3`)** | **`0.0540` vs `0.0633`** *(önizleme önde)* | **`0.0298` vs `0.0230`** *(`N3` önde)* | **50 turda `N3` MAE'de de anlamlı biçimde daha düşük (`p = 0.0017`)** |

---

## 6. Yeniden Üretme Komutları

```bash
# 1) 50 tur önizleme vs. 64 koalisyon LOO yeniden eğitim dizisini üretir (features/ ve 50 tur reference/ gerekir)
python rq3_preview_vs_retrain.py --rounds 50

# 2) Tek koşu, 20-seed ve merkez bazlı korelasyon özetini hesaplar
python rq3_correlation.py

# 3) N1–N4 naif tahminciler kıyaslamasını ve 1..50 tur yörüngesini üretir
python scripts/rq3_naive.py --outdir results/r50/rq3/naive
```
