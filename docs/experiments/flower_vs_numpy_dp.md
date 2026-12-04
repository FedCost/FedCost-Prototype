> **Kaynak:** helper raporu, 3–4 Aralık 2026. **Tur rejimi:** erken eğitim rejimi (15 tur); açıklama tur sayısından bağımsız. Ham çıktılar `results/` altında (git dışı).

# Flower (`fedcost_flwr`) vs Pure-NumPy (`engine.py`) Karşılaştırması ve DP-SGD Alt-Örnekleme Analizi (Görev P1)

Bu rapor yalnızca okuma amaçlı kod ve log incelemesine dayanmaktadır; hiçbir mevcut dosya değiştirilmemiştir.

---

## Bölüm A — Flower (`runs/flwr_*`) ile Pure-NumPy (`engine.py`) Koşularının Karşılaştırması

### A.1 Mevcut Koşu Çiftleri ve Son Tur (`round_14.json`, `R = 15`) Metrikleri

`runs/` dizininde toplam **4 adet** Flower koşusu bulunmaktadır (`flwr_fedavg_atk0_s0`, `flwr_fedavg_atkNone_s0`, `flwr_trimmed_atkNone_s0`, `flwr_krum_atkNone_s0`). Dördü de gerçek `Fed-ISIC2019` öznitelikleri (`features/`, eğitim boyutları `[9930, 3163, 2691, 1807, 655, 351]`, test toplamı `4650`), `seed = 0`, `dp_eps = None` ve **`rounds = 15`** (`round_0.json`..`round_14.json`) ile koşulmuştur.

Her Flower koşusunun aynı `(agg, attack, seed=0, rounds=15)` ayarındaki pure-NumPy karşılıkları hem erken tekil koşularda (`runs/{agg}_atk{atk}_s0`) hem de 20-seed tarama koşularında (`runs/sweep_{agg}_atk{atk}_s0`) **bit düzeyinde birbirinin aynısıdır** (`max |Δ| = 0.0`). Buna karşılık **Flower koşuları ile pure-NumPy koşuları özdeş değildir**:

#### Özet Dengeli Doğruluk (`balanced_acc`, Tur 14 / Son Tur)

| Koşu Çifti (`agg`, `attack`, `seed=0`, `R=15`) | Flower (`runs/flwr_*`) | NumPy (`runs/{agg}_*` == `runs/sweep_*`) | Fark (`Flower − NumPy`) |
|---|---:|---:|---:|
| **`fedavg`, `attack=0`** (`flwr_fedavg_atk0_s0` vs `fedavg_atk0_s0`) | `0.165393` (`0.165`) | `0.161893` (`0.162`) | `+0.003500` (`+0.35 pp`) |
| **`fedavg`, `attack=None`** (`flwr_fedavg_atkNone_s0` vs `fedavg_atkNone_s0`) | `0.369663` (`0.370`) | `0.369835` (`0.370`) | `-0.000172` (`-0.02 pp`) |
| **`trimmed`, `attack=None`** (`flwr_trimmed_atkNone_s0` vs `trimmed_atkNone_s0`) | `0.248229` (`0.248`) | `0.279265` (`0.279`) | `-0.031036` (`-3.10 pp`) |
| **`krum`, `attack=None`** (`flwr_krum_atkNone_s0` vs `krum_atkNone_s0`) | `0.145121` (`0.145`) | `0.151749` (`0.152`) | `-0.006628` (`-0.66 pp`) |

#### Sınıf Bazlı Recall (`global_class_recall`, Tur 14 / Son Tur)

| Koşu | Bal. Acc | MEL (0) | NV (1) | BCC (2) | AK (3) | BKL (4) | DF (5) | VASC (6) | SCC (7) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `flwr_fedavg_atk0_s0` | `0.165393` | `0.011723` | `0.376896` | `0.001484` | `0.025806` | `0.420168` | `0.254545` | `0.134615` | `0.097902` |
| `fedavg_atk0_s0` | `0.161893` | `0.045721` | `0.254237` | `0.000000` | `0.025806` | `0.355042` | `0.381818` | `0.211538` | `0.020979` |
| **Δ (`flwr − numpy`)** | **`+0.003500`** | `-0.033998` | `+0.122658` | `+0.001484` | `+0.000000` | `+0.065126` | `-0.127273` | `-0.076923` | `+0.076923` |
| `flwr_fedavg_atkNone_s0` | `0.369663` | `0.451348` | `0.933541` | `0.611276` | `0.180645` | `0.302521` | `0.018182` | `0.403846` | `0.055944` |
| `fedavg_atkNone_s0` | `0.369835` | `0.491208` | `0.899197` | `0.744807` | `0.129032` | `0.271008` | `0.054545` | `0.326923` | `0.041958` |
| **Δ (`flwr − numpy`)** | **`-0.000172`** | `-0.039859` | `+0.034344` | `-0.133531` | `+0.051613` | `+0.031513` | `-0.036364` | `+0.076923` | `+0.013986` |
| `flwr_trimmed_atkNone_s0` | `0.248229` | `0.283705` | `0.969670` | `0.179525` | `0.000000` | `0.346639` | `0.000000` | `0.192308` | `0.013986` |
| `trimmed_atkNone_s0` | `0.279265` | `0.451348` | `0.931757` | `0.320475` | `0.000000` | `0.338235` | `0.000000` | `0.192308` | `0.000000` |
| **Δ (`flwr − numpy`)** | **`-0.031036`** | `-0.167644` | `+0.037913` | `-0.140950` | `+0.000000` | `+0.008403` | `+0.000000` | `+0.000000` | `+0.013986` |
| `flwr_krum_atkNone_s0` | `0.145121` | `0.128957` | `0.985281` | `0.034125` | `0.000000` | `0.012605` | `0.000000` | `0.000000` | `0.000000` |
| `krum_atkNone_s0` | `0.151749` | `0.178195` | `0.977698` | `0.037092` | `0.000000` | `0.021008` | `0.000000` | `0.000000` | `0.000000` |
| **Δ (`flwr − numpy`)** | **`-0.006628`** | `-0.049238` | `+0.007583` | `-0.002967` | `+0.000000` | `-0.008403` | `+0.000000` | `+0.000000` | `+0.000000` |

*Not:* Tüm çiftlerde nitel savunma davranışı korunmaktadır: `trimmed_atkNone_s0` ve `flwr_trimmed_atkNone_s0` koşularının ikisinde de `c0` dışlanmaktadır (`excluded=True`; budanan koordinat oranı sırasıyla `0.64` ve `0.66`), `krum_atkNone_s0` ve `flwr_krum_atkNone_s0` koşularının ikisinde de yalnızca `c5` seçilmektedir (`excluded=False`). Metrik farkları 20-seed mini-yığın (minibatch) varyansı aralığındadır (`reports/dp_and_attack_sweep_report.md:55-61`: FedAvg `0.38±0.01`, Trimmed `0.26±0.02`, Krum `0.15±0.00`).

---

### A.2 Farkın Kök Nedeni ve Tüm Aday Etkenlerin Kod Üzerinden Doğrulanması

Salt okunur bellekte yapılan doğrulama testinde, `engine.py` içindeki yalnızca RNG ilklendirmesi Flower'daki `np.random.default_rng([seed, t + 1, cid])` şemasıyla değiştirildiğinde, **dört `runs/flwr_*` koşusunun tamamında 15 turun her birindeki `global_class_recall` değerleri (`max |Δ| = 0.000e+00`) ve diske yazılan tüm `updates/r14_c{0..5}.npy` ağırlık matrisleri (`max |Δ| = 0.000e+00`) bit düzeyinde birebir yeniden üretilmiştir.**

Dolayısıyla mevcut `runs/flwr_*` ile `runs/{agg}_atk{atk}_s0` arasındaki farkın **%100'ü tek bir nedenden (RNG akışı şeması)** kaynaklanmaktadır. Tüm aday etkenlerin satır referanslı dökümü aşağıdadır:

1. **İstemci ve Tur Başına RNG Akışı (FARKIN TEK AKTİF NEDENİ — %100 açıklama):**
   - **Pure-NumPy (`engine.py:199`, `231`, `233`, `235`, `238`):** `engine.run` başında tek bir paylaşımlı üreteç oluşturulur (`rng = np.random.default_rng(seed)`, `engine.py:199`) ve aynı `rng` nesnesi tüm turlar (`for t in range(rounds):`, `engine.py:231`) ve tüm aktif merkezler (`for k in active:`, `engine.py:233`) boyunca ardışık olarak `local_train(..., rng=rng)` çağrılarına aktarılır (`engine.py:235, 238`). Her merkez `local_train` içinde epoch başına `rng.permutation(len(X))` (`engine.py:66` veya DP açıkken `engine.py:83` ve `engine.py:103-104`) çağırarak bu tek akışı ilerletir.
   - **Flower (`fedcost_flwr/client_app.py:31, 42` ve `fedcost_flwr/strategy.py:31`):** İstemci süreçleri dağıtık/sanal düğümlerde çalıştığından paylaşımlı bir `Generator` nesnesi taşınamaz; bunun yerine her `(seed, server-round, cid)` üçlüsü için bağımsız bir `SeedSequence` akışı açılır: `rng = np.random.default_rng([seed, rnd, cid])` (`fedcost_flwr/client_app.py:42`). Burada `rnd = int(cfg["server-round"])` (`fedcost_flwr/client_app.py:31`), `FedCostStrategy.configure_train` (`fedcost_flwr/strategy.py:31`) içinden çağrılan `FedAvg.configure_train` tarafından **1-indeksli** (`1..rounds`) olarak mesaja eklenir.
   - **Sonuç:** Daha ilk turun ilk merkezinde (`t=0`, `cid=0`) dahi `np.random.default_rng(0)` ile `np.random.default_rng([0, 1, 0])` farklı `PCG64` akışları üretir; mini-yığın karıştırma sıraları (`engine.py:66`) ayrışır (`round_0` `c0` güncelleme normu: NumPy `1.543514`, Flower `1.547034`).

2. **Varsayılan Tur Sayısı (`rounds`) Uyuşmazlığı (Komut satırı varsayılanlarında potansiyel fark; mevcut `runs/` çiftlerinde etkisiz):**
   - `engine.py:192` (`def run(..., rounds=30, ...)`) ve `engine.py:279` (`--rounds`, `default=30`) varsayılan olarak **30 tur** koşar.
   - Buna karşılık `pyproject.toml:24` (`rounds = 15`), `scripts/flwr_run.sh:6` (`ROUNDS=${2:-15}`), `fedcost_flwr/client_app.py:35` (`cfg.get("rounds", 15)`) ve `scripts/sweep.py:60` (`default=15`) varsayılan olarak **15 tur** kullanır.
   - Mevcut `runs/flwr_*` ve karşılaştırılan `runs/{agg}_atk{atk}_s0` / `runs/sweep_{agg}_atk{atk}_s0` koşularının tamamı açıkça **15 tur** (`round_0`..`round_14`) olarak üretildiği için karşılaştırılan sayılarda tur sayısı farkı yoktur; ancak `--rounds` verilmeden `python engine.py` çağrılırsa 30'a karşı 15 tur farkı oluşur (ör. `runs/engine_fedavg_atkNone_s1` 30 turludur).

3. **İstemci Sırası (`client order`) — Özdeş (Fark yaratmıyor):**
   - `engine.py:206, 233, 242` merkezleri `[0, 1, 2, 3, 4, 5]` sırasında işler.
   - Flower'da istemci yanıtları (`replies`) eşzamansız gelse de `fedcost_flwr/strategy.py:42` birleştirme öncesinde yanıtları açıkça merkez kimliğine göre sıralar: `ok.sort(key=lambda m: int(m.content["metrics"]["client-id"]))`. Böylece `AGG[self.agg](ups, sizes)` çağrısına (`fedcost_flwr/strategy.py:49`) giden sıra `[0, 1, 2, 3, 4, 5]` ile birebir aynıdır; kayan nokta toplama sırası ve `argsort`/`argmin` eşitlik bozma (tie-breaking) davranışı değişmez.

4. **Merkez Boyutları ve Ağırlıklar (`sizes / weights`) — Özdeş (Fark yaratmıyor):**
   - `engine.py:222, 242` eğitim kümesi uzunluklarını `sizes = [len(d[1]) for d in data]` (`[9930, 3163, 2691, 1807, 655, 351]`) olarak hesaplar ve `agg_fedavg` (`engine.py:126-127`) `w = np.array(sizes, float) / sum(sizes)` ağırlıklarını kullanır.
   - `fedcost_flwr/client_app.py:53` her merkezde `"num-examples": len(y)` gönderir; `fedcost_flwr/strategy.py:45, 49` sıralanmış yanıtlardan aynı `[9930, 3163, 2691, 1807, 655, 351]` listesini çıkarıp doğrudan `engine.AGG[self.agg](ups, sizes)` fonksiyonuna verir. *(Not: 10 Ekim tarihli erken koşular olan `flwr_{fedavg,trimmed,krum}_atkNone_s0` ve `{fedavg,trimmed,krum}_atk*_s0` kayıtlarında `run_meta`'ya `client_sizes` alanı henüz eklenmemiş olduğu için JSON `meta` sözlüğünde görünmez; ancak ağırlıklandırma ve kullanılan veri kümesi birebir aynıdır.)*

5. **`float32` / `float64` Dönüşümleri — Özdeş (Fark yaratmıyor):**
   - Diskteki öznitelikler `X` `float32` olarak saklanır (`contract.py:19`).
   - Başlangıç ağırlıkları hem `engine.py:230` hem `fedcost_flwr/server_app.py:29` içinde `np.zeros((FEAT_DIM + 1, N_CLASSES))` ile **`float64`** olarak oluşturulur. `local_train` içinde `X[b] @ W[:-1]` çarpımı (`engine.py:69, 88`) `float64` hassasiyetine yükselir.
   - Flower'ın `ArrayRecord.from_numpy_ndarrays([W])` / `.to_numpy_ndarrays()[0]` serileştirmesi (`fedcost_flwr/server_app.py:33`, `fedcost_flwr/client_app.py:37, 60, 70`, `fedcost_flwr/strategy.py:30, 44, 64`) `flwr==1.39.0` altında `float64` dizilerini `float32`'ye düşürmeden bit-birebir `float64` olarak korur.
   - `W.astype(np.float32)` dönüşümü yalnızca `contract.save_update` (`contract.py:40`, çağrıldığı yerler `engine.py:241` ve `fedcost_flwr/strategy.py:48`) ile konsol önizlemesi için diske `updates/r{t}_c{k}.npy` yazılırken yapılır; ne `engine.py` ne de `FedCostStrategy` eğitim sırasında bu `float32` dosyalarını geri okur.

6. **Global Test Değerlendirmesi — Özdeş (Fark yaratmıyor):**
   - `engine.py:221, 270` tüm test verisini `Xg, yg` olarak birleştirip `class_recall` (`engine.py:119-122`) hesaplar.
   - `fedcost_flwr/client_app.py:72-76` her merkezde `predict(W, Xt)` ile sınıf bazlı tam sayı `correct` ve `count` vektörlerini döndürür; `fedcost_flwr/strategy.py:70-73` bunları toplayıp `correct / count` böler. `predict` satır bazında bağımsız olduğundan iki hesaplama tam olarak aynı sonucu üretir.

---

## Bölüm B — DP-SGD Mini-Yığın Örneklemesi vs. RDP Muhasebesi (Poisson Varsayımı)

### B.1 Kod Üzerinden Doğrulama (`file:line`)

Kod incelemesi, eğitim döngüsündeki örnekleme şeması ile gizlilik muhasebecisinin (privacy accountant) varsaydığı örnekleme şeması arasındaki uyumsuzluğu doğrulamaktadır:

1. **RDP Muhasebecisi Poisson Alt-Örnekleme Varsayar (`engine.py:20-52`):**
   - `rdp_subsampled_gaussian(q, sigma, alpha)` (`engine.py:20-30`), Mironov, Talwar ve Zhang (2019) makalesindeki **Poisson alt-örneklemeli Gauss mekanizmasının** tam Rényi DP formülünü uygular (`engine.py:25-29`: binom karışım terimleri $\binom{\alpha}{k}(1-q)^{\alpha-k}q^k \exp(k(k-1)/(2\sigma^2))$). Bu formül, her adımda veri kümesindeki her kaydın diğerlerinden bağımsız olarak $\text{Bernoulli}(q)$ olasılığıyla seçildiğini varsayar.
   - `eps_from_sigma(q, sigma, steps, delta)` (`engine.py:33-37`), `steps` adet bağımsız Poisson alt-örneklemeli adımı doğrusal RDP bileşimiyle toplar (`engine.py:35`) ve Balle vd. (2020) dönüşümüyle $(\varepsilon, \delta)$-DP'ye çevirir (`engine.py:36-37`).
   - `solve_noise_multiplier` (`engine.py:40-52`), örnekleme oranını `q = min(1.0, bs / max(int(n_samples), 1))` (`engine.py:47`) ve toplam adım sayısını `steps = max(1, int(rounds) * int(epochs) * int(np.ceil(n_samples / bs)))` (`engine.py:48`) alıp hedef `target_eps` için `sigma` değerini çözer (`engine.py:52`).

2. **`engine.local_train` İadeli Olmayan Epoch Karıştırması (`rng.permutation`) ve Değişken Son Yığın Paydası Kullanır (`engine.py:82-104`):**
   - DP dalında (`engine.py:82-85`), her epoch başında `idx = rng.permutation(len(X))` (`engine.py:83`) ile tüm eğitim dizinleri iadesiz karıştırılır ve `for i in range(0, len(X), bs): b = idx[i:i + bs]` (`engine.py:84-85`) ile sabit `bs = 128` uzunluğunda ardışık dilimlere bölünür (son dilim $N_k \bmod 128$ boyutundadır).
   - Ayrıca kırpılmış gradyan toplamı ve eklenen Gauss gürültüsü sabit beklenen yığın boyutu $q N_k$ yerine gerçekleşen dilim uzunluğu `len(b)`'ye bölünür (`engine.py:99-100`: `gW = (Xb.T @ Ec) / len(b)`, `gb = Ec.sum(0) / len(b)`; `engine.py:102`: `std = dp_sigma * dp_clip / len(b)`).
   - Sabit boyutlu epoch karıştırması (shuffle-then-slice) altında yığınlar birbirinden bağımsız değildir (bir kaydın ilk yığında yer almaması sonraki yığınlarda yer alma olasılığını artırır). Literatürde (ör. Chua vd., 2024) gösterildiği üzere, Poisson RDP muhasebesi sabit yığınlı karıştırmaya uygulandığında gerçek $(\varepsilon, \delta)$ bütçesini olduğundan düşük tahmin edebilir; bu nedenle raporlanan $\varepsilon \in \{8, 3\}$ değerleri katı (strict) üst sınır değil, Poisson alt-örnekleme varsayımı altındaki **nominal** gizlilik bütçeleridir (`reports/dp_and_attack_sweep_report.md:82-83`).

---

### B.2 Tez İçin Önerilen Tam Metin (Nominal $\varepsilon$ İfadesi)

Tezin **Yöntem (DP-SGD kurulumu)** veya **Sınırlar (`docs/thesis/tez_sinirlar.md` formatına uyumlu)** bölümüne doğrudan eklenebilecek metin önerisi:

> **Diferansiyel gizlilik muhasebesi ve nominal $\varepsilon$ bütçesi.** Kayıt düzeyindeki DP-SGD deneylerinde merkez başına gürültü çarpanı $\sigma_k$, Mironov vd. (2019) ve Balle vd. (2020) tarafından tanımlanan alt-örneklemeli Gauss Rényi Diferansiyel Gizlilik (RDP) muhasebecisi kullanılarak, her eğitim kaydının her adımda $q_k = \min(1, B / N_k)$ olasılığıyla bağımsız olarak seçildiği *Poisson alt-örnekleme* varsayımı altında kalibre edilmiştir ($\delta = 10^{-5}$, kırpma eşiği $C = 10.0$). Buna karşılık yerel eğitim döngüsü (`engine.local_train`), standart derin öğrenme uygulamalarıyla uyumlu biçimde her epoch başında yerel veriyi iadesiz karıştırarak (`rng.permutation`) $B = 128$ boyutlu ardışık mini-yığınlara bölmektedir. İadesiz karıştırma ile bağımsız Poisson alt-örnekleme arasındaki gizlilik farkı nedeniyle (Chua vd., 2024), çalışmada bildirilen $\varepsilon \in \{8, 3\}$ değerleri kesin (sertifikalı) $(\varepsilon, \delta)$-DP üst sınırları olarak değil, standart Poisson alt-örnekleme varsayımı altındaki **nominal gizlilik bütçeleri** olarak yorumlanmalıdır.

*(İngilizce özet/tablo altı dipnotu gerekirse tek cümlelik karşılığı:)*
> *"Reported privacy budgets $\varepsilon \in \{8, 3\}$ ($\delta = 10^{-5}$) are nominal values calibrated under the standard Poisson-subsampled Gaussian RDP accountant (Mironov et al., 2019; Balle et al., 2020), whereas local training uses standard per-epoch random shuffling (`rng.permutation`) with fixed-size minibatches."*

---

### B.3 Gerçek Poisson Alt-Örneklemeye Geçişin Maliyet Tahmini (Uygulanmamıştır)

1. **Gerekli Kod Değişikliği (~14–20 satır):**
   - **`engine.py` (`local_train`, satır `82-106` — yaklaşık 10–12 satır değişiklik):**
     - `q = min(1.0, bs / max(len(X), 1))`, sabit beklenen yığın boyutu `expected_bs = q * len(X)` (`= min(float(bs), float(len(X)))`) ve tur içi adım sayısı `n_steps = int(epochs) * int(np.ceil(len(X) / bs))` (`solve_noise_multiplier` `engine.py:47-48` ile birebir aynı adım sayısı) tanımlanır.
     - İki katmanlı `epochs` / `rng.permutation` döngüsü (`engine.py:82-85`) kaldırılarak `for _ in range(n_steps): b = np.flatnonzero(rng.random(len(X)) < q)` döngüsüne geçilir.
     - Komşuluk (ekleme/çıkarma) duyarlılığının tam olarak `dp_clip / expected_bs` kalması ve boş yığın (`len(b) == 0`) durumunda sıfıra bölme hatası oluşmaması için hem kırpılmış gradyan toplamı (`engine.py:99-100`) hem de Gauss gürültüsü standart sapması (`engine.py:102`: `std = dp_sigma * dp_clip / expected_bs`) gerçekleşen `len(b)` yerine sabit `expected_bs`'ye bölünür; `len(b) == 0` olduğunda gradyan toplamı sıfır alınıp yalnızca Gauss gürültüsü + `l2` terimi uygulanır.
   - **`tests/test_engine.py` (yaklaşık 6–8 satır yeni test):** Mevcut `test_dp_vectorized_clipping_matches_naive_per_sample_loop` (`tests/test_engine.py:139-176`) `bs = len(X) = 16` (`q = 1.0`) kullandığından kırılmaz; ek olarak Poisson yığın boyutunun $\text{Binomial}(N, q)$ dağıldığını ve boş yığın (`len(b) == 0`) güvenliğini doğrulayan kısa bir birim testi eklenir.
   - **`fedcost_flwr/` ve `scripts/sweep.py` (0 satır):** İkisi de doğrudan `engine.local_train` ve `engine.solve_noise_multiplier` fonksiyonlarını çağırdığı için değişiklik gerektirmez.

2. **Yeniden Koşulması Gerekecek Deneyler ve Güncellenecek Çıktılar:**
   - **Yalnızca DP-aktif koşular etkilenir** (`dp_eps = None` / `inf` koşuları `engine.py:64-75` erken dalından geçtiği için bit-birebir aynı kalır).
   - `runs/` altında yenilenecek koşular: **120 DP koşusu** (`sweep_{fedavg,trimmed,krum}_atkNone_dp{8,3}_s{0..19}` = `3 kural × 2 epsilon × 20 seed`).
   - `scripts/sweep.py` tek komutta eşleştirilmiş `inf` tabanını da birlikte koşturduğundan (`python scripts/sweep.py --no-attack-only --dp-eps inf 8 3 --seeds 20 --rounds 15 --out results/dp_20seeds`), toplam **180 koşuluk** tek tarama komutu çalıştırılır (CPU üzerinde önceki zaman damgalarına göre **~4.5–5 dakika** sürer).
   - Yenilenecek çıktı ve rapor dosyaları: `results/dp_20seeds/sweep_summary.csv`, `results/dp_20seeds/sweep_raw.npz`, `results/sweep_dp_20seeds.txt` ve `reports/dp_and_attack_sweep_report.md` Bölüm 2 (Tablo 2.1, Tablo 2.2 ve Bölüm 2.3–2.4).
   - **Etkilenmeyen koşular (yeniden koşulmaz):** Etiket çevirme taraması (`results/attacks_c0_c3/`, 300 koşu), canlı demo doğrulaması (`results/demo_check/`), karar ömrü / gölge mod deneyleri (`results/lifecycle/`, 160 koşu), operatör kuralı, temel çizgiler (`baselines`), `bootstrap` analizleri ve mevcut DP'siz `runs/flwr_*` koşuları.
