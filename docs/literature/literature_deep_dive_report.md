# FedCost — Umut'un Literatür Boşlukları Denetimi ve 5 Kritik Makale Tam Metin Sentezi

> **Bağlam:** Drive'daki `Literatür Tablosu` (`Araştırma Boşlukları` + `Literatür` sekmeleri), `FedCost Akademik ve Sektörel Konumlandırma (5.11 / 22 Kasım güncellemesi)`, `Ek: Yeni Veri Geldiğinde Kararlar`, `FedCost Prototipi: Durum`, `Consensus Taraması Yönergesi`, repo kodları (`engine.py`, `preview.py`, `reference/`) ve `.claude/SESSION_HISTORY.md` bütünleşik olarak incelendi. Seçilen 5 makalenin açık erişim tam metin PDF'leri indirilip **OpenCode (`opencode/deepseek-v4.1-flash-free`)** ajanlarına okutuldu.

---

## 1. Neden Bu 5 Makale Seçildi? (12 Kayıttan Eleme)

`Literatür Tablosu → Araştırma Boşlukları` sekmesinde **`Umut Kızıltoprak`** tarafından eklenen **12 kaydın tamamı** şu an `Tam metinden doğrulandı mı?: Hayır (yalnızca özet)` durumundaydı. Bunlar arasından yalnızca "motivasyon / genel derleme" olan 7 makaleyi (*Mohammadi 2026*, *Kang 2026*, *Fed-ARDP 2026*, *Dwivedi 2026*, *Li 2026*, *Mohammed 2026*, *Smestad & Li 2023*) ikinci plana alıp, **FedCost'un yenilik iddiasını, deney tasarımını ve tehdit modelini doğrudan değiştirebilecek 5 çekirdek makaleyi** tam metin okuma için seçtik:

| # | Makale | Neden Tam Metin Okumak Şarttı? | Tam Rapor (OpenCode) |
|---|---|---|---|
| **1** | **FedC²I** (Tan ve ark., arXiv:2410.03315v2) | **En yüksek örtüşme tehdidi + RQ3 baseline.** Birleştirme öncesi sınıf bazlı LOO yapıyor; `preview.py` ile farkı netleştirilmeliydi. | `01_FedC2I.md` |
| **2** | **Qi, Wang, Huang** (AAAI 2024) | **Ana bilimsel sorunun dayanağı.** DP gürültüsünün robust birleştiricileri bozduğu hipotezi buradan geliyor; iyi niyetli dışlama ölçümü var mı kontrol edilmeliydi. | `02_Qi_AAAI2024.md` |
| **3** | **DP-BREM** (Gu, Li, Xiong, arXiv:2306.12608v4 / USENIX Sec. '25) | **En güçlü karşı-argüman & DP konumu ekseni.** Sunucu tarafı DP gürültüsü robustluğu nasıl koruyor, FedCost'un mevcut Opacus planını nasıl vuruyor? | `03_DP_BREM.md` |
| **4** | **Naseri, Hayes, De Cristofaro** (NDSS 2022) | **Öneri motorunun & LDP/CDP kıyasının en yakın komşusu.** LDP vs CDP etkileşimi, opt-out riski ve küçük `n` uyarısı. | `04_Naseri_NDSS2022.md` |
| **5** | **PoisonedFL** (Xie, Fang, Gong, CVPR 2025) | **RQ4b karar tazeliği / yeniden kabul tehdit modeli.** Çok turlu tutarlı saldırı, `Ek: Yeni Veri Geldiğinde Kararlar`'daki `K`-tur kalıcılık kuralını nasıl etkiliyor? | `05_PoisonedFL.md` |

---

## 2. Beş Makaleden Neleri Öğrendik? (6 Büyük Bulgu)

### Bulgu 1: 5 Makalenin **Hiçbirinde** Sınıf Bazlı Recall veya İyi Niyetli Yanlış Dışlama Sayımı Yok!
- Beş makalenin tamamı **yalnızca tek skaler doğruluk / hata oranı / ASR** raporluyor; tek bir per-class recall, PR-AUC, en kötü sınıf (worst-class) veya "iyi niyetli azınlık istemcisi kaç turda yanlış dışlandı?" sayısı yok.
- **Qi ve ark. (AAAI-24)** Fig. 2b'de (s. 19914) DP gürültüsünün temiz gradyanları aykırılaştırdığını *mekanizma olarak* çiziyor, ama **hiç saymıyor** — üstelik Fig. 4'te (s. 19917) **%0 saldırgan (saldırısız kontrol) kolu bile yok**! K-means(k=2) tabanlı `Robust-DPFL` saldırı yokken bile iki kümeye bölüp bir kümeyi atmak zorunda.
- **Konumlandırma sonucu:** `FedCost`'un ana boşluğu (sınıf bazlı bedel + yanlış dışlama sayımı + operatör karar anı) 5 kritik makalenin tam metniyle **%100 doğrulandı**.

### Bulgu 2: **FedC²I** `preview.py`'ye Tehdit Değil — Ama Nadir Sınıflara *Yapısal Olarak Kör* Müthiş Bir Baseline!
- **Nasıl çalışıyor?** FedC²I bir kişiselleştirme yöntemi (§IV-C–D, s. 4–6): Sunucu **tüm `M` istemcinin modelini her istemciye gönderiyor (`O(M²)` iletişim!)**. Hedef istemci `m`, kendi eğitim verisinden `B=32`'lik rastgele bir mini-batch çekiyor; sınıf `c` için `φ_{j,c}` vektörlerinin ortalamasından `i`'yi çıkarıp **tüm batch üzerindeki cross-entropy loss'u** hesaplıyor ve `Λ^{i,c}_m = [l^{-i,-c}_m]^γ / Σ_j [l^{-j,-c}_m]^γ` (`γ=5`) ile ağırlık çıkarıyor.
- **Neden FedCost'u öncelemiyor?**
  1. **LOO üç farklı şeye dönüşmüş:** Tezde üçlü taksonomi kurmalıyız:
     - **LOO-R (Retrain):** Koalisyonu sıfırdan yeniden eğitmek (`reference/coalition_recall_seeds.npy` — ground truth).
     - **LOO-A (Re-aggregate):** Gerçek kuralı (FedAvg/Trimmed/Krum) uygulayıp held-out testte **sınıf bazlı recall** ölçmek (`preview.py`).
     - **LOO-P (Parameter):** Düz ortalamadan parametre dilimi çıkarıp eğitim batch'inde **skaler CE loss** ölçmek (`FedC²I`).
  2. **Nadir sınıfta yapısal körlük:** Batch boyutu 32 ve DF/VASC frekansı ~%1 iken, bir batch'te sıfır DF örneği olma olasılığı `0.99^32 ≈ %72.5`! Üstelik loss sınıf-koşullu değil (tüm batch üzerinden) ve `Λ` konveks ağırlık olduğu için 0 ağırlık veya negatif katkı veremiyor → nadir sınıf taşıyıcılarını seyreltiyor.
  3. **Sıfır sadakat doğrulaması:** FedC²I ürettiği etki skorlarını hiçbir yeniden eğitim/Shapley referansına karşı test etmiyor; deneyleri de sınıf dengesizliği içermeyen domain-shift (Digit-5, Office-10, 3 seed) kurulumunda.

### Bulgu 3: DP Konumu Ekseninde **Kritik Birim Hatası** Yakaladık (LDP vs CDP vs DP-BREM)
Şu anki `Konumlandırma (5.11)` notunda *"DP konumu: yok / istemci / sunucu × birleştirici"* tek bir `ε` ekseni gibi planlanıyor. Üç DP makalesi burada **3 hayati düzeltme** çıkardı:
1. **Aynı `ε` kıyaslanamaz!**
   - **Qi (AAAI-24):** İstemci-düzeyi **LDP** (tüm yerel güncelleme kırpılıp gürültü eklenir; RDP `(α=1.2, ε=5)`). **Trimmed Mean'i hiç test etmemiş** (Median, Krum, MKrum, Norm, Contra test edilmiş).
   - **Naseri (NDSS-22):** **LDP = kayıt düzeyi (record-level DP-SGD)**, **CDP = katılımcı düzeyi (participant/client-level DP)**. Makale s. 9 §3.6 ve s. 15–16'da açıkça uyarıyor: *"Using the same ε values for CDP/LDP does not imply that they provide the same level of privacy."*
   - **DP-BREM (USENIX Sec. '25 / arXiv v4):** **Kayıt düzeyi (record-level) DP** ama gürültüyü **sunucuda, merkezî kırpmadan (`Clip_C`) sonra toplanmış momentuma** ekliyor (Denklem 12, s. 6).
2. **Mevcut Opacus + Trimmed/Krum planımız DP-BREM'in "kötü mimari" (`DP-LFH`) dediği kol!**
   - DP-BREM Teorem 2–3 (Tablo 2, s. 8) gösteriyor ki yerel DP gürültüsü dürüst varyansı (`ρ`) şişirdiği için **Byzantine hata terimiyle çarpılıyor**. Sunucu tarafında kırpma sonrası eklenen gürültü ise Byzantine teriminden ayrılıyor. Yani `Opacus DP-SGD + Krum/Trimmed` kolu çok kötü çıkarsa bunun bir kısmı DP'nin değil *yerel gürültü yerleştirmenin* bedeli olacak — ikisini birlikte ölçmek makaleyi çok güçlendirir!
3. **Naseri'den iki altın bulgu:**
   - **LDP Opt-Out Tehlikesi (s. 2, 8, 15):** Yalnızca dürüst hastaneler LDP uygulayıp saldırgan uygulamazsa ("opt-out"), saldırı **DP yokkenkinden bile daha güçlü** hale geliyor!
   - **Küçük `n` Uyarısı (s. 15):** Katılımcı sayısı küçükken (`n=6` gibi cross-silo tıbbi FL!) CDP, property inference'a karşı koruma sağlayamıyor ("ya gizlilik ya utility"). Ayrıca `ISIC2019`'da aynı hastadan birden fazla görüntü varsa **record-level DP ≠ patient-level DP** (DP-BREM Lemma 8, grup gizliliği)!

### Bulgu 4: DP ve Momentum, FedCost'un **İki Temel Varsayımını** Sarsıyor
DP-BREM tam metni, proje mimarimizdeki iki sessiz varsayımı yakaladı:
1. **Sert Dışlama vs. Yumuşak Dışlama (Soft Exclusion):** DP-BREM hiçbir istemciyi tamamen atmıyor (`excluded=False`), `Clip_C` ile katkıyı ölçekliyor. Hata terimi `T11` (Ek F, s. 19–20) tam olarak dürüst ama heterojen istemcinin kırpılma yanlılığını veriyor. Dolayısıyla RQ2'yi sadece `excluded: bool` ile değil, **"kısılma oranı (`scale_i = min(1, C / ||Δ_i||)`)"** ile ölçmek gerekiyor.
2. **Momentum & Stokastiklik → Önizleme ve Shapley Etkisi:**
   - Momentum (`β=0.9`) eklenirse toplama **yol bağımlı (path-dependent)** olur → tek turluk `preview.py` karşı-olgusallığı bozulur.
   - DP gürültüsü (`σ > 0`) eklenince 64 koalisyonun "kesin Shapley"i **stokastik** hale gelir → DP açıkken "exact Shapley" yerine **Common Random Numbers (CRN) + çoklu seed ortalama ± güven aralığı** raporlanmalı.
   - Ayrıca **Telemetri gizliliği:** Nadir sınıflarda (DF=55, VASC=52 test görüntüsü; bazı merkezlerde <10 örnek) merkez bazlı ham `class_recall` bildirmek DP kapsamında değil — tezde açıkça *"telemetri DP korumalı değildir"* ya da *"`n_c < 5` hücreleri gizlenir"* kuralı konmalı.

### Bulgu 5: **PoisonedFL (CVPR 2025)** — `Ek: Yeni Veri Geldiğinde Kararlar`'daki `K`-Tur Kalıcılık Kuralını Tersine Çeviriyor!
- **Mekanizma:** PoisonedFL, her tur sabit bir rastgele işaret vektörü `s ∈ {+1, -1}^d` seçiyor (`g_i^t = k^t ⊙ s`, Denklem 4, s. 4), büyüklük profilini önceki global model farkından tahmin ediyor (`v^t`, Denklem 6) ve son `e` turda yön tutmadıysa büyüklüğünü `c^t = β·c^{t-1}` ile sessizce küçültüyor (s. 5–6).
- **Şok Edici Sonuç:** Turlar arası tutarlılığa bakan **FLDetector sıfır (%0) tespit** yapıyor (s. 14); FLTrust'ta kötü istemcilerin güven skoru (0.008) iyilerden (0.007) bile yüksek çıkıyor (Tablo 6, s. 14)!
- **FedCost'un `RQ4b` Tasarımına Doğrudan Etkisi:**
  - `Ek: Yeni Veri Geldiğinde Kararlar` dokümanındaki *"Kalıcılık: değişim K tur boyunca sürer"* kuralı, yalnızca güncelleme kararlılığına/sapma düşüşüne bakarsa **PoisonedFL veya "sabırlı saldırgan" (K tur uslu durup kabul alan) tarafından doğrudan istismar edilir** (`c^t` küçülünce "artık sapmıyor" sanılır!).
  - **Öte yandan büyük bir fırsat:** Yazarlar Ek D.3'te (s. 18–19) açıkça **cross-silo FL** (doğrulanmış hastaneler) için gerçekçi tehdit modelini **Future Work** olarak bırakıyor ve makalede **hiç DP ve hiç sınıf bazlı metrik yok**!

### Bulgu 6: Kendi İç Dokümanlarımızdaki Tutarsızlıklar (Acil Düzeltilecek)
OpenCode ajanları makaleleri okurken repo ve Drive dokümanlarımızda da 3 önemli tutarsızlık yakaladı:
1. **RQ3 Korelasyon Sayısı Tutarsızlığı:** `docs/FedCost_Literatur_ve_Kaynakca.md`'de `r = 0.90` tek koşu gibi duruyor; `.claude/SESSION_HISTORY.md`'de `0.45` geçiyor; `app.py:674` ve `Prototip Durum` dokümanı ise doğru olanı yazıyor: **tek koşu ortalama `r = 0.68` (0.41–0.87), 20-seed ortalaması `r = 0.90`, büyüklük ~1.5× eksik tahmin**. Tüm dokümanlar bu tek tanıma hizalanmalı.
2. **Krum Çöküşünün İki Ayrı Mekanizması:** `thesis_proposal.md` Krum'un çöküşünü yalnızca `n ≤ 2f+2` (6 istemci) ile açıklıyor. Qi (AAAI-24) ise `n=100, f=15` (koşul **sağlanırken!**) DP gürültüsü yüzünden Krum'un %9.97'ye çöktüğünü gösteriyor. Bizde ise saldırı yokken bile Krum her tur Center 5'i seçiyor (heterojenlik + boyut geometrisi). Tezde bu **iki ayrı mekanizma** (geometri/heterojenlik vs DP gürültüsü) mutlaka ayrıştırılmalı.
3. **DP-BREM ve FedC²I Künye Notları:** `FedC²I` (`arXiv:2410.03315v2`, 9 Eylül 2026) hâlâ hakemli mekanı belirtilmemiş bir preprint; `DP-BREM` v4 PDF'inde konferans adı geçmiyor (USENIX Security 2025 yayınını DOI/programdan teyit ederek atıf yapmalı).

---

## 3. Projede ve Tezde Neler Değişebilir? (Somut Yol Haritası)

### P0 — Hemen Yapılacaklar (Kodsuz / 1–2 Gün, Tez İddiasını Kurtarır)
1. **Google Drive `Literatür Tablosu` Güncellemesi:** Bu 5 satırın `Tam metinden doğrulandı mı?` sütununu **"Evet"** yapıp, her biri için yukarıdaki kesin sayfa/bölüm numaraları ve orijinal İngilizce alıntıları işle.
2. **Üçlü LOO Taksonomisi & Yenilik İfadesi Keskinleştirmesi:**
   - Tezde **LOO-R** (retrain, ground truth) vs **LOO-A** (`preview.py`, kural-farkında recall uzayı) vs **LOO-P** (`FedC²I`, düz ortalama loss uzayı) ayrımını koy.
   - "İlk sınıf bazlı LOO" değil, **"ilk doğrulanmış, kural-farkında, recall-uzaylı, karar-anı dışlama önizlemesi"** konumlandırmasını sabitle.
3. **DP Ekseni Yeniden Tanımı (Birim + Güven Modeli Netliği):**
   - `DP konumu` deneyinde **3 net kol** tanımla ve tablolarda `korunan birim` + `güven varsayımı` sütunu zorunlu olsun:
     - **Kol A (Yok):** Baseline.
     - **Kol B (İstemci DP — Record-level DP-SGD / Opacus + opsiyonel Qi-tarzı Client-level LDP):** Sunucuya güven gerektirmez; `LDP opt-out` (yalnızca dürüstler DP açarsa) alt-senaryosu ekle!
     - **Kol C (Sunucu DP — Central / DP-BREM tarzı kırpma sonrası gürültü):** Güvenilir sunucu varsayar; `scale_i(t)` (yumuşak dışlama oranı) loglanır.
   - **Öneri Motoruna Yeni Sert Kısıtlar:**
     - `sunucu_güvenilir == False` ise Sunucu DP / DP-BREM **elenir**.
     - `dp_zorunlu_tüm_istemciler == False` ise LDP için **"opt-out riski: saldırıyı güçlendirebilir (Naseri 2022)"** uyarısı çıkar.
     - `DP açık` iken Krum için **"DP gürültüsü altında çökme riski (Qi 2024; DP-BREM)"** uyarısı çıkar.

### P1 — Yüksek Getirili Yeni Deneyler (Mevcut `engine.py` + `runs/` Altyapısıyla Çok Ucuz!)
1. **En Hızlı "Vurucu" Deney (Eğitim Yok — 2 Saat): `Robust-DPFL` (Qi 2024) Dedektörünü Kayıtlı `updates/*.npy` Üzerinde Saldırısız Çalıştır!**
   - Qi ve ark. Fig. 4'te **0% saldırgan** durumunu hiç test etmemiş! Bizde `runs/*/updates/r{t}_c{k}.npy` dosyaları zaten duruyor.
   - `Z(S_k) = |mean(W_k - W_global)|` + `K-means(k=2)` filtresini saldırısız gerçek Fed-ISIC2019 güncellemelerine uygulayıp *"Qi'nin savunması saldırı yokken 6 hastanemizden hangilerini (ve hangi nadir sınıfları) atıyor?"* sayısını çıkar. Bu, Qi'nin kör noktasını doğrudan kapatan harika bir RQ2 bulgusu olur!
2. **RQ3 Sadakat Çalışmasına `FedC²I-Λ` Baseline'ı Ekle (`scripts/fedc2i_baseline.py`):**
   - `contract.py` değişmeden pure numpy ile yazılabilir (OpenCode raporu Ek A'da iskeleti hazır!).
   - **Hipotez testi:** FedC²I'nın `Λ` matrisi sık sınıflarda (NV, MEL, BCC) makul sıralama verirken, DF/VASC gibi %1'lik sınıflarda batch yokluğu (`0.99^32 ≈ %72.5`) ve sınıf-koşulsuz loss yüzünden exact Shapley'e karşı düşük korelasyon verecek → FedCost'un `preview.py` (LOO-A) yaklaşımının neden üstün olduğunu kanıtlar!
3. **RQ2'yi "Sert Dışlama + Yumuşak Kısılma" Eksenine Genişlet:**
   - DP-BREM tarzı **Centered Clipping (`Clip_C`)** + Naseri'nin **Norm Bounding** ve **Weak DP** kurallarını `engine.py` arayüzüne uygun `(updates, sizes) -> (new_global, info)` biçiminde ekle.
   - Her turda `scale_i(t) = min(1, C / ||Δ_i||)` (yumuşak dışlama) ve Trimmed Mean için "etkin ağırlık" logla.
   - Ayrıca Naseri'nin "toplu doğruluk zararı gizler" bulgusunu resmileştiren bir **`SilentHarm` metriği** tanımla (ör. balanced acc `< %1` değişirken en kötü sınıf `> %10` düşüyorsa alarm!).
4. **RQ4b Tehdit Modeli ve Yeniden Kabul Kapısını Yeniden Tasarla (PoisonedFL'e Karşı!):**
   - `Ek: Yeni Veri Geldiğinde Kararlar`'daki tek boyutlu `K`-tur kalıcılık şartını **ikiye ayır**: `K₁` (karar geçerlilik ömrü) ve `K₂` (yeniden kabul kalıcılığı).
   - **Kritik değişiklik:** Güncelleme tutarlılığı (`G_pers` / `G_sign`) **güven kanıtı değil, sürüklenme şüphesi** olabilir! Yeniden kabul kapısını şu **3 koşulun bileşimi** yap:
     1. **Diğer merkezlerde sınıf bazlı kazanç (`G_class`):** Gölge dahil etme önizlemesinde hiçbir kritik sınıf negatif değil (tek başına nadir sınıf değil, tüm sınıflar kontrol edilir — çünkü PoisonedFL hedefsiz!).
     2. **Sürüklenme hizası kontrolü (`cos_to_drift`):** İstemcinin güncellemesi kümülatif global sürüklenmeyle (`W^t - W^0`) aşırı hizalıysa uyarı!
     3. **Tek istemci yerine küme önizlemesi (64 koalisyon avantajı):** `m=2` işbirlikçi saldırganda tekil LOO/Shapley saldırganları gizler; 64 koalisyonlu FedCost bunu çift/küme bazında yakalayabilir!
   - Umut'un `RQ4b` saldırı setine **PoisonedFL (cross-silo uyarlaması: `m=1`, `e=min(50, tur)` ve `t=0` başlangıcıyla)** + **"Patient Attacker" (`K₂` tur uslu durup kabul aldıktan sonra saldıran)** ekle!

### P2 — Tez Yazımı & Savunma Kalkanları
- **DP altında Shapley metodolojisi:** DP açıkken `σ=0` referansı + `CRN` (ortak rastgele sayı tohumu) ile ortalama ± %95 CI raporla.
- **Hasta vs Görüntü (Record) DP dürüstlüğü:** Fed-ISIC2019'da aynı hastadan birden fazla lezyon görüntüsü olup olmadığını kontrol et; yoksa/bilinmiyorsa "görüntü (record) düzeyi DP, hasta düzeyi değil" diye açıkça sınır koy.
- **Telemetri mahremiyeti kuralı:** Bir merkezde bir sınıfın test örneği `< 5` ise o hücrenin recall'unu konsolda maskele veya DP dışı olduğunu açıkça etiketle.
