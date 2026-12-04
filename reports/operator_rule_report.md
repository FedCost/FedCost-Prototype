# Operatör kuralıyla karar ömrü deneyi (RQ3-Ek)

> **Tur rejimi notu (4 Aralık 2026):** Bu deney kendi tasarımı gereği 15 turluk dönemlerle koşulmuştur (0–14. turlar %30 veri, ardından %50, %75 ve %100 için 15'er tur). RQ1/RQ2 ana sonuçları ise 50 turdur (`docs/experiments/dp_and_attack_sweep_report.md`). Tezde bu dosyadaki sayılar "15 tur" etiketiyle verilmelidir; Şevval'in 50 turluk koalisyon ve RQ3 önizleme–yeniden eğitim dosyaları gelince RQ3 sayıları güncellenecektir.

> **Hangi sayıyı alıntılamalı? (3 Aralık 2026)** Bu dosya üç ayrı sonucu kronolojik sırayla taşır. Tezde ve sunumda **yalnızca en alttaki "Ayrı doğrulama bölümüyle yeniden koşu" bölümünün sayıları** kullanılmalı: sınıf eşikleri (MEL/SCC 5, BCC/AK 10, diğerleri 20), karar doğrulama parçasında, eskime testte; yalnız karantinadaki senaryoda 11 eskime, 0 yakalama. Hemen aşağıdaki "Sonuç" tablosu (20/9, 55/27) **eski, bütün sınıflarda 5 puanlık eşik setine** aittir; ortadaki sınıf eşikli tablo (2/2, 12/2) doğrulama bölümü olmadan koşulmuştur. Bu ikisi yalnızca duyarlılık ve tarihçe içindir. Tez metni: `docs/tez_karar_omru.md`.

Fed-ISIC2019, FedAvg, 6 hastane, 20 seed, 60 tur (15'er tur %30, %50, %75, %100), `split_seed=42`. Kodlar: `scripts/operator_rule_sim.py`, `operator_rule_report.py`, `operator_rule_classcheck.py`. Çıktılar: `results/operator_rule/`.

## Kural (bu deneyin sonuçlarından önce sabitlendi)
Kör ön kayıt değildir: 5 puan, aynı veri setindeki önceki lifecycle sonuçları görüldükten sonra örnek olarak seçildi ve klinik eşik değildir. Kural bir dışlama sebebi değil bedel sınırıdır; dışlama sebebi (ör. saldırı şüphesi) bu deneyde varsayılmıştır.
Hastaneyi çıkarmak bir sınıfta son 3 turun her birinde 5 puandan fazla kaybettiriyorsa hastane dışlanamaz. 15. turda önizlemeyle karar verilir. Dışlanan hastane gölge moda geçer; 60. turda aynı kural yeniden uygulanır. Sonuç analizinin sınıf eşleşme kontrolü (aşağıda) sonradan eklendi. Eşik ve K için gösterilen diğer değerler duyarlılık analizidir.

"Geçerli dışlama": hem önizleme hem gerçek referans 15. turda izin veriyor. "Eskimiş": gerçek referansta kural 60. turda ihlal ediliyor. Gerçek referans 15. turda hastanesiz baştan eğitim, sonrasında hiç dışlamamış kol ile gölge kolun farkıdır.

## Sonuç
120 (hastane, seed) çiftinin 99'unda dışlamaya izin çıktı; 3'ü gerçekte zaten pahalıydı, 96'sı geçerli. c0 hiçbir seed'de dışlanamadı.

| Veri artışı | Eskiyen / 96 | Alarm | Yakalanan (TP) | Kaçan (FN) | Yanlış alarm (FP) |
|---|---|---|---|---|---|
| Herkes | 20 | 9 | 9 | 11 | 0 |
| Yalnız karantinadaki | 55 | 27 | 27 | 28 | 0 |
| Hiç kimse (kontrol) | 6 | 1 | 1 | 5 | 0 |

| Eskiyen / geçerli | Herkes | Yalnız karantinadaki | Kontrol |
|---|---|---|---|
| c1 | 15/16 | 16/16 | 5/16 |
| c2 | 5/20 | 20/20 | 0/20 |
| c3 | 0/20 | 19/20 | 1/20 |
| c4, c5 | 0/20 | 0/20 | 0/20 |

Yukarıdaki FP=0 "herhangi bir sınıf" düzeyindedir. Sınıf düzeyinde:

| Veri artışı | Alarm | En az bir adı doğru | Pahalı sınıfların hepsini sayan | Sınıf TP / FN / FP | Alarm var, geri alınca başka bir sınıf >5 puan kaybediyor |
|---|---|---|---|---|---|
| Herkes | 9 | 7 | 3 | 8 / 19 / 2 | 5 |
| Yalnız karantinadaki | 27 | 24 | 3 | 30 / 63 / 10 | 19 |
| Kontrol | 1 | 1 | 1 | 1 / 5 / 0 | 1 |

60. turda VASC gerçekte herkes senaryosunda 15, yalnız karantinadaki senaryosunda 36 kararı eskitti; önizleme VASC için **hiç** alarm vermedi.

## Sınırlar
- 20 seed yalnız mini-batch sırasını değiştirir; veri bölünmesi tektir. 16/16 gibi sayılar bağımsız 16 gözlem değildir.
- Kontrolde veri artmadan da kararlar eskiyebiliyor (45. turda 26/96, 60. turda 6/96; herhangi bir turda 46). Veri artışına bağlanabilecek kısım, kontrolün üstündeki farktır. Yeniden kontrolün zamanlaması sonucu değiştirir.
- Test öznitelikleri hem önizlemede hem ölçümde kullanıldı. A yarısında karar, B yarısında ölçümle eskiyen/yakalanan: 18/7, 50/30, 2/0.
- Duyarlılık: 8 puan eşiğinde herkes senaryosunda eskiyen 0/100; 3 puanda 12/82 (10'u yakalanıyor). K=1 tek yanlış alarmla 6/21 kaçırıyor, K=5 18/18 kaçırıyor. Yani sonuç eşiğe ve K'ye duyarlı.
- Saldırgan yok; FedAvg ve tek veri seti.

## Sınıf bazlı eşiklerle yeniden okuma (2 Aralık 2026, ana sonuç)

Eşikler sonuç görülmeden kilitlendi (`reports/gecici_esik_protokolu.md`, KİLİT bölümü): MEL ve SCC 5, BCC ve AK 10, NV, BKL, DF ve VASC 20 puan. K = 3, karar anları ve senaryolar aynı. Yeni eğitim yok; `raw.npz` yeniden okundu. Kod: `scripts/operator_rule_classtau.py`, çıktı: `results/operator_rule/classtau.txt`. Kod doğrulaması: tek eşik 5 seti yukarıdaki tabloyu birebir verdi.

| Eşik seti | Senaryo | Geçerli dışlama | Eskiyen | Alarm | TP | FN | FP |
|---|---|---|---|---|---|---|---|
| **Sınıf bazlı (ana)** | Herkes | 100 | 2 | 2 | 2 | 0 | 0 |
| | Yalnız karantinadaki | 100 | 12 | 3 | 2 | 10 | 1 |
| | Kontrol | 100 | 0 | 0 | 0 | 0 | 0 |
| Sıkı (½×) | Herkes | 98 | 1 | 1 | 1 | 0 | 0 |
| | Yalnız karantinadaki | 98 | 46 | 11 | 11 | 35 | 0 |
| | Kontrol | 98 | 2 | 2 | 1 | 1 | 1 |
| Gevşek (2×) | Herkes | 100 | 0 | 0 | 0 | 0 | 0 |
| | Yalnız karantinadaki | 100 | 2 | 2 | 2 | 0 | 0 |
| | Kontrol | 100 | 0 | 0 | 0 | 0 | 0 |
| Tek eşik 5 (önceki) | Herkes | 96 | 20 | 9 | 9 | 11 | 0 |
| | Yalnız karantinadaki | 96 | 55 | 27 | 27 | 28 | 0 |
| | Kontrol | 96 | 6 | 1 | 1 | 5 | 0 |

Gevşek sette 120 kararın tamamında dışlamaya izin çıktı; bunların 20'si (c0) gerçekte zaten pahalıydı.

**Okuma:**
- Ciddiyete göre eşik verilince **eskiyen karar sayısı çok düşüyor** (herkes senaryosunda 20'den 2'ye). Önceki eskimelerin çoğu VASC, NV, BKL ve DF gibi iyi huylu sınıflardaydı; bu sınıflarda eşik artık 20 puan.
- Herkes senaryosunda kalan 2 eskime c2'de, MEL kaynaklı; ikisi de yakalandı, yanlış alarm yok. **2 olay üzerinden bir yakalama oranı söylenemez.**
- Yalnız karantinadaki senaryosunda 12 eskimenin 10'u kaçtı. 8'i c3'te AK kaynaklı (10 puan eşiği); önizleme AK için hiç alarm vermedi. Tek yanlış alarm BKL'de.
- c0 hâlâ hiçbir seed'de dışlanamıyor (BCC 17, MEL 4 seed'de eşiği aşıyor).
- A/B kontrolü aynı tabloyu veriyor (herkes 2/2, yalnız karantinadaki 2/10, FP 1).
- Sonuç eşik setine çok duyarlı: sıkı sette yalnız karantinadaki senaryosunda 46 eskime, gevşek sette 2.

**Tezde iddia:** "Ciddiyete göre eşik verildiğinde, bütün hastanelerin verisi arttığında eskiyen az sayıdaki (2) kararı alarm yakaladı ve yanlış alarm vermedi. Yalnız karantinadaki hastanenin verisi arttığında alarm eskimelerin çoğunu (12'de 10) kaçırdı; kaçanların çoğu AK sınıfındaydı." Eşikler literatürden yararlanan ekip varsayımıdır, uzman onayı yoktur.

## Ayrı doğrulama bölümüyle yeniden koşu (2 Aralık 2026)

**Tasarım:** her merkezin eğitim verisinden sınıf oranları korunarak %15 ayrıldı; bu parça hiç eğitilmedi.
Dışlama kararı ve alarm doğrulama parçasındaki önizlemeyle, gerçek eskime test setinde ölçüldü. Eşikler kilitli
sınıf setiyle aynıydı. 20 seed, toplam 11 dk 48 sn sürdü. `--val-frac 0` ile eski çıktı bit bit yeniden üretildi.
Dosyalar: `scripts/operator_rule_sim.py --val-frac 0.15`, `scripts/operator_rule_valsplit.py`,
`results/operator_rule_val/raw.npz`, `results/operator_rule_val/valsplit.txt`.

Eğitim verisi %15 küçüldüğü için bu koşu önceki koşunun birebir tekrarı değildir; eskime deseni değişti.

| Sınıf temel seti | Geçerli dışlama | Eskiyen | Alarm | TP | FN | FP |
|---|---|---|---|---|---|---|
| all | 100 | 0 | 0 | 0 | 0 | 0 |
| only_k | 100 | 11 | 0 | 0 | 11 | 0 |
| none | 100 | 0 | 0 | 0 | 0 | 0 |

- only_k'daki 11 eskime: 10'u c1 VASC, 1'i c3 SCC. Önizleme hiçbirini yakalamadı.
- Yanlış dışlama olmadı: hiçbir dışlama testte daha baştan pahalı değildi.
- c0 yine hiçbir seed'de dışlanamadı.
- Aynı koşuda yalnız test ile karar verilse de sonuç aynı (11 eskime, 0 alarm). Bu, kararın doğrulama yerine
  testte verilmesinin bu sette sonucu iyimser göstermediğini söylüyor.
- Sıkı set (½×), only_k: 43 eskimenin 18'i yakalandı, 5 yanlış alarm. Gevşek set: eskime yok, ama 14 dışlama
  testte daha baştan pahalı.

**Okuma:** dışlama kararı bağımsız veride de güvenli çıktı. Ancak alarm, yalnız karantinadaki hastane büyüdüğünde
oluşan eskimeleri (özellikle VASC) bu eşiklerde yakalayamadı. "Alarm başarılı" iddiası desteklenmiyor; savunulabilir
iddia "karar anındaki dışlama kuralı güvenilir, sonradan eskimeyi tek turluk önizleme güvenilir biçimde göstermiyor".

## Boyut kuralıyla kıyas (3 Aralık 2026)

Önizlemenin karar anında bir boyut kuralından fazlasını söyleyip söylemediği, aynı kayıtlı sonuçlar (`results/operator_rule_val/raw.npz`) yeniden okunarak sınandı; yeni eğitim yok. Kıyas kuralı: "yalnızca en büyük merkezi (c0) koru, diğerlerini dışlamaya izin ver". Doğruluk ölçütü, karar anında testteki gerçek bedel.

| Eşik seti | Gerçekte izinli | Önizleme: yanlış izin | Boyut kuralı: yanlış izin | İki kuralın aynı karar verdiği oran |
|---|---|---|---|---|
| Sınıf (ana) | 100 | 0 | 0 | 120/120 |
| Sıkı (½×) | 99 | 1 | 1 | 120/120 |
| Gevşek (2×) | 100 | 14 | 0 | 106/120 |
| Bütün sınıflarda 5 | 83 | 11 | 17 | 114/120 |

Hiçbir sette iki kural da gerçekte izinli bir kararı engellemedi. Ana eşiklerde önizleme boyut kuralıyla birebir aynı kararı verdi, yani karar anında boyut kuralına bir şey eklemedi. Yalnız bütün sınıflarda 5 puanlık sette önizleme c1'i 6 seed'de doğru biçimde engelledi ve boyut kuralından iyi çıktı (11'e karşı 17 yanlış izin). Gevşek sette ise boyut kuralından kötüydü (c0'a 14 yanlış izin). Boyut kuralının c0'ı seçmesi de sonuçları bildikten sonra yapılmış bir seçimdir.
