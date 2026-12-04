# Geri Alma Önizlemesi ve Karar Ömrü (`RQ3-Ek`) — Genel Durum ve Çıktı Özeti

> **Tur rejimi notu (4 Aralık 2026):** Buradaki geri alma önizlemesi, gölge mod, karar ömrü ve operatör kuralı (`RQ3-Ek`) deneyleri kendi tasarımları gereği 15 turluk dönemlerle koşulmuştur. RQ1/RQ2 ana sonuçları (`docs/experiments/dp_and_attack_sweep_report.md`) ile ana RQ3 önizleme–yeniden eğitim doğrulaması ve 64 koalisyonluk Shapley referansı ise 50 turdur (`docs/experiments/rq3_report.md`). Tezde bu dosyadaki karar ömrü sayıları "15 tur" etiketiyle verilmelidir.

*Tarih: 3 Aralık 2026 · İncelenen Kaynaklar: Repo (`engine.py`, `scripts/`, `docs/`), `reports/` ve Google Drive (`06_Yazım`, `04_Deneyler`)*

---

## 1. Büyük Resim: Nereden Nereye Gelindi?

27 Kasım'da kilitlenen kapsam doğrultusunda karmaşık literatür mekanizmalarına (`CUSUM`, `FLARE`, `PoisonedFL` vb.) hiç girilmeden, hocanın **"Yeni veriler geldikçe dışlama kararlarının ömrü ne olacak?"** sorusu uçtan uca kodlanmış, gerçek `Fed-ISIC2019` verisinde sınanmış ve tez bölümü olarak yazılmıştır.

En önemli bilimsel kazanım şudur: Çalışma, **"tek turluk önizleme eskimeleri otomatik yakalar" gibi abartılı ve yanlış bir iddiaya sığınmak yerine**, tek turluk önizlemenin karar anında güvenli çalıştığını ama zamanla biriken (kümülatif) etkiyi göremediği için **sonradan oluşan eskimeleri kaçırdığını (`11` eskimede `0` alarm)** kanıtlamıştır. Bu dürüst negatif bulgu, tezi jüri karşısında çok sağlam ve savunulabilir bir noktaya taşımıştır.

---

## 2. Üç Katmanda Üretilen Çıktılar

### A. Repo ve Kod Katmanı (`engine.py` & `scripts/`)
1. **Gölge Mod ve Alt-Örnekleme (`main` dalında birleştirildi — `f1d6ab8`):**
   * [`engine.py`](../../engine.py): `shadow_clients`, `subsample_client`, `data_fraction` ve `split_seed` eklendi. Karantinadaki hastane izole `shadow_rng` ile yerel eğitim yapıp `updates/r{t}_c{k}.npy` üretir; küresel ağırlık `W`, hastane tamamen dışlanmış koalisyonla **bit düzeyinde aynı** kalır (31/31 birim testi geçiyor).
   * [`scripts/lifecycle_sim.py`](../../scripts/lifecycle_sim.py): İlk iki dönemli (`%30 → %100` veri, 15'er tur) gölge mod ve `0.2 sn` ters yönlü geri alma önizlemesi betiği; konsol demosu için `runs/lifecycle_p1_f30_shadow_c{0,1,2}_s0` ve `runs/lifecycle_p2_f100_shadow_c{0,1,2}_s0` koşularını üretti.
2. **60 Turluk Operatör Kuralı ve Bağımsız Doğrulama Deneyi (`scripts/operator_rule_*.py`):**
   * [`scripts/operator_rule_sim.py`](../../scripts/operator_rule_sim.py), [`operator_rule_classtau.py`](../../scripts/operator_rule_classtau.py), [`operator_rule_valsplit.py`](../../scripts/operator_rule_valsplit.py), [`operator_rule_report.py`](../../scripts/operator_rule_report.py), [`operator_rule_classcheck.py`](../../scripts/operator_rule_classcheck.py).
   * **Deney kurgusu:** Tek bir kesintisiz `FedAvg` federasyonu 60 tur sürer (`%30 → %50 → %75 → %100` iç içe büyüyen veri dilimleri). `15.` turda dışlama kararı verilir, dışlanan merkez gölge moda geçer, `60.` turda aynı kural yeniden sınanır.
   * **Metodolojik titizlik:** Her merkezin eğitim verisinden sınıf oranları korunarak hiç eğitilmeyen **`%15` doğrulama (`val`)** bölümü ayrılmış; karar ve alarm `val` üzerinde verilirken gerçek eskime bağımsız `test` kümesinde ölçülmüştür (`6 merkez × 20 seed = 120 karar`).

### B. `reports/` Klasöründeki Analiz Evrimi
1. [`lifecycle_shadow_report.md`](../experiments/lifecycle_shadow_report.md): `C1` gölgedeyken gerçek `VASC` geri alma kazancının `%30` veride `+0.04`'ten `%100` veride `+0.16`'ya (4 kat) çıktığını, ancak tek turluk önizlemenin bunu `+0.05` olarak ~3 kat küçük tahmin ettiğini ve tek koşuda seed gürültüsü taşıdığını gösterdi.
2. [`gecici_esik_protokolu.md`](./gecici_esik_protokolu.md): Tek tip `5 puan` eşiğinin iyi huylu sınıflardaki doğal oynama yüzünden aşırı eskime üretmesi üzerine, klinik ciddiyet sıralamasına dayalı **3 kademeli kayıp eşiği ($\tau_c$)** analiz öncesi kilitlendi: **Yüksek (`MEL, SCC`: 5 puan)**, **Orta (`BCC, AK`: 10 puan)**, **Düşük (`NV, BKL, DF, VASC`: 20 puan)** ve $K=3$ ardışık tur koşulu.
3. [`operator_rule_report.md`](../experiments/operator_rule_report.md) & [`tez_sinirlar.md`](./tez_sinirlar.md): Kronolojik üç deneyi ve tezde kullanılacak **nihai kilitli sayıları** (`--val-frac 0.15`) belgeledi:
   * **Karar Anı (15. Tur):** `120` kararın `100`'üne izin çıktı (`C0` her seed'de korundu), bağımsız testte **0 yanlış izin** verildi. Ancak *"yalnızca en büyük merkezi (`C0`) koru"* diyen basit **boyut kuralı** da ana eşiklerde `120/120` aynı kararı verdi (önizleme yalnızca düz `5 puan` setinde `11`'e karşı `17` yanlış izinle boyut kuralını geçti).
   * **Eskime ve Alarm (60. Tur):** Tüm hastaneler birlikte büyüdüğünde (`all`) veya veri sabit kaldığında (`none`) **0 eskime** oldu. **Yalnız karantinadaki hastane büyüdüğünde (`only_k`) `100` kararın `11`'i eskidi** (`10`'u `C1-VASC`, `1`'i `C3-SCC`); fakat **tek turluk önizleme bu `11` eskimenin `0`'ını yakaladı** (`0` yanlış alarm).

### C. Drive `06_Yazım` ve Yerel `docs/` Katmanı
* Google Drive `06_Yazım / FedCost Tez — Karar Ömrü Bölümü` dokümanı, yerel [`docs/tez_karar_omru.md`](../tez_karar_omru.md) ve [`docs/karar_omru_zaman_cizelgesi.png`](../docs/karar_omru_zaman_cizelgesi.png) ile tezin ilgili bölümü baştan sona tamamlanmıştır.
* **Sürüm farkı notu:** Drive `06_Yazım`'daki Google Doc sürümü yerel `docs/tez_karar_omru.md` dosyasından biraz daha günceldir; Drive sürümünde ek olarak *(i)* dengeli doğruluk yerine neden sınıf bazlı sınır kullanıldığı (`C1`'de `VASC +16` ve `BCC -9` birbirini götürürken ortalamanın `+1` kalması), *(ii)* **Boyut kuralı karşılaştırma tablosu** ve *(iii)* **"Yalnızca recall"** sınırı (`NV` 1 puan $\approx 22$ hasta vs `VASC` $\approx 0.5$ hasta) yer almaktadır.

---

## 3. Kalan Küçük Toparlama Noktaları (Kontrol Listesi)

1. **Git Takibi:** `scripts/operator_rule_*.py` altındaki 5 betik şu an `git status`'ta izlenmiyor (`??`). Tezdeki nihai tablonun yeniden üretilebilirliği için commitlenmeli.
2. **Metin Senkronu:** Drive `06_Yazım`'daki son 3 ek paragraf/tablo yerel [`docs/tez_karar_omru.md`](../tez_karar_omru.md) dosyasına da kopyalanarak iki kopya eşitlenebilir.
3. **Konsol (`app.py`) Tasarım Notu (Bülent İçin):** Deney bulgusu doğrultusunda konsola *"karar geçerlidir / otomatik tazelik onayı"* gibi yanıltıcı bir yeşil rozet **konmamalı**; gölge merkez için sınıf bazlı geri alma değişim çubukları (`Δ_c`), son kontrol turu ve *"Tek turluk önizleme kümülatif etkiyi küçük tahmin eder; alarm çalmaması kararın eskimediğini garanti etmez"* uyarısı gösterilmelidir.
