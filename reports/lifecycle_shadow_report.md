# FedCost — RQ3-Ek Raporu: Dönem 1 (%30) → Dönem 2 (%100) Gölge Mod ve Karar Ömrü Simülasyonu

> **Tur rejimi notu (4 Aralık 2026):** Bu deney kendi tasarımı gereği dönem başına 15 turla koşulmuştur. RQ1/RQ2 ana sonuçları ise 50 turdur (`docs/experiments/dp_and_attack_sweep_report.md`). Tezde bu dosyadaki sayılar "15 tur" etiketiyle verilmelidir; Şevval'in 50 turluk koalisyon ve RQ3 önizleme–yeniden eğitim dosyaları gelince RQ3 sayıları güncellenecektir.

*Tarih: 27 Kasım 2026 · Veri: Gerçek `Fed-ISIC2019` (`features/`) · 20 seed × 15 tur · `split_seed=42` · Branch: `feat/lifecycle-shadow-mode`*

Kaynak ham çıktı: `results/lifecycle_20seeds.txt`, `results/lifecycle/lifecycle_summary.csv`, `results/lifecycle/lifecycle_raw.npz`.

---

## 1. Mimari Özet (Şevval ve Bülent İçin Hizalama Sözleşmesi)

1. **Deterministik `%30` alt-küme (`engine.subsample_client`):**
   - `engine.subsample_client(X, y, frac=0.30, split_seed=42, client_id=k)` — Şevval bu fonksiyonu doğrudan import ederek Dönem 1 (`%30`) LOO referans tablosunda motorla **birebir aynı örnekleri** kullanabilir.
2. **Gölge Mod (`shadow_clients=[k]`):**
   - Karantinadaki merkez `k` global toplamaya **girmez** (izole `shadow_rng` sayesinde global ağırlık `W`, `excluded_clients=[k]` ile **bit düzeyinde aynıdır**; birim testle doğrulandı).
   - Buna karşın yerel eğitimini yapıp `runs/{run_id}/updates/r{t}_c{k}.npy` dosyasını yazar; `round_{t}.json` içinde:
     - `meta["shadow_clients"] = [k]`
     - `clients[str(k)]["excluded"] = True`, `clients[str(k)]["shadow"] = True`, `clients[str(k)]["reason"] = "quarantine (shadow)"`
   - Bülent'in mevcut `preview.py` modülü (`preview_exclusion(run_id, round_t, excluded_clients=[k])`) ters yönde çalıştırıldığında (`full_recalls - preview_recalls`) **0.2 saniyelik "Geri Alma Önizlemesi"** verir.
   - Hazır demo koşuları (`updates/` korunmuş): `runs/lifecycle_p1_f30_shadow_c{0,1,2}_s0` ve `runs/lifecycle_p2_f100_shadow_c{0,1,2}_s0`.

---

## 2. 20-Seed Sonuçları: Geri Alma Kazancı (`with_k - without_k`, `+` = geri alınınca artış)

### 2.1 En Çarpıcı Karar Eskimesi Örneği: **Gölge Merkez `c1`** (`VASC` Kazancı 4 Katına Çıkıyor!)

| Dönem | Ölçüm | bal.acc | MEL | NV | BCC | AK | BKL | DF | **VASC (nadir)** | SCC | `r` (8 sınıf) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Dönem 1 (%30)** | Geri Alma Önizleme (0.2s) | -0.01±0.00 | -0.07±0.02 | +0.05±0.02 | -0.07±0.02 | -0.00±0.02 | +0.02±0.02 | -0.00±0.01 | **+0.01±0.02** | +0.00±0.01 | **0.908** |
| **Dönem 1 (%30)** | Gerçek Yeniden Eğitim | -0.00±0.01 | -0.05±0.10 | +0.04±0.06 | -0.08±0.08 | -0.02±0.07 | +0.06±0.10 | -0.00±0.01 | **+0.04±0.03** | -0.00±0.01 | — |
| **Dönem 2 (%100)** | Geri Alma Önizleme (0.2s) | -0.00±0.00 | -0.07±0.02 | +0.04±0.03 | -0.09±0.01 | -0.00±0.01 | +0.06±0.01 | -0.00±0.02 | **+0.05±0.03** | -0.00±0.01 | **0.870** |
| **Dönem 2 (%100)** | Gerçek Yeniden Eğitim | +0.01±0.02 | -0.06±0.10 | +0.03±0.06 | -0.09±0.06 | -0.03±0.05 | +0.09±0.09 | -0.01±0.04 | **+0.16±0.04** | -0.01±0.02 | — |

> **Yorum (30 Kasım 2026'da düzeltildi):** Gerçek VASC geri alma kazancı +0.04±0.03'ten +0.16±0.04'e çıkıyor. Önizleme bunu belirgin biçimde küçük tahmin ediyor (+0.014±0.021 → +0.050±0.025); artış eşleştirilmiş 20 seed'in 17'sinde var, ortalaması 0.036±0.029. VASC testte 52 görüntü (bir görüntü ≈ 2 puan) olduğundan tek koşuda "Karar Eskidi" uyarısı için bu fark zayıf bir sinyal. `c1`'in dengeli doğruluk kazancı Dönem 2'de de gürültü içinde (+0.012±0.015).
>
> `%30` alt-örnekleme yalnız `c1`'e değil **bütün merkezlere** uygulanıyor; sonuç "`c1`'de yeni nadir vaka birikti" diye yorumlanamaz, tüm federasyonun verisi büyürken `c1`'in katkısının değişmesidir.

### 2.2 Gölge Merkez `c0` ve `c2` Özeti

| Merkez | Dönem | Gerçek Geri Alma Kazancı (`bal.acc` / en güçlü sınıflar) | Önizleme vs Gerçek `r` (8 sınıf) |
|---|---|---|---|
| **c0** | Dönem 1 (%30) | `+0.11±0.02` (`BCC +0.50`, `MEL +0.36`, `AK +0.13`) | **0.955** |
| **c0** | Dönem 2 (%100) | `+0.12±0.02` (`BCC +0.50`, `MEL +0.28`, `AK +0.16`) | **0.975** |
| **c2** | Dönem 1 (%30) | `+0.00±0.01` (`BKL +0.06`, `VASC +0.04`) | **0.931** |
| **c2** | Dönem 2 (%100) | `+0.01±0.02` (`BKL +0.10`, `VASC +0.08` — 2× artış) | **0.622** |

### 2.3 Korelasyonların okunması
Yukarıdaki `r` değerleri 20 seed **ortalaması** üzerindendir (8 nokta). Operatörün göreceği tek koşu değerleri daha düşük:

| Merkez | Dönem | r (20 seed ort.) | r (tek koşu, ort.±std) | en kötü seed |
|---|---|---|---|---|
| c0 | %30 | 0.955 | 0.88±0.10 | 0.58 |
| c0 | %100 | 0.975 | 0.92±0.07 | 0.68 |
| c1 | %30 | 0.908 | 0.63±0.36 | −0.47 |
| c1 | %100 | 0.870 | 0.71±0.23 | −0.04 |
| c2 | %30 | 0.931 | 0.55±0.29 | −0.19 |
| c2 | %100 | 0.622 | 0.36±0.36 | −0.48 |
