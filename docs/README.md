# FedCost belgeleri — dizin

Kural: **sayıların kaynağı repo, tez metninin kaynağı Drive.** Her belge tek yerde yaşar; öteki yerde kopyası ya da bağlantısı bulunur. Drive kopyalarının başında kaynak commit ve tur rejimi yazılır.

| Klasör | İçerik | Drive karşılığı | Kanonik |
|---|---|---|---|
| [`experiments/`](experiments/README.md) | Deney raporları, küçük özet csv'ler, yeniden üretme komutları | `04_Deneyler` | Repo |
| [`thesis/`](thesis/) | Tez bölümü taslakları ve kilitli protokoller | `06_Yazım` | Drive (repo kopyası referans) |
| [`literature/`](literature/) | Literatür denetimi, konumlandırma, tarama yönergesi | `02_Literatür` | Drive |
| [`project/`](project/) | Drive README kopyası, prototip durum belgesi | `00_Başlangıç ve Yönetim` | Drive |
| [`archive/`](archive/) | Geçersiz belgeler (kullanmayın) | `99_Arşiv` | — |
| `thesis_proposal.md`, `prototype_plan.md` | Öneri ve prototip haftası planı (CLAUDE.md bu yollara bağlı) | `01_Öneri` | Drive |

## Tez bölümleri (`thesis/`)

| Belge | Ne için |
|---|---|
| [`tez_sinirlar.md`](thesis/tez_sinirlar.md) | Sınırlar bölümü paragrafları, her biri kaynak dosyasıyla |
| [`gecici_esik_protokolu.md`](thesis/gecici_esik_protokolu.md) | Sınıf bazlı eşik protokolü (2 Aralık'ta kilitlendi; scriptler buna bağlı) |
| [`ek_yeni_veri_kararlar.md`](thesis/ek_yeni_veri_kararlar.md) | Yeni veri geldiğinde kararlar (RQ3-Ek tasarımı) |
| [`geri_alma_ve_karar_omru_genel_ozet.md`](thesis/geri_alma_ve_karar_omru_genel_ozet.md) | Geri alma önizlemesi ve karar ömrü genel özeti (15 tur) |

## Git dışında tutulan yerel belgeler

- `docs/tez_karar_omru.md`, `docs/karar_omru_zaman_cizelgesi.png`, `docs/FedCost_Literatur_ve_Kaynakca.{md,html}`: `.git/info/exclude` ile kasıtlı olarak yerelde. Tez metni Drive `06_Yazım` sürümüdür.
- `reports/`: kişisel çalışma notları (görev defteri, sorumluluklar, okuma planı).
- `.hc-reports/`: helper görev dosyaları ve ham raporlar; biten raporlar `experiments/` altına taşınır.
- `results/`, `runs/`: ham deney çıktıları (büyük; git dışı).
