# Geçici sınıf bazlı eşik protokolü (taslak, 1 Aralık 2026)

## KİLİT (2 Aralık 2026, yeniden analiz çalıştırılmadan önce)

Umut'un onayıyla kilitlendi. Aşağıdaki tanımlar yeniden analizin sonucu görülmeden yazıldı ve sonradan değiştirilmez.

- **Ana sonuç:** operatör kuralı deneyi (`results/operator_rule/raw.npz`) sınıf bazlı temel eşiklerle yeniden okunur:
  MEL 5, NV 20, BCC 10, AK 10, BKL 20, DF 20, VASC 20, SCC 5 puan.
- **Ek analizler:** sıkı set (½×: 2,5 / 5 / 10), gevşek set (2×: 10 / 20 / 40) ve bütün sınıflarda 5 puan (önceki sonuç).
- **Değişmeyenler:** K = 3 tur, 15. turda karar ve 60. turda yeniden kontrol, aynı kural iki karar anında da uygulanır; senaryolar ve A/B yarı kontrolü önceki raporla aynı.
- **Uygulanmayan:** §3'teki güven aralığı kuralı bu yeniden analizde kullanılmaz; K = 3 kalıcılık kuralı korunur.
- Yeni eğitim veya koşu yoktur; yalnızca kayıtlı önizleme ve gerçek değerler yeniden okunur.
- Sonuç ne çıkarsa iki set yan yana raporlanır.

**Ekip içi. Dermatoloğa formdan önce gönderilmez** (önerilen sayılar yanıtı etkiler).

Durum: "literatürden yararlanan, gösterim amaçlı eşikler". Klinik olarak onaylanmış değildir.
Aşağıdaki sayılar ekip onayıyla kilitlenene kadar taslaktır.

## 1. Kaynaklar neyi destekliyor?

| Sınıf | Kaynakta bulunan | Geçici düzey |
|---|---|---|
| MEL | Metastaz ve ölüm potansiyeli yüksek riskli kanser [1] | Yüksek |
| SCC | Metastaz %1,9-2,6 (8.997 tümör) [2]; 985 hastada nodal metastaz %3,7, hastalığa özgü ölüm %2,1 [3] | Yüksek |
| BCC | Nadir metastaz, gecikmede belirgin yerel doku hasarı [4] | Orta |
| AK | SCC'ye ilerleme 1 yılda %0,60, 4 yılda %2,57 [5]; derleme güvenilir tahmin verilemeyeceğini söylüyor [6] | Orta |
| NV, BKL, DF, VASC | İyi huylu; bu dört sınıf için ayrı kaynak incelenmedi | Düşük |

Bu kaynaklar **düzey sıralamasını** destekler, **puan değerlerini** vermez.
İlerleme ve metastaz oranları doğrudan recall eşiğine çevrilemez. Orta düzeyde AK ile BCC'yi
aynı yere koymak da ekip yargısıdır.

## 2. Geçici eşikler (izin verilen en büyük recall kaybı, puan)

| Düzey | Sıkı (½×) | Temel (1×) | Gevşek (2×) |
|---|---|---|---|
| Yüksek: MEL, SCC | 2,5 | **5** | 10 |
| Orta: BCC, AK | 5 | **10** | 20 |
| Düşük: NV, BKL, DF, VASC | 10 | **20** | 40 |

- **5 puanın dayanağı:** ADAE çalışması, melanom duyarlılığı için en çok %5 eşdeğer-altı olmama payı
  önceden belirlemiş [7]. Yalnızca melanom ve tek bir YZ aracı için emsaldir; hastane dışlama için değildir.
  SCC'ye uygulanması ekip varsayımıdır.
- **1:2:4 oranı ekip varsayımıdır**, hiçbir kaynaktan gelmez.
- Duyarlılık analizi: yukarıdaki üç set ve ayrıca bütün sınıflarda tek eşik (5 puan).
- Bir taban recall değeri konmuyor: incelenen kaynaklardan sınıf bazlı güvenilir bir taban çıkmadı.

## 3. Karar kuralı

Kayıp = recall(hastane dahil) − recall(hastane hariç). Her sınıf için %95 güven aralığı:

- Aralığın alt ucu eşiğin üstünde: **yeniden değerlendirme alarmı**
- Aralığın üst ucu eşikte veya altında: **bu sınıf için kabul edilebilir**
- Diğer: **veri yetersiz, operatöre bırak**

Aralık test görüntüleri ve seed üzerinden birlikte yeniden örneklemeyle hesaplanır; aynı görüntülerde
iki modelin farkı eşleştirilmiş tutulur. Bir sınıftaki kazanç diğerinin kaybını telafi etmez.
Sekiz sınıfa birden bakıldığı için yanlış alarm oranı ayrıca raporlanır. Alarm otomatik geri alma yapmaz.

## 4. Bağımsızlık ve sınırlar

- Bu taslak yazılırken c0-c2 sonuçları görülmüştü; eşikler **kör ön kayıt sayılmaz**.
- Mevcut 20 seed yalnızca kuralı geliştirmek için kullanılır. Doğrulama kilitten sonra yapılır; yeni seed
  aynı test görüntülerini kullandığından tek başına bağımsız doğrulama değildir, ayrı doğrulama verisi gerekir.
- Kaynaklardaki ölçütler (metastaz, ikili melanom duyarlılığı) 8 sınıflı recall ile aynı şey değildir.
- Dermatolog yanıtı gelirse bu set silinmez; iki set yan yana raporlanır.

## Kaynaklar

[1], [2], [3], [4], [5] ve [6] için PubMed özeti, [7] için tam metindeki yöntem bölümü okundu.

1. Cochrane 2018, CD013186: https://pubmed.ncbi.nlm.nih.gov/30521691/
2. Brougham ve ark., 2012: https://pubmed.ncbi.nlm.nih.gov/22592943/
3. Schmults ve ark., 2013: https://pubmed.ncbi.nlm.nih.gov/23677079/
4. StatPearls, Basal Cell Carcinoma: https://pubmed.ncbi.nlm.nih.gov/29494046/
5. Criscione ve ark., 2009: https://pubmed.ncbi.nlm.nih.gov/19382202/
6. Werner ve ark., 2013: https://pubmed.ncbi.nlm.nih.gov/23647091/
7. ADAE prospektif doğrulama, npj Digital Medicine 2023: https://www.nature.com/articles/s41746-023-00872-1
