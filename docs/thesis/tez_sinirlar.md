# Tez — Sınırlar bölümü (taslak)

Tezin "Sınırlar" bölümüne girecek paragraflar. Her madde, dayandığı sonuç dosyasıyla birlikte.

## Karar ömrü: alarmın eskimeyi yakalayamaması

Alarmın eskimeyi yakalayamaması doğrulama bölümünden kaynaklanmamaktadır: aynı koşuda karar test kümesinde verildiğinde de sonuç değişmemiş, doğrulama bölümü kullanılmayan koşuda da eskimelerin çoğu kaçırılmıştır. Neden, tek turluk önizlemenin dışlanan hastanenin birikimli katkısını görememesidir.

*Dayanak (yalnız karantinadaki hastanenin verisi artıyor, kilitli sınıf eşikleri): doğrulamasız koşuda 12 eskimenin 2'si, doğrulamalı koşuda karar doğrulamada verildiğinde de testte verildiğinde de 11 eskimenin 0'ı yakalandı. Kaynak: `results/operator_rule/classtau.txt`, `results/operator_rule_val/valsplit.txt`.*

## Doğrulama bölümünün kapsamı

Federasyon deneyleri hiçbir ayarı test verisine göre seçmediği için sonuçlar doğrudan test kümesinde ölçülmüştür. Bir eşiğe göre karar verilen karar ömrü deneyinde karar, eğitime katılmayan %15'lik bir doğrulama bölümünde verilmiş ve sonuç testte değerlendirilmiştir. Bu koşu eğitim verisinin %85'iyle yapıldığından sayıları, diğer bölümlerdeki LOO ve önizleme sayılarıyla doğrudan karşılaştırılamaz.

## Görüntü düzeyinde bölme

Eğitim/test ayrımı, kullanılan Fed-ISIC2019 (FLamby / Flower) bölmesinden gelir ve görüntü düzeyindedir. Öznitelik dosyalarında lezyon kimliği bulunmadığından aynı lezyonun görüntülerinin farklı kümelere düşmesi engellenmemiştir; testte eğitimle birebir aynı 16 satır tespit edilmiştir. Mutlak başarı değerleri bu nedenle iyimser olabilir. Sonuçlar iki modelin farkına dayandığı için bu etkinin farklarda daha küçük olması beklenir, ancak bu ölçülmemiştir.

## Eşiklerin seçimi

Sınıf bazlı zarar eşikleri (MEL/SCC 5, BCC/AK 10, diğerleri 20 puan) literatürdeki ciddiyet sıralamasından yararlanılarak gösterim amacıyla belirlenmiştir; klinik eşik değildir. Eşikler önceki sonuçlar görüldükten sonra kilitlendiği için kör bir ön kayıt sayılmaz. Sonuçlar eşiğe duyarlıdır; yarı ve iki kat eşiklerdeki sonuçlar ayrıca raporlanmıştır.

## Tek veri bölünmesi

Karar ömrü deneyinde 20 seed yalnızca mini-yığın sırasını değiştirir; hangi %30'un seçildiği ve doğrulama parçası her seed'de aynıdır (`split_seed=42`). "20 seed'in 10'u" gibi sayılar bu nedenle 20 bağımsız gözlem değildir.

## Varsayılan dışlama sebebi

Operatör kuralı bir dışlama sebebi değil, bedel sınırıdır. Karar ömrü deneyinde dışlamanın sebebi (örneğin saldırı şüphesi) varsayılmıştır; deneyde saldırgan ya da bozuk veri yoktur.

## Tek birleştirme kuralı

Karar ömrü deneyi yalnızca FedAvg ile koşulmuştur. Trimmed Mean ve Krum altında karar ömrü ölçülmemiştir.

## Merkezi test havuzu

Önizleme ve ölçüm, altı merkezin test özniteliklerini sunucuda birleştirir. Gerçek bir federasyonda bu ölçüm hastanelerde yapılmalı, sunucuya yalnızca sınıf bazlı toplam sayılar gönderilmelidir. Prototip bu ölçümü merkezi bir test havuzuyla taklit eder.

## Küçük nadir sınıflar

Testte VASC için 52, DF için 55 görüntü vardır; tek bir görüntü yaklaşık 2 recall puanına karşılık gelir. Bu sınıflardaki eskime kararları birkaç görüntünün sonucuna dayanır.

## Sabit öznitelikler

Model, önceden çıkarılmış EfficientNet-B0 öznitelikleri üzerinde doğrusal bir sınıflandırıcıdır. Uçtan uca eğitilen bir ağda eskime deseni farklı olabilir.

## Yalnızca recall

Geri alma kararı sınıf bazlı recall değişimine dayanır. Yanlış pozitiflerin maliyeti (precision) ve sınıf başına etkilenen hasta sayısı gösterilmez: testte NV'de 1 recall puanı yaklaşık 22 hastaya (2242 görüntü), VASC'ta yaklaşık 0,5 hastaya (52 görüntü) karşılık gelir. Recall'un seçilme nedeni, tıbbi taramada kaçırma maliyetinin baskın olmasıdır. Geri alma iki aşamalıdır: önce dışlama sebebinin geçerliliği, sonra sınıf bazlı recall değişiminin bedel sınırlarıyla karşılaştırılması; sistem karar vermez, ödünleşimi gösterir.

## Ağırlıksız ortalama ile kırpma ayrımı

FedAvg merkezleri örneklem büyüklüğüyle ağırlıklandırırken (`c0` tek başına eğitim verisinin %53,4'ünü oluşturur: 9.930 / 18.597), Trimmed Mean her koordinatta uç değerleri kırptıktan sonra kalan merkezlerin eşit ağırlıklı ortalamasını alır. Bu nedenle FedAvg ile Trimmed Mean arasındaki başarım farkının önemli bir bölümü kırpmanın kendisinden değil, örneklem ağırlıklandırmasının kalkmasından (`1/6` eşit ağırlık) kaynaklanmaktadır. Eşit ağırlıklı FedAvg temel çizgisiyle (`scripts/baselines.py`, 5 seed: `0..4`) karşılaştırıldığında merkezi eğitim / ağırlıklı FedAvg / ağırlıksız FedAvg dengeli doğruluk ortalamaları 15 turda `0,439 / 0,384 / 0,324` (`FedAvg − ağırlıksız = 5,9` puan), 50 turda `0,482 / 0,430 / 0,378` (`5,2` puan) ve 100 turda `0,488 / 0,453 / 0,410` (`4,2` puan) düzeyindedir. 50 turda aynı 5 seed üzerinde `FedAvg → Trimmed Mean` toplam dengeli doğruluk kaybı `9,0` puandır (`0,430 → 0,341`; 20 seed taramasında `9,6` puan, `0,435 → 0,339`): bunun `5,2` puanı (%57,9'u; 20 seed farkına oranla %53,8'i) tek başına ağırlıksız ortalamadan, kalan `3,8` puanı (%42,1'i) ise koordinat kırpmadan gelmektedir. Sınıf bazında da (5 seed) `DF` (`0,135 → 0,055` ağırlıksız, `0,055` Trimmed; 20 seed `10,5` puanlık kaybın `8,0` puanı) ve `VASC` (`0,542 → 0,485` ağırlıksız, `0,481` Trimmed; `6,2` puanlık kaybın `5,8` puanı, %93,8'i) kaybının neredeyse tamamını eşit ağırlıklandırma açıklarken, `BCC` (`0,628 → 0,431 → 0,295`) ve `AK` (`0,263 → 0,173 → 0,086`) sınıflarında kırpma belirgin ek kayıp üretmektedir.

*Kaynak: `results/baselines/baselines_summary.csv`, `results/baselines/baselines_per_seed.csv`, `results/r50/attacks_c0_c3/sweep_raw.npz`.*

## Diferansiyel gizlilik muhasebesi ve nominal ε bütçesi

Kayıt düzeyindeki DP-SGD deneylerinde merkez başına gürültü çarpanı $\sigma_k$, Mironov vd. (2019) ve Balle vd. (2020) tarafından tanımlanan alt-örneklemeli Gauss Rényi Diferansiyel Gizlilik (RDP) muhasebecisi kullanılarak, her eğitim kaydının her adımda $q_k = \min(1, B / N_k)$ olasılığıyla bağımsız olarak seçildiği *Poisson alt-örnekleme* varsayımı altında kalibre edilmiştir ($\delta = 10^{-5}$, kırpma eşiği $C = 10.0$). Buna karşılık yerel eğitim döngüsü (`engine.local_train`), standart derin öğrenme uygulamalarıyla uyumlu biçimde her epoch başında yerel veriyi iadesiz karıştırarak (`rng.permutation`) $B = 128$ boyutlu ardışık mini-yığınlara bölmektedir. İadesiz karıştırma ile bağımsız Poisson alt-örnekleme arasındaki gizlilik farkı nedeniyle (Chua vd., 2024), çalışmada bildirilen $\varepsilon \in \{8, 3\}$ değerleri kesin (sertifikalı) $(\varepsilon, \delta)$-DP üst sınırları olarak değil, standart Poisson alt-örnekleme varsayımı altındaki **nominal gizlilik bütçeleri** olarak yorumlanmalıdır.

*Kaynak: `engine.py`, `results/r50/dp_20seeds/sweep_summary.csv`.*

## Erken eğitim rejimi olarak 15 tur sonuçları

Tezin ana RQ1/RQ2 taramaları (`results/r50/`) ile RQ3 önizleme–yeniden eğitim karşılaştırması ve 64 koalisyonluk sınıf bazlı Shapley değerleri (`docs/experiments/rq3_report.md`, `results/r50/rq3/`) 50 federasyon turu üzerinden raporlanmıştır; ilk aşamada alınan 15 turluk sonuçlar yakınsama öncesi bir "erken eğitim rejimi" niteliğindedir (karar ömrü, gölge mod ve operatör kuralı deneyleri ise çok dönemli tasarımları gereği 15'er turluk dönemlerle koşulmuştur). 15 turda saldırısız ve DP'siz FedAvg dahi `DF` sınıfını neredeyse hiç öğrenemediği için (`DF` recall `0,028`, dengeli doğruluk `0,380`; 50 turda `DF` `0,156`, dengeli doğruluk `0,435`), 15 turluk sınıf bazlı maliyetler `DF` kaybını taban etkisi nedeniyle olduğundan küçük göstermektedir: saldırısız Trimmed Mean altında `DF` maliyeti 15 turda `0,025` iken 50 turda `0,105`'e yükselmekte (`VASC` maliyeti ise `0,205`'ten `0,062`'ye inerek en çok kayıp yaşayan nadir sınıf `VASC`'tan `DF`'ye dönmekte), Krum'da `0,028`'den `0,156`'ya, DP (`ε=3`) altında FedAvg'de `0,006`'dan `0,122`'ye çıkmakta ve `c0` etiket çevirme saldırısında 15 turda görülen yapay FedAvg `DF` artışı (`cost_DF = −0,184`) 50 turda ortadan kalkmaktadır (`−0,008`).

Karar ömrü, gölge mod ve operatör kuralı deneyleri (`RQ3-Ek`) kendi tasarımları gereği 15 turluk dönemlere dayanır; ana RQ3 önizleme–yeniden eğitim doğrulaması ve sınıf bazlı Shapley referansı ise 50 turda yeniden üretilmiştir (`docs/experiments/rq3_report.md`). 15 turluk karar ömrü sonuçları tezde açıkça "15 tur" etiketiyle verilir ve 50 turluk RQ1/RQ2/RQ3 sayılarıyla doğrudan karşılaştırılmaz.

*Kaynak: `results/r50/compare_15_vs_50.txt`, `results/r50/attacks_c0_c3/sweep_summary.csv`, `results/r50/dp_20seeds/sweep_summary.csv`, `docs/experiments/rq3_report.md`.*

## Etiket sırasının dolaylı doğrulanması

Özniteliklerin çıkarıldığı `flwrlabs/fed-isic2019` veri kümesi yalnızca `0..7` tam sayı etiketlerini içermekte, orijinal `ISIC_2019_Training_GroundTruth.csv` ve FLamby bölme dosyaları ise lisans kısıtları (CC BY-NC 4.0) nedeniyle depoda yer almamaktadır. Bu nedenle `contract.CLASS_NAMES` içindeki `DF = 5` ve `VASC = 6` sıra eşlemesi orijinal etiket dosyasına karşı görüntü kimliği bazında doğrudan değil, bölmemizdeki sınıf toplamları (`DF = 184 + 55 = 239`, `VASC = 201 + 52 = 253`; toplam `23.247`) ve resmi ISIC 2019 sütun sırası üzerinden dolaylı olarak doğrulanmıştır (FLamby tarafından merkez bilgisi eksik olduğu için çıkarılan `2.084` görüntüde `DF` ve `VASC` örneği bulunmadığından bu iki sınıfın toplam sayıları orijinal ISIC 2019 toplamlarıyla birebir eşleşmektedir).

*Kaynak: `reference/class_distribution.csv`, `reference/features_meta.json`.*

## Tek koşuluk bootstrap güven aralıkları ve sıfır recall sınırı

50 turluk sekiz temel tekil koşu (`seed 0`, `N = 4.650` test görüntüsü) üzerinde sınıf tabakalı yüzdelik bootstrap (`1.000` yeniden örnekleme) ile hesaplanan %95 güven aralığı genişlikleri (`ci_high − ci_low`), dengeli doğrulukta `2,6–5,0` puan (`0,0255–0,0500`) ve `NV`'de (`n = 2.242`) `2,0–4,2` puan (`0,0201–0,0419`) iken, testte 52 görüntüsü bulunan `VASC` sınıfında `17,3–26,9` puana (`0,1731–0,2692`) ve 55 görüntüsü bulunan `DF` sınıfında sıfır olmayan koşularda `9,1–20,0` puana (`0,0909–0,2000`; sıfır recall'lu Krum koşuları dahil tüm koşularda `0,0–20,0` puan) ulaşmaktadır. Ayrıca tek bir koşuda recall değeri sıfır olan sınıflarda (`0/55` `DF` gibi) yüzdelik bootstrap yalnızca sıfırları yeniden örneklediği için `[0, 0]` aralığı döndürmektedir; oysa iki yönlü tam Clopper–Pearson %95 binom üst sınırı `DF` (`0/55`) için yaklaşık `%6,5` (`0,0649`; `VASC` `0/52` için `%6,8`) düzeyindedir. Bu nedenle güven aralığı genişliğinden küçük sınıf bazlı farklar tek bir koşudan iddia edilmemeli; tezdeki karşılaştırmalar eşleştirilmiş 20 seed ortalamalarına dayandırılmalıdır.

*Kaynak: `results/r50/bootstrap/bootstrap_ci_summary.csv`.*

## Nadir sınıflarda tek turluk önizlemenin merkez büyüklüğü tahmincisinin gerisinde kalması

50 turluk saldırısız FedAvg koşularında son tur dışlama önizlemesi, tüm 48 `(merkez, sınıf)` hücresi genelinde sınıf bazlı eğitim örneği payını kullanan basit merkez büyüklüğü tahmincisini (`N3_center_size`) geçse de (tek koşu Pearson $r$: `0,713 ± 0,153` vs `0,615 ± 0,071`, eşleştirilmiş $p = 0,0089$; MAE: `0,0533` vs `0,0577`, $p = 1,5 \times 10^{-4}$), `%1` sıklıktaki nadir sınıflarda (`DF` ve `VASC`) sıralama tersine dönmektedir. 50 turda tek koşu Pearson $r$ değerleri `DF` sınıfında önizleme için `0,187 ± 0,521` iken merkez büyüklüğü tahmincisi için `0,567 ± 0,306` (`20` seed ortalamasında `0,666` vs `0,926`; eşleştirilmiş $p = 0,011$), `VASC` sınıfında ise önizleme için `0,316 ± 0,504` (`19/20` geçerli seed) iken merkez büyüklüğü tahmincisi için `0,645 ± 0,277` (`20` seed ortalamasında `0,427` vs `0,766`; eşleştirilmiş $p = 0,012$) düzeyindedir ve `VASC` ortalama mutlak hatası da önizlemede daha yüksektir (`0,0298` vs `0,0230`, $p = 0,0017$; 15 turluk erken eğitim rejiminde `VASC` sıralaması ters yöndeydi: `0,572` vs `0,244`). Bunun nedeni, 50 tur sonunda model yakınsadığında gerçek yeniden eğitim kayıplarının merkezlerin nadir sınıf örneklem paylarıyla hizalanması, buna karşılık son turdaki tek adımlık önizlemenin önceki 49 turun birikimli ağırlık katkısını geri alamayıp `52–55` görüntülük test kümelerinde çoğunlukla sıfır veya `1` görüntülük (`≈ 2` recall puanı) değişim üretmesidir. Bu nedenle yakınsamış federasyonda tek turluk önizleme nadir sınıflar (`DF`, `VASC`) için tek başına karar dayanağı yapılmamalı, merkezlerin sınıf bazlı veri payları ve koalisyon/Shapley referansıyla birlikte değerlendirilmelidir.

*Kaynak: `docs/experiments/rq3_report.md`, `results/r50/rq3/naive/summary_metrics.csv`, `results/r50/rq3/naive/rq3_naive.json`.*
