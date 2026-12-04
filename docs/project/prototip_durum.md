# **FedCost Prototipi: Durum, Yetenekler ve Kapsam**

*Durum tarihi: 5 Kasım 2026\. Anlatılan sürüm: GitHub FedCost/FedCost-Prototype, main dalı, commit b9b986f (13 Ekim 2026).*

## **Özet**

Prototip, "savunma ya da dışlama kararının bedelini hangi hastalık sınıfı ödüyor" sorusunu gerçek Fed-ISIC2019 öznitelikleri üzerinde uçtan uca ölçebiliyor. Federasyon motoru, 64 koalisyonluk Shapley referansı ve operatör konsolu birbirine bağlı çalışıyor; motorun ürettiği sonuçlar bağımsız olarak hesaplanan referansla 20 seed'in hepsinde birebir aynı.  
İlk bulgular tezin ana iddiasını destekliyor: Trimmed Mean ve Krum saldırı yokken de belirgin bir bedel çıkarıyor ve bu bedel en yaygın sınıf NV'ye değil, BCC, MEL ve VASC'ye düşüyor. Konsoldaki hızlı dışlama önizlemesi bedelin yönünü ve merkez sıralamasını büyük ölçüde doğru veriyor, ancak büyüklüğünü yaklaşık 1.5 kat küçük tahmin ediyor. Otomatik "saldırgan / değerli merkez" tanısı gerçek veride tutarsız çıktığı için kaldırıldı; karar operatöre bırakılıyor.

## **Sistemin parçaları**

| Parça | Sorumlu | Dosyalar | Ne yapıyor |
| :---- | :---- | :---- | :---- |
| Ortak sözleşme | Ekip | contract.py | Öznitelik, tur logu ve istemci güncellemesi dosya biçimlerini sabitler. Üç parça yalnızca bu dosya üzerinden konuşur. |
| Federasyon motoru | Umut | engine.py, fedcost\_flwr/, scripts/sweep.py | EfficientNet-B0 öznitelikleri üzerinde doğrusal softmax başlığını federe olarak eğitir. FedAvg, Trimmed Mean ve Krum kurallarını, etiket çevirme saldırısını ve merkez dışlamayı (LOO / özel koalisyon) destekler. Her tur için sınıf bazlı recall, istemci telemetrisi ve istemci ağırlıklarını kaydeder. Aynı mantık Flower 1.39 (Message API) üzerinden de çalışır. |
| Shapley referansı | Şevval | reference/ | 64 koalisyonun tamamını 20 seed ile baştan eğitir; her merkezin her sınıfa katkısını (kesin Shapley) ve her merkezin dışlanma bedelini (LOO) verir. Önizlemenin doğruluğunu ölçmek için gerçek değer olarak kullanılır. |
| Operatör konsolu | Bülent | app.py, preview.py, audit\_log.py | Streamlit arayüzü: tur bazlı sınıf recall'u, istemci telemetrisi, dışlama önizlemesi, savunma karşılaştırması ve denetim kaydı. |

## **Prototipin yapabildikleri**

> * Altı merkezli gerçek Fed-ISIC2019 bölünmesinde (8 sınıf, 18.597 eğitim, 4.650 test görüntüsü) FedAvg, Trimmed Mean ve Krum ile 15 turluk federasyon koşturmak; tek koşu yaklaşık 1.5 saniye sürüyor.  
> * Merkez 0'da etiket çevirme saldırısı ile saldırılı koşular üretmek.  
> * Bir ya da birkaç merkezi baştan dışarıda bırakarak koşturmak (LOO ve özel koalisyonlar).  
> * Her tur için 8 sınıfın global recall'unu, her merkezin kendi test verisindeki recall'unu, güncelleme normunu ve savunmanın o merkezi dışlayıp dışlamadığını gerekçesiyle kaydetmek. Trimmed Mean için "dışlandı" bilgisi, merkezin koordinatlarının yarısından fazlasının kırpıldığı anlamına gelir; merkez tamamen atılmaz.  
> * 20 seed × 3 kural × saldırılı/saldırısız tarama yapıp sınıf bazlı bedel tablolarını ortalama ± standart sapma olarak üretmek (scripts/sweep.py).  
> * Konsolda bir veya birkaç merkezi seçip "şimdi dışlarsam ne olur" sorusuna, yeniden eğitim yapmadan, kaydedilmiş ağırlıkları yeniden toplayarak anında yanıt vermek.  
> * Saldırısız FedAvg koşularında bu önizlemeyi Şevval'in yeniden eğitim referansıyla yan yana göstermek.  
> * Operatörün "dışla" veya "federasyonda tut" kararını gerekçesi ve önizleme özetiyle denetim kaydına yazmak ve CSV olarak indirmek.  
> * Konsoldan yeni bir gerçek motor koşusu başlatmak (kural, saldırı, dışlanan merkezler, seed ve tur sayısı seçilerek).

## **Doğrulama**

> * Otomatik testler: 23 test, temiz bir klonda da geçiyor. Sözleşmeye uygunluk, seed ile tekrarlanabilirlik, Flower katmanının tek turu ve LOO davranışı test ediliyor.  
> * Motor ile referans: FedAvg tam federasyon sonucu 20 seed'in hepsinde Şevval'in koalisyon tablosuyla birebir aynı. Merkez 0 ve merkez 2 dışlanarak yapılan LOO koşuları da referansla birebir eşleşiyor.  
> * Konsol ile motor: önizlemenin hesapladığı "tam model" recall'u, FedAvg, Trimmed Mean, Krum ve LOO koşularının hepsinde motorun logladığı değerle aynı.  
> * Arayüz: beş sekme gerçek koşularla tarayıcıda denendi; saldırılı, LOO ve sentetik koşular doğru etiketleniyor.

## **İlk bulgular**

### **Savunmaların bedeli (RQ1)**

Saldırı yokken, 20 seed ortalaması (± standart sapma), 15\. tur:

| Kural | Dengeli doğruluk | MEL | NV | BCC | VASC | DF |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| FedAvg | 0.38 ± 0.01 | 0.47 | 0.91 | 0.61 | 0.40 | 0.03 |
| Trimmed Mean | 0.26 ± 0.02 | 0.34 | 0.95 | 0.20 | 0.20 | 0.00 |
| Krum | 0.15 ± 0.00 | 0.15 | 0.98 | 0.04 | 0.00 | 0.00 |

> * Trimmed Mean saldırı yokken dengeli doğruluktan 12 puan kaybettiriyor. Kaybın büyük kısmı BCC'de (41 puan) ve VASC'de (20 puan); NV ise 4 puan artıyor.  
> * Trimmed Mean, en büyük ve en değerli merkez olan merkez 0'ı 20 seed'in her turunda "dışlandı" olarak işaretliyor.  
> * Krum her seed'de ve her turda yalnızca en küçük merkezi (merkez 5, 351 görüntü) seçiyor; diğer beş merkez dışlanıyor. Model neredeyse yalnızca NV tanıyor ve VASC recall'u 0.40'tan 0'a düşüyor.  
> * Merkez 0'da etiket çevirme saldırısı altında FedAvg 0.16'ya düşüyor, Trimmed Mean 0.23'te kalıyor. Savunma bu durumda işe yarıyor, ancak bedelini yine BCC ve VASC ödüyor.

Sentetik veride beklenen "en büyük kayıp DF ve VASC'de" örüntüsü gerçek veride kısmen tutmadı: DF, savunma olmadan da öğrenilmiyor (recall 0.03), en değerli merkez merkez 0 ve en büyük kayıp BCC'de.

### **Merkez dışlamanın bedeli**

FedAvg, seed 0: merkez 0 dışarıda bırakıldığında dengeli doğruluk 0.370'ten 0.248'e düşüyor; MEL recall'u 0.49'dan 0.12'ye, BCC 0.74'ten 0.07'ye iniyor. Merkez 2 dışarıda bırakıldığında ise dengeli doğruluk değişmiyor (0.376). Hangi merkezin dışlandığı, hangi hastalığın tespitinin çöktüğünü belirliyor.

### **Hızlı önizleme ne kadar doğru (RQ3)**

Saldırısız FedAvg, son tur, 20 seed; her seed için 6 merkez × 8 sınıf karşılaştırıldı (50 tur ana rejim ve 15 tur erken eğitim rejimi; ayrıntı: `docs/experiments/rq3_report.md`):

| Ölçüm | Sonuç (50 tur) | Sonuç (15 tur) |
| :---- | :---- | :---- |
| Tek bir koşuda önizleme ile yeniden eğitim arasındaki korelasyon | Ortalama 0.71 ± 0.15 (en kötü seed 0.31, en iyi 0.88) | Ortalama 0.68 ± 0.14 (en kötü seed 0.41, en iyi 0.87) |
| 20 seed ortalaması alındığında korelasyon | 0.94 | 0.90 |
| Gerçek etkinin 2 puandan büyük olduğu hücrelerde yön tutarlılığı | 22 hücrenin 19'u | 20 hücrenin 19'u |
| Ortalama mutlak etki, önizleme / yeniden eğitim | 0.022 / 0.042 (medyan oran 1.95×) | 0.026 / 0.045 |
| Merkezlerin dengeli doğruluk bedeli sıralaması, korelasyon | 0.96 | 0.99 |

Önizleme büyük merkezlerde (0, 1, 2\) iyi çalışıyor (merkez başına korelasyon 50 turda sırasıyla 0.99, 0.89 ve 0.73; 15 turda 0.91 ile 0.92 arası); küçük merkezlerde (3, 4, 5\) etki seed gürültüsünün altında kaldığı için ayırt edici değil. Tüm 48 hücre genelinde önizleme, sınıf bazlı eğitim payını kullanan merkez büyüklüğü tahmincisini (`N3`) 50 turda da geçiyor (tek koşu korelasyonu 0.713 vs 0.615), ancak nadir sınıflarda (DF ve VASC) 50 turda basit merkez büyüklüğü tahmincisinin gerisinde kalıyor. Bedeli küçük tahmin etmesinin nedeni, son turda bir merkezi çıkarmanın o merkezin önceki turlarda modele kattığını geri almaması. Bu karşılaştırma yalnızca FedAvg için yapıldı; Trimmed Mean ve Krum için yeniden eğitim referansı yok.

## **Konsol nasıl okunmalı**

> * **Sınıf Bazlı İlerleme:** her sınıfın recall'unun turlar boyunca seyri. Doğrudan motor logu, güvenilir.  
> * **İstemci Telemetrisi:** her merkezin kendi test verisindeki başarısı ve o turda savunma tarafından işaretlenip işaretlenmediği. Bir merkezin test verisinde bulunmayan sınıflar boş gösterilir.  
> * **Dışlama Önizleme:** yön ve sıralama için kullanılmalı, kesin miktar olarak okunmamalı. AK, DF ve SCC çubukları taralı gösterilir; bu sınıflar zayıf öğrenildiği için değişimleri seed gürültüsü içindedir. Tek bir koşudaki sayılar seed'den seed'e belirgin oynar.  
> * **Savunma Karşılaştırması:** seçilen koşuların son tur recall'ları yan yana. Varsayılan olarak saldırısız FedAvg, Trimmed Mean ve Krum koşularıyla açılır.  
> * **Denetim Raporu:** operatör kararlarının gerekçeli kaydı.

Koşu listesinde gerçek motor koşuları ve sentetik (uydurma eğrili) demo koşuları ayrı etiketlenir. Bulgu olarak yalnızca gerçek motor koşuları kullanılmalı.

## **Kapsam ve sınırlar**

**Kapsam içinde:** dondurulmuş EfficientNet-B0 öznitelikleri üzerinde doğrusal başlık, üç toplama kuralı, tek bir saldırı türü (merkez 0'da etiket çevirme), LOO ve özel koalisyonlar, tek makinede simülasyon.  
**Kapsam dışında:**

> * Görüntüler üzerinde uçtan uca derin ağ eğitimi.  
> * Diferansiyel gizlilik (RQ2'nin DP kolu henüz yok).  
> * Gerçek dağıtık kurulum; Flower yalnızca simülasyon modunda kullanılıyor.  
> * Sapma açıklaması ve otomatik "saldırgan / değerli merkez" tanısı. İlk sürümdeki tanı etiketleri gerçek veride dürüst merkezleri saldırgan, saldırganı değerli olarak işaretlediği için kaldırıldı.

**Bilinen sınırlar:**

> * Tek seed'lik sonuçlar gürültülü; sınıf recall'u seed'den seed'e 0.09'a kadar oynuyor. Tezdeki iddialar 20 seed ortalamasına dayanmalı.  
> * DF (test kümesinde 55 görüntü) ve VASC (52 görüntü) çok küçük; bir görüntü yaklaşık 2 recall puanı demek.  
> * DF ve VASC etiket sırası sınıf frekanslarıyla kontrol edildi, orijinal etiket dosyasıyla henüz doğrulanmadı.  
> * Flower yolu ile numpy motoru aynı seed'de farklı sayılar üretiyor (Trimmed Mean seed 0: 0.248 ve 0.279). Sayıların istemci başına rastgele sayı akışı farkından mı geldiği henüz incelenmedi; tezdeki tablolar numpy motorundan üretiliyor.  
> * Öznitelikler bulunmadığında önizleme, tur telemetrisinden kaba bir tahmin üretiyor; konsol bu durumda uyarı gösteriyor.

## **Açık işler**

> * Trimmed Mean ve Krum için yeniden eğitim referansı (RQ3'ü FedAvg dışına genişletmek için).  
> * Diferansiyel gizlilik kolunun eklenmesi (RQ2).  
> * Önizleme–yeniden eğitim karşılaştırmasını üreten betiğin depoya eklenmesi (şu an ham sonuç yalnızca results/rq3\_preview\_vs\_retrain.npz içinde).  
> * Konsol üzerinde yerelde süren ve henüz GitHub'a gönderilmemiş bir çalışma var (koşu favorileri, yeniden adlandırma ve silme, nadir sınıf uyarısı, tüm merkezler dışlandığında önizlemenin düzeltilmesi). Bu doküman o değişiklikleri kapsamıyor.  
> * Drive'daki "FedCost\_Prototipi\_Tam\_Kapsamli\_Rapor" belgesi önizleme için r \= 0.90 değerini tek koşu sonucu gibi sunuyor; bu değer 20 seed ortalamasına ait, tek koşuda ortalama 0.68.

## **Çalıştırma**

Gereksinimler: Python 3.11 veya üstü, pip install \-r requirements.txt, gerçek öznitelikler için features/ klasöründe 12 adet .npz dosyası (lisans gereği depoda yok; Şevval'den alınır).

> * Tek koşu: python engine.py \--agg trimmed \--rounds 15 \--seed 0 (saldırı için \--attack 0\)  
> * 20 seed taraması: python scripts/sweep.py \--seeds 20  
> * Flower ile tek koşu: scripts/flwr\_run.sh trimmed 15  
> * Konsol: streamlit run app.py  
> * Testler: pytest \-q