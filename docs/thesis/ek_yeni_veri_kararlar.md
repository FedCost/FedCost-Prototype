# **Ek: Yeni Veri Geldiğinde Kararlar**

Nov 5, 2026 · @Umut Kızıltoprak

## **Sorun: model öğreniyor, kararlar donuk kalıyor**

Federe öğrenmede yeni veri için ayrı bir hat gerekmez. Hastane her turda o anki yerel verisiyle eğitim yapar; yeni hastalar bir sonraki turda modele zaten girer.

Otomatik olarak güncellenmeyen şey kararlardır: "X hastanesini dışla" ya da "Trimmed Mean kullan". Bu kararlar verildikleri andaki veriye dayanır. Veri büyüdükçe veya değiştikçe geçerliliklerini yitirebilirler. Örneğin az veriyle başladığı için sapan ve dışlanan bir merkez, nadir sınıf örnekleri biriktikçe en değerli merkez haline gelebilir.

Bu ek, sistemin karar akışını otomatikleştirmeden bu durumu nasıl ele aldığını tanımlar: **yeni veri otomatik karar üretmez, otomatik yeniden sorgulama üretir.** Son karar operatörde kalır.

## **Konsola eklenen üç yetenek**

Üç yetenek de mevcut telemetri ve dışlama önizlemesi mekanizmasını yeniden kullanır; yeni bir veri kanalı gerektirmez.

1. **Karar tazeliği izleme.** Dışlanan hastane telemetri göndermeye devam eder: sınıf başına recall, güncelleme normu ve isteğe bağlı olarak gürültü eklenmiş sınıf sayıları. Bir nadir sınıfta örnek artışı ya da sapmada belirgin düşüş görülürse konsol "bu karar eskimiş olabilir" uyarısı verir ve önizlemeyi yeniden çalıştırır.  
2. **Dahil etme önizlemesi.** Yeni bir hastane katıldığında ya da dışlanan bir hastane geri dönmek istediğinde "hangi sınıf ne kazanır, ne kaybeder" sorusunu cevaplar. Dışlama önizlemesinin simetriğidir: aynı koalisyon modeli, hastaneyle ve hastane olmadan karşılaştırılır.  
3. **Sapma mı, saldırı mı?** Yeni veri gelen hastanenin güncellemeleri aniden sapabilir ve dayanıklı toplama bunu saldırı gibi görür. Sapma, örnek sayısı artan sınıflarda yoğunlaşıyorsa konsol bunu muhtemel meşru değişim (yeni cihaz, yeni hasta profili) olarak işaretler. Tüm sınıflara yayılmış sapma şüpheli kalır. Bu sinyal saldırgan tarafından taklit edilebileceği için güvenlik kanıtı değil, açıklayıcı ipucu olarak sunulur.

Her yeniden değerlendirme ve operatörün sonraki kararı denetim raporuna kaydedilir. Böylece rapor yalnızca kimin dışlandığını değil, kararın ne zaman ve hangi yeni bilgiyle gözden geçirildiğini de gösterir. Aynı tetikleyici yalnızca dışlama kararlarını değil, öneri motorunun birleştirici, DP konumu ve ε önerisini de yeniden hesaplar; böylece "Trimmed Mean kullan" gibi savunma kararları da veriyle birlikte gözden geçirilir.

## **Değişim nasıl fark ediliyor**

Konsol değişimi veriye bakarak değil, dışlanan istemcinin göndermeye devam ettiği özetlerden ve "geri alırsam ne olur" önizlemesinin yeniden hesaplanmasından fark eder.

**Gölge mod.** Dışlanan hastane federasyondan kopmaz: her turda ya da her N turda bir eğitim yapıp güncellemesini ve sınıf bazlı özetini göndermeye devam eder, ama güncellemesi küresel modele katılmaz.

**İzlenen sinyaller:**

* Sınıf başına örnek sayısı (isteğe bağlı, gürültü eklenmiş): nadir bir sınıfta veri birikiyor mu.  
* Küresel modelin istemcinin doğrulama verisindeki sınıf bazlı recall'u: istemcinin farkı hâlâ sürüyor mu.  
* Güncellemenin çoğunluktan sapması (robust birleştiriciye uzaklık, Krum skoru, Trimmed Mean'de kırpılan koordinat oranı): istemci hâlâ aykırı mı.  
* Gölge dahil etme önizlemesi: istemciyle ve istemcisiz kurulan modelin diğer istemcilerdeki sınıf bazlı farkı. Kararın asıl ölçütü budur; diğer üç sinyal bu pahalı hesabın ne zaman yeniden yapılacağını belirleyen ucuz tetikleyicilerdir.

**Karar anının kaydı.** Dışlama kararıyla birlikte kararın dayandığı koşullar da denetim raporuna kaydedilir; örneğin "sapma eşiğin 2 katı, DF sınıfında 12 örnek, geri almak genel recall'u 0,03 düşürüyordu". Bayatlık, bu koşulların artık tutmaması demektir.

**Tetikleme kuralı:**

1. Değişim tespiti: sinyal karar anındaki değerinden belirgin biçimde uzaklaşır (hareketli ortalama ya da CUSUM gibi basit bir yöntemle).  
2. Kalıcılık: değişim K tur boyunca sürer; tek turluk dalgalanma ve tek seferlik manipülasyon elenir.  
3. Önizlemenin yeniden çalıştırılması: gölge dahil etme önizlemesi ve simüle saldırı altındaki kayıp hesaplanır.  
4. Uyarı: öngörülen kazanç operatörün kısıtlarını karşılıyorsa konsol "bu karar eskimiş olabilir" uyarısını kazanılacak ve kaybedilecek sınıflarla birlikte verir.  
5. Operatör kararı: operatör geri alır, bekler ya da reddeder; seçim denetime yazılır.

Tetikleyicilere ek olarak her N turda bir zorunlu yeniden değerlendirme yapılır. Bu aynı zamanda RQ4a'daki "sabit aralıklarla yeniden değerlendirme" tabanıdır.

**Güvenlik önlemleri:**

* Asıl ölçüt diğer istemcilerin değerlendirmesidir; istemcinin kendi raporu yalnızca tetikleyicidir. Sınıf sayılarını şişiren bir saldırgan önizlemeyi tek başına değiştiremez.  
* Kalıcılık şartı ve operatör onayı, çok turlu tutarlı saldırılara (Xie, Fang, Gong, CVPR 2025\) karşı tek başına yeterli değildir; bu nedenle tehdit modelinde ayrıca sınanır.  
* Deneme süreci: geri alınan istemci önce düşük ağırlıkla katılır ve birkaç tur izlenir; sorun çıkmazsa tam ağırlığa geçer. FL-LTD ve FLARE'in otomatik geri dönüşlerinden farkı operatör onayı ve sınıf bazlı bedelin gösterilmesidir. Düşük ağırlık FedAvg için tanımlıdır; tek güncelleme seçen Krum ve koordinat bazlı kırpan Trimmed Mean'de deneme süreci, istemcinin aday kümesine geri alınıp birkaç tur yakından izlenmesi olarak uygulanır.

**Maliyet ve sınırlar:** dışlanan istemcinin gölge modda hesaplamaya devam etmesi gerçek dağıtımda bir katılım anlaşması gerektirir; sınıf sayıları küçük bir sızıntı olduğu için isteğe bağlıdır ve gürültü eklenir; önizleme pahalı olduğu için yalnızca tetiklenince ya da N turda bir çalışır; eşikler ve K değeri RQ4a deneyiyle seçilir.

## **Deney: veri akışı senaryoları ve RQ4**

**RQ4 — Kararların ömrü.** Az veriyle verilen dışlama ve savunma kararları, veri büyüdükçe ne sıklıkla yanlış hale geliyor ve bunun sınıf bazında bedeli ne?

Fed-ISIC2019 statiktir, ancak veri gelişi simüle edilebilir. Özellikler önceden çıkarıldığı için bu senaryolar ek hesaplama yükü getirmez. Senaryolar veri setine özgü değildir; aynı kurulum ikinci veri setinde (Dirichlet ile bölünmüş CIFAR-10) de koşulur ve sınıf adları yalnızca ayar dosyasından gelir.

| Senaryo | Kurulum | Ölçülen |
| :---- | :---- | :---- |
| Kademeli veri gelişi | Her merkez verisinin %30'uyla başlar, kalanı belirli turlarda eklenir | Erken dışlama kararlarının sonradan yanlışa dönme oranı |
| Geç gelen nadir sınıf | Bir merkezin DF ve VASC örnekleri T. turdan sonra gelir | Krum/Trimmed Mean'in o merkezi dışlayıp dışlamadığı, nadir sınıf recall kaybı |
| Geç katılan merkez | 6 merkezden biri federasyona T. turda katılır | Dahil etme önizlemesinin gerçek kazançla uyumu |

Altı istemciyle kesin sınıf bazlı Shapley her aşamada yeniden hesaplanabilir (64 koalisyon). Bu, önizlemenin sadakatini yalnızca tek bir anda değil, zaman boyunca ölçmeyi sağlar ve RQ3'ü doğal olarak genişletir.

Savunma demosuna ikinci bir sahne eklenir: başta küçük olduğu için dışlanan merkez, nadir sınıf verisi geldikçe konsolda "yeniden değerlendir" uyarısı üretir ve operatör onu geri alır.

## **Kapsam ve iş bölümü**

* **Yenilik iddiası.** Kavram kayması altında federe öğrenme ayrı bir literatürdür; burada kaymayı yönetmek iddia edilmez. Katkı, savunma ve dışlama kararlarının veriyle birlikte eskimesini ölçmek ve operatöre görünür kılmaktır. Kayma ile zehirleme ayrımı, itibar kurtarma ve katılım öncesi değerleme de ayrı literatürlerdir; bkz. Literatürdeki konum.  
* **Mahremiyet.** Sınıf bazlı örnek sayısı küçük bir sızıntı sayılabilir. Bu alan isteğe bağlıdır ve gönderilirse gürültü eklenir.  
* **Otomasyon sınırı.** Çekirdek tasarım insan onaylıdır. "Tahmini nadir sınıf kaybı eşiği aşarsa dışlamayı engelle" gibi bir politika modu isteğe bağlı uzantı ya da gelecek çalışmadır.

| Üye | Bu ekteki payı |
| :---- | :---- |
| Umut Kızıltoprak | Veri akışı senaryolarının federasyona eklenmesi, savunmaların bu senaryolarda koşturulması |
| Şevval Gürler | Önizlemenin yeniden çalıştırılması, zamansal Shapley referansı, RQ4 analizi |
| Ömer Bülent Gürer | Tazelik uyarıları, dahil etme ekranı, denetim raporuna yeniden değerlendirme kaydı |

## **Literatürdeki konum (Kasım 2026 ön taraması)**

Dört parçayı FedCost'taki biçimiyle, yani operatör kararı, sınıf bazlı sinyal ve "karar eskidi" tetikleyicisiyle birlikte yapan bir çalışma bulunamadı. Ancak her parçanın literatürde kısmi bir karşılığı var:

* Karar tazeliği (kısmen yapılmış). FLARE (arXiv 2511.14715) itibar azalması ve kurtarma, FedDLAD'ın Pardon modülü (IJCAI 2025\) yanlış dışlananları geri alma, FL-MalDrift (Scientific Reports 2025\) kayan istemciyi stabilleşene kadar dışarıda tutma yapıyor. Hepsi otomatik ve tek bir güven skoruna dayanıyor; "karar eskidi" uyarısı ve operatör onayı yok. FL-LTD (arXiv 2601.20915) bildirilen kayıp eğilimi düzelince istemciyi sabit sayıda temiz turdan sonra otomatik olarak tam ağırlığa döndürüyor. Gorkhali ve Shrestha (arXiv 2026\) sorunlu sitenin duraklatılıp düzeltilince yeniden katılmasını öneriyor, ama bu kararın nasıl verileceğini ve bedelini göstermiyor.  
* Dahil etme önizlemesi (kısmen yapılmış). FedBary (CVPR 2024\) ve Collaboration Equilibrium (KDD 2022\) istemciyi katılımdan önce değerliyor. Sınıf bazlı ve savunma/DP maliyetiyle birlikte sunulan bir önizleme bulunamadı. Hakem bunu "leave-one-out'un tersi" olarak görebilir; katkı yöntemde değil, savunmalarla etkileşimde ve denetim izinde. FedC²I (arXiv 2410.03315) sınıf bazlı leave-one-out etkisini ölçüyor ama yalnızca kişiselleştirilmiş ağırlık için kullanıyor. Bujotzek ve ark. (RACOON, JAMIA 2025\) rastgele site eklemenin performansı düşürebildiğini gösteriyor ve bir sitenin katılımını eğitimden önce değerlendiren göstergeleri gelecek çalışma olarak öneriyor; bu, dahil etme önizlemesinin doğrudan gerekçesi.  
* Sapma mı, saldırı mı (kısmen yapılmış). FLTracer (arXiv 2310.13424) kademeli değişimi iyi huylu, ani değişimi saldırı sayıyor; Korycki ve Krawczyk (Machine Learning 2022\) federe olmayan akış verisinde aynı ayrımı yapıyor. Sınıf sayısı büyümesine dayanan bir ölçüt bulunamadı. Konunun geniş bir literatürü var (AdaAggRL, AAAI 2025; EnCAgg, 2026; SimGuard, 2026); bu nedenle ayrımın kendisinde yenilik iddia edilmiyor.  
* Karar ömrü, RQ4 (bulunamadı). Erken dışlama kararlarının veri biriktikçe ne sıklıkla geçersiz kaldığını ölçen bir çalışma yok; bu ekin en özgün kısmı. En yakın dayanak, Shapley katkılarının turlar arasındaki oynaklığını gösteren çalışma (arXiv 2405.08044, IJCNN 2025).

En ciddi itiraz: Szeląg ve ark. (IACR ePrint 2025/510), bağlantıyı kesip başka bir saldırı stratejisiyle yeniden bağlanan kötü niyetli istemciler karşısında Krum ve Trimmed Mean'in yetersiz kaldığını gösteriyor (tek koşu, anlamlılık testi yok). Yeniden dahil etme önerisi bu nedenle tehdit modelinde ayrıca ele alınmalı.

## **Literatüre göre güncellenen kararlar**

* İddia edilecekler: dışlama ve dahil etme önizlemesinin aynı arayüzde, sınıf bazlı ve savunma/DP maliyetiyle birlikte sunulması; karar tazeliği kavramı ve tetikleyicisi; karar ömrünün ilk ampirik ölçümü. "İlk" yerine "taradığımız literatürde (2019 ila Kasım 2026\) karşılığını bulamadığımız" ifadesi kullanılacak.  
* İddia edilmeyecekler: kavram kayması tespiti, kayma ile zehirleme ayrımı, itibar kurtarma, katılım öncesi değerleme ya da sınıf bazlı katkı ölçümünde yenilik; sınıf sayısı sinyalinin saldırıya karşı sağlam olduğu.  
* Sınıf sayısı sinyali taklit edilebilir: saldırgan bildirdiği sınıf sayılarını şişirip zehirlemeyi o sınıflara yoğunlaştırabilir. Sinyal güvenlik kanıtı değil, operatöre sunulan açıklayıcı ipucu olarak gösterilecek; bildirilen sayıların doğrulanamadığı tehdit modelinde yazılacak.

## **Ek araştırma soruları ve karşılaştırma tabanları**

* RQ4a, tetikleyici kalitesi: tazelik tetikleyicisinin iyi huylu kayma ve saldırı senaryolarında isabeti ve yanlış alarm oranı. Tabanlar: sabit aralıklarla yeniden değerlendirme, FLARE tarzı itibar kurtarma ve FedDLAD tarzı Pardon.  
* RQ4b, güvenlik bedeli: sınıf sayılarını şişiren uyarlanabilir bir saldırgan karşısında yeniden kabul önerisinin ürettiği yanlış kabul oranı.  
* Karar ömrü ölçütleri: karar çevrilme oranı, kararın yarı ömrü ve karar eskiyken kaybedilen nadir sınıf recall'u.

## **Yapılacaklar**

* Umut Kızıltoprak: uyarlanabilir saldırgan senaryosu (sınıf sayılarını şişiren ve yeniden bağlanan istemci); FLARE ve FedDLAD Pardon'un basitleştirilmiş sürümlerini taban olarak motora eklemek; Consensus taramasında S10 sorgusu (tamamlandı).  
* Şevval Gürler: zamansal Shapley oynaklığını arXiv 2405.08044 ile karşılaştırmak; karar çevrilme oranı ve yarı ömür ölçütlerini RQ4 analizine eklemek; Consensus taramasında S11 sorgusu.  
* Ömer Bülent Gürer: tazelik uyarısında sınıf sayısı sinyalini "açıklayıcı ipucu" olarak etiketlemek; yeniden kabul ekranına tehdit uyarısı ve operatör onayı eklemek; Flower ve NVIDIA FLARE belgelerinde karantina ve yeniden kabul iş akışı olmadığını konumlandırma için kaydetmek; Consensus taramasında S12 sorgusu (tamamlandı).