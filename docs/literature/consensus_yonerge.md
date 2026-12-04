# **Consensus Taraması Yönergesi ve Görev Dağılımı**

*5 Kasım 2026 · Umut Kızıltoprak, Şevval Gürler, Ömer Bülent Gürer*

## **Amaç**

Danışmanımız, FedCost ile ilişkili makaleleri Consensus üzerinden taramamızı ve bu makalelerin araştırma boşluğu (research gap) kısımlarına bakmamızı istedi. Hedef, başka yazarların açıkça "gelecek çalışma" ya da "sınırlılık" olarak bıraktığı soruları toplamak ve FedCost'un bunlardan hangilerini cevapladığını göstermek. Bu liste, yenilik iddiamızın en güçlü dayanağı ve tezin giriş bölümündeki "literatürde eksik olan" paragrafının kaynağı olacak.  
Elimizde iki örnek zaten var: Lethe (2026) silme zorluğunu sınıf desteğinden tahmin etmeyi, OptiGradTrust (2026) ise site bazlı analizi gelecek çalışmaya bırakıyor. Taramanın amacı bu türden boşlukları sistematik biçimde bulmak.  
Tüm kayıtlar [Literatür Tablosu](https://docs.google.com/spreadsheets/d/1BewfuDMrVdI7jkGeplKgmR7hWaU2-rJvRqftPMMzQn4/edit)'nun Görev Dağılımı, Consensus Sorguları, Araştırma Boşlukları ve Özet sekmelerinde tutulacak. Bağlam için [FedCost Akademik ve Sektörel Konumlandırma](https://docs.google.com/document/d/1qwdAyibP6PQcKiU3nX4gjZM34oshsyAC05Fh9YqqsIc/edit) dokümanı ve aynı tablonun Literatür sekmesi okunmalı.

## **Görev dağılımı**

Her kişi kendi teknik sorumluluk alanına yakın bir ekseni tarıyor. Sorgu kimlikleri tablodaki Consensus Sorguları sekmesiyle aynı.

| Kişi | Eksen | Sorgular | Hedef makale sayısı |
| :---- | :---- | :---- | :---- |
| Umut Kızıltoprak | Savunma ve DP bedeli | S1, S2, S3, S10 | 12 |
| Şevval Gürler | Değerleme ve istemci dışlama tahmini | S4, S5, S6, S11 | 12 |
| Ömer Bülent Gürer | İzleme araçları, gerçek dağıtımlar ve operatör kararı | S7, S8, S9, S12 | 12 |

Sorgular (Consensus'a aynen yazılacak):

| ID | Sorgu | Sorumlu |
| :---- | :---- | :---- |
| S1 | Does Byzantine-robust aggregation harm minority classes or benign outlier clients in federated learning? | Umut |
| S2 | Does differential privacy disproportionately reduce accuracy for underrepresented classes in federated learning? | Umut |
| S3 | How does differential privacy interact with robust aggregation in federated learning? | Umut |
| S4 | Can the impact of removing a client from federated learning be estimated without retraining? | Şevval |
| S5 | How accurate are approximations of Shapley value for client contribution in federated learning? | Şevval |
| S6 | Can client contributions in federated learning be measured per class? | Şevval |
| S7 | What are the challenges of deploying federated learning across hospitals? | Bülent |
| S8 | How can federated learning systems be monitored or audited? | Bülent |
| S9 | How do practitioners choose privacy and robustness settings in federated learning? | Bülent |
| S10 | How can federated learning distinguish benign data drift from poisoning attacks? | Umut |
| S11 | Can the value of a new client be estimated before it joins federated learning, and how stable are contribution values over time? | Şevval |
| S12 | How can clients excluded by robust aggregation regain trust or be re-admitted in federated learning? | Bülent |

## **Adımlar**

> 1. **Sorguları çalıştırın.** Consensus'ta size atanan sorguları soru biçiminde arayın, yıl filtresini 2022 ve sonrasına ayarlayın, her sorguda ilk 10 ila 15 sonuca bakın. İlgili olanları seçin; Consensus Sorguları sekmesinde durumu ve incelenen makale sayısını güncelleyin.  
> 2. **Boşluğu makalenin kendisinden okuyun.** Consensus özetlerden iddia çıkarır, boşluklar ise genelde özette değil şu bölümlerdedir: Limitations, Future Work, Discussion ve Conclusion'ın son paragrafı. Makalede "future work", "remains open", "we leave", "limitation" ifadelerini aratın. Consensus'un makale içi sohbet özelliğini kullanırsanız ("What limitations and future work do the authors state?"), cevabı mutlaka metinden teyit edin.  
> 3. **Boşluğu kaydedin.** Araştırma Boşlukları sekmesine bir satır ekleyin: kısa alıntı, sayfa/bölüm, boşluk türü, FedCost'un karşılayıp karşılamadığı ve hangi deneyle karşıladığı. Ekleyen sütununa adınızı tablodaki Görev Dağılımı sekmesindeki yazımla aynen yazın; sayaç buna göre çalışıyor. Makale Literatür Tablosu'nda yoksa oraya da ekleyin.  
> 4. **Birlikte değerlendirin.** Sekme dolduğunda ekip olarak Özet sekmesinde dört soruyu cevaplayın (aşağıda).  
> 5. **Danışmana özet hazırlayın.** Tek sayfalık not: tekrarlayan 3 ila 4 boşluk, bunları dile getiren makaleler ve FedCost'un her birini nasıl cevapladığı.

## **Kayıt kuralları**

> * Boşluğu yazarların kendi cümlesine dayandırın. Kendi gözleminizse (yazarlar söylemiyorsa) bunu alıntı sütununda açıkça belirtin.  
> * Tam metni okumadıysanız "Tam metinden doğrulandı mı?" sütununa "Hayır (yalnızca özet)" yazın.  
> * Boşluk türü için ortak kategorileri kullanın: sınıf bazlı analiz yok, gerçek tıbbi veri yok, DP ve savunma birlikte test edilmemiş, karar anı / operatör yok, site / istemci bazlı analiz yok, ölçek sorunu, öz-değerlendirme sorunu, zaman boyutu / karar yeniden değerlendirmesi yok, yeniden kabulün güvenlik riski (karşı argüman olarak işaretlenir). Uymayan bir boşluk için yeni kategori açabilirsiniz, ama önce ekiple paylaşın.  
> * Veri seti farkını tek başına boşluk saymayın. Konsol veri setinden bağımsız olduğu için örtüşmeyi yöntem ve amaç üzerinden değerlendiriyoruz.  
> * Araştırma Boşlukları sekmesinde on örnek satır var (Ekleyen: Ön doldurma). Bunlar özetlerden çıkarıldı; ilgili eksenin sahibi tam metinden doğrulayıp sütunu güncellemeli.  
> * "Sapma, örnek sayısı artan sınıfta yoğunlaşıyorsa meşru kaymadır" sezgisini bir saldırgan taklit edebilir. Bu sezgiyi destekleyen bulguları güvenlik kanıtı olarak değil, operatöre sunulan açıklayıcı ipucu olarak kaydedin.

## **Ekip değerlendirmesi**

Tarama bittiğinde Özet sekmesinde şu sorular cevaplanacak:

> 1. FedCost hangi boşlukları karşılıyor? Birden fazla makalede tekrarlanan boşluklar en güçlü dayanaktır.  
> 2. Kimsenin karşılamadığı ve bizim de karşılamadığımız bir boşluk var mı? Varsa kapsam fırsatı olabilir.  
> 3. Bizim karşıladığımızı düşündüğümüz bir boşluğu kapatan bir çalışma çıktı mı? Bu bir tehdittir; Literatür Tablosu'na yüksek örtüşme olarak eklenmeli ve hemen ekiple paylaşılmalı.  
> 4. Danışmana hangi 3 ila 4 boşluk götürülecek?  
> 5. Karar ömrü sorusunu (erken alınan dışlama kararlarının veri biriktikçe ne sıklıkla geçersiz kaldığını) doğrudan ölçen bir çalışma çıktı mı? Ön taramada bulunamadı; bulunursa hemen ekiple paylaşılmalı.

## **Ek eksen: karar yaşam döngüsü ve yeniden dahil etme**

Yeni veri geldiğinde kararların yeniden değerlendirilmesi ve dışlanan istemcilerin geri alınması için yapılan ön tarama, bu eksenin ayrıca taranmasını gerektiriyor. S10, S11 ve S12 sorguları bu eksen için eklendi. Mekanizmanın tasarımı, literatürdeki konumu ve yapılacaklar Ek: Yeni Veri Geldiğinde Kararlar dokümanında.

Ön taramada bulunan şu çalışmalar tabloya baştan girilmeli; yeniden aranmaları gerekmiyor:

* FLARE (arXiv 2511.14715) ve FedDLAD'ın Pardon modülü (IJCAI 2025): dışlanan istemciyi itibar kurtarma ya da affetme yoluyla geri alıyor. Otomatik ve skaler; sınıf bazlı önizleme ve operatör kararı yok.  
* FLTracer (arXiv 2310.13424): kademeli değişimi iyi huylu, ani değişimi saldırı sayarak kayma ile zehirlemeyi ayırıyor; sınıf bazlı değil.  
* FedBary (CVPR 2024\) ve Collaboration Equilibrium (KDD 2022): istemciyi katılımdan önce değerliyor; sınıf bazlı kazanç ve kayıp önizlemesi yok.  
* Shapley katkılarının oynaklığı (arXiv 2405.08044, IJCNN 2025): karar ömrü sorusuna en yakın ampirik dayanak.  
* Szeląg ve ark. (IACR ePrint 2025/510): yeniden bağlanan kötü niyetli istemcilerin performansı düşürdüğünü gösteriyor. Boşluk olarak değil, karşı argüman olarak kaydedilmeli.  
* Heterojenlik farkındalıklı zehirleme taraması (Electronics 2026): savunmaların meşru kaymayı saldırıdan ayırıp ayıramadığının raporlanmasını öneriyor; doğrudan bir boşluk kaydı olarak girilebilir.

## **Açık noktalar**

> * Son tarih henüz belirlenmedi; Görev Dağılımı sekmesindeki Son tarih sütunu ekip toplantısında doldurulacak.  
> * Bu dönem iş yükü yüksek olan ekip üyeleri için hedef makale sayısı düşürülebilir.  
> * Tarama sonucu, danışmanla bir sonraki görüşmede konumlandırma dokümanıyla birlikte sunulacak.

>   Consensus app: [https\://consensus.app/](https://consensus.app/)