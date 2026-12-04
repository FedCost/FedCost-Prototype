# **FedCost Akademik ve Sektörel Konumlandırma (Son Sürüm)**

*5 Kasım 2026 · Umut Kızıltoprak, Şevval Gürler, Ömer Bülent Gürer · Literatür taraması Ekim 2026 itibarıyla*

## **Özet**

Taranan literatürde ve incelenen platformlarda FedCost ile aynı işi yapan bir çalışma ya da ürün bulunmadı. Fikri bırakmayı gerektiren bir çakışma yok.  
Veri seti farkını ayrım olarak saymadığımızda iki bileşen yeni değil: savunmaların nadir sınıflara orantısız bedeli (BOBA, AISTATS 2024; IPCCC 2025\) ve sınıf bazlı istemci değerlemesi (CSSV/ShapFed, IJCAI 2024; CELM, 2026). Yeni olan, bu bilgiyi herhangi bir federasyonda operatörün karar anında kullanabileceği, veri setinden bağımsız bir karar etkisi katmanına dönüştürmek, bu katmanın tahminlerinin ne kadar doğru olduğunu ölçmek ve operatör kısıtları altında federasyona özgü bir savunma önerisi üretmek.  
Paper potansiyeli: araç ve sadakat (fidelity) değerlendirmesi olarak çalıştay ya da araç/demo bildirisi düzeyinde gerçekçi. Ana konferans için ek bir bilimsel soru gerekiyor (bkz. Paper potansiyeli).

## **Güncelleme (22 Kasım 2026): Consensus taraması sonuçları**

Umut'un ekseninde (savunma ve DP bedeli, kayma mı saldırı mı) yapılan Consensus taraması konumlandırmayı aşağıdaki noktalarda değiştirdi. Kaynaklar Literatür Tablosu'nun Literatür ve Araştırma Boşlukları sekmelerinde.

* Önizleme mekanizmasının daha yakın bir öncülü var: FedC²I (Tan ve ark., arXiv 2410.03315) sınıf bazlı leave-one-out etkisini birleştirmeden önce ölçüyor, ama yalnızca kişiselleştirilmiş ağırlık için kullanıyor. Yenilik mekanizmada değil; kararın savunma bedeliyle birlikte operatöre sunulmasında, denetime yazılmasında ve doğruluğunun ölçülmesinde. FedC²I sadakat çalışmasına baseline olarak eklenecek.  
* Operatör iddiası yeniden yazıldı. "Sınıf bazlı bedel hiç görünmüyor" yerine: değerlendirmeler sınıf bazlı sonuçları tutarsız raporluyor ve her savunmanın ve ε değerinin sınıf bazlı ek bedelini ayrıca ölçmüyor (Mohammadi ve ark. 2026; Kang ve ark. 2026); gerçek sağlık FL dağıtımları site düzeyinde ve toplu metrik raporluyor, yönetişim araçları denetim kaydı ve kayma izlemeye odaklanıyor (Li ve ark. 2026; Zhang ve ark. 2026; Gorkhali ve Shrestha 2026). Küçük bir kullanıcı çalışması isteğe bağlı güçlendirme olarak kalıyor.  
* Paper'ın bilimsel sorusu netleşti. DP gürültüsünün robust birleştiricilerin iyi niyetli istemcileri yanlış sınıflamasına yol açtığı mekanizma düzeyinde destekleniyor (Qi ve ark., AAAI 2024), ama taranan çalışmaların hiçbiri iyi niyetli azınlık istemcilerinin yanlış reddini doğrudan saymıyor. Etki DP'nin konumuna da bağlı: gürültü birleştirilmiş modele eklenince robustluk büyük ölçüde korunuyor (DP-BREM, USENIX Security 2025). Soru: istemci tarafı DP, Trimmed Mean ve Krum'un nadir sınıf taşıyan iyi niyetli istemcileri yanlış dışlamasını artırıyor mu, sunucu tarafı DP bunu ne ölçüde önlüyor ve bedel hangi sınıflarda yoğunlaşıyor? Deney: DP konumu (yok, istemci, sunucu) × birleştirici (FedAvg, Trimmed Mean, Krum); ölçüm: tur başına yanlış dışlama, istemci başına kırpılan koordinat oranı ve sınıf bazlı recall.  
* Tehdit modeline eklenenler: sunucu tarafı DP güvenilir sunucu varsayar ve sunucuya karşı gizlilik sağlamaz; öneri motoru DP konumunu bu ödünleşimle birlikte bir seçenek olarak sunacak. Saldırganlar DP gürültüsünün arkasına saklanabilir (DP-Poison, ACM TOPS 2024\) ve çok turlu tutarlı saldırılar geçmişe dayalı savunmaları aşabilir (Xie, Fang, Gong, CVPR 2025).  
* Öneri motorunun komşuları belirlendi: gizlilik, sağlamlık ve faydayı birlikte ele alan çerçeveler var (Naseri ve ark., NDSS 2022; Zhang ve ark., ACM TIST 2023; Fed-ARDP 2026; Pandey ve ark. 2025). Bunlar uyarlamalı algoritmalar ya da parametre seçme ilkeleri sunuyor; belirli bir dağıtım için doğrulanmış, sınıf bazlı ve operatör onaylı ayar önermiyor. Fed-ARDP'nin yazarları da çoğu çalışmanın bu üç boyutu birleşik bir karar yerine ayrı problemler olarak ele aldığını belirtiyor.  
* Kayma ile zehirlemeyi ayırma geniş bir literatür (AdaAggRL, FLARE-TDSC 2024, EnCAgg, SimGuard, Singh ve ark. 2023); bu konuda yenilik iddia edilmeyecek. Sınıf sayısı büyümesine dayalı sezgiyi yapan bir çalışma çıkmadı; açıklayıcı ipucu olarak kalacak.  
* Sınırlama: bulgular Consensus özetlerine dayanıyor. FedC²I, Singh ve ark. 2023, Naseri ve ark. 2022, Qi ve ark. 2024 ve Zhang ve ark. 2026 tam metinden okunmadan atıf yapılmamalı.

Aşağıdaki "Önerilen yenilik ifadesi" bölümü bu bulgulara göre güncellendi.

## **Güncelleme (22 Kasım 2026): Consensus taraması, dağıtım ve operatör ekseni**

Bülent'in ekseninde (hastanelerde dağıtım, izleme ve denetim, ayar seçimi, dışlanan istemcinin yeniden kabulü; S7, S8, S9, S12) yapılan Consensus taraması konumlandırmayı aşağıdaki noktalarda değiştirdi. 16 kayıt Literatür Tablosu'nun Araştırma Boşlukları sekmesinde, 15 makale Literatür sekmesinde.

* Motivasyonun en güçlü dayanağı gerçek dağıtımlardan geldi. FeTS'in yazarları (Pati ve ark., Nature Communications 2022\) Site 48'deki hatalı referans etiketleri eğitim bittikten sonra site bazlı doğrulama skorlarından fark ettiklerini ve sorunlu siteyi dışlamanın modeli ne kadar iyileştireceğini bilmediklerini kendileri yazıyor. RACOON'da (Bujotzek ve ark., JAMIA 2025; altı Alman üniversite hastanesi) anotasyon tutarsızlıkları ancak bazı sitelerdeki düşük performanstan anlaşıldı. Rastgele site eklemek performansı düşürebiliyor; yazarlar bir sitenin katılımını eğitimden önce değerlendiren otomatik göstergeleri gelecek çalışma olarak öneriyor. İki çalışma dışlama ve dahil etme önizlemesini doğrudan destekliyor. Africa chest imaging FL (2025) düşük kaliteli görüntülü bir sitenin yine de katkı verdiğini gösteriyor; "farklı ama değerli olabilir" uyarısının gerçek örneği. FeTS'e atıf Nature sürümüne yapılmalı; arXiv v2'de bu bölüm yok.  
* Gerçek dağıtımlar site düzeyinde ve sonradan analiz ediyor. 107 sağlık FL çalışmasını inceleyen derlemeye göre (Li ve ark., Medical Image Analysis 2025\) bunların yalnız 10'u gerçek dağıtık klinik ortamda yapılmış, yüzde 84'ü istemci başına eğitim/test ayrımını tanımlamıyor; yazarlar istemciler içinde ve arasında sürekli yanlılık izlemesi öneriyor. Schoenpflug ve ark. (J Pathol Inform 2025; üç klinik kohort, NVIDIA FLARE) FL'nin her kohortta yerel modeli geçmediğini ve toplama yöntemi gibi etkenleri değiştirmediklerini belirtiyor.  
* Dışlanan istemcinin yeniden kabulü için yöntemler var; hepsi otomatik ve skaler. FLARE (arXiv 2511.14715) itibar puanını sabit adımlarla düşürüp yükseltiyor; FedDLAD'ın Pardon modülü (IJCAI 2025\) yanlış dışlananı kosinüs benzerliğiyle her turda otomatik geri alıyor; FL-LTD (arXiv 2601.20915) sabit sayıda temiz turdan sonra tam ağırlığa döndürüyor. Hiçbiri sınıf bazlı etki göstermiyor ve operatör onayı istemiyor. FLARE'in yazarları nadir ama geçerli verisi olan istemcileri cezalandırmamayı gelecek çalışmaya bırakıyor. Yenilik yeniden kabul mekanizmasında değil; kararın sınıf bazlı önizlemeyle operatöre sunulmasında.  
* Tehdit modeline eklenenler: yeniden kabul bir saldırı yüzeyi. Bağlantıyı kesip başka stratejiyle geri bağlanan kötü niyetli istemciler karşısında Krum ve Trimmed Mean yetersiz kalıyor (Szeląg ve ark., IACR ePrint 2025/510). Aynı yazarlar kimlik tabanlı doğrulamayla yeniden bağlanmayı tamamen engelliyor ama yanlış dışlanan dürüst istemciye geri dönüş yolu bırakmıyor (arXiv 2504.03077). Yeniden kabul ekranında tehdit uyarısı ve operatör onayı olacak; kimlik doğrulama tamamlayıcı olabilir. ePrint'teki "istatistiksel olarak anlamlı" ifadesi doğrulanamadı (kardeş makalede tek koşu, anlamlılık testi yok, veri IID); tezde "anlamlı" diye yazılmamalı.  
* Denetim katkısı destekleniyor: izleme ve denetim çalışmaları ne olduğunu kaydediyor, kararın bedelini değil. MediVault (Algorithms 2026\) katılımcıları, mesajları ve protokol zaman çizelgesini kaydediyor, dayanıklı toplamayı kapsam dışı bırakıyor. FedMon (IoT 2024\) sistem ve model metriklerini tura hizalıyor; sınıf bazlı metrik ve dışlama bedeli yok. Gorkhali ve Shrestha (arXiv 2026\) yalnız global ortalamayı izlemenin bir sitedeki kötüleşmeyi gizlediğini söylüyor ve sorunlu sitenin incelenene kadar duraklatılıp düzeltilince yeniden katılmasını öneriyor; kararın nasıl verileceğini ve bedelini göstermiyor, deney yok. Bu, FedCost'un karantina, önizleme ve denetim akışının kavramsal karşılığı.  
* Ayar seçiminde uygulayıcı kanıtı yok. Uygulayıcıların gizlilik ve sağlamlık ayarını nasıl seçtiğine dair mülakat ya da anket çıkmadı. Mevcut çalışmalar ayarı ya otomatik seçiyor (Zhang ve ark., ACM TIST 2024, meta-öğrenme) ya da insana yalnız toplam doğruluğu gösteriyor. FLIP (Ahmadi ve ark., 2025\) gizlilik uzmanına DP parametrelerini seçtiriyor ama sınıf ya da istemci bazlı bedel, dayanıklı toplama ve dışlama yok; "insan karar veriyor" fikrinde orta örtüşme. Wasif ve ark. (AIES 2025\) DP, HE ve SMPC'yi adalet açısından karşılaştırıyor ama dayanıklı toplamayı denemiyor ve adaleti sınıf değil istemci düzeyinde ölçüyor. Küçük kullanıcı çalışması isteğe bağlı kalıyor; bu boşluk onu daha değerli kılıyor.  
* Karar ömrünü ölçen çalışma çıkmadı. FLARE ve FL-LTD zamanla otomatik geri dönüş yapıyor ama erken dışlama kararlarının ne sıklıkla yanlışa döndüğünü ölçmüyor. RQ4'ün boşluğu açık.  
* Boşluğu kapatan çalışma çıkmadı. Dışlamanın sınıf bazlı bedelini karar öncesinde gösteren bir çalışma bu eksende de bulunmadı.  
* Sınırlama: TriGuard-FL (CVPR 2026 Findings) ve zero-trust yeniden kabul çalışması (Zhang 2025, TMC) açılamadı. FedMon ve Szeląg ePrint yalnız özetten okundu; diğer 14 kayıt tam metinden.

## **FedCost ne yapıyor**

FedCost, Flower'a eklenti olarak takılan ve veri setinden bağımsız çalışan bir operatör konsolu. Her federasyonda zaten var olan iki girdiyle çalışıyor: sunucuya gelen güncellemeler (modelden bağımsız parametre vektörü) ve her istemcinin kendi doğrulama setinden gönderdiği sınıf bazlı özet (sınıf başına TP/FN/FP, güncelleme normu, DP kırpma istatistiği). Görüntü ya da etiket gönderilmiyor.

| Özellik | Cevapladığı soru | Nasıl hesaplanır |
| :---- | :---- | :---- |
| Algoritma bedeli | FedAvg, Trimmed Mean, Krum ve DP hangi sınıfa ne kadara mal oluyor? | Aynı turun güncellemeleri paralel birleştirilir, aday modeller federe olarak değerlendirilir |
| Dışlama bedeli | Savunma kimi dışladı, bunun sınıf bazlı bedeli ne? | Tur tur dışlama/kırpma kaydı ve dışlamalı ile dışlamasız modellerin sınıf bazlı farkı |
| Dışlama önizlemesi | Bu istemciyi atarsam hangi sınıf ne kadar düşer? | Karar öncesinde istemci olmadan bir model kurulur ve diğer istemcilere değerlendirtilir |
| Sapma açıklaması | Sapma bir bozukluk mu, nadir sınıf mı? | Sapma, istemcinin sınıf profiliyle ilişkilendirilir; gerekirse "farklı ama değerli olabilir" uyarısı verilir |
| Savunma önerisi | Bu federasyon için hangi ayar uygun? | Operatör kısıtları altında hedefi en iyileyen seçenek ve Pareto grafiği (bkz. Öneri motoru) |
| Denetim raporu | Kim, ne zaman, neden dışlandı, bedeli ne oldu? | Kararlar ve sınıf bazlı sonuçları kaydedilir |

Yeni bir veri setine geçmek kod değişikliği değil, ayar dosyası gerektiriyor: sınıf listesi ve istemcideki küçük bir değerlendirme kancası. Fed-ISIC2019 tezin konusu değil, ana vaka çalışması olarak konumlanıyor.  
Kapsam sınırları:

> * Ayrık etiketli görevler (sınıflandırma, etiket başına segmentasyon). Regresyon ve sağkalım görevlerinde gruplar kullanıcı tarafından tanımlanmalı.  
> * Az istemcili hastaneler arası (cross-silo) federasyonlar. Binlerce cihazlı kurulumlar hedef dışında.  
> * Secure aggregation açıkken sunucu tek istemcinin katkısını göremez; önizleme yeniden birleştirme gerektirir.  
> * Kesin Shapley yalnızca yaklaşık 10 ila 12 istemciye kadar referans olarak hesaplanabilir; daha büyük federasyonlarda Monte Carlo veya GTG gibi yaklaşık yöntemler kullanılmalı.

## **Akademik konum**

En yakın çalışmalar fikrin parçalarını ayrı ayrı kapsıyor. Hiçbiri karar anında sınıf bazlı bedel gösteren genel bir operatör katmanı değil. Bu karşılaştırmada veri seti farkı ayrım olarak sayılmadı.

| Çalışma | Ne yapıyor | Örtüşme | FedCost'tan farkı |
| :---- | :---- | :---- | :---- |
| [BOBA](https://proceedings.mlr.press/v238/bao24a.html) (AISTATS 2024\) | Robust birleştiricilerin saldırı yokken bile azınlık sınıfları düşürdüğünü sınıf bazlı max-recall-drop (MRD) metriğiyle gösteriyor | Yüksek | Yeni bir birleştirici öneriyor; DP, önizleme ve operatör aracı yok |
| On the Hidden Costs of Fairness in Byzantine-Robust Decentralized FL (IEEE IPCCC 2025\) | Altı robust yöntemin saldırı olmadan da adaleti düşürdüğünü gösteriyor | Yüksek (ana mesaj) | Grup adaleti, merkeziyetsiz FL; karar desteği yok |
| [CSSV/ShapFed](https://arxiv.org/abs/2406.00569) (IJCAI 2024\) | İstemci × sınıf katkı matrisi, ağırlıklı birleştirme ve kişiselleştirme; Fed-ISIC2019'un 6 merkezinde | Yüksek (değerleme) | Dışlama etkisi tahmini ve savunma bağlantısı yok |
| [CELM](https://arxiv.org/html/2605.18892v2) (arXiv, Eylül 2026\) | Veri gerektirmeyen sınıf bazlı kanıt matrisi; nadir sınıf tutan istemciyi koruyor | Orta-yüksek | Tek bir istemci ağırlığına indiriyor; saldırganları kapsam dışı bırakıyor; önizleme yok |
| [Beyond Leave-One-Out](https://arxiv.org/abs/2602.21721) (ISWA 2026\) | "Diğer istemciler değerlendirsin" mantığıyla katkı skoru; ISIC2019'da Shapley'e karşı doğrulanmış | Orta-yüksek | Skaler skor, sınıf bazlı değil; operatör aracı yok |
| [FedMS](https://arxiv.org/html/2405.12590v1) (TMLR 2025\) | Nadir sınıf tutan "Maverick" istemcinin değerini koruyan sınıf bazlı Shapley | Orta-yüksek (kavram) | İstemci seçimi için; savunma kararıyla bağı yok |
| HadAGG (IEEE TNSE 2026\) | "Anormal ama iyi niyetli" istemci kategorisi | Orta-yüksek (açıklama) | Özete göre sınıf atfı ve operatöre açıklama yok |
| [FedVal](https://arxiv.org/abs/2306.04040) (2023) | "Farklı iyi / farklı kötü" ayrımını otomatik ağırlığa çeviriyor | Orta | Operatöre açıklama, önizleme ve denetim yok |
| [FedDebug](https://arxiv.org/abs/2301.03553v2) (ICSE 2023), [TraceFL](https://arxiv.org/html/2312.13632v4) (ICSE 2025\) | Hatalı istemciyi bulur; tahmini sorumlu istemciye atfeder | Orta (araç) | "Kim sapıyor" sorusunu cevaplar, "onu atmak neye mal olur" sorusunu cevaplamaz; konsola girdi olabilir |
| [Federated Behavioural Planes](https://arxiv.org/html/2405.15632v2) (2024) | İstemci davranışını izleyip dışlıyor (Flower üzerinde) | Orta | Dışlıyor ama sınıf bazlı bedeli göstermiyor |
| Fed-Influence (AAAI 2021), FedSV (2025) | İstemci çıkarmanın etkisini tahmin ediyor; Shapley ile dışlıyor | Orta | Tek bir sayı veriyor, sınıf bazlı değil |
| FLARE (arXiv 2025), FedDLAD Pardon (IJCAI 2025), FL-LTD (arXiv 2026\) | Dışlanan ya da ağırlığı düşürülen istemciyi itibar veya affetme ile otomatik geri alıyor | Orta (yeniden kabul) | Skaler ve otomatik; sınıf bazlı etki ve operatör onayı yok. FLARE nadir ama geçerli veriyi korumayı gelecek çalışmaya bırakıyor |
| FLIP (Ahmadi ve ark., 2025\) | Gizlilik uzmanı DP parametrelerini seçiyor | Orta (insan karar veriyor) | Uzman yalnız toplam doğruluğu görüyor; sınıf ve istemci bazlı bedel, dayanıklı toplama, dışlama yok; NLP verisi |
| Gorkhali ve Shrestha (arXiv 2026\) | Sorunlu siteyi duraklatma, düzeltince yeniden katma ve kararları kaydetme önerisi | Orta (kavram) | Uygulama, deney ve bedel ölçümü yok |
| MediVault (Algorithms 2026), FedMon (IoT 2024\) | Sağlık FL denetim panosu; tura hizalı sistem ve model izleme | Düşük-orta (araç) | “Ne oldu”yu kaydediyor; sınıf bazlı bedel ve dışlama kararı yok |
| [Lethe](https://arxiv.org/pdf/2608.01094) (2026, federe unlearning) | İstemci silme benchmark'ı | Düşük | Silme zorluğunu sınıf desteğinden tahmin etmeyi gelecek çalışma olarak bırakıyor; FedCost'un doldurduğu boşluk |

Hakemin ilk soracağı üç çalışma CSSV, BOBA ve Beyond Leave-One-Out. Üçü de değerlendirmede rakip olarak değil, karşılaştırma (baseline) olarak kullanılmalı.

## **Yeni olan ve yeni olmayan**

**Savunulabilir katkılar:**

> 1. Bir savunmanın, DP ayarının ya da istemci dışlamanın sınıf bazlı bedelini karar verilmeden önce gösteren, veri setinden ve modelden bağımsız bir operatör katmanı. Bunu yapan bir araç ne literatürde ne sektörde bulundu.  
> 2. Bu önizlemenin ve mevcut ucuz tahmincilerin (CSSV, CELM, Everybody-Else, leave-one-out) kesin sınıf bazlı Shapley'e karşı sadakatinin birden fazla veri setinde ölçülmesi.  
> 3. Operatör kısıtları altında federasyona özgü savunma önerisi: aynı kod, farklı veri setinde farklı öneri üretir.  
> 4. Denetim kaydının içeriği: "kim ne yaptı" değil, "hangi karar hangi sınıfa neye mal oldu".

**İddia edilmemesi gerekenler:**

> * "Robust aggregation ve DP azınlık sınıflarını cezalandırıyor" bulgusu. Bu bulgu yanlış değil, prototipteki sentetik sonuçlarla da tutarlı (Trimmed Mean'de VASC recall'u 0,02'ye, Krum'da DF ve VASC recall'u sıfıra indi). Ancak BOBA, IPCCC 2025 ve Bagdasaryan ve ark. (NeurIPS 2019\) tarafından zaten gösterildi; tezde motivasyon ve doğrulama olarak kullanılmalı.  
> * "İlk sınıf bazlı istemci değerlemesi" (CSSV, FedMS, FedShapleX, CELM).  
> * "İyi niyetli aykırı istemciyi saldırgandan ilk ayıran çalışma" (HadAGG, FedVal, BOBA).  
> * Önizleme mekanizmasının kendisi: özünde sınıf bazlı bir leave-one-out. Yenilik mekanizmada değil, çıktının sınıf bazlı olmasında, karar anına bağlanmasında ve doğruluğunun ölçülmesinde.

Dürüst risk: bir hakem "bilinen yöntemlerin mühendislikle birleştirilmesi" diyebilir. Buna karşı en güçlü cevap, sadakat çalışmasının üreteceği yeni bilgi: ucuz tahminciler hangi koşullarda yanılıyor.

## **Sektörel konum**

Pazarda yönetişim/erişim denetimi ve sistem sağlığı katmanları var. Karar etkisi analitiği ("bu karar hangi sınıfa neye mal olur") incelenen hiçbir platformun kamuya açık belgelerinde yok. FedCost bu boş katmanı hedefliyor.

| Platform | Sunduğu | Sınıf bazlı telemetri | Dışlama önizlemesi | Karar denetimi |
| :---- | :---- | :---- | :---- | :---- |
| [Flower](https://pypi.org/pypi/flwr/json) 1.42 | FedTrimmedAvg, Krum, DP sarmalayıcıları, SuperGrid durum paneli, Enterprise denetim kaydı | Yok | Yok | Yalnızca operasyonel (kim, ne yaptı) |
| [NVIDIA FLARE](https://nvflare.readthedocs.io/en/2.8.1/_sources/user_guide/admin_guide/monitoring.rst.txt) 2.9 | Site politikası, DP filtreleri, Prometheus izleme (belgelerde "ML eğitim metrikleri değil" yazıyor) | Yerleşik yok | Yok | Komut ve iş olayları |
| [Apheris](https://www.apheris.com/docs/gateway/latest/general/concepts-and-features.html), [Bitfount](https://www.bitfount.com/product/platform), Rhino | Hesaplamalı yönetişim, erişim izi | Belirtilmemiş | Belirtilmemiş | Veri kullanım izi |
| [Substra](https://github.com/Substra) | Ledger ile varlık kökeni | Toplu metrik | Yok | Varlık kökeni, karar değil |
| FedCost | Karar etkisi katmanı | Var | Var | Karar ve sınıf bazlı sonuç |

FedCost bir Flower eklentisi olarak geliştiriliyor. FLARE, Flower uygulamalarını değişiklik gerektirmeden çalıştırabildiği için ([NVFLARE belgeleri](https://nvflare.readthedocs.io/en/2.6/user_guide/flower_integration.html)) aynı kod tabanı ekosistemin büyük kısmına ulaşabilir. 2026'daki gerçek dağıtımlar ([FLIP](https://www.digitalhealth.net/2026/03/open-source-platform-launched-to-scale-health-ai-innovation/) Flower üzerinde, [FLAIMME](https://www.cancer.gov/about-nci/organization/cbiit/news-events/events/federated-learning-across-nci-cancer-centers-flaimme-nvidia-flare-2026) FLARE üzerinde) kamu açıklamalarında yönetişime odaklanıyor; sonuç şeffaflığına girmiyor. Yayımlanmış gerçek dağıtım raporları da aynı tabloyu gösteriyor: FeTS’te veri sorunu eğitim bittikten sonra fark edildi, RACOON’da anotasyon tutarsızlıkları sitelerdeki düşük performanstan anlaşıldı. İki çalışma da site katkısını ya da katılımı önceden değerlendiren bir aracı gelecek çalışma olarak bırakıyor.  
Mevzuat: AB Yapay Zekâ Yasası [Madde 10](https://artificialintelligenceact.eu/article/10/) (yanlılık incelemesi, temsil edici veri) ve [Madde 12](https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-12) (otomatik kayıt) konsolun denetim raporunu destekliyor. Digital Omnibus (Tüzük 2026/1744) sonrasında yüksek risk yükümlülükleri Ek III için 2 Aralık 2027'de, MDR kapsamındaki tıbbi cihazlar için 2 Ağustos 2028'de başlıyor ([Hunton](https://www.hunton.com/privacy-and-cybersecurity-law-blog/eu-digital-omnibus-on-ai-enters-into-force)). Yasa federe öğrenmeyi açıkça anmıyor; rapor "uyum garantisi" değil, "destekleyici kanıt" olarak sunulmalı.  
Kapalı ticari ürünlerin iç analitiği görülemiyor. Tezde "bildiğimiz kadarıyla, kamuya açık belgelere göre" ifadesi kullanılmalı.

## **Danışmanın prototip soruları**

**FedAvg her zaman en iyi sonucu mu verir?** Yalnızca tüm istemciler dürüst ve verileri sağlamken. Operatör bunu önceden bilemez:

| Durum | Daha iyi sonuç veren | Bedeli ödeyen |
| :---- | :---- | :---- |
| Tüm istemciler dürüst | FedAvg | Savunma açılırsa nadir sınıflar gereksiz yere kaybeder |
| Bir merkez bozuk (etiket hatası, arızalı cihaz, saldırı) | Robust birleştirme ya da o merkezi dışlamak | FedAvg bozukluğu tüm modele yayar |
| Bir merkez dürüst ama farklı (nadir sınıf, farklı cihaz) | FedAvg ya da hafif bir savunma | Robust birleştirme merkezi atar, nadir sınıf recall'u düşer |
| Gizlilik zorunlu | DP (zorunlu) | Soru "açalım mı" değil, "hangi ε değerinde hangi sınıf ne kaybeder" |

Savunmalar bir risk önlemi; konsolun işi en iyi algoritmayı bulmak değil, bu önlemin sınıf bazlı maliyetini ve hangi durumda işe yaradığını göstermek. Algoritmalar ayrı ayrı baştan eğitilmiyor: aynı turun güncellemeleri paralel birleştirildiği için karşılaştırma ucuz. İstemci tarafı DP-SGD istisna, her ε için ayrı eğitim gerektiriyor; prototipte sunucu tarafı DP ile paralel hesaplanabilir.  
**Sistem sonunda o veri setine özgü en uygun seçimi öneriyor mu?** Evet, ama "en uygun" kavramı operatörün kısıtları ve hedefiyle tanımlanmalı; aksi halde sistem her zaman FedAvg'ı önerir. Ayrıntılı tasarım "Öneri motoru tasarımı ve açık sorular" bölümünde. Veri setinden bağımsızlığın en ikna edici kanıtı, aynı kodun iki veri setinde farklı öneri üretmesi.

## **Teknik düzeltmeler**

> * **Trimmed Mean istemciyi bütünüyle dışlamaz.** Tez önerisindeki "Trimmed Mean ikisini de dışlar" ifadesi yanlıştı. Trimmed Mean koordinat bazlı çalışır, her parametrede uç değerleri kırpar. Bütün bir istemciyi dışlayan Krum'dur. Motorda Trimmed Mean için istemci başına "kırpılan koordinat oranı" tutuluyor; 0,5'i geçen oran şimdilik keyfi bir eşikle "fiilen dışlandı" olarak işaretleniyor. Konsoldaki "dışlandı" etiketinin anlamı birleştiriciye göre değişiyor.  
> * **Kırpılan koordinatların sınıfa atfı yalnızca son katmanda geçerli.** Sınıflandırıcı başında her ağırlık satırı bir sınıfa karşılık geldiği için kırpma bir sınıfa bağlanabilir. İç katmanlarda bu eşleşme tanımlı değil. Model ve veri setinden bağımsız konsolda sınıf bedeli kırpma oranından değil, sonuçtan (kırpmalı ve kırpmasız modellerin sınıf bazlı recall farkı) ölçülmeli.  
> * **Sınıf başına DP kırpma oranı yalnızca istemci tarafı DP-SGD'de hesaplanabilir.** Sunucu tarafı DP'de kırpma güncellemenin tamamına uygulanır ve bir sınıfa atfedilemez.

## **Paper potansiyeli**

Çalıştay ya da araç/demo bildirisi yüksek ihtimalle mümkün. Ana konferans ancak aşağıdaki üçüncü yol tutarsa gerçekçi. Üç kişilik bir lisans ekibi için iki dönemde çalıştay hedefi uygun.

| Yol | İddia | Gereken kanıt | Uygun mecra | Gerçekçilik |
| :---- | :---- | :---- | :---- | :---- |
| Araç bildirisi | Veri setinden bağımsız karar etkisi katmanı | Çalışan Flower eklentisi, 2 ila 3 veri setinde demo, farklı öneriler | Araç/demo bildirileri (FedDebug ICSE'de, HFLens IEEE VIS'te yayımlandı) | Yüksek |
| Sadakat çalışması | Ucuz sınıf bazlı tahminciler dışlama etkisini ne kadar doğru tahmin ediyor? | Önizleme, CSSV, CELM, Everybody-Else ve leave-one-out; kesin Shapley'e karşı, 2 ila 3 veri setinde | CVPR FedVision, MICCAI DeCaF, NeurIPS/ICML FL çalıştayları | Orta-yüksek |
| Güçlü yol | Yukarıdakiler ve bir bilimsel soru | DP gürültüsü azınlık güncellemelerini saldırı gibi gösterip yanlış dışlamayı artırıyor mu? ([arXiv 2609.03420](https://arxiv.org/pdf/2609.03420) bunu yalnızca IID kurulumda önerdi) | MICCAI, MIDL; genişletilmiş sürüm IEEE JBHI | Düşük-orta |

**Başlıca riskler:**

> * "Mühendislik birleşimi, yeni katkı yok" itirazı. Cevap: sadakat sonuçları ve tahmincilerin yanıldığı koşullar.  
> * Öz-değerlendirme: önizleme istemcilerin kendi recall raporuna dayanıyorsa kötü niyetli bir istemci değerini şişirebilir (Beyond Leave-One-Out'un eleştirisi). Yanlış raporlayan bir istemciyle deney eklenmeli.  
> * Bağımsızlık iddiası tek veri setiyle ispatlanamaz; en az 2 ila 3 veri seti gerekli (Fed-ISIC2019, FLamby'den bir veri seti daha, Dirichlet ile bölünmüş CIFAR-10).  
> * Küçük ölçek: 6 istemcide Krum en fazla 1 bozuk istemciyi garanti eder; kesin Shapley 10 ila 12 istemcide sınırına ulaşır.  
> * Rekabet: aynı alanda MBZUAI grubu hızlı yayın yapıyor (CSSV 2024, CELM Eylül 2026). Boşluk açık ama kalıcı olmayabilir; erken bir çalıştay bildirisi avantaj sağlar.

Mecra tarihleri doğrulanmadı; başvurmadan önce kontrol edilmeli.

## **Önerilen yenilik ifadesi**

*Federe öğrenmede dayanıklı birleştirme ve diferansiyel gizliliğin azınlık sınıflarına bedeli bilinmektedir \[BOBA; Bagdasaryan 2019; Qi 2024\]; sınıf bazlı istemci etkisi ve katkısı da ölçülmüştür \[CSSV; FedMS; CELM; FedC²I\]. Ancak mevcut değerlendirmeler sınıf bazlı sonuçları tutarsız raporlamakta ve her savunmanın ve gizlilik bütçesinin sınıf bazındaki ek bedelini ayrıca ölçmemektedir \[Mohammadi 2026; Kang 2026\]; gerçek sağlık FL dağıtımları da site düzeyinde ve toplu metrikler raporlamaktadır \[Li 2026; Zhang 2026\]. Veri sorunları ise çoğu zaman eğitim bittikten sonra fark edilmekte ve bir siteyi dışlamanın ya da eklemenin etkisi önceden bilinmemektedir \[FeTS; Bujotzek 2025\]; dışlanan istemcileri geri almak için önerilen yöntemler de otomatik ve skalerdir \[FLARE; FedDLAD\]. Bu çalışma, bir savunmayı açmanın, DP'yi istemci ya da sunucu tarafında uygulamanın veya bir istemciyi dışlamanın sınıf bazlı bedelini karar öncesinde, ham veriye dokunmadan ve veri setine özgü kod gerektirmeden tahmin eden ve operatör kısıtları altında federasyona özgü ayar öneren bir Flower eklentisi (FedCost) sunar. DP gürültüsünün robust birleştiricilerin nadir sınıf taşıyan iyi niyetli istemcileri yanlış dışlamasına etkisini, literatürde mekanizma düzeyinde önerilen ancak taradığımız çalışmalarda doğrudan ölçülmeyen bu etkiyi, sınıf bazında sayar. Önizlemenin ve mevcut ucuz tahmincilerin sadakati üç farklı veri setinde kesin sınıf bazlı Shapley değerlerine karşı ölçülmüştür. Bildiğimiz kadarıyla, kamuya açık belgelerine göre Flower, NVIDIA FLARE ve incelenen ticari platformlarda benzer bir katman bulunmamaktadır.*

## **Öneri motoru tasarımı ve açık sorular**

Danışmanın "optimum seçimi öneriyor mu" sorusuna yönelik önerimiz: operatörden yüzdelik ağırlıklar değil, kesin kısıtlar ve tek bir hedef almak; bunları hazır profillerle kolaylaştırmak. Gizlilik, sağlamlık ve nadir sınıf doğruluğu arasında gerçek bir denge (trilemma) var: ε küçüldükçe gürültü artar ve nadir sınıf recall'u düşer; sağlamlık arttıkça farklı ama dürüst hastaneler atılır; ikisi birlikte açıldığında DP gürültüsü azınlık güncellemelerini saldırı gibi gösterebilir.  
**Yüzdelik ağırlıklar neden önerilmiyor:**

> * Metriklerin birimleri farklı (ε, recall, tolere edilen bozuk merkez sayısı); "yüzde 40 gizlilik" ifadesinin anlamı normalleştirmeye bağlı kalır.  
> * Ağırlıklı toplam, Pareto cephesi dışbükey değilse bazı uzlaşma noktalarını hiç bulamaz.  
> * Gizlilik ve güvenlik çoğu zaman tercih değil zorunluluktur; etik kurul ε ≤ 8 diyorsa bu kesin bir sınırdır.

**Önerilen yapı (ε-kısıt yöntemi):** operatör kısıtları (ε üst sınırı, dayanıklı olunacak bozuk merkez sayısı f, kritik sınıflar için minimum recall, genel doğrulukta izin verilen en fazla kayıp) ve tek bir hedefi (en kötü sınıfın recall'u, seçilen nadir sınıfların ortalama recall'u ya da balanced accuracy) belirler. Hazır profiller örnek değerlerle:

| Profil | Kısıtlar | Hedef |
| :---- | :---- | :---- |
| Gizlilik öncelikli | ε ≤ 3 | Bu kısıt altında en iyi balanced accuracy |
| Nadir sınıf öncelikli | ε ≤ 8 | En kötü sınıfın recall'u |
| Güvenlik öncelikli | f ≥ 1, simüle saldırıda kayıp ≤ yüzde 5 | Nadir sınıf recall'u |
| Dengeli | ε ≤ 8, f ≥ 1, kritik sınıf recall'u ≥ 0,3 | Balanced accuracy |

**Arka planda hesaplananlar:**

> * Arama uzayı küçük ve tamamı denenebilir: {FedAvg, Trimmed Mean β=0,1 ve 0,2, Krum, Multi-Krum} × {ε: ∞, 8, 3} × {dışlanacak merkez}.  
> * Sağlamlık dürüst bir koşudan ölçülemez; gölge değerlendirmede simüle bir saldırı (örneğin bir merkezde etiket çevirme) eklenir ve her adayın bu saldırıdaki kaybı ölçülür.  
> * Öneriler birkaç seed ile hesaplanıp aralık olarak verilir (örneğin "DF recall 0,41 ± 0,06").

**Operatöre sunulan çıktı:**

> 1. Önerilen ayar (örneğin Trimmed Mean β=0,1, ε=8, Merkez 4 tutulsun).  
> 2. Gerekçe: hangi kısıt bağlayıcı oldu (örneğin "ε ≤ 8 sınırı Krum'u eledi").  
> 3. Ödünleşim cümleleri (örneğin "ε'u 3'e indirirseniz DF recall'u 0,12 düşer").  
> 4. Seçilebilir iki eksenli Pareto grafiği, önerilen nokta işaretli.  
> 5. Kısıtlar birlikte sağlanamıyorsa en yakın seçenek ve hangi kısıtın ne kadar gevşetilmesi gerektiği.

Tezde "optimum" yerine "operatör kısıtları altında önerilen ayar" ifadesi kullanılmalı; öneri doğrulama setlerinde ölçülen değerlere dayanıyor ve otomatik uygulanmıyor. Operatör onayladığında denetim kaydına seçilen profil, bağlayıcı kısıt ve sınıf bazlı bedel yazılıyor.  
**Açık sorular:**

> * Varsayılan hedef ne olmalı: en kötü sınıfın recall'u mu, kritik sınıfların recall'u mu?  
> * Kritik sınıfları kim belirler: operatör mü, klinik ekip mi?  
> * Sağlamlık stres testi hangi saldırı modelleriyle yapılmalı (etiket çevirme, güncelleme ölçekleme, birden fazla saldırgan)?  
> * Öneri ne sıklıkla yeniden hesaplanmalı: her N turda mı, yalnızca operatör istediğinde mi?  
> * İstemci tarafı DP-SGD her ε için ayrı eğitim gerektiriyor; arama uzayına dahil edilecek mi, yoksa sunucu tarafı DP ile mi sınırlı kalınacak?  
> * Profil eşikleri nasıl belirlenecek; küçük bir kullanıcı çalışması yapılacak mı?  
> * Önerinin iyimserliği ayrı tutulmuş bir doğrulama verisiyle mi ölçülecek?  
> * Danışmana: hedef mecra çalıştay mı olmalı, tez başlığının veri setinden bağımsız çerçeveye taşınması uygun mu?

## **Sonraki adımlar**

> * Prototip demosu: iki veri seti (Fed-ISIC2019 ve Dirichlet ile bölünmüş CIFAR-10), üç senaryo (tüm istemciler dürüst, bir merkez bozuk, bir merkez dürüst ama farklı) ve her biri için konsolun önerisi.  
> * Tez başlığını veri setinden bağımsız çerçeveye taşımak; Fed-ISIC2019'u vaka çalışması olarak konumlamak.  
> * Sadakat çalışmasına CSSV, CELM ve Everybody-Else'i baseline olarak eklemek; BOBA'nın MRD metriğini raporlamak.  
> * Üçüncü veri setini seçmek (FLamby: Fed-Heart-Disease ya da Fed-Camelyon16).  
> * Öneri motorunun profil ve kısıt arayüzünü konsol tasarımına eklemek.  
> * Hedef mecrayı ve tarihini danışmanla belirlemek.  
> * Tam metinleri okunamayan üç çalışmayı (HadAGG, IPCCC 2025, Beyond Leave-One-Out) okuyup karşılaştırma tablosunu kesinleştirmek.  
> * Flower ve NVIDIA FLARE belgelerinde karantina ve yeniden kabul iş akışı olup olmadığını kontrol edip sektör tablosuna işlemek.  
> * TriGuard-FL ve zero-trust yeniden kabul çalışmasını okuyup S12 kayıtlarını tamamlamak; Szeląg ePrint 2025/510’u tam metinden okumak.

## **Doğrulanamayanlar ve kaynaklar**

HadAGG, IPCCC 2025 ve Beyond Leave-One-Out çalışmalarının yalnızca özetleri okundu. Kapalı ticari ürünlerin iç analitiği bilinmiyor. Google Scholar ve OpenReview doğrudan taranmadı; 2026 sonu ön baskıları eksik olabilir. S7-S12 taramasında TriGuard-FL ve zero-trust yeniden kabul çalışması açılamadı; FedMon ve Szeląg ePrint 2025/510 yalnız özetten okundu.

> * [BOBA, AISTATS 2024](https://proceedings.mlr.press/v238/bao24a.html)  
> * [CSSV/ShapFed, IJCAI 2024](https://arxiv.org/abs/2406.00569)  
> * [CELM, arXiv 2605.18892](https://arxiv.org/html/2605.18892v2)  
> * [Beyond Leave-One-Out, arXiv 2602.21721](https://arxiv.org/abs/2602.21721)  
> * [FedMS, arXiv 2405.12590](https://arxiv.org/html/2405.12590v1)  
> * [FedVal, arXiv 2306.04040](https://arxiv.org/abs/2306.04040)  
> * [FedDebug, arXiv 2301.03553](https://arxiv.org/abs/2301.03553v2)  
> * [TraceFL, arXiv 2312.13632](https://arxiv.org/html/2312.13632v4)  
> * [Federated Behavioural Planes, arXiv 2405.15632](https://arxiv.org/html/2405.15632v2)  
> * [Lethe, arXiv 2608.01094](https://arxiv.org/pdf/2608.01094)  
> * [Privacy, Robustness, and Fairness Trade-offs in Federated Intrusion Detection, arXiv 2609.03420](https://arxiv.org/pdf/2609.03420)  
> * [FLamby, arXiv 2210.04620](https://arxiv.org/pdf/2210.04620)  
> * [Tolerating Outliers, IJCAI 2024](https://www.ijcai.org/proceedings/2024/0435.pdf)  
> * [Flower denetim kaydı belgeleri](https://flower.ai/docs/framework/_sources/how-to-configure-audit-logging.rst.txt)  
> * [NVIDIA FLARE izleme belgeleri](https://nvflare.readthedocs.io/en/2.8.1/_sources/user_guide/admin_guide/monitoring.rst.txt)  
> * [AB Yapay Zekâ Yasası Madde 10](https://artificialintelligenceact.eu/article/10/), [Madde 12](https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-12)  
> * [Digital Omnibus yürürlüğü (Hunton)](https://www.hunton.com/privacy-and-cybersecurity-law-blog/eu-digital-omnibus-on-ai-enters-into-force)  
> * [FeTS, Nature Communications 2022](https://www.nature.com/articles/s41467-022-33407-5)  
> * [Bujotzek ve ark. (RACOON), arXiv 2405.09409](https://arxiv.org/abs/2405.09409)  
> * [FLARE, arXiv 2511.14715](https://arxiv.org/abs/2511.14715)  
> * [FedDLAD, IJCAI 2025](https://www.ijcai.org/proceedings/2025/559)  
> * [FL-LTD, arXiv 2601.20915](https://arxiv.org/abs/2601.20915)  
> * [Szeląg ve ark., IACR ePrint 2025/510](https://eprint.iacr.org/2025/510)  
> * [Szeląg ve ark., arXiv 2504.03077](https://arxiv.org/abs/2504.03077)  
> * [Gorkhali ve Shrestha, arXiv 2607.10467](https://arxiv.org/abs/2607.10467)  
> * [MediVault, Algorithms 2026](https://www.mdpi.com/1999-4893/19/6/427)  
> * [FLIP (Ahmadi ve ark.), arXiv 2502.08008](https://arxiv.org/abs/2502.08008)  
> * [Li ve ark. derleme, arXiv 2409.09727](https://arxiv.org/abs/2409.09727)

