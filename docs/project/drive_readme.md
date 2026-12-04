# README — Federe Tıbbi Görüntülemede Korumanın ve Dışlamanın Sınıf Bazlı Bedeli

**Proje.** Hastaneler arası federe öğrenmede bir hastaneyi dışlamanın ya da bir korumayı (dayanıklı toplama, diferansiyel gizlilik) açmanın hangi hastalık sınıfına ne kadar mal olduğunu, veriye dokunmadan ve karar anında gösteren bir sistem (Federasyon Sağlık Konsolu) geliştiriyoruz. Veri: Fed-ISIC2019.

## Ekip ve görev dağılımı

Görevler dönemlere göre dağıtıldı: birinci dönem altyapı, ikinci dönem sistem ve analiz. Araç bazındaki sorumlular 00\_Başlangıç ve Yönetim / Araçlar ve Gerekçeler belgesindedir.

**Birinci dönem — altyapı ve prototip**

| Kişi | Görevler |
| :---- | :---- |
| Umut Kızıltoprak | Flower üzerinde FedAvg ile uçtan uca federasyon; sınıf başına metrik çıktısı; koalisyon, seed ve ayar alıp sınıf bazlı sonuç döndüren eğitim fonksiyonu |
| Ömer Bülent Gürer | Özellik çıkarma hattı (EfficientNet-B0, özellik önbelleği); tek senaryo için tam Shapley hesabı; deney altyapısı (konfigürasyon, koşum kayıtları); konsolun ilk taslakları |
| Şevval Gürler | Literatür tablosunun doldurulması; merkez × sınıf veri istatistikleri; dışlama önizlemesi için kodsuz tasarım notu; öğretim dokümanının 9–11. bölümleri |
| Hepsi | Literatür taramasının genişletilmesi; deney matrisinin dondurulması |

**İkinci dönem — sistem, deneyler ve analiz**

| Kişi | Görevler |
| :---- | :---- |
| Umut Kızıltoprak | Savunmalar (Trimmed Mean, Krum); DP; saldırı senaryoları; tam deney matrisinin koşulması |
| Şevval Gürler | Dışlama önizlemesi; 64 koalisyonun tamamı için Shapley referansı; RQ3 değerlendirmesi; RQ1 ve RQ2 istatistik analizi ve grafikler |
| Ömer Bülent Gürer | Telemetri; sapma açıklaması ve uyarılar; konsol; denetim raporu; demo |
| Hepsi | Tez yazımı ve açık kaynak yayın |

**Devir.** Birinci dönem sonunda Bülent, tek senaryo Shapley kodunu kısa bir devir notuyla Şevval'e teslim eder; Şevval ikinci dönemde bunu 64 koalisyona genişletir.

**Yedekler.** Shapley ve önizleme: Umut. Analiz: Bülent. Konsol: Şevval.

**Danışman:** (doldurulacak)

## Klasör haritası

| Klasör | İçinde ne var |
| :---- | :---- |
| 00\_Başlangıç ve Yönetim | Araçlar ve gerekçeler, toplantı notları, karar günlüğü, takvim, risk listesi |
| 01\_Öneri | Güncel tez önerisi; eski sürümler alt klasörde |
| 02\_Literatür | Literatür tablosu, taramalar ve okuma notları; tüm makale PDF'leri tek "Makaleler" klasöründe |
| 03\_Veri | Veri kartı, lisans notu, merkez × sınıf istatistikleri (görüntüler yok) |
| 04\_Deneyler | Deney matrisi, koşum kayıtları, RQ1–RQ3 sonuç tabloları ve grafikleri |
| 05\_Sistem — Konsol | Mimari, telemetri şeması, ekran taslakları, demo senaryosu |
| 06\_Yazım | Tez taslağı, şekiller, ara raporlar |
| 07\_Sunumlar | Danışman görüşmeleri, ara dönem ve savunma sunumları, demo videosu |
| 99\_Arşiv | Artık kullanılmayan belgeler |

## Literatür nasıl düzenleniyor

Künyeler ve atıflar Zotero grup kütüphanesinde tutulur; PDF'ler Zotero'ya yüklenmez, Drive'da kalır. Zotero'daki etiketler aşağıdaki listeyle aynıdır.

Etiket listesi: FL Temelleri · Dayanıklı Toplama · Diferansiyel Gizlilik · Değerleme/Shapley · Arıza Tespiti · Tıbbi FL · Non-IID/Nadir Sınıf. Yeni etiket gerekirse önce bu listeye eklenir.

## Projenin diğer parçaları

| Parça | Nerede | Not |
| :---- | :---- | :---- |
| Kod (federasyon, savunmalar, konsol) | GitHub: [https\://github.com/FedCost/FedCost-Prototype](https://github.com/FedCost/FedCost-Prototype) | Sonuç tablolarındaki her koşum bir commit'e bağlanır |
| Ham veri (Fed-ISIC2019) | Her üyenin kendi makinesi | FLamby talimatıyla indirilir; lisans gereği paylaşılmaz. Ayrıntı: 03\_Veri / Veri Kartı |
| Özellik önbelleği ve model ağırlıkları | (konum doldurulacak) | Büyük dosyalar; Drive'a konmaz |
| Kaynakça | Zotero grup kütüphanesi (FedCost): [https\://www\.zotero.org/groups/6703541/fedcost](https://www.zotero.org/groups/6703541/fedcost) | Künyeler ve atıflar; erişim için gruba üye olmak gerekir |
| Deney takibi | (araç ve link doldurulacak) | Özet sonuçlar 04\_Deneyler'e aktarılır |

