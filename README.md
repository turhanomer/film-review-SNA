# Film İnceleme Sosyal Ağ Analizi

## Genel Bakış

Bu proje, film inceleme verileri üzerinde uçtan uca ağ analizi gerçekleştirerek:
- Kullanıcı davranışlarını ve inceleyici kalıplarını anlamak
- Etkili inceleyicileri ve popüler filmleri belirlemek
- Zevk topluluklarını (benzer tercihlere sahip gruplar) tespit etmek
- Grafik tabanlı bir öneri sistemi oluşturmak

## Özellikler

### 1. Veri Temizleme ve Ayrıştırma
- **Gelişmiş Encoding Desteği**: Birden fazla encoding formatını otomatik olarak dener (latin-1, utf-8, cp1252, iso-8859-1)
- **Hatalı Satır Yönetimi**: Bozuk CSV satırlarını otomatik olarak atlar
- **Letterboxd Puan Ayrıştırıcı**: Özel karakter puanlarını (yıldız sembolleri, bozuk formlar) ayrıştırır
- **Metin Normalizasyonu**: Kullanıcı adları ve film isimlerindeki boşlukları temizler
- **Veri Doğrulama**: Metacritic verileriyle entegre edilmiş doğrulama
- **Fallback Mekanizması**: Orijinal dosyalar bulunamazsa önceki çalıştırmadan temizlenmiş verileri kullanır

### 2. Ağ Yapısı
- **İki Parçalı Grafik (Bipartite Graph)**: İnceleyicileri inceledikleri filmlerle bağlar
- **Kullanıcı-Kullanıcı Projeksiyonu**: Aynı filmleri inceleyen kullanıcıları bağlar
- **Film-Film Projeksiyonu**: Aynı kullanıcılar tarafından incelenen filmleri bağlar

### 3. Ağ Analizi
- **Merkezilik Ölçüleri**: Derece, Betweenness, Closeness, Eigenvector, PageRank
- **Topluluk Tespiti**: Zevk kümelerini belirlemek için Louvain algoritması
- **Grafik Metrikleri**: Yoğunluk, kümeleme katsayısı, yol uzunlukları

### 4. Öneri Sistemi
- **Kullanıcıdan-Filme**: Benzer kullanıcıların tercihlerine dayalı film önerileri
- **Filmden-Kullanıcıya**: Belirli bir filmi beğenebilecek kullanıcıları belirler
- Grafik tabanlı benzerlik skorlaması

### 5. Görselleştirmeler
- **Topluluk Renklendirmeli Ağ Düzenleri**: Spring Layout ile ağ görselleştirmeleri
- **Encoding Güvenli Görselleştirmeler**: Sorunlu karakterleri otomatik olarak filtreler
- **Akıllı Etiketleme**: Sadece encoding sorunu olmayan node'ları etiketler
- **Derece Dağılımları**: Log-log ölçekli dağılım analizleri
- **Merkezilik Karşılaştırmaları**: 5 farklı merkezilik ölçüsü karşılaştırması
- **Topluluk Boyutu Dağılımları**: Topluluk istatistikleri
- **Puan Dağılımı Karşılaştırmaları**: Letterboxd vs Metacritic karşılaştırmaları
- **Top 10% Bipartite Subgraph**: En aktif node'ların filtrelenmiş görselleştirmesi

## Kurulum

1. Gerekli bağımlılıkları yükleyin:
```bash
pip install -r requirements.txt
```

2. Gelişmiş topluluk tespiti için opsiyonel bağımlılıklar:
```bash
pip install cdlib  # Leiden algoritması için (opsiyonel)
```

## Kullanım

1. Veri dosyalarınızı `archive/` dizinine yerleştirin:
   - `letterboxd-reviews.csv`
   - `metacritic-reviews.csv`

2. Analizi çalıştırın:
```bash
python sna_movie_analysis.py
```

3. Sonuçlar `outputs/` dizinine kaydedilir:
   - `cleaned_data/`: Temizlenmiş CSV dosyaları
   - `graphs/`: NetworkX grafik dosyaları (GEXF formatı)
   - `visualizations/`: Oluşturulan tüm grafikler
   - `reports/`: Analiz raporları ve merkezilik verileri

## Veri Formatı

### Letterboxd İncelemeler CSV
Gerekli sütunlar:
- `Movie name`: Filmin başlığı
- `Reviewer name`: İnceleyicinin kullanıcı adı
- `Rating`: Özel karakterlerle puan (yıldızlar/yarım yıldızlar)
- `Review date`, `Review`, `Comment count`, `Like count`: Opsiyonel metadata

### Metacritic İncelemeler CSV
Gerekli sütunlar:
- `Movie name`: Filmin başlığı
- `User rating`: Kullanıcı puanı (0-10 ölçeği)
- `Website rating`: Metascore (0-100)

## Çıktı Dosyaları

### Grafikler
- `bipartite_graph.gexf`: Tam iki parçalı ağ
- `user_user_projection.gexf`: Kullanıcı benzerlik ağı
- `movie_movie_projection.gexf`: Film benzerlik ağı

### Raporlar
- `analysis_report.txt`: İstatistiklerle kapsamlı metin raporu
- `user_centralities.csv`: Tüm inceleyiciler için merkezilik ölçüleri
- `movie_centralities.csv`: Tüm filmler için merkezilik ölçüleri

## Görselleştirmeler ve Sonuçlar

Aşağıda oluşturulan görselleştirmeler, kullanılan metodlar ve sonuçları bulunmaktadır:

### 1. Kullanıcı-Kullanıcı Ağı (User-User Network)

![User-User Network](outputs/visualizations/user_user_network.png)

**Metod**: Spring Layout algoritması ile ağ görselleştirmesi, Louvain algoritması ile topluluk tespiti

**Sonuçlar**:
- 253 kullanıcı ve 1640 bağlantı içeren bir ağ oluşturuldu
- 8 farklı topluluk tespit edildi (en büyük topluluk 94 kullanıcı içeriyor)
- Kümeleme katsayısı 0.5978 (yüksek bağlantılılık gösteriyor)
- Ortalama yol uzunluğu 2.32 (küçük dünya özelliği)
- Grafik, benzer film zevklerine sahip kullanıcıların gruplandığını gösteriyor

### 2. Film-Film Ağı (Movie-Movie Network)

![Movie-Movie Network](outputs/visualizations/movie_movie_network_sample.png)

**Metod**: Spring Layout algoritması ile ağ görselleştirmesi, Louvain algoritması ile topluluk tespiti

**Sonuçlar**:
- 539 film ve 11,256 bağlantı içeren bir ağ oluşturuldu
- 9 farklı topluluk tespit edildi (en büyük topluluk 111 film içeriyor)
- Kümeleme katsayısı 0.6410 (filmler arasında güçlü benzerlik)
- Ortalama yol uzunluğu 2.31 (filmler arasında kısa mesafeler)
- Grafik, benzer kullanıcılar tarafından izlenen filmlerin gruplandığını gösteriyor

### 3. Kullanıcı Derece Dağılımı (User Degree Distribution)

![User Degree Distribution](outputs/visualizations/user_degree_distribution.png)

**Metod**: Log-log ölçekli derece dağılımı analizi

**Sonuçlar**:
- Dağılım güç yasası (power-law) özelliği gösteriyor
- Çoğu kullanıcının az sayıda bağlantısı var (uzun kuyruk)
- Az sayıda kullanıcı çok fazla bağlantıya sahip (hub kullanıcılar)
- Bu, ağda etkili kullanıcıların (influencer) varlığını gösteriyor

### 4. Film Derece Dağılımı (Movie Degree Distribution)

![Movie Degree Distribution](outputs/visualizations/movie_degree_distribution.png)

**Metod**: Log-log ölçekli derece dağılımı analizi

**Sonuçlar**:
- Film ağında da güç yasası dağılımı görülüyor
- Çoğu filmin az sayıda benzer film bağlantısı var
- Popüler filmler (hub'lar) çok sayıda bağlantıya sahip
- Bu, popüler filmlerin ağda merkezi konumda olduğunu gösteriyor

### 5. Kullanıcı Merkezilik Karşılaştırması (User Centrality Comparison)

![User Centrality Comparison](outputs/visualizations/user_centrality_comparison.png)

**Metod**: 5 farklı merkezilik ölçüsü (Degree, Betweenness, Closeness, Eigenvector, PageRank)

**Sonuçlar**:
- **PageRank**: En etkili kullanıcılar (örn: kársten, davidehrlich, Lucy)
- **Degree Centrality**: En çok bağlantıya sahip kullanıcılar
- **Betweenness Centrality**: Ağda köprü görevi gören kullanıcılar
- **Closeness Centrality**: Ağın merkezine en yakın kullanıcılar
- **Eigenvector Centrality**: Etkili kullanıcılarla bağlantılı olanlar
- Farklı merkezilik ölçüleri farklı etki türlerini ortaya koyuyor

### 6. Film Merkezilik Karşılaştırması (Movie Centrality Comparison)

![Movie Centrality Comparison](outputs/visualizations/movie_centrality_comparison.png)

**Metod**: 5 farklı merkezilik ölçüsü (Degree, Betweenness, Closeness, Eigenvector, PageRank)

**Sonuçlar**:
- **PageRank**: En popüler filmler (örn: Malignant, Dune, Soul, Uncut Gems)
- **Degree Centrality**: En çok benzer film bağlantısına sahip filmler
- **Betweenness Centrality**: Farklı film toplulukları arasında köprü görevi gören filmler
- **Closeness Centrality**: Film ağının merkezine en yakın olanlar
- **Eigenvector Centrality**: Popüler filmlerle benzerlik gösteren filmler
- Bu metrikler, filmlerin ağdaki farklı rollerini ortaya koyuyor

### 7. Kullanıcı Topluluk Boyutları (User Community Sizes)

![User Community Sizes](outputs/visualizations/user_community_sizes.png)

**Metod**: Louvain algoritması ile topluluk tespiti, topluluk boyutu dağılımı

**Sonuçlar**:
- 8 farklı kullanıcı topluluğu tespit edildi
- En büyük topluluk 94 kullanıcı içeriyor
- Ortalama topluluk boyutu 31.62 kullanıcı
- Topluluklar, benzer film zevklerine sahip kullanıcı gruplarını temsil ediyor
- Dağılım, bazı büyük topluluklar ve birkaç küçük topluluk olduğunu gösteriyor

### 8. Film Topluluk Boyutları (Movie Community Sizes)

![Movie Community Sizes](outputs/visualizations/movie_community_sizes.png)

**Metod**: Louvain algoritması ile topluluk tespiti, topluluk boyutu dağılımı

**Sonuçlar**:
- 9 farklı film topluluğu tespit edildi
- En büyük topluluk 111 film içeriyor
- Ortalama topluluk boyutu 59.89 film
- Topluluklar, benzer kullanıcılar tarafından izlenen film gruplarını temsil ediyor
- Dağılım, filmlerin daha homojen bir şekilde dağıldığını gösteriyor

### 9. Puan Dağılımı Karşılaştırması (Rating Comparison)

![Rating Comparison](outputs/visualizations/rating_comparison.png)

**Metod**: Histogram ile puan dağılımı karşılaştırması (Letterboxd vs Metacritic)

**Sonuçlar**:
- **Letterboxd**: Ortalama puan 4.30, medyan 5.00 (0-5 ölçeği)
- **Metacritic**: Kullanıcı puanları 0-10 ölçeğinden 0-5 ölçeğine dönüştürüldü
- Letterboxd kullanıcıları daha yüksek puanlar verme eğiliminde
- Her iki platformda da pozitif puanlama eğilimi görülüyor
- Dağılımlar, farklı platformlardaki kullanıcı davranışlarını karşılaştırmaya olanak sağlıyor

### 10. Top 10% Bipartite Subgraph

![Top 10% Bipartite Subgraph](outputs/visualizations/top10_bipartite_subgraph.png)

**Metod**: Degree centrality'ye göre en aktif %10 node'un filtrelenmiş görselleştirmesi, Spring Layout

**Sonuçlar**:
- En aktif kullanıcılar ve filmler gösterilir
- Node boyutları degree'ye göre ayarlanır (daha büyük = daha fazla bağlantı)
- Mavi node'lar = İnceleyiciler, Turuncu node'lar = Filmler
- Top 20 en merkezi node etiketlenir (encoding sorunlu olanlar atlanır)
- "Hairball" problemini önlemek için filtrelenmiş görselleştirme
- Ağın en önemli kısmını net bir şekilde gösterir

## Puan Ayrıştırıcı (Rating Parser)

Script, aşağıdakileri işleyen sağlam bir puan ayrıştırıcı içerir:
- **Yıldız Sembolleri**: ★, ☆, ve 'ā??' gibi bozuk formlar
- **Yarım Yıldız**: ½, 'Ā½' gibi yarım puanlar
- **Regex Tabanlı Ayrıştırma**: Daha güvenilir pattern matching
- **Eksik/Geçersiz Puanlar**: NaN değerleri graceful handling
- **0-5.0 Ölçeği**: Tüm puanlar sayısal ölçeğe dönüştürülür
- **Robust Parsing**: Birden fazla bozuk formu otomatik olarak düzeltir

## Örnek Öneriler

Script, örnek kullanıcılar için öneriler içerir ve şunları gösterir:
- Benzer kullanıcılara dayalı en iyi önerilen filmler
- Öneri skorları
- Grafik tabanlı benzerlik hesaplamaları

## Teknik Detaylar

### Ağ Projeksiyonları
- **Jaccard Benzerliği**: Projeksiyonlarda kenar ağırlıkları için kullanılır
- **Minimum Paylaşılan Eşikler**: Yapılandırılabilir (varsayılan: 2 paylaşılan öğe)
- **Ağırlıklı Benzerlik**: Benzerlik hesaplamalarında puan değerlerini dikkate alır

### Topluluk Tespiti
- Birincil: Louvain algoritması (modularity optimizasyonu)
- Yedek: Label Propagation (Louvain mevcut değilse)
- Opsiyonel: Leiden algoritması (cdlib yüklüyse)

### Performans ve Optimizasyon
- Büyük ağları verimli bir şekilde işler
- Görselleştirme için büyük grafikleri otomatik örnekler (>500 düğüm)
- Çok büyük ağlar için yaklaşık algoritmalar kullanır
- Eski görselleştirme dosyalarını otomatik temizler
- Memory management: Her görselleştirmeden sonra figure'lar kapatılır
- Encoding işlemleri optimize edilmiştir

## Sorun Giderme

### Encoding Sorunları
Script, gelişmiş encoding yönetimi ile sorunları otomatik olarak çözer:

**Veri Yükleme**:
- Birden fazla encoding formatını sırayla dener (latin-1, utf-8, cp1252, iso-8859-1)
- Bozuk CSV satırlarını otomatik olarak atlar
- Python engine fallback mekanizması ile hatalı satırları yok sayar

**Görselleştirmeler**:
- Encoding sorunlu node'ları otomatik olarak filtreler
- Sadece geçerli encoding'e sahip node'lar etiketlenir
- Birden fazla encoding düzeltme yöntemi denenir (latin-1→utf-8, cp1252→utf-8, iso-8859-1→utf-8)
- Düzeltilemeyen node'lar atlanır ve alternatif node'lar seçilir
- Görselleştirmelerde bozuk karakterler (Ã, Â, Ä, vb.) görünmez

### Eksik Bağımlılıklar
- `python-louvain`: Topluluk tespiti için gerekli
- `cdlib`: Opsiyonel, Leiden algoritması için
- Diğer tüm bağımlılıklar standart bilimsel Python paketleridir

### Büyük Ağlar
Çok büyük ağlar için (>500 düğüm):
- Görselleştirmeler otomatik olarak örneklenir (ilk 500 node)
- Betweenness merkeziliği örnekleme kullanır
- Top 10% subgraph görselleştirmesi ile en önemli node'lar gösterilir
- Eski görselleştirme dosyaları otomatik olarak temizlenir
- Analizden önce veriyi filtrelemeyi düşünün

### Görselleştirme İyileştirmeleri
- **Otomatik Temizlik**: Script çalıştırıldığında eski PNG dosyaları silinir
- **Encoding Filtreleme**: Sorunlu karakterler içeren node'lar görselleştirmelerden çıkarılır
- **Akıllı Etiketleme**: Yeterli sayıda geçerli node bulunamazsa daha fazla node denenir
- **Font Optimizasyonu**: Tüm görselleştirmelerde okunabilir font boyutları kullanılır
- **Bbox Etiketleri**: Network görselleştirmelerinde arka plan kutusu ile daha iyi okunabilirlik

## Analiz Özeti

### İki Parçalı Grafik İstatistikleri
- **Toplam Düğüm**: 2,395 (253 kullanıcı + 539 film)
- **Toplam Kenar**: 4,468 inceleme bağlantısı
- **Yoğunluk**: 0.001559
- **Bileşen Sayısı**: 111

### Kullanıcı-Kullanıcı Projeksiyonu
- **Düğümler**: 253 kullanıcı
- **Kenarlar**: 1,640 benzerlik bağlantısı
- **Yoğunluk**: 0.051446
- **Ortalama Yol Uzunluğu**: 2.32
- **Çap**: 4
- **Kümeleme Katsayısı**: 0.5978

### Film-Film Projeksiyonu
- **Düğümler**: 539 film
- **Kenarlar**: 11,256 benzerlik bağlantısı
- **Yoğunluk**: 0.077632
- **Ortalama Yol Uzunluğu**: 2.31
- **Çap**: 6
- **Kümeleme Katsayısı**: 0.6410

### En Etkili İnceleyiciler (PageRank'e göre)
1. kársten (0.030602)
2. davidehrlich (0.024085)
3. Lucy (0.023847)
4. tyler (0.021915)
5. 24framesofnick (0.021083)

### En Popüler Filmler (PageRank'e göre)
1. Malignant (0.008041)
2. Dune (0.007786)
3. Soul (0.007565)
4. Uncut Gems (0.007299)
5. La La Land (0.007113)

## Lisans

Bu proje eğitim ve araştırma amaçlı olarak olduğu gibi sağlanmaktadır.

## Yazar

Veri Bilimi & Sosyal Ağ Analizi Pipeline
