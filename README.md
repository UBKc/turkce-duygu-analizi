# Türkçe Duygu Analizi: TF-IDF ve BERTurk

*Turkish sentiment classification (positive / negative) on 300k+ product, movie, store and tweet texts. A TF-IDF + logistic regression baseline versus BERTurk fine-tuned on my RTX 3050 Ti. With the same 120k training examples, BERTurk improves macro F1 from 0.895 to 0.924. The largest gains are on store reviews and imbalanced product reviews; part of the remaining errors are label noise.*

Profilimdeki projelerin hepsi görüntü üzerineydi. Bu projede metne, hem de Türkçe metne geçtim. Sorum basitti: **büyük bir dil modeli, iyi kurulmuş klasik bir yöntemden gerçekten ne kadar iyi, ve nerede iyi?**

## Veri

[winvoker/turkish-sentiment-analysis-dataset](https://huggingface.co/datasets/winvoker/turkish-sentiment-analysis-dataset) (CC BY-SA 4.0). Ürün yorumları, film yorumları (HUMIR), mağaza yorumları ve tweet'lerden derlenmiş.

Veriyi kullanmadan önce üç şey yaptım:

1. **Nötr sınıfı çıkardım.** Nötr örneklerin hepsi Vikipedi cümlelerinden alınmış ("Kral akbaba dikkat çekici renklere sahiptir" gibi). Bunlar gerçek yorum değil ve üslupları çok farklı olduğu için ayırması yapay olarak kolay. Bu yüzden olumlu / olumsuz iki sınıfla çalıştım.
2. **Test setinde eğitimdekiyle birebir aynı olan 245 yorumu attım.** Kalsalardı sonuç olduğundan iyi görünürdü.
3. **Eğitim setinin %5'ini doğrulama için ayırdım.** Model ve parametre seçimini bununla yaptım, test setine en sonda bir kere baktım.

| | Eğitim | Doğrulama | Test |
|---|---|---|---|
| Örnek | 271.368 | 14.282 | 31.603 |
| Olumsuz oranı | %17,7 | | %17,7 |

**Veri çok dengesiz.** Ürün yorumlarının sadece %6'sı olumsuz. Bu yüzden doğruluk (accuracy) yerine **makro F1**'e baktım. Her şeye "olumlu" diyen bir model bile %82 doğruluk alır, ama makro F1'i 0,45 civarında kalır.

## Yöntemler

**Klasik yöntem (`tfidf.py`):** Kelime (1-2 gram) ve harf (2-5 gram) TF-IDF özellikleri ve lojistik regresyon. Harf n-gramlarını ekleme sebebim Türkçe'deki ekler: "beğenmedim" ile "beğendim" kelime olarak farklı, ama harf n-gramları "-me-" ekini yakalayabiliyor. Bir de Python'un `lower()` fonksiyonu Türkçe'de "I" harfini "i" yapıyor; doğrusu "ı". Küçük harfe çevirmeyi bu yüzden kendim yazdım. C parametresini doğrulama setinde seçtim (bütün veride 4, 120 bin örnekte 16).

**BERTurk (`berturk.py`):** [dbmdz/bert-base-turkish-cased](https://huggingface.co/dbmdz/bert-base-turkish-cased) üzerine sınıflandırma katmanı ekleyip ince ayar yaptım. Hugging Face Trainer yerine eğitim döngüsünü düz PyTorch ile yazdım:
- AdamW, öğrenme oranı 2e-5
- ilk %6 adımda ısınma, sonra lineer azalma
- FP16 karışık hassasiyet ve gradyan kırpma

Eğitim RTX 3050 Ti'de 21 dakika sürdü.

## Sonuçlar

Test setinde (31.603 yorum):

| Yöntem | Eğitim örneği | Doğruluk | Makro F1 |
|---|---|---|---|
| TF-IDF + lojistik regresyon | 120.000 | %94,11 | 0,895 |
| TF-IDF + lojistik regresyon | 271.368 (hepsi) | %94,48 | 0,901 |
| **BERTurk** | **120.000** | **%95,66** | **0,924** |

Aynı 120 bin örnekle BERTurk makro F1'i **0,895'ten 0,924'e** çıkardı. Klasik yönteme verinin tamamını vermek bile bu farkı kapatmıyor (0,901).

Alt gruplara göre makro F1 (BERTurk 120 bin, TF-IDF bütün veriyle):

| Grup | Yorum | Olumsuz oranı | TF-IDF | BERTurk | Fark |
|---|---|---|---|---|---|
| Film yorumları (HUMIR) | 6.328 | %51 | 0,921 | 0,932 | +0,011 |
| Mağaza yorumları | 846 | %50 | 0,829 | 0,886 | +0,057 |
| Tweet'ler | 1.093 | %47 | 0,863 | 0,891 | +0,028 |
| **Ürün yorumları** | 23.336 | **%6** | 0,799 | 0,856 | **+0,057** |
| Olumsuzluk eki içeren | 9.713 | %31 | 0,905 | 0,932 | +0,027 |
| "ama / fakat / ancak" içeren | 6.891 | %28 | 0,885 | 0,913 | +0,028 |
| 5 kelimeden kısa | 1.626 | %18 | 0,874 | 0,890 | +0,016 |

![kayıp](sonuclar/kayip_grafigi.png)

## Çıkardığım sonuçlar

- **En büyük kazanç ürün ve mağaza yorumlarında** (ikisinde de +0,057). Ürün yorumlarında olumsuz yorum çok az (%6). Klasik yöntem az sayıdaki olumsuz örnekten genelleme yapmakta zorlanıyor. BERTurk ise önceden öğrendiği dil bilgisiyle bunları daha iyi tanıyor.
- **Olumsuzluk ve "ama"lı cümlelerde fark beklediğimden küçük** (+0,03). Harf n-gramları Türkçe'deki olumsuzluk eklerini zaten iyi yakalıyor. Olumsuzluk grubunu "değil" ve "-mıyor, -madı, -maz" gibi eklerle kaba bir kuralla seçtim; bu yüzden bu satır yaklaşık bir sonuç.
- **BERTurk'ün kazandığı olumsuz yorumların yaklaşık yarısında açık bir olumsuzluk eki ya da "değil" yok.** Sadece BERTurk'ün doğru bildiği 530 olumsuz yorumun 273'ü yukarıdaki kaba kurala takılmıyor. Örneğin "Ocak ambalajın içinde ezilmiş olarak geldi"; klasik yöntem bunu olumlu sanıyor.
- **Etiketlerin bir kısmı bence yanlış ya da tartışmalı.** İki modelin de yanıldığı 847 yorumdan biri "süper hızlı gönderim denilen ürün 5 günde elime ulaştı teşekkürler". Olumsuz etiketlenmiş, büyük ihtimalle ironi. "ürün elime ulaştı gerçekten çok güzel tavsiye etmem" ise olumlu etiketlenmiş; BERTurk buna olumsuz dediği için yanılmış sayılıyor. Bu yüzden bu veri setinde %100'e yaklaşmak mümkün değil.
- **Hız farkı büyük.** TF-IDF işlemcide yorum başına yaklaşık 0,3-0,5 ms, BERTurk ekran kartında 64'lük gruplarla yorum başına yaklaşık 2,1 ms (farklı donanımlar, birebir karşılaştırma değil). Çok yüksek hacimde ve hızın önemli olduğu bir yerde klasik yöntem hâlâ mantıklı bir seçim.

## Yaptığım hata

BERTurk'ü ilk denemede batch 32 ve verinin tamamıyla (2 epoch) başlattım. Eğitim saniyede sadece 1 adım ilerliyordu ve 4,5 saat sürecekti. Görev Yöneticisi'nde ekran kartı kullanımı %96 görünüyordu, yani kart boş beklemiyordu. 4 GB bellek yetmeyince Windows'un belleği sistem RAM'ine taşıdığını düşündüm. Batch'i 16'ya indirince hız saniyede 6 adıma çıktı: örnek başına 3 kat hızlı. Süreye sığması için de 120 bin örnek ve 1 epoch ile eğittim. Daha fazla veri ve epoch ile sonucun biraz daha iyi olması muhtemel, ama bunu denemedim.

## Dosyalar

| Dosya | Ne işe yarıyor |
|---|---|
| `veri_indir.py` | veri setini Hugging Face'ten indiriyor |
| `veri.py` | okuma, nötrü çıkarma, tekrarları atma, bölme, Türkçe küçük harf |
| `tfidf.py` | klasik yöntem |
| `berturk.py` | BERTurk ince ayarı (düz PyTorch döngüsü) |
| `analiz.py` | alt gruplara göre F1, iki modelin ayrıştığı örnekler, kayıp grafiği |
| `sonuclar/` | sonuçlar |

## Çalıştırma

```
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python veri_indir.py
python tfidf.py
python tfidf.py --en_fazla 120000 --ek _120k
python berturk.py --batch 16 --epoch 1 --en_fazla 120000
python analiz.py
```

İlk satır PyTorch'un ekran kartı (CUDA) sürümünü kuruyor; Windows'ta sadece `requirements.txt` ile kurulunca işlemci sürümü geliyor. `berturk.py` ekran kartı bulamazsa işlemciye geçiyor ama eğitim çok yavaş olur.

`berturk.py` eğitilmiş modeli `model/` klasörüne kaydediyor (yaklaşık 440 MB, GitHub'a koymadım).

## Lisans

Kod MIT. Veri seti CC BY-SA 4.0, BERTurk MIT lisanslı.
