# Göz Takibi Heatmap

Kameradan gerçek zamanlı göz takibi yaparak ekrandaki bakış noktalarını kaydeden ve heatmap görselleştirmesi oluşturan bir Python uygulaması.

## Ne Yapıyor?

1. **Kalibrasyon** — Ekranda 9 farklı noktaya bakmanız istenir. Bu adımda iris pozisyonu ile ekran koordinatları arasındaki ilişki hesaplanır.
2. **Göz Takibi** — Webcam üzerinden yüz landmarkları algılanır, iris hareketine göre ekrandaki bakış noktası tahmin edilir ve kayıt edilir.
3. **Heatmap Oluşturma** — ESC'ye basıldığında toplanan tüm bakış noktaları Gaussian filtresiyle yumuşatılarak bir heatmap görseli (`gaze_heatmap.png`) olarak kaydedilir.

## Kullanılan Teknolojiler

| Kütüphane | Kullanım Amacı |
|-----------|----------------|
| **MediaPipe** | Yüz landmark tespiti ve iris takibi |
| **OpenCV** | Kamera görüntüsü alma ve pencere yönetimi |
| **NumPy** | Matris işlemleri ve doğrusal regresyon (kalibrasyon modeli) |
| **SciPy** | Gaussian filtresi ile heatmap yumuşatma |
| **Matplotlib** | Heatmap görselleştirme ve PNG çıktısı |

## Kurulum

```bash
# Sanal ortam oluştur ve aktive et
python3 -m venv venv
source venv/bin/activate

# Bağımlılıkları yükle
pip install mediapipe opencv-python numpy scipy matplotlib
```

## Çalıştırma

```bash
python heatmap.py
```

- Kalibrasyon ekranı açılır, sırasıyla 9 noktaya bakın
- Kalibrasyon bittikten sonra göz takibi başlar
- **ESC** tuşuna basınca heatmap oluşturulur ve `gaze_heatmap.png` olarak kaydedilir

## Gereksinimler

- Python 3.9+
- Webcam
- macOS (ekran çözünürlüğü otomatik algılanır)
- `face_landmarker.task` model dosyası (proje klasöründe bulunmalı)
