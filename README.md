# Göz Takibi & Dikkat Heatmap'i (Gaze Tracking Heatmap)

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-FaceLandmarker-0097A7)](https://developers.google.com/mediapipe)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Standart bir webcam üzerinden gerçek zamanlı iris takibi, kafa pozu (head pose) ve göz kırpma/kapanma (EAR) analizi yaparak ekran bakış noktalarını kaydeden ve oturum sonunda Gaussian yumuşatmalı bakış yoğunluğu haritası (`gaze_heatmap.png`) üreten Python uygulaması.

## Örnek Çıktı

Oturum sonunda toplanan geçerli bakış noktaları (`looking=True`), Gaussian filtresi ile yumuşatılarak yüksek çözünürlüklü bir heatmap görseline dönüştürülür:

![Örnek Göz Takibi Heatmap Çıktısı](assets/sample_heatmap.png)

> Yukarıdaki örnek çıktıda 1920×1080 çözünürlüklü bir ekranda 940 bakış noktasının yoğunluk dağılımı (parlak sarı alanlar en uzun odaklanılan bölgeler) görülmektedir.

## Özellikler

- **9 Noktalı İnteraktif Kalibrasyon:** Tam ekran animasyonlu kalibrasyon akışı ile iris oranlarını ekran piksel koordinatlarına eşler (`calibration.npz` olarak saklanır ve tekrar kullanılabilir).
- **Gerçek Zamanlı Dikkat Tespiti:**
  - **Kafa Pozu (Head Pose):** 3B yüz dönüşüm matrisinden Pitch, Yaw, Roll açılarını hesaplar ve baş ekrandan döndüğünde bakış kaydını duraklatır.
  - **Eye Aspect Ratio (EAR):** Göz kapanma süresini ölçerek uzun süreli göz kapanmalarını (`>= 2.0s`) tespit eder.
  - **İris Sapma Kontrolü (Iris Offset):** İrisin göz çerçevesi merkezinden aşırı sapmalarını filtreler.
- **Canlı HUD Arayüzü:** Kamera akışı üzerinde anlık durum rozeti (`BAKIYOR` / `BAKMIYOR`), kafa açıları, EAR değeri, tahmin edilen ekran koordinatı ve oturum sürelerini gösterir.
- **Platformlar Arası Destek:** macOS, Windows ve Linux üzerinde ekran çözünürlüğünü otomatik algılar.

## Nasıl Çalışır?

1. **Kalibrasyon:** Ekrandaki 9 referans noktasına bakılırken sol ve sağ gözün normalize edilmiş yatay/dikey iris oranları `(h, v)` toplanır. Toplanan örnekler ile ekran koordinatları arasında en küçük kareler (least-squares) doğrusal regresyon modeli kurulur.
2. **Göz Takibi & Filtreleme:** Her karede MediaPipe `FaceLandmarker` ile 478 yüz/iris landmark'ı çıkarılır. Yalnızca kullanıcının ekrana dikkatle baktığı anlardaki tahminler (`gaze_points`) kaydedilir.
3. **Heatmap Üretimi:** `ESC` tuşuna basıldığında biriken koordinatlar ekran matrisine işlenir, `scipy.ndimage.gaussian_filter` ile yumuşatılır ve `matplotlib` ile PNG olarak dışa aktarılır.

## Kullanılan Teknolojiler

| Kütüphane | Kullanım Amacı |
|-----------|----------------|
| **MediaPipe** | Yüz landmark tespiti, iris takibi ve 3B yüz dönüşüm matrisi |
| **OpenCV** | Kamera yakalama, kalibrasyon arayüzü ve canlı HUD çizimi |
| **NumPy** | Matris işlemleri ve doğrusal regresyon kalibrasyon modeli |
| **SciPy** | Gaussian filtresi ile heatmap yoğunluk yumuşatma |
| **Matplotlib** | Heatmap görselleştirme ve PNG dışa aktarma |

## Kurulum

```bash
# Repoyu klonla
git clone https://github.com/<kullanici-adin>/gaze-tracking-heatmap.git
cd gaze-tracking-heatmap

# Sanal ortam oluştur ve aktive et
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Bağımlılıkları yükle
pip install -r requirements.txt
```

## Kullanım

```bash
python heatmap.py
```

### İsteğe Bağlı CLI Parametreleri

```bash
python heatmap.py --camera 0 --output cikti.png --recalibrate --no-open
```

- `--camera`: Kullanılacak kamera indeksi (varsayılan: `0`)
- `--model`: `face_landmarker.task` model dosya yolu
- `--calib-file`: Kalibrasyon dosyası yolu (varsayılan: `calibration.npz`)
- `--output`: Üretilecek heatmap PNG yolu (varsayılan: `gaze_heatmap.png`)
- `--recalibrate`: Kayıtlı kalibrasyonu yoksayıp yeniden kalibrasyon başlatır
- `--no-open`: İşlem sonunda görseli otomatik açmaz

### Kontroller

- Mevcut kalibrasyon varsa açılış ekranında **`E`** (eskiyi kullan), **`Y`** (yeniden kalibre et) veya **`ESC`** (çıkış) tuşlarını kullanabilirsiniz.
- Takip sırasında **`ESC`** tuşuna basarak oturumu sonlandırıp heatmap'i oluşturabilirsiniz.

## Testler

Çekirdek matematik ve heatmap üretim fonksiyonları için birim testlerini çalıştırmak için:

```bash
python3 -m unittest discover -s tests -v
```

## Gereksinimler

- Python 3.8+
- Webcam
- `face_landmarker.task` model dosyası (proje kök dizininde mevcuttur)
