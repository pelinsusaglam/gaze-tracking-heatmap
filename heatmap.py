"""
Göz takibi verilerinden ekran heatmap'i oluşturur (MediaPipe iris tracking).
Çalıştır: python heatmap.py
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import os
import subprocess
import time
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# Ekran çözünürlüğünü al (macOS)
out = subprocess.check_output(
    ['osascript', '-e', 'tell application "Finder" to get bounds of window of desktop'],
    text=True).strip()
parts = out.split(', ')
SCREEN_W, SCREEN_H = int(parts[2]), int(parts[3])

# MediaPipe iris landmark indisleri
LEFT_IRIS,  RIGHT_IRIS  = 468, 473
L_OUTER,    L_INNER     = 33,  133
R_INNER,    R_OUTER     = 362, 263

# 9 kalibrasyon noktası
CALIB_POINTS = [
    (0.1, 0.1), (0.5, 0.1), (0.9, 0.1),
    (0.1, 0.5), (0.5, 0.5), (0.9, 0.5),
    (0.1, 0.9), (0.5, 0.9), (0.9, 0.9),
]


def get_iris_ratios(landmarks, fw, fh):
    def pt(idx):
        return landmarks[idx].x * fw, landmarks[idx].y * fh

    lx_out, ly_out = pt(L_OUTER);  lx_in, _   = pt(L_INNER)
    lx_ir,  ly_ir  = pt(LEFT_IRIS)
    rx_in,  _      = pt(R_INNER);  rx_out, ry_out = pt(R_OUTER)
    rx_ir,  ry_ir  = pt(RIGHT_IRIS)

    h_l = (lx_ir - lx_out) / (lx_in  - lx_out) if lx_in  != lx_out else 0.5
    h_r = (rx_ir - rx_in)  / (rx_out - rx_in)   if rx_out != rx_in  else 0.5
    h   = (h_l + h_r) / 2

    eye_ref_y  = (ly_out + ry_out) / 2
    iris_y_avg = (ly_ir  + ry_ir)  / 2
    face_w     = abs(rx_out - lx_out)
    v = (iris_y_avg - eye_ref_y) / face_w + 0.5 if face_w > 0 else 0.5

    return h, v


def calibrate(landmarker, webcam):
    calib_screen, calib_ratios = [], []

    win = "Kalibrasyon"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    for i, (nx, ny) in enumerate(CALIB_POINTS):
        px, py      = int(nx * SCREEN_W), int(ny * SCREEN_H)
        collected   = []
        start       = time.time()
        collect_start = None
        print(f"Nokta {i+1}/9 → ({px}, {py}) noktasına bakın...")

        while True:
            ret, cam_frame = webcam.read()
            if not ret:
                continue
            fh, fw = cam_frame.shape[:2]
            mp_img  = mp.Image(image_format=mp.ImageFormat.SRGB,
                               data=cv2.cvtColor(cam_frame, cv2.COLOR_BGR2RGB))
            results = landmarker.detect_for_video(mp_img, int(time.time() * 1000))

            elapsed = time.time() - start
            bg = np.zeros((SCREEN_H, SCREEN_W, 3), dtype=np.uint8)

            if elapsed < 1.0:
                cv2.circle(bg, (px, py), 25, (255, 255, 255), -1)
                cv2.putText(bg, f"Noktaya bakin  ({i+1}/9)",
                            (SCREEN_W // 2 - 180, 50),
                            cv2.FONT_HERSHEY_DUPLEX, 1.2, (180, 180, 180), 2)
            else:
                if collect_start is None:
                    collect_start = time.time()
                cv2.circle(bg, (px, py), 10, (0, 255, 0), -1)

                if results.face_landmarks:
                    lms = results.face_landmarks[0]
                    h, v = get_iris_ratios(lms, fw, fh)
                    collected.append((h, v))

                if time.time() - collect_start > 1.5:
                    break

            cv2.imshow(win, bg)
            if cv2.waitKey(1) == 27:
                cv2.destroyWindow(win)
                return np.array(calib_ratios), np.array(calib_screen)

        if collected:
            avg_h = float(np.mean([p[0] for p in collected]))
            avg_v = float(np.mean([p[1] for p in collected]))
            calib_ratios.append((avg_h, avg_v))
            calib_screen.append((px, py))
            print(f"         ratio: h={avg_h:.3f}  v={avg_v:.3f}  ({len(collected)} örnek)")
        else:
            print(f"         Veri toplanamadı, atlandı.")

    cv2.destroyWindow(win)
    return np.array(calib_ratios), np.array(calib_screen)


def fit_model(calib_ratios, calib_screen):
    A = np.column_stack([calib_ratios, np.ones(len(calib_ratios))])
    cx, _, _, _ = np.linalg.lstsq(A, calib_screen[:, 0], rcond=None)
    cy, _, _, _ = np.linalg.lstsq(A, calib_screen[:, 1], rcond=None)
    return cx, cy


def ratio_to_screen(h, v, cx, cy):
    x = cx[0] * h + cx[1] * v + cx[2]
    y = cy[0] * h + cy[1] * v + cy[2]
    return int(np.clip(x, 0, SCREEN_W - 1)), int(np.clip(y, 0, SCREEN_H - 1))


# ── Ana program ───────────────────────────────────────────────────────────────
webcam  = cv2.VideoCapture(0)
options = mp_vision.FaceLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path="face_landmarker.task"),
    running_mode=mp_vision.RunningMode.VIDEO,
    num_faces=1,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False)

with mp_vision.FaceLandmarker.create_from_options(options) as landmarker:

    print(f"Ekran: {SCREEN_W}x{SCREEN_H}")
    print("=== Kalibrasyon başlıyor ===")

    calib_ratios, calib_screen = calibrate(landmarker, webcam)

    if len(calib_ratios) < 4:
        print("Yeterli kalibrasyon noktası toplanamadı. Çıkılıyor.")
        webcam.release()
        exit()

    cx, cy = fit_model(calib_ratios, calib_screen)
    print(f"\n=== Kalibrasyon tamamlandı ({len(calib_ratios)} nokta) ===")
    print("Ekrana bakın. ESC ile durdurun ve heatmap oluşturun.\n")

    gaze_points    = []
    center_seconds = 0.0
    last_frame_time = time.time()

    while True:
        now = time.time()
        dt  = now - last_frame_time
        last_frame_time = now

        ret, frame = webcam.read()
        if not ret:
            continue
        fh, fw = frame.shape[:2]
        mp_img  = mp.Image(image_format=mp.ImageFormat.SRGB,
                           data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        results = landmarker.detect_for_video(mp_img, int(time.time() * 1000))

        if results.face_landmarks:
            lms  = results.face_landmarks[0]
            h, v = get_iris_ratios(lms, fw, fh)
            x, y = ratio_to_screen(h, v, cx, cy)
            gaze_points.append((x, y))

            if (SCREEN_W * 0.35 < x < SCREEN_W * 0.65 and
                    SCREEN_H * 0.35 < y < SCREEN_H * 0.65):
                center_seconds += dt

            cv2.putText(frame, f"h={h:.2f}  v={v:.2f}", (10, 30),
                        cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 255, 0), 1)
            cv2.putText(frame, f"ekran: ({x}, {y})", (10, 55),
                        cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 255, 0), 1)
        else:
            cv2.putText(frame, "tespit yok", (10, 30),
                        cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 0, 255), 1)

        cv2.putText(frame, f"Kayit: {len(gaze_points)}  Merkez: {center_seconds:.1f}s",
                    (10, 85), cv2.FONT_HERSHEY_DUPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(frame, "ESC ile durdur", (10, 108),
                    cv2.FONT_HERSHEY_DUPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("Gaze Tracking", frame)
        if cv2.waitKey(1) == 27:
            break

webcam.release()
cv2.destroyAllWindows()

print(f"\n--- Sonuçlar ---")
print(f"Merkeze bakış süresi : {center_seconds:.2f} saniye")
print(f"Toplam kayıt         : {len(gaze_points)} nokta")

# ── Heatmap ───────────────────────────────────────────────────────────────────
if len(gaze_points) < 10:
    print("Yeterli veri toplanamadı.")
else:
    print("Heatmap oluşturuluyor...")

    heatmap = np.zeros((SCREEN_H, SCREEN_W))
    for x, y in gaze_points:
        heatmap[y, x] += 1

    heatmap = gaussian_filter(heatmap, sigma=40)

    threshold      = heatmap.max() * 0.02
    heatmap_masked = np.ma.masked_where(heatmap < threshold, heatmap)
    cmap           = plt.cm.hot.copy()
    cmap.set_bad(color="white")

    fig, ax = plt.subplots(figsize=(16, 9), facecolor="white")
    ax.set_facecolor("white")
    ax.imshow(heatmap_masked, cmap=cmap, interpolation="bilinear",
              extent=[0, SCREEN_W, SCREEN_H, 0], aspect="auto")
    fig.colorbar(ax.images[0], ax=ax, label="Bakış yoğunluğu")
    ax.set_title(f"Göz Takibi Heatmap  ({len(gaze_points)} nokta)")
    ax.set_xlabel("Ekran X (px)")
    ax.set_ylabel("Ekran Y (px)")
    fig.tight_layout()
    fig.savefig("gaze_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Heatmap 'gaze_heatmap.png' olarak kaydedildi.")
    os.system("open gaze_heatmap.png")
