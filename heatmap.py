"""
Göz takibi verilerinden ekran heatmap'i oluşturur (MediaPipe Iris Tracking).
Çalıştır: python heatmap.py
"""

import argparse
import ctypes
import os
import platform
import subprocess
import sys
import time
from typing import List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
from scipy.ndimage import gaussian_filter

# MediaPipe iris ve göz köşesi landmark indisleri
LEFT_IRIS, RIGHT_IRIS = 468, 473
L_OUTER, L_INNER = 33, 133
R_INNER, R_OUTER = 362, 263

# Göz çerçevesi landmark setleri (iris offset hesabı için)
L_EYE_FRAME = [33, 160, 158, 133, 153, 145]   # sol göz kontur noktaları
R_EYE_FRAME = [362, 385, 387, 263, 373, 374]  # sağ göz kontur noktaları

# ── Dikkat tespiti eşik değerleri ──────────────────────────────────────────────
IRIS_OFFSET_THRESHOLD = 0.55   # iris -> göz merkezi uzaklığı / göz genişliği
HEAD_YAW_THRESHOLD    = 35.0   # derece (sol-sağ kafa dönüşü)
HEAD_PITCH_THRESHOLD  = 45.0   # derece (yukarı-aşağı kafa eğimi)
EAR_THRESHOLD         = 0.15   # göz kapalı eşiği (Eye Aspect Ratio)
EYE_CLOSE_TIMEOUT     = 2.0    # saniye sonra "bakmıyor" sayılır

# 9 kalibrasyon noktası (normalize ekran koordinatları)
CALIB_POINTS: List[Tuple[float, float]] = [
    (0.1, 0.1), (0.5, 0.1), (0.9, 0.1),
    (0.1, 0.5), (0.5, 0.5), (0.9, 0.5),
    (0.1, 0.9), (0.5, 0.9), (0.9, 0.9),
]

DEFAULT_CALIB_FILE = "calibration.npz"
DEFAULT_MODEL_FILE = "face_landmarker.task"
DEFAULT_OUTPUT_FILE = "gaze_heatmap.png"

# ── Renk paleti (BGR) ─────────────────────────────────────────────────────────
C_BG     = (14, 14, 20)
C_PANEL  = (28, 28, 38)
C_ACCENT = (60, 190, 240)
C_GOOD   = (110, 210, 110)
C_BAD    = (80, 90, 220)
C_TEXT   = (220, 220, 228)
C_DIM    = (110, 110, 120)
C_TEAL   = (170, 210, 120)


class MonotonicTimestamp:
    """MediaPipe VIDEO modu için kesin artan milisaniye zaman damgası üretir."""

    def __init__(self) -> None:
        self._last_ms = 0

    def next_ms(self) -> int:
        now_ms = time.monotonic_ns() // 1_000_000
        self._last_ms = max(self._last_ms + 1, now_ms)
        return self._last_ms


def get_screen_resolution() -> Tuple[int, int]:
    """İşletim sistemine göre birincil ekran çözünürlüğünü döndürür."""
    system = platform.system()

    if system == "Darwin":
        try:
            out = subprocess.check_output(
                ["osascript", "-e", 'tell application "Finder" to get bounds of window of desktop'],
                text=True,
                timeout=3,
            ).strip()
            parts = [int(p.strip()) for p in out.split(",")]
            if len(parts) == 4:
                w, h = parts[2] - parts[0], parts[3] - parts[1]
                if w > 0 and h > 0:
                    return w, h
        except Exception:
            pass

    if system == "Windows":
        try:
            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            w, h = int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
            if w > 0 and h > 0:
                return w, h
        except Exception:
            pass

    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        w, h = int(root.winfo_screenwidth()), int(root.winfo_screenheight())
        root.destroy()
        if w > 0 and h > 0:
            return w, h
    except Exception:
        pass

    return 1920, 1080


def open_file(path: str) -> None:
    """Oluşturulan dosyayı varsayılan sistem görüntüleyicisi ile açar."""
    system = platform.system()
    try:
        if system == "Darwin":
            subprocess.Popen(["open", path])
        elif system == "Windows":
            os.startfile(path)  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["xdg-open", path])
    except Exception:
        pass


def get_iris_ratios(landmarks, fw: int, fh: int) -> Tuple[float, float]:
    """Göz köşelerine göre normalize edilmiş yatay (h) ve dikey (v) iris oranlarını döndürür."""
    def pt(idx: int) -> Tuple[float, float]:
        return landmarks[idx].x * fw, landmarks[idx].y * fh

    lx_out, ly_out = pt(L_OUTER)
    lx_in, _ = pt(L_INNER)
    lx_ir, ly_ir = pt(LEFT_IRIS)

    rx_in, _ = pt(R_INNER)
    rx_out, ry_out = pt(R_OUTER)
    rx_ir, ry_ir = pt(RIGHT_IRIS)

    l_span = lx_in - lx_out
    r_span = rx_out - rx_in
    h_l = (lx_ir - lx_out) / l_span if abs(l_span) > 1e-6 else 0.5
    h_r = (rx_ir - rx_in) / r_span if abs(r_span) > 1e-6 else 0.5
    h = (h_l + h_r) / 2.0

    eye_ref_y = (ly_out + ry_out) / 2.0
    iris_y_avg = (ly_ir + ry_ir) / 2.0
    face_w = abs(rx_out - lx_out)
    v = (iris_y_avg - eye_ref_y) / face_w + 0.5 if face_w > 1e-6 else 0.5

    return float(h), float(v)


def get_head_pose(face_matrix) -> Tuple[float, float, float]:
    """
    MediaPipe facial_transformation_matrixes (4x4) matrisinden
    Pitch, Yaw, Roll açılarını derece olarak döndürür.
    """
    R = np.array(face_matrix, dtype=np.float64).reshape(4, 4)[:3, :3]
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    if sy > 1e-6:
        pitch = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
        yaw   = np.degrees(np.arctan2(-R[2, 0], sy))
        roll  = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    else:
        pitch = np.degrees(np.arctan2(-R[1, 2], R[1, 1]))
        yaw   = np.degrees(np.arctan2(-R[2, 0], sy))
        roll  = 0.0
    return float(pitch), float(yaw), float(roll)


def get_ear(landmarks, fw: int, fh: int) -> float:
    """
    Her iki göz için Eye Aspect Ratio (EAR) hesaplar.
    EAR < EAR_THRESHOLD ise göz kapalı sayılır.
    """
    def pt(idx: int) -> np.ndarray:
        return np.array([landmarks[idx].x * fw, landmarks[idx].y * fh], dtype=np.float64)

    # Sol göz: 33(dış), 160(üst1), 158(üst2), 133(iç), 153(alt2), 145(alt1)
    l_ear = (
        np.linalg.norm(pt(160) - pt(145)) + np.linalg.norm(pt(158) - pt(153))
    ) / (2.0 * np.linalg.norm(pt(33) - pt(133)) + 1e-6)

    # Sağ göz: 362(iç), 385(üst1), 387(üst2), 263(dış), 373(alt2), 380(alt1)
    r_ear = (
        np.linalg.norm(pt(385) - pt(380)) + np.linalg.norm(pt(387) - pt(373))
    ) / (2.0 * np.linalg.norm(pt(362) - pt(263)) + 1e-6)

    return float((l_ear + r_ear) / 2.0)


def get_iris_offset(landmarks, fw: int, fh: int) -> Tuple[float, float]:
    """
    Her göz için iris merkezi ile göz kapağı geometrik merkezi arasındaki
    normalize edilmiş mesafeyi (offset / göz genişliği) döndürür.
    """
    def pt(idx: int) -> np.ndarray:
        return np.array([landmarks[idx].x * fw, landmarks[idx].y * fh], dtype=np.float64)

    l_frame = np.array([pt(i) for i in L_EYE_FRAME])
    l_center = l_frame.mean(axis=0)
    l_iris = pt(LEFT_IRIS)
    l_eye_w = np.linalg.norm(pt(L_OUTER) - pt(L_INNER))
    l_offset = np.linalg.norm(l_iris - l_center) / l_eye_w if l_eye_w > 1e-6 else 0.0

    r_frame = np.array([pt(i) for i in R_EYE_FRAME])
    r_center = r_frame.mean(axis=0)
    r_iris = pt(RIGHT_IRIS)
    r_eye_w = np.linalg.norm(pt(R_OUTER) - pt(R_INNER))
    r_offset = np.linalg.norm(r_iris - r_center) / r_eye_w if r_eye_w > 1e-6 else 0.0

    return float(l_offset), float(r_offset)


def draw_panel(img: np.ndarray, x: int, y: int, w: int, h: int, color=C_PANEL, alpha: float = 0.82) -> None:
    """Yarı saydam dikdörtgen panel çizer."""
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def check_attention(pitch: float, yaw: float, l_offset: float, r_offset: float) -> Tuple[bool, str]:
    """
    Kafa açıları ve iris offset'lerine göre kullanıcının ekrana bakıp
    bakmadığını kontrol eder.
    Döndürür: (bakiyor: bool, sebep: str)
    """
    if abs(yaw) > HEAD_YAW_THRESHOLD:
        return False, f"Bas donuk  yaw={yaw:+.0f} deg"
    if abs(pitch) > HEAD_PITCH_THRESHOLD:
        return False, f"Bas egik   pitch={pitch:+.0f} deg"
    if l_offset > IRIS_OFFSET_THRESHOLD and r_offset > IRIS_OFFSET_THRESHOLD:
        return False, f"Goz sapti  L={l_offset:.2f}  R={r_offset:.2f}"
    return True, ""


def calibrate(
    landmarker,
    webcam: cv2.VideoCapture,
    screen_w: int,
    screen_h: int,
    ts_gen: MonotonicTimestamp,
) -> Tuple[np.ndarray, np.ndarray]:
    """9 noktalı tam ekran kalibrasyon akışını çalıştırır."""
    calib_screen: List[Tuple[int, int]] = []
    calib_ratios: List[Tuple[float, float]] = []

    win = "Kalibrasyon"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    try:
        for i, (nx, ny) in enumerate(CALIB_POINTS):
            px, py = int(nx * screen_w), int(ny * screen_h)
            collected: List[Tuple[float, float]] = []
            start = time.time()
            collect_start: Optional[float] = None
            print(f"Nokta {i+1}/{len(CALIB_POINTS)} -> ({px}, {py}) noktasına bakın...")

            while True:
                ret, cam_frame = webcam.read()
                if not ret:
                    if cv2.waitKey(10) == 27:
                        return np.array(calib_ratios), np.array(calib_screen)
                    continue

                fh, fw = cam_frame.shape[:2]
                mp_img = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(cam_frame, cv2.COLOR_BGR2RGB),
                )
                results = landmarker.detect_for_video(mp_img, ts_gen.next_ms())

                elapsed = time.time() - start
                bg = np.full((screen_h, screen_w, 3), C_BG, dtype=np.uint8)

                for j, (nx2, ny2) in enumerate(CALIB_POINTS):
                    px2, py2 = int(nx2 * screen_w), int(ny2 * screen_h)
                    if j < i:
                        cv2.circle(bg, (px2, py2), 7, (70, 130, 90), -1)
                        cv2.circle(bg, (px2, py2), 11, (50, 90, 65), 1)
                    elif j > i:
                        cv2.circle(bg, (px2, py2), 7, (45, 45, 55), 1)

                pulse = 0.5 + 0.5 * np.sin(elapsed * 5)

                if elapsed < 1.0:
                    outer_r = int(28 + 8 * pulse)
                    cv2.circle(bg, (px, py), outer_r, (int(160 + 60 * pulse),) * 3, 2)
                    cv2.circle(bg, (px, py), 14, C_TEXT, -1)
                    label = "Noktaya bakin"
                    tw = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0][0]
                    cv2.putText(bg, label, (screen_w // 2 - tw // 2, 52),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, C_DIM, 2)
                else:
                    if collect_start is None:
                        collect_start = time.time()

                    outer_r = int(24 + 6 * pulse)
                    col = (int(100 + 40 * pulse), int(190 + 20 * pulse), int(120 + 30 * pulse))
                    cv2.circle(bg, (px, py), outer_r, col, 2)
                    cv2.circle(bg, (px, py), 10, C_GOOD, -1)
                    cv2.circle(bg, (px, py), 4, C_BG, -1)

                    if results.face_landmarks:
                        lms = results.face_landmarks[0]
                        h, v = get_iris_ratios(lms, fw, fh)
                        collected.append((h, v))

                    if time.time() - collect_start > 1.5:
                        break

                    label = "Veri toplaniyor..."
                    tw = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0][0]
                    cv2.putText(bg, label, (screen_w // 2 - tw // 2, 52),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, C_GOOD, 2)

                bar_y = screen_h - 40
                bar_x0, bar_x1 = screen_w // 2 - 120, screen_w // 2 + 120
                cv2.rectangle(bg, (bar_x0, bar_y), (bar_x1, bar_y + 6), (45, 45, 55), -1)
                filled = bar_x0 + int((bar_x1 - bar_x0) * i / len(CALIB_POINTS))
                cv2.rectangle(bg, (bar_x0, bar_y), (filled, bar_y + 6), C_ACCENT, -1)
                prog = f"{i+1} / {len(CALIB_POINTS)}"
                cv2.putText(bg, prog, (screen_w // 2 - 24, bar_y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_DIM, 1)

                cv2.imshow(win, bg)
                if cv2.waitKey(1) == 27:
                    return np.array(calib_ratios), np.array(calib_screen)

            if collected:
                avg_h = float(np.mean([p[0] for p in collected]))
                avg_v = float(np.mean([p[1] for p in collected]))
                calib_ratios.append((avg_h, avg_v))
                calib_screen.append((px, py))
                print(f"         ratio: h={avg_h:.3f}  v={avg_v:.3f}  ({len(collected)} örnek)")
            else:
                print("         Veri toplanamadı, atlandı.")
    finally:
        cv2.destroyWindow(win)

    return np.array(calib_ratios), np.array(calib_screen)


def save_calibration(
    calib_ratios: np.ndarray,
    calib_screen: np.ndarray,
    screen_w: int,
    screen_h: int,
    calib_file: str = DEFAULT_CALIB_FILE,
) -> None:
    np.savez(
        calib_file,
        ratios=calib_ratios,
        screen=calib_screen,
        screen_size=np.array([screen_w, screen_h]),
    )
    print(f"Kalibrasyon '{calib_file}' olarak kaydedildi.")


def load_calibration(
    screen_w: int,
    screen_h: int,
    calib_file: str = DEFAULT_CALIB_FILE,
) -> Tuple[np.ndarray, np.ndarray]:
    data = np.load(calib_file)
    ratios = data["ratios"]
    screen = data["screen"].astype(np.float64)
    if "screen_size" in data:
        old_w, old_h = int(data["screen_size"][0]), int(data["screen_size"][1])
        if old_w > 0 and old_h > 0 and (old_w != screen_w or old_h != screen_h):
            screen[:, 0] *= screen_w / old_w
            screen[:, 1] *= screen_h / old_h
    return ratios, screen


def ask_use_existing_calib(webcam: cv2.VideoCapture, screen_w: int, screen_h: int) -> Optional[bool]:
    """
    Eski kalibrasyon dosyası varsa kullanılıp kullanılmayacağını sorar.
    Döndürür: True (eskiyi kullan), False (yeniden kalibre et), None (ESC ile iptal).
    """
    win = "Kalibrasyon Secimi"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    cw, ch = 580, 300
    try:
        while True:
            webcam.read()
            bg = np.full((screen_h, screen_w, 3), C_BG, dtype=np.uint8)
            ox = screen_w // 2 - cw // 2
            oy = screen_h // 2 - ch // 2

            draw_panel(bg, ox, oy, cw, ch)
            cv2.rectangle(bg, (ox, oy), (ox + cw, oy + 4), C_ACCENT, -1)

            title = "Kalibrasyon Mevcut"
            tw = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 1.05, 2)[0][0]
            cv2.putText(bg, title, (ox + cw // 2 - tw // 2, oy + 52),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.05, C_TEXT, 2)

            cv2.rectangle(bg, (ox + 30, oy + 80), (ox + cw - 30, oy + 150), (28, 40, 30), -1)
            cv2.rectangle(bg, (ox + 30, oy + 80), (ox + 34, oy + 150), C_GOOD, -1)
            cv2.putText(bg, "E    Eski kalibrasyonu kullan",
                        (ox + 50, oy + 124), cv2.FONT_HERSHEY_SIMPLEX, 0.78, C_GOOD, 2)

            cv2.rectangle(bg, (ox + 30, oy + 168), (ox + cw - 30, oy + 238), (30, 30, 42), -1)
            cv2.rectangle(bg, (ox + 30, oy + 168), (ox + 34, oy + 238), C_ACCENT, -1)
            cv2.putText(bg, "Y    Yeniden kalibrasyon yap",
                        (ox + 50, oy + 212), cv2.FONT_HERSHEY_SIMPLEX, 0.78, C_ACCENT, 2)

            note = "Klavyeden E veya Y'ye basin (ESC: Cikis)"
            nw = cv2.getTextSize(note, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)[0][0]
            cv2.putText(bg, note, (ox + cw // 2 - nw // 2, oy + ch - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, C_DIM, 1)

            cv2.imshow(win, bg)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("e"), ord("E")):
                return True
            if key in (ord("y"), ord("Y")):
                return False
            if key == 27:
                return None
    finally:
        cv2.destroyWindow(win)


def fit_model(calib_ratios: np.ndarray, calib_screen: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """İris oranlarından ekran koordinatlarına doğrusal regresyon modeli kurar."""
    A = np.column_stack([calib_ratios, np.ones(len(calib_ratios))])
    cx, _, _, _ = np.linalg.lstsq(A, calib_screen[:, 0], rcond=None)
    cy, _, _, _ = np.linalg.lstsq(A, calib_screen[:, 1], rcond=None)
    return cx, cy


def ratio_to_screen(
    h: float,
    v: float,
    cx: np.ndarray,
    cy: np.ndarray,
    screen_w: int,
    screen_h: int,
) -> Tuple[int, int]:
    """İris oranını ekran piksel koordinatlarına dönüştürür ve ekran sınırlarına kırpar."""
    x = cx[0] * h + cx[1] * v + cx[2]
    y = cy[0] * h + cy[1] * v + cy[2]
    return int(np.clip(x, 0, screen_w - 1)), int(np.clip(y, 0, screen_h - 1))


def generate_heatmap(
    gaze_points: List[Tuple[int, int]],
    screen_w: int,
    screen_h: int,
    output_path: str = DEFAULT_OUTPUT_FILE,
    sigma: float = 40.0,
) -> bool:
    """Toplanan bakış noktalarından Gaussian yumuşatmalı heatmap PNG üretir."""
    if len(gaze_points) < 10:
        print("Yeterli veri toplanamadı (en az 10 bakış noktası gerekli).")
        return False

    print("Heatmap oluşturuluyor...")
    heatmap = np.zeros((screen_h, screen_w), dtype=np.float32)
    for x, y in gaze_points:
        if 0 <= x < screen_w and 0 <= y < screen_h:
            heatmap[y, x] += 1.0

    heatmap = gaussian_filter(heatmap, sigma=sigma)
    max_val = float(heatmap.max())
    if max_val <= 0:
        print("Geçerli bakış noktası bulunamadı.")
        return False

    threshold = max_val * 0.02
    heatmap_masked = np.ma.masked_where(heatmap < threshold, heatmap)
    cmap = plt.cm.hot.copy()
    cmap.set_bad(color="white")

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(16, 9), facecolor="white")
    ax.set_facecolor("white")
    ax.imshow(
        heatmap_masked,
        cmap=cmap,
        interpolation="bilinear",
        extent=[0, screen_w, screen_h, 0],
        aspect="auto",
    )
    fig.colorbar(ax.images[0], ax=ax, label="Bakış yoğunluğu")
    ax.set_title(f"Göz Takibi Heatmap ({len(gaze_points)} nokta)")
    ax.set_xlabel("Ekran X (px)")
    ax.set_ylabel("Ekran Y (px)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Heatmap '{output_path}' olarak kaydedildi.")
    return True


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MediaPipe tabanlı gerçek zamanlı göz takibi ve heatmap oluşturucu."
    )
    parser.add_argument("--camera", type=int, default=0, help="Kamera indeksi (varsayılan: 0)")
    parser.add_argument("--model", default=DEFAULT_MODEL_FILE, help="MediaPipe FaceLandmarker model yolu")
    parser.add_argument("--calib-file", default=DEFAULT_CALIB_FILE, help="Kalibrasyon dosya yolu")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_FILE, help="Çıktı heatmap PNG yolu")
    parser.add_argument("--recalibrate", action="store_true", help="Mevcut kalibrasyonu yoksay ve yeniden kalibre et")
    parser.add_argument("--no-open", action="store_true", help="İşlem sonunda heatmap görselini otomatik açma")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    if not os.path.exists(args.model):
        print(f"Hata: Model dosyası bulunamadı: '{args.model}'", file=sys.stderr)
        return 1

    screen_w, screen_h = get_screen_resolution()
    webcam = cv2.VideoCapture(args.camera)
    if not webcam.isOpened():
        print(f"Hata: Kamera açılamadı (indeks={args.camera}).", file=sys.stderr)
        return 1

    ts_gen = MonotonicTimestamp()
    options = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=args.model),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=True,
    )

    gaze_points: List[Tuple[int, int]] = []
    center_seconds = 0.0
    not_looking_secs = 0.0
    session_start = time.time()

    try:
        with mp_vision.FaceLandmarker.create_from_options(options) as landmarker:
            print(f"Ekran: {screen_w}x{screen_h}")

            if not args.recalibrate and os.path.exists(args.calib_file):
                use_old = ask_use_existing_calib(webcam, screen_w, screen_h)
                if use_old is None:
                    print("Kullanıcı tarafından iptal edildi.")
                    return 0
                if use_old:
                    calib_ratios, calib_screen = load_calibration(screen_w, screen_h, args.calib_file)
                    print(f"Eski kalibrasyon yüklendi ({len(calib_ratios)} nokta).")
                else:
                    print("=== Yeni kalibrasyon başlıyor ===")
                    calib_ratios, calib_screen = calibrate(landmarker, webcam, screen_w, screen_h, ts_gen)
                    if len(calib_ratios) >= 4:
                        save_calibration(calib_ratios, calib_screen, screen_w, screen_h, args.calib_file)
            else:
                print("=== Kalibrasyon başlıyor ===")
                calib_ratios, calib_screen = calibrate(landmarker, webcam, screen_w, screen_h, ts_gen)
                if len(calib_ratios) >= 4:
                    save_calibration(calib_ratios, calib_screen, screen_w, screen_h, args.calib_file)

            if len(calib_ratios) < 4:
                print("Yeterli kalibrasyon noktası toplanamadı. Çıkılıyor.")
                return 1

            cx, cy = fit_model(calib_ratios, calib_screen)
            print(f"\n=== Kalibrasyon tamamlandı ({len(calib_ratios)} nokta) ===")
            print("Ekrana bakın. ESC ile durdurun ve heatmap oluşturun.\n")

            last_frame_time = time.time()
            session_start = last_frame_time
            eyes_closed_since: Optional[float] = None

            while True:
                now = time.time()
                dt = now - last_frame_time
                last_frame_time = now

                ret, frame = webcam.read()
                if not ret:
                    if cv2.waitKey(10) == 27:
                        break
                    continue

                fh, fw = frame.shape[:2]
                mp_img = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                )
                results = landmarker.detect_for_video(mp_img, ts_gen.next_ms())

                if results.face_landmarks:
                    lms = results.face_landmarks[0]
                    h, v = get_iris_ratios(lms, fw, fh)
                    x, y = ratio_to_screen(h, v, cx, cy, screen_w, screen_h)

                    pitch, yaw, roll = 0.0, 0.0, 0.0
                    if results.facial_transformation_matrixes:
                        pitch, yaw, roll = get_head_pose(results.facial_transformation_matrixes[0])

                    l_off, r_off = get_iris_offset(lms, fw, fh)
                    ear = get_ear(lms, fw, fh)

                    if ear < EAR_THRESHOLD:
                        if eyes_closed_since is None:
                            eyes_closed_since = now
                        closed_dur = now - eyes_closed_since
                    else:
                        eyes_closed_since = None
                        closed_dur = 0.0

                    if closed_dur >= EYE_CLOSE_TIMEOUT:
                        looking, reason = False, f"Goz kapali  {closed_dur:.1f}s"
                    else:
                        looking, reason = check_attention(pitch, yaw, l_off, r_off)

                    if looking:
                        gaze_points.append((x, y))
                        if (screen_w * 0.35 < x < screen_w * 0.65
                                and screen_h * 0.35 < y < screen_h * 0.65):
                            center_seconds += dt
                    else:
                        not_looking_secs += dt

                    # ── HUD ────────────────────────────────────────────────────
                    draw_panel(frame, 8, 8, 248, 178)
                    badge_col, badge_txt = (C_GOOD, "  BAKIYOR") if looking else (C_BAD, "  BAKMIYOR")
                    cv2.circle(frame, (22, 26), 6, badge_col, -1)
                    cv2.putText(frame, badge_txt, (14, 32),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.62, badge_col, 2)

                    if not looking:
                        cv2.putText(frame, reason, (14, 52),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_BAD, 1)

                    def row(label: str, val: str, ry: int) -> None:
                        cv2.putText(frame, label, (14, ry),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_DIM, 1)
                        cv2.putText(frame, val, (100, ry),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_TEAL, 1)

                    row("Bakis", f"h={h:.2f}  v={v:.2f}", 76)
                    row("Ekran", f"({x}, {y})", 96)
                    row("Kafa", f"P={pitch:+.0f} Y={yaw:+.0f} R={roll:+.0f}", 116)
                    row("Goz", f"EAR={ear:.2f}  L={l_off:.2f} R={r_off:.2f}", 136)
                    row("Kayit", f"{len(gaze_points)}  pts", 156)
                else:
                    draw_panel(frame, 8, 8, 180, 44)
                    cv2.circle(frame, (22, 26), 6, C_BAD, -1)
                    cv2.putText(frame, "  Yuz bulunamadi", (14, 32),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.52, C_BAD, 1)
                    not_looking_secs += dt

                draw_panel(frame, 8, frame.shape[0] - 34, 310, 26, alpha=0.65)
                info = (f"Merkez {center_seconds:.0f}s  |  "
                        f"Bakmiyor {not_looking_secs:.0f}s  |  ESC")
                cv2.putText(frame, info, (14, frame.shape[0] - 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_DIM, 1)

                cv2.imshow("Gaze Tracking", frame)
                if cv2.waitKey(1) == 27:
                    break
    finally:
        webcam.release()
        cv2.destroyAllWindows()

    session_secs = time.time() - session_start
    print("\n--- Sonuçlar ---")
    print(f"Oturum süresi        : {session_secs:.2f} saniye")
    print(f"Merkeze bakış süresi : {center_seconds:.2f} saniye")
    print(f"Bakmıyor süresi      : {not_looking_secs:.2f} saniye")
    print(f"Toplam kayıt         : {len(gaze_points)} nokta")

    if generate_heatmap(gaze_points, screen_w, screen_h, output_path=args.output):
        if not args.no_open:
            open_file(args.output)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
