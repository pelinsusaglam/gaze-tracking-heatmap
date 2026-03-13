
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

# Göz çerçevesi landmark setleri (iris offset hesabı için)
L_EYE_FRAME = [33, 160, 158, 133, 153, 145]   # sol göz kontur noktaları
R_EYE_FRAME = [362, 385, 387, 263, 373, 374]  # sağ göz kontur noktaları

# ── Dikkat tespiti eşik değerleri ──────────────────────────────────────────────
IRIS_OFFSET_THRESHOLD = 0.55   # iris → göz merkezi uzaklığı / göz genişliği
HEAD_YAW_THRESHOLD    = 35.0   # derece (sol-sağ kafa dönüşü)
HEAD_PITCH_THRESHOLD  = 45.0   # derece (yukarı-aşağı kafa eğimi)
EAR_THRESHOLD         = 0.15   # göz kapalı eşiği (Eye Aspect Ratio)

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


def get_head_pose(face_matrix):
    """
    MediaPipe facial_transformation_matrixes (4x4) matrisinden
    Pitch, Yaw, Roll açılarını derece olarak döndürür.
    """
    R = np.array(face_matrix).reshape(4, 4)[:3, :3]
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    if sy > 1e-6:
        pitch = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
        yaw   = np.degrees(np.arctan2(-R[2, 0], sy))
        roll  = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    else:
        pitch = np.degrees(np.arctan2(-R[1, 2], R[1, 1]))
        yaw   = np.degrees(np.arctan2(-R[2, 0], sy))
        roll  = 0.0
    return pitch, yaw, roll


def get_ear(landmarks, fw, fh):
    """
    Her iki göz için Eye Aspect Ratio (EAR) hesaplar.
    EAR < EAR_THRESHOLD ise göz kapalı sayılır.
    Sol/sağ EAR ortalaması döndürülür.
    """
    def pt(idx):
        return np.array([landmarks[idx].x * fw, landmarks[idx].y * fh])

    # Sol göz:  33(dış), 160(üst1), 158(üst2), 133(iç), 153(alt2), 145(alt1)
    l_ear = (np.linalg.norm(pt(160) - pt(145)) +
             np.linalg.norm(pt(158) - pt(153))) / (2.0 * np.linalg.norm(pt(33) - pt(133)) + 1e-6)

    # Sağ göz:  362(iç), 385(üst1), 387(üst2), 263(dış), 373(alt2), 380(alt1)
    r_ear = (np.linalg.norm(pt(385) - pt(380)) +
             np.linalg.norm(pt(387) - pt(373))) / (2.0 * np.linalg.norm(pt(362) - pt(263)) + 1e-6)

    return (l_ear + r_ear) / 2.0


def get_iris_offset(landmarks, fw, fh):
    """
    Her göz için iris merkezi ile göz kapağı geometrik merkezi arasındaki
    normalize edilmiş mesafeyi (offset / göz genişliği) döndürür.
    """
    def pt(idx):
        return np.array([landmarks[idx].x * fw, landmarks[idx].y * fh])

    # Sol göz
    l_frame  = np.array([pt(i) for i in L_EYE_FRAME])
    l_center = l_frame.mean(axis=0)
    l_iris   = pt(LEFT_IRIS)
    l_eye_w  = np.linalg.norm(pt(L_OUTER) - pt(L_INNER))
    l_offset = np.linalg.norm(l_iris - l_center) / l_eye_w if l_eye_w > 0 else 0.0

    # Sağ göz
    r_frame  = np.array([pt(i) for i in R_EYE_FRAME])
    r_center = r_frame.mean(axis=0)
    r_iris   = pt(RIGHT_IRIS)
    r_eye_w  = np.linalg.norm(pt(R_OUTER) - pt(R_INNER))
    r_offset = np.linalg.norm(r_iris - r_center) / r_eye_w if r_eye_w > 0 else 0.0

    return l_offset, r_offset


# ── Renk paleti ───────────────────────────────────────────────────────────────
C_BG        = (14, 14, 20)       # ana arka plan
C_PANEL     = (28, 28, 38)       # panel arka planı
C_ACCENT    = (60, 190, 240)     # altın sarısı vurgu (BGR)
C_GOOD      = (110, 210, 110)    # yeşil — bakıyor
C_BAD       = (80,  90, 220)     # kırmızı-mercan — bakmiyor
C_TEXT      = (220, 220, 228)    # ana metin
C_DIM       = (110, 110, 120)    # soluk metin
C_TEAL      = (170, 210, 120)    # veri değerleri


def draw_panel(img, x, y, w, h, color=C_PANEL, alpha=0.82):
    """Yarı saydam dikdörtgen panel çizer."""
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def check_attention(pitch, yaw, l_offset, r_offset):
    """
    Kafa açıları ve iris offset'lerine göre kullanıcının ekrana bakıp
    bakmadığını kontrol eder.
    Döndürür: (bakiyor: bool, sebep: str)
    """
    if abs(yaw) > HEAD_YAW_THRESHOLD:
        return False, f"Bas donuk  yaw={yaw:+.0f}°"
    if abs(pitch) > HEAD_PITCH_THRESHOLD:
        return False, f"Bas egik   pitch={pitch:+.0f}°"
    if l_offset > IRIS_OFFSET_THRESHOLD and r_offset > IRIS_OFFSET_THRESHOLD:
        return False, f"Goz sapti  L={l_offset:.2f}  R={r_offset:.2f}"
    return True, ""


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
            bg = np.full((SCREEN_H, SCREEN_W, 3), C_BG, dtype=np.uint8)

            # Tamamlanan / bekleyen noktaları soluk göster
            for j, (nx2, ny2) in enumerate(CALIB_POINTS):
                px2, py2 = int(nx2 * SCREEN_W), int(ny2 * SCREEN_H)
                if j < i:
                    cv2.circle(bg, (px2, py2), 7, (70, 130, 90), -1)
                    cv2.circle(bg, (px2, py2), 11, (50, 90, 65), 1)
                elif j > i:
                    cv2.circle(bg, (px2, py2), 7, (45, 45, 55), 1)

            # Aktif nokta animasyonu
            pulse = 0.5 + 0.5 * np.sin(elapsed * 5)

            if elapsed < 1.0:
                # Bekleme fazı — beyaz halka
                outer_r = int(28 + 8 * pulse)
                cv2.circle(bg, (px, py), outer_r,
                           (int(160 + 60*pulse),)*3, 2)
                cv2.circle(bg, (px, py), 14, C_TEXT, -1)
                # Başlık
                label = f"Noktaya bakin"
                tw = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0][0]
                cv2.putText(bg, label, (SCREEN_W//2 - tw//2, 52),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, C_DIM, 2)
            else:
                if collect_start is None:
                    collect_start = time.time()
                # Toplama fazı — teal halka
                outer_r = int(24 + 6 * pulse)
                col = (int(100 + 40*pulse), int(190 + 20*pulse), int(120 + 30*pulse))
                cv2.circle(bg, (px, py), outer_r, col, 2)
                cv2.circle(bg, (px, py), 10, C_GOOD, -1)
                cv2.circle(bg, (px, py), 4,  C_BG, -1)   # iç boşluk

                if results.face_landmarks:
                    lms = results.face_landmarks[0]
                    h, v = get_iris_ratios(lms, fw, fh)
                    collected.append((h, v))

                if time.time() - collect_start > 1.5:
                    break

                label = f"Veri toplaniyor..."
                tw = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0][0]
                cv2.putText(bg, label, (SCREEN_W//2 - tw//2, 52),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, C_GOOD, 2)

            # İlerleme çubuğu
            bar_y = SCREEN_H - 40
            bar_x0, bar_x1 = SCREEN_W//2 - 120, SCREEN_W//2 + 120
            cv2.rectangle(bg, (bar_x0, bar_y), (bar_x1, bar_y + 6), (45, 45, 55), -1)
            filled = bar_x0 + int((bar_x1 - bar_x0) * i / len(CALIB_POINTS))
            cv2.rectangle(bg, (bar_x0, bar_y), (filled, bar_y + 6), C_ACCENT, -1)
            prog = f"{i+1} / {len(CALIB_POINTS)}"
            cv2.putText(bg, prog, (SCREEN_W//2 - 24, bar_y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_DIM, 1)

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


CALIB_FILE = "calibration.npz"


def save_calibration(calib_ratios, calib_screen):
    np.savez(CALIB_FILE, ratios=calib_ratios, screen=calib_screen)
    print(f"Kalibrasyon '{CALIB_FILE}' olarak kaydedildi.")


def load_calibration():
    data = np.load(CALIB_FILE)
    return data['ratios'], data['screen']


def ask_use_existing_calib(webcam):
    """Eski kalibrasyon dosyası varsa kullanılıp kullanılmayacağını sorar."""
    win = "Kalibrasyon Secimi"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    cw, ch = 580, 300
    while True:
        webcam.read()
        bg = np.full((SCREEN_H, SCREEN_W, 3), C_BG, dtype=np.uint8)
        ox = SCREEN_W // 2 - cw // 2
        oy = SCREEN_H // 2 - ch // 2

        # Kart arka planı
        draw_panel(bg, ox, oy, cw, ch)
        # Üst aksent çizgi
        cv2.rectangle(bg, (ox, oy), (ox + cw, oy + 4), C_ACCENT, -1)

        # Başlık
        title = "Kalibrasyon Mevcut"
        tw = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 1.05, 2)[0][0]
        cv2.putText(bg, title, (ox + cw//2 - tw//2, oy + 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.05, C_TEXT, 2)

        # Seçenek E
        cv2.rectangle(bg, (ox + 30, oy + 80),  (ox + cw - 30, oy + 150), (28, 40, 30), -1)
        cv2.rectangle(bg, (ox + 30, oy + 80),  (ox + 34,      oy + 150), C_GOOD, -1)
        cv2.putText(bg, "E    Eski kalibrasyonu kullan",
                    (ox + 50, oy + 124), cv2.FONT_HERSHEY_SIMPLEX, 0.78, C_GOOD, 2)

        # Seçenek Y
        cv2.rectangle(bg, (ox + 30, oy + 168), (ox + cw - 30, oy + 238), (30, 30, 42), -1)
        cv2.rectangle(bg, (ox + 30, oy + 168), (ox + 34,      oy + 238), C_ACCENT, -1)
        cv2.putText(bg, "Y    Yeniden kalibrasyon yap",
                    (ox + 50, oy + 212), cv2.FONT_HERSHEY_SIMPLEX, 0.78, C_ACCENT, 2)

        # Alt not
        note = "Klavyeden E veya Y'ye basin"
        nw = cv2.getTextSize(note, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)[0][0]
        cv2.putText(bg, note, (ox + cw//2 - nw//2, oy + ch - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, C_DIM, 1)

        cv2.imshow(win, bg)
        key = cv2.waitKey(30) & 0xFF
        if key in (ord('e'), ord('E')):
            cv2.destroyWindow(win)
            return True
        if key in (ord('y'), ord('Y')):
            cv2.destroyWindow(win)
            return False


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
    output_facial_transformation_matrixes=True)   # head pose için açık

with mp_vision.FaceLandmarker.create_from_options(options) as landmarker:

    print(f"Ekran: {SCREEN_W}x{SCREEN_H}")

    if os.path.exists(CALIB_FILE):
        use_old = ask_use_existing_calib(webcam)
        if use_old:
            calib_ratios, calib_screen = load_calibration()
            print(f"Eski kalibrasyon yüklendi ({len(calib_ratios)} nokta).")
        else:
            print("=== Yeni kalibrasyon başlıyor ===")
            calib_ratios, calib_screen = calibrate(landmarker, webcam)
            if len(calib_ratios) >= 4:
                save_calibration(calib_ratios, calib_screen)
    else:
        print("=== Kalibrasyon başlıyor ===")
        calib_ratios, calib_screen = calibrate(landmarker, webcam)
        if len(calib_ratios) >= 4:
            save_calibration(calib_ratios, calib_screen)

    if len(calib_ratios) < 4:
        print("Yeterli kalibrasyon noktası toplanamadı. Çıkılıyor.")
        webcam.release()
        exit()

    cx, cy = fit_model(calib_ratios, calib_screen)
    print(f"\n=== Kalibrasyon tamamlandı ({len(calib_ratios)} nokta) ===")
    print("Ekrana bakın. ESC ile durdurun ve heatmap oluşturun.\n")

    gaze_points      = []
    center_seconds   = 0.0
    not_looking_secs = 0.0
    last_frame_time  = time.time()
    session_start    = time.time()
    eyes_closed_since = None          # göz kapanmaya başladığı an
    EYE_CLOSE_TIMEOUT = 2.0           # kaç saniye sonra "bakmıyor" sayılsın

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

            # ── Head Pose ──────────────────────────────────────────────────────
            pitch, yaw, roll = 0.0, 0.0, 0.0
            if results.facial_transformation_matrixes:
                pitch, yaw, roll = get_head_pose(
                    results.facial_transformation_matrixes[0])

            # ── Iris Offset & EAR ─────────────────────────────────────────────
            l_off, r_off = get_iris_offset(lms, fw, fh)
            ear          = get_ear(lms, fw, fh)

            # ── Göz kapama süresi ──────────────────────────────────────────────
            if ear < EAR_THRESHOLD:
                if eyes_closed_since is None:
                    eyes_closed_since = now
                closed_dur = now - eyes_closed_since
            else:
                eyes_closed_since = None
                closed_dur = 0.0

            # ── Dikkat Kontrolü ────────────────────────────────────────────────
            if closed_dur >= EYE_CLOSE_TIMEOUT:
                looking, reason = False, f"Goz kapali  {closed_dur:.1f}s"
            else:
                looking, reason = check_attention(pitch, yaw, l_off, r_off)

            if looking and (SCREEN_W * 0.35 < x < SCREEN_W * 0.65 and
                            SCREEN_H * 0.35 < y < SCREEN_H * 0.65):
                center_seconds += dt
            if not looking:
                not_looking_secs += dt

            # ── HUD ────────────────────────────────────────────────────────────
            draw_panel(frame, 8, 8, 248, 178)

            # Durum rozeti
            if looking:
                badge_col, badge_txt = C_GOOD, "  BAKIYOR"
            else:
                badge_col, badge_txt = C_BAD,  "  BAKMIYOR"
            cv2.circle(frame, (22, 26), 6, badge_col, -1)
            cv2.putText(frame, badge_txt, (14, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, badge_col, 2)

            if not looking:
                cv2.putText(frame, reason, (14, 52),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_BAD, 1)

            # Metrik satırları
            def row(label, val, y):
                cv2.putText(frame, label, (14, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_DIM, 1)
                cv2.putText(frame, val, (100, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_TEAL, 1)

            row("Bakis",   f"h={h:.2f}  v={v:.2f}",           76)
            row("Ekran",   f"({x}, {y})",                       96)
            row("Kafa",    f"P={pitch:+.0f} Y={yaw:+.0f} R={roll:+.0f}",  116)
            row("Goz",     f"EAR={ear:.2f}  L={l_off:.2f} R={r_off:.2f}", 136)
            row("Kayit",   f"{len(gaze_points)}  pts",          156)

        else:
            draw_panel(frame, 8, 8, 180, 44)
            cv2.circle(frame, (22, 26), 6, C_BAD, -1)
            cv2.putText(frame, "  Yuz bulunamadi", (14, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, C_BAD, 1)
            not_looking_secs += dt

        # Alt bilgi şeridi
        draw_panel(frame, 8, frame.shape[0] - 34, 310, 26, alpha=0.65)
        info = (f"Merkez {center_seconds:.0f}s  |  "
                f"Bakmiyor {not_looking_secs:.0f}s  |  ESC")
        cv2.putText(frame, info, (14, frame.shape[0] - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_DIM, 1)

        cv2.imshow("Gaze Tracking", frame)
        if cv2.waitKey(1) == 27:
            break

session_secs = time.time() - session_start
webcam.release()
cv2.destroyAllWindows()

print(f"\n--- Sonuçlar ---")
print(f"Oturum süresi        : {session_secs:.2f} saniye")
print(f"Merkeze bakış süresi : {center_seconds:.2f} saniye")
print(f"Bakmıyor süresi      : {not_looking_secs:.2f} saniye")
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
