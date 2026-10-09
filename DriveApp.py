import time 
import math
import numpy as np 
import cv2 
import h5py 
import tensorflow as tf
from tf_keras.models import Sequential
from tf_keras.layers import Conv2D, Activation, MaxPooling2D, Flatten, Dropout, Dense


 
def build_and_load_model(h5_path):
    model = Sequential([
        Conv2D(32, (3, 3), padding='same', input_shape=(40, 40, 1), name='conv2d_1'),
        Activation('relu', name='activation_1'),
        MaxPooling2D(pool_size=(2, 2), name='max_pooling2d_1'),
        Conv2D(64, (3, 3), padding='same', name='conv2d_2'),
        Activation('relu', name='activation_2'),
        MaxPooling2D(pool_size=(2, 2), name='max_pooling2d_2'),
        Conv2D(128, (3, 3), padding='same', name='conv2d_3'),
        Activation('relu', name='activation_3'),
        MaxPooling2D(pool_size=(2, 2), name='max_pooling2d_3'),
        Flatten(name='flatten_1'),
        Dropout(0.5, name='dropout_1'),
        Dense(128, name='dense_1'),
        Dense(64, name='dense_2'),
        Dense(1, name='dense_3'),
    ])
    with h5py.File(h5_path, 'r') as f:
        wg = f['model_weights']
        for layer in model.layers:
            layer_key = layer.name.encode()
            if layer_key in wg and len(layer.weights) > 0:
                g = wg[layer_key]
                weight_names = list(g.attrs.get('weight_names', []))
                layer.set_weights([np.array(g[w]) for w in weight_names])
    return model


model = build_and_load_model('Autopilot.h5')


@tf.function(reduce_retracing=True)
def fast_predict(x):
    return model(x, training=False)


def keras_predict(image):
    img = cv2.resize(image, (40, 40))
    img = np.array(img, dtype=np.float32) / 255.0 - 0.5
    img = img.reshape(-1, 40, 40, 1)
    return float(fast_predict(img)[0, 0]) * 100

 
DASH_W,  DASH_H  = 1100, 660
CAM_W,   CAM_H   = 680,  400
CAM_X,   CAM_Y   = 8,    50
DIR_Y            = CAM_Y + CAM_H + 6   # direction badge strip below camera
PANEL_X          = CAM_W + 24
PANEL_W          = DASH_W - PANEL_X - 8

STEER_CX = PANEL_X + PANEL_W // 2
STEER_CY = 58 + 155
STEER_R  = 120
 
C_BG      = ( 10,  12,  18)
C_PANEL   = ( 20,  23,  33)
C_CARD    = ( 28,  32,  46)
C_BORDER  = ( 45,  52,  70)
C_ACCENT  = ( 80, 220, 100)   # green
C_CYAN    = (200, 210,  50)   # cyan-ish
C_YELLOW  = (  0, 195, 245)
C_RED     = ( 60,  60, 230)
C_WHITE   = (230, 235, 245)
C_SUBTEXT = ( 95, 105, 125)
C_TOPBAR  = ( 15,  18,  28)
C_DOT_ON  = ( 80, 220, 100)
C_DOT_OFF = ( 35,  40,  55)

FONT      = cv2.FONT_HERSHEY_SIMPLEX
FONT_BOLD = cv2.FONT_HERSHEY_DUPLEX

HISTORY_LEN = 80   # angle history bars


# ──────────────────────────────────────────────────────────────────────────────
# Low-level drawing utilities
# ──────────────────────────────────────────────────────────────────────────────

def filled_rounded_rect(img, x1, y1, x2, y2, r, color):
    """Draw a filled rounded rectangle."""
    cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
    cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
    for cx, cy in ((x1+r, y1+r), (x2-r, y1+r), (x1+r, y2-r), (x2-r, y2-r)):
        cv2.circle(img, (cx, cy), r, color, -1)


def border_rounded_rect(img, x1, y1, x2, y2, r, color, t=1):
    cv2.rectangle(img, (x1 + r, y1), (x2 - r, y1 + t - 1), color, -1)
    cv2.rectangle(img, (x1 + r, y2 - t + 1), (x2 - r, y2), color, -1)
    cv2.rectangle(img, (x1, y1 + r), (x1 + t - 1, y2 - r), color, -1)
    cv2.rectangle(img, (x2 - t + 1, y1 + r), (x2, y2 - r), color, -1)
    for cx, cy, a0 in ((x1+r, y1+r, 180), (x2-r, y1+r, 270), (x1+r, y2-r, 90), (x2-r, y2-r, 0)):
        cv2.ellipse(img, (cx, cy), (r, r), 0, a0, a0 + 90, color, t, cv2.LINE_AA)


def draw_glow_line(img, pt1, pt2, color, thickness=2, glow_t=6):
    """Line with a soft glow halo."""
    glow_col = tuple(max(0, c // 4) for c in color)
    cv2.line(img, pt1, pt2, glow_col, glow_t, cv2.LINE_AA)
    cv2.line(img, pt1, pt2, color,    thickness, cv2.LINE_AA)


def alpha_blend_rect(img, x1, y1, x2, y2, color, alpha=0.55):
    """Semi-transparent filled rectangle."""
    roi = img[y1:y2, x1:x2].copy()
    overlay = roi.copy()
    overlay[:] = color
    cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, roi)
    img[y1:y2, x1:x2] = roi


# ──────────────────────────────────────────────────────────────────────────────
# Steering wheel — loaded from steering_wheel_image.jpg
# ──────────────────────────────────────────────────────────────────────────────

_steer_src = cv2.imread('steering_wheel_image.jpg')
if _steer_src is None:
    raise FileNotFoundError("steering_wheel_image.jpg not found")
# Pre-convert to BGRA so we can composite with alpha mask (circular crop)
_steer_src = cv2.cvtColor(_steer_src, cv2.COLOR_BGR2BGRA)
_STEER_SIZE = STEER_R * 2 + 4   # diameter we'll resize to
_steer_src = cv2.resize(_steer_src, (_STEER_SIZE, _STEER_SIZE), interpolation=cv2.INTER_AREA)
# Build a circular alpha mask so it blends neatly onto the dark panel
_steer_mask = np.zeros((_STEER_SIZE, _STEER_SIZE), np.uint8)
cv2.circle(_steer_mask, (_STEER_SIZE//2, _STEER_SIZE//2), STEER_R, 255, -1)
_steer_src[:, :, 3] = _steer_mask


def draw_steering_wheel(canvas, cx, cy, angle_deg, R):
    """Rotate steering_wheel_image.jpg to angle_deg and blit onto canvas."""
    size = _STEER_SIZE
    M = cv2.getRotationMatrix2D((size / 2, size / 2), -angle_deg, 1.0)
    rotated = cv2.warpAffine(_steer_src, M, (size, size), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))

    # Blit region top-left corner
    x1 = cx - size // 2
    y1 = cy - size // 2
    x2, y2 = x1 + size, y1 + size

    # Clamp to canvas bounds
    cx1 = max(x1, 0);  cy1 = max(y1, 0)
    cx2 = min(x2, canvas.shape[1]);  cy2 = min(y2, canvas.shape[0])
    rx1 = cx1 - x1;  ry1 = cy1 - y1
    rx2 = rx1 + (cx2 - cx1);  ry2 = ry1 + (cy2 - cy1)
    if cx2 <= cx1 or cy2 <= cy1:
        return

    src_crop = rotated[ry1:ry2, rx1:rx2]
    alpha    = src_crop[:, :, 3:4].astype(np.float32) / 255.0
    dst_crop = canvas[cy1:cy2, cx1:cx2].astype(np.float32)
    bgr      = src_crop[:, :, :3].astype(np.float32)
    blended  = bgr * alpha + dst_crop * (1.0 - alpha)
    canvas[cy1:cy2, cx1:cx2] = blended.astype(np.uint8)

    # Subtle glow ring around the wheel
    for dr in range(5, 0, -1):
        g = int(40 * (1 - dr / 6))
        cv2.circle(canvas, (cx, cy), R + dr + 2, (0, g, 0), 1, cv2.LINE_AA)


# ──────────────────────────────────────────────────────────────────────────────
# Arc gauge
# ──────────────────────────────────────────────────────────────────────────────

def draw_arc_gauge(canvas, cx, cy, angle_deg, R, max_angle=60):
    bar_r  = R + 28
    tck_r  = R + 20
    label_r = R + 42

    # background arc: −135° → +135° (top-left to top-right, semicircle below)
    START_ANG = -225   # degrees, OpenCV convention
    SWEEP     = 270
    step = 2
    for a in range(0, SWEEP + 1, step):
        ang = math.radians(START_ANG + a)
        px = cx + int(bar_r * math.cos(ang))
        py = cy + int(bar_r * math.sin(ang))
        cv2.circle(canvas, (px, py), 4, C_CARD, -1)

    # filled arc
    fill_frac = np.clip(angle_deg / max_angle, -1.0, 1.0)
    fill_deg  = int(abs(fill_frac) * (SWEEP / 2))
    mid_ang   = START_ANG + SWEEP // 2   # = -90 deg → top
    if fill_frac >= 0:
        arc_start, arc_end = mid_ang, mid_ang + fill_deg
    else:
        arc_start, arc_end = mid_ang - fill_deg, mid_ang

    fill_color = (C_ACCENT if abs(angle_deg) < max_angle * 0.5 else
                  C_YELLOW if abs(angle_deg) < max_angle * 0.80 else C_RED)

    for a in range(arc_start, arc_end + 1, step):
        ang = math.radians(a)
        px = cx + int(bar_r * math.cos(ang))
        py = cy + int(bar_r * math.sin(ang))
        cv2.circle(canvas, (px, py), 4, fill_color, -1)

    # tick marks at −max, −half, 0, +half, +max
    for frac, label in ((-1, f"-{max_angle}°"), (-0.5, ""), (0, "0°"), (0.5, ""), (1, f"+{max_angle}°")):
        ang_d = mid_ang + frac * (SWEEP / 2)
        ang_r = math.radians(ang_d)
        tx1 = cx + int((bar_r - 6) * math.cos(ang_r))
        ty1 = cy + int((bar_r - 6) * math.sin(ang_r))
        tx2 = cx + int((bar_r + 6) * math.cos(ang_r))
        ty2 = cy + int((bar_r + 6) * math.sin(ang_r))
        cv2.line(canvas, (tx1, ty1), (tx2, ty2), C_SUBTEXT, 2, cv2.LINE_AA)
        if label:
            lx = cx + int(label_r * math.cos(ang_r))
            ly = cy + int(label_r * math.sin(ang_r))
            (tw, th), _ = cv2.getTextSize(label, FONT, 0.33, 1)
            cv2.putText(canvas, label, (lx - tw // 2, ly + th // 2),
                        FONT, 0.33, C_SUBTEXT, 1, cv2.LINE_AA)

    # centre top tick
    top_ang = math.radians(mid_ang)
    cv2.line(canvas,
             (cx + int((bar_r-8)*math.cos(top_ang)), cy + int((bar_r-8)*math.sin(top_ang))),
             (cx + int((bar_r+8)*math.cos(top_ang)), cy + int((bar_r+8)*math.sin(top_ang))),
             C_WHITE, 2, cv2.LINE_AA)


# ──────────────────────────────────────────────────────────────────────────────
# Angle history sparkline
# ──────────────────────────────────────────────────────────────────────────────

angle_history: list = []

def update_history(angle):
    angle_history.append(angle)
    if len(angle_history) > HISTORY_LEN:
        angle_history.pop(0)


def draw_sparkline(canvas, x, y, w, h, history, max_val=60):
    filled_rounded_rect(canvas, x, y, x+w, y+h, 4, C_CARD)
    border_rounded_rect(canvas, x, y, x+w, y+h, 4, C_BORDER)
    mid_y = y + h // 2
    cv2.line(canvas, (x+4, mid_y), (x+w-4, mid_y), C_BORDER, 1)

    if len(history) < 2:
        return
    pts = []
    for i, v in enumerate(history):
        px = x + 4 + int(i * (w - 8) / (HISTORY_LEN - 1))
        py = mid_y - int(np.clip(v / max_val, -1, 1) * (h // 2 - 4))
        pts.append((px, py))

    for i in range(1, len(pts)):
        frac = abs(history[i]) / max_val
        col = (C_ACCENT if frac < 0.5 else C_YELLOW if frac < 0.8 else C_RED)
        cv2.line(canvas, pts[i-1], pts[i], col, 2, cv2.LINE_AA)

    # latest dot
    cv2.circle(canvas, pts[-1], 4, C_WHITE, -1, cv2.LINE_AA)


# ──────────────────────────────────────────────────────────────────────────────
# Stat card
# ──────────────────────────────────────────────────────────────────────────────

def draw_stat_card(canvas, x, y, w, h, label, value, unit, value_color=C_WHITE):
    filled_rounded_rect(canvas, x, y, x+w, y+h, 6, C_CARD)
    border_rounded_rect(canvas, x, y, x+w, y+h, 6, C_BORDER)
    cv2.putText(canvas, label, (x+10, y+18),
                FONT, 0.38, C_SUBTEXT, 1, cv2.LINE_AA)
    cv2.putText(canvas, value, (x+10, y+h-10),
                FONT_BOLD, 0.62, value_color, 1, cv2.LINE_AA)
    if unit:
        (vw, _), _ = cv2.getTextSize(value, FONT_BOLD, 0.62, 1)
        cv2.putText(canvas, unit, (x+12+vw, y+h-10),
                    FONT, 0.36, C_SUBTEXT, 1, cv2.LINE_AA)


# ──────────────────────────────────────────────────────────────────────────────
# Full dashboard compositor
# ──────────────────────────────────────────────────────────────────────────────

def build_dashboard(frame, smoothed, raw, frame_no, live_fps, paused):
    canvas = np.full((DASH_H, DASH_W, 3), C_BG, dtype=np.uint8)

    # ── top bar ────────────────────────────────────────────────────────────────
    cv2.rectangle(canvas, (0, 0), (DASH_W, 46), C_TOPBAR, -1)
    cv2.line(canvas, (0, 46), (DASH_W, 46), C_BORDER, 1)
    cv2.rectangle(canvas, (0, 0), (4, 46), C_ACCENT, -1)
    cv2.putText(canvas, "AUTONOMOUS VEHICLE", (14, 20),
                FONT_BOLD, 0.58, C_WHITE, 1, cv2.LINE_AA)
    cv2.putText(canvas, "CNN AUTOPILOT  v2.0", (14, 38),
                FONT, 0.40, C_SUBTEXT, 1, cv2.LINE_AA)
    dot_col = C_DOT_ON if not paused else C_YELLOW
    cv2.circle(canvas, (DASH_W - 120, 23), 6, dot_col, -1, cv2.LINE_AA)
    cv2.putText(canvas, "LIVE" if not paused else "PAUSED", (DASH_W - 108, 28),
                FONT, 0.44, dot_col, 1, cv2.LINE_AA)
    cv2.putText(canvas, f"{live_fps:5.1f} fps", (DASH_W - 110, 42),
                FONT, 0.36, C_SUBTEXT, 1, cv2.LINE_AA)

    # ── camera feed ───────────────────────────────────────────────────────────
    cam = cv2.resize(frame, (CAM_W, CAM_H))
    for row in range(0, CAM_H, 4):
        cam[row, :] = (cam[row, :].astype(np.int32) * 85 // 100).astype(np.uint8)
    vm = np.ones((CAM_H, CAM_W), dtype=np.float32)
    for d in range(30):
        vm[d, :] *= d / 30;         vm[CAM_H-1-d, :] *= d / 30
        vm[:, d] *= d / 30;         vm[:, CAM_W-1-d] *= d / 30
    cam = (cam * vm[:, :, None]).astype(np.uint8)
    canvas[CAM_Y:CAM_Y+CAM_H, CAM_X:CAM_X+CAM_W] = cam
    border_rounded_rect(canvas, CAM_X, CAM_Y, CAM_X+CAM_W, CAM_Y+CAM_H, 4, C_ACCENT, t=2)

    # frame counter (top-left corner of cam)
    cv2.putText(canvas, f"FRAME  {frame_no:06d}", (CAM_X+10, CAM_Y+22),
                FONT, 0.42, C_ACCENT, 1, cv2.LINE_AA)

    # ── blinker arrows (left side / right side of camera feed) ────────────────
    # Use raw_angle for immediate response; smoothed can lag
    trigger = smoothed if abs(smoothed) > 2 else raw
    going_left  = trigger < -3
    going_right = trigger >  3

    def draw_blinker_arrow(img, cx, cy, pointing_left, active):
        sz = 28
        if pointing_left:
            pts = np.array([[cx+sz//2, cy-sz//2],[cx-sz//2, cy],[cx+sz//2, cy+sz//2],[cx+sz//4, cy]], np.int32)
        else:
            pts = np.array([[cx-sz//2, cy-sz//2],[cx+sz//2, cy],[cx-sz//2, cy+sz//2],[cx-sz//4, cy]], np.int32)
        if active:
            for g in range(5, 0, -1):
                cv2.polylines(img, [pts], True, (0, 60+g*12, 80+g*15), g*2, cv2.LINE_AA)
        cv2.fillPoly(img, [pts], C_YELLOW if active else (35, 40, 54))
        cv2.polylines(img, [pts], True, C_WHITE if active else (28, 32, 44), 1, cv2.LINE_AA)

    for i in range(3):
        off = i * 22
        # cascade: arrow 0 always lights when turning, 1 at >15, 2 at >30
        lit_l = going_left  and (i == 0 or (i == 1 and abs(trigger) > 15) or (i == 2 and abs(trigger) > 30))
        lit_r = going_right and (i == 0 or (i == 1 and abs(trigger) > 15) or (i == 2 and abs(trigger) > 30))
        ay = CAM_Y + CAM_H - 42
        # LEFT arrows: leftmost arrow is the tip (cascade outward from centre)
        draw_blinker_arrow(canvas, CAM_X + 32 + off,          ay, True,  lit_l)
        draw_blinker_arrow(canvas, CAM_X + CAM_W - 32 - off,  ay, False, lit_r)

    # ── direction badge — BELOW camera, NOT inside it ─────────────────────────
    BADGE_H = DASH_H - 28 - DIR_Y
    filled_rounded_rect(canvas, CAM_X, DIR_Y, CAM_X+CAM_W, DIR_Y+BADGE_H, 6, C_CARD)
    border_rounded_rect(canvas, CAM_X, DIR_Y, CAM_X+CAM_W, DIR_Y+BADGE_H, 6, C_BORDER)

    if abs(smoothed) < 3:
        dir_label = "GOING STRAIGHT"
        dir_col   = C_ACCENT
    elif smoothed < 0:
        dir_label = "<<  TURNING LEFT"
        dir_col   = C_YELLOW
    else:
        dir_label = "TURNING RIGHT  >>"
        dir_col   = C_YELLOW

    # big arrow fill on the active side of the badge
    if abs(smoothed) >= 3:
        side_x   = CAM_X + 2
        side_w   = 90
        side_col = (0, 60, 80)
        if smoothed > 0:
            side_x = CAM_X + CAM_W - side_w - 2
        filled_rounded_rect(canvas, side_x, DIR_Y+2, side_x+side_w, DIR_Y+BADGE_H-2, 5, side_col)

    (dlw, dlh), _ = cv2.getTextSize(dir_label, FONT_BOLD, 0.70, 1)
    tx = CAM_X + CAM_W // 2 - dlw // 2
    ty = DIR_Y + BADGE_H // 2 + dlh // 2
    cv2.putText(canvas, dir_label, (tx, ty), FONT_BOLD, 0.70, dir_col, 1, cv2.LINE_AA)

    # ── right panel ───────────────────────────────────────────────────────────
    PX, PY, PW = PANEL_X, 50, PANEL_W
    filled_rounded_rect(canvas, PX, PY, PX+PW, DASH_H-8, 6, C_PANEL)
    border_rounded_rect(canvas, PX, PY, PX+PW, DASH_H-8, 6, C_BORDER)
    cv2.putText(canvas, "STEERING CONTROL", (PX+10, PY+18),
                FONT, 0.40, C_SUBTEXT, 1, cv2.LINE_AA)
    cv2.line(canvas, (PX+10, PY+24), (PX+PW-10, PY+24), C_BORDER, 1)

    draw_arc_gauge(canvas, STEER_CX, STEER_CY, smoothed, STEER_R)
    draw_steering_wheel(canvas, STEER_CX, STEER_CY, smoothed, STEER_R)

    angle_color = (C_ACCENT if abs(smoothed) < 20 else
                   C_YELLOW if abs(smoothed) < 45 else C_RED)
    angle_str = f"{smoothed:+.1f}°"
    (aw, _), _ = cv2.getTextSize(angle_str, FONT_BOLD, 0.90, 1)
    cv2.putText(canvas, angle_str,
                (STEER_CX - aw//2, STEER_CY + STEER_R + 44),
                FONT_BOLD, 0.90, angle_color, 1, cv2.LINE_AA)

    steer_dir = ("STRAIGHT" if abs(smoothed) < 3 else
                 "<<  LEFT" if smoothed < 0 else "RIGHT  >>")
    (dw, _), _ = cv2.getTextSize(steer_dir, FONT_BOLD, 0.60, 1)
    cv2.putText(canvas, steer_dir,
                (STEER_CX - dw//2, STEER_CY + STEER_R + 68),
                FONT_BOLD, 0.60, angle_color, 1, cv2.LINE_AA)

    # ── stat cards ────────────────────────────────────────────────────────────
    CARD_Y = STEER_CY + STEER_R + 90
    CW, CH = (PW - 28) // 2, 56
    GAP    = 6
    raw_col = (C_ACCENT if abs(raw) < 20 else C_YELLOW if abs(raw) < 45 else C_RED)
    fps_col = (C_ACCENT if live_fps >= 20 else C_YELLOW if live_fps >= 10 else C_RED)
    for i, (val, unit, lbl, col) in enumerate([
        (f"{raw:+.2f}",      "°",   "RAW ANGLE",  raw_col),
        (f"{smoothed:+.2f}", "°",   "SMOOTHED",   angle_color),
        (f"{live_fps:.1f}",  "fps", "LIVE FPS",   fps_col),
        (f"{frame_no}",      "",    "FRAME #",    C_WHITE),
    ]):
        draw_stat_card(canvas, PX+8+(i%2)*(CW+GAP), CARD_Y+(i//2)*(CH+GAP), CW, CH, lbl, val, unit, col)

    # ── sparkline ─────────────────────────────────────────────────────────────
    SPK_Y = CARD_Y + 2*(CH+GAP) + 10
    SPK_H = DASH_H - 8 - SPK_Y - 28
    if SPK_H > 30:
        cv2.putText(canvas, "ANGLE HISTORY", (PX+10, SPK_Y-4),
                    FONT, 0.36, C_SUBTEXT, 1, cv2.LINE_AA)
        draw_sparkline(canvas, PX+8, SPK_Y, PW-16, SPK_H, angle_history)

    # ── bottom hint bar ───────────────────────────────────────────────────────
    cv2.rectangle(canvas, (0, DASH_H-24), (DASH_W, DASH_H), C_TOPBAR, -1)
    cv2.line(canvas, (0, DASH_H-24), (DASH_W, DASH_H-24), C_BORDER, 1)
    cv2.putText(canvas, "  [Q] Quit    [SPACE] Pause / Resume",
                (10, DASH_H-8), FONT, 0.38, C_SUBTEXT, 1, cv2.LINE_AA)

    return canvas

 
cap = cv2.VideoCapture('run2.mp4')
fps = cap.get(cv2.CAP_PROP_FPS) or 30
frame_delay = 1.0 / fps

smoothed_angle = 0.0
frame_no       = 0
paused         = False
live_fps       = fps

cv2.namedWindow("Autopilot Dashboard", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Autopilot Dashboard", DASH_W, DASH_H)

while cap.isOpened():
    if paused:
        dashboard = build_dashboard(frame if frame_no > 0 else
                                    np.zeros((CAM_H, CAM_W, 3), dtype=np.uint8),
                                    smoothed_angle, 0.0, frame_no, live_fps, paused=True)
        cv2.imshow("Autopilot Dashboard", dashboard)
        key = cv2.waitKey(50) & 0xFF
        if key == ord('q'):
            break
        if key == ord(' '):
            paused = False
        continue

    t_start = time.time()
    ret, frame = cap.read()
    if not ret:
        break
    frame_no += 1
    update_history(smoothed_angle)

    s_channel = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 1]
    raw_angle  = keras_predict(s_channel)

    angle_diff = raw_angle - smoothed_angle
    if abs(angle_diff) > 0.01:
        smoothed_angle += 0.2 * pow(abs(angle_diff), 2.0 / 3.0) * (angle_diff / abs(angle_diff))

    dashboard = build_dashboard(frame, smoothed_angle, raw_angle, frame_no, live_fps, paused=False)
    cv2.imshow("Autopilot Dashboard", dashboard)

    elapsed  = time.time() - t_start
    live_fps = 1.0 / max(elapsed, 1e-6)
    wait_ms  = max(1, int((frame_delay - elapsed) * 1000))

    key = cv2.waitKey(wait_ms) & 0xFF
    if key == ord('q'):
        break
    if key == ord(' '):
        paused = True

cap.release()
cv2.destroyAllWindows()
