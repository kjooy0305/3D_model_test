"""머리 부위(얼굴 + 머리카락 + 리본) 제작 코드.

방법 요약
- 얼굴: 정면 그림에서 잰 턱선 반폭 표(FACE_HALF_W)와 옆 그림에서 잰 옆얼굴 깊이 표(FACE_PROFILE)로
  높이장(heightfield) 곡면을 만들고, 눈구멍 2개와 입 틈을 실제 구멍으로 뚫는다.
- 머리카락: "가닥(lock)" 하나 = 기준 그림 한 각도에서 잰 중심선 (px, py, 너비px) 목록.
  깊이는 머리 타원체(CAP_C, CAP_R)에 광선을 쏴서 얻는다. 단면은 마름모(앞 볼록·뒤 볼록)라서 옆에서도 두께가 있다.
- 텍스처는 전부 아래 상수로 코드가 그린다(기준 그림 픽셀은 쓰지 않는다).
- 세 기준 그림의 원점 높이가 서로 0.052 m 어긋나 있다(정면 눈 z=+0.02, 옆 눈 z=-0.033).
  규칙대로 정면을 우선하고, 옆·뒤 그림에서 잰 값은 DZ 만큼 올려 쓴다.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tools"))
import partlib  # noqa: E402

PART = "head"

# ------------------------------------------------------------------ 잰 수치 (상수)
DZ = {"front": 0.0, "side": 0.052, "back": 0.052}   # 각도별 원점 높이 보정(m). 정면 기준.

# 색 (기준 그림 대표색, sRGB 0~255)
C_INK = (48, 38, 42)
C_HAIR_LIGHT_TOP = (238, 234, 233)
C_HAIR_LIGHT_BOT = (231, 227, 227)
C_HAIR_MID = (214, 207, 210)
C_HAIR_DEEP = (198, 189, 192)
C_HAIR_STREAK = (203, 196, 199)
C_SKIN = (243, 238, 234)
C_SKIN_SHADE = (226, 217, 217)
C_RIBBON = (52, 47, 53)
C_RIBBON_EDGE = (30, 26, 30)
C_WING = (244, 243, 242)
C_MOUTH_DARK = (72, 44, 50)
C_TONGUE = (205, 142, 150)
C_SCLERA = (236, 230, 230)
C_EYE_SHADE = (188, 174, 178)
C_IRIS = (172, 158, 163)
C_IRIS_RING = (112, 102, 108)
C_PUPIL = (78, 68, 76)

# 머리카락 타원체(머리 덮개): 중심, 반지름 (m). 옆 그림: 앞머리 앞끝 y=-0.155, 뒤통수 y=+0.195, 정수리 z=+0.23
CAP_C = np.array([0.0, 0.020, 0.080])
CAP_R = np.array([0.135, 0.175, 0.152])

# 얼굴. 정면 그림 픽셀 기준
FACE_CX = 228.0            # 얼굴 중심선 px
FACE_TOP_PY = 58.0
CHIN_PY = 275.0
# (py, 반폭 px): 정면 그림의 턱선 먹선을 잰 것
FACE_HALF_W = [(58, 100), (100, 108), (140, 107), (170, 104), (200, 99), (222, 90), (245, 68),
               (256, 50), (264, 34), (270, 20), (275, 4)]
# (py, 중심선 깊이 y m): 옆 그림 옆얼굴 윤곽(코 제외)
FACE_PROFILE = [(58, -0.118), (120, -0.126), (160, -0.125), (195, -0.124), (215, -0.121), (238, -0.111),
                (262, -0.101), (275, -0.089)]
# (py, 턱선(얼굴 가장자리) 깊이 y m): 옆 그림에서 턱끝→귀밑 선
FACE_EDGE_Y = [(58, 0.025), (160, 0.022), (195, 0.006), (222, -0.018), (245, -0.044), (264, -0.070), (275, -0.086)]
FACE_ROUND_P = 2.5         # 가로 단면의 둥글기 지수
NOSE = dict(px=216.0, py=203.0, height=0.011, rx=7.0, ry=11.0)   # 코끝 위치, 돌출, 범위(px)
EYES = [dict(cx=148.0, cy=168.0, rx=36.0, ry=21.0, iris=(155.0, 168.0, 17.0, 19.0), name="standin_eye_r"),
        dict(cx=283.0, cy=160.0, rx=39.0, ry=20.0, iris=(280.0, 160.0, 18.0, 19.0), name="standin_eye_l")]
MOUTH = dict(cx=218.5, cy=237.5, half_w=11.0, slit=1.3, open_px=11.0, fall_px=15.0, jaw_px=2.0)
# 얼굴 그늘(타원: cx, cy, rx, ry px) - 앞머리 밑, 오른쪽 관자
FACE_SHADES = [(150, 150, 46, 22), (283, 140, 44, 16), (318, 140, 16, 62), (140, 196, 14, 8), (215, 120, 40, 18)]
EAR = dict(x=0.129, y=0.030, z=0.032, half_w=0.020, half_h=0.027)

# 머리카락 가닥. (px, py, 너비px) 중심선. 정면 그림 기준.
FRONT_BANGS = [  # (이름, 톤, 겹 높이 m, 점들)
    ("bang_r_outer", "light", 0.004, [(205, -40, 30), (170, 10, 50), (140, 60, 56), (122, 110, 46), (118, 150, 30), (135, 195, 14), (152, 216, 2)]),
    ("bang_r_inner", "light", 0.007, [(212, -40, 26), (190, 20, 40), (172, 70, 40), (168, 115, 32), (180, 150, 20), (196, 182, 3)]),
    ("bang_center", "light", 0.010, [(218, -40, 24), (212, 30, 40), (212, 90, 40), (222, 140, 30), (240, 172, 14), (251, 188, 2)]),
    ("bang_l_inner", "light", 0.007, [(225, -40, 24), (245, 20, 40), (262, 70, 42), (280, 100, 30), (298, 120, 14), (312, 132, 2)]),
    ("bang_l_outer", "light", 0.004, [(232, -40, 30), (275, 10, 48), (305, 60, 50), (322, 110, 40), (326, 160, 28), (308, 195, 12), (285, 209, 2)]),
]
SIDE_LOCKS_R = [  # 화면 왼쪽(캐릭터 오른쪽, -X)
    ("side_r_main", "light", 0.004, [(120, -20, 40), (95, 40, 44), (88, 100, 40), (92, 170, 36), (105, 240, 34), (118, 300, 30), (128, 354, 26), (135, 420, 14), (138, 470, 2)]),
    ("side_r_under", "mid", 0.000, [(70, 40, 40), (55, 120, 44), (60, 200, 44), (75, 280, 40), (85, 354, 36), (90, 440, 16), (92, 490, 2)]),
    ("side_r_far", "mid", 0.002, [(80, -10, 36), (48, 50, 44), (30, 120, 46), (22, 200, 44), (28, 280, 40), (40, 354, 36), (48, 430, 16), (52, 480, 2)]),
    ("side_r_far2", "mid", 0.000, [(40, 120, 30), (12, 200, 34), (4, 280, 30), (8, 354, 24), (14, 420, 3)]),
]
SIDE_LOCKS_L = [  # 화면 오른쪽(캐릭터 왼쪽, +X)
    ("side_l_main", "light", 0.004, [(300, -20, 40), (335, 40, 40), (345, 100, 36), (345, 170, 34), (338, 240, 34), (328, 300, 32), (322, 354, 28), (318, 420, 14), (316, 470, 2)]),
    ("side_l_under", "mid", 0.000, [(365, 60, 30), (372, 150, 36), (368, 240, 40), (360, 310, 36), (355, 354, 34), (350, 440, 16), (348, 490, 2)]),
    ("side_l_far", "light", 0.002, [(350, 0, 30), (385, 60, 36), (398, 140, 40), (400, 230, 40), (392, 310, 36), (385, 354, 34), (380, 440, 14), (378, 480, 2)]),
]
# 정면 기준 늘어진 가닥의 깊이 y(m): 옆 그림에서 귀 앞 가닥은 y=-0.06 부근, 나머지는 타원체 규칙(None)
SIDE_HANG_Y = {"side_r_main": -0.062, "side_l_main": -0.062, "side_r_under": 0.035, "side_l_under": 0.05,
               "side_r_far": 0.075, "side_r_far2": 0.09, "side_l_far": 0.095}
FLY_HANG_Y = 0.06
FLYAWAYS = [  # 삐친 잔가닥(정면 기준, 가는 것)
    ("fly_r1", [(62, 28, 9), (30, 52, 7), (2, 92, 2)]),
    ("fly_r2", [(52, 60, 8), (20, 120, 6), (-4, 182, 2)]),
    ("fly_r3", [(42, 228, 9), (18, 296, 7), (4, 356, 3)]),
    ("fly_r4", [(70, 150, 7), (40, 200, 6), (22, 262, 2)]),
    ("fly_l1", [(398, 248, 9), (412, 300, 7), (421, 352, 3)]),
    ("fly_l2", [(385, 120, 7), (404, 170, 6), (418, 232, 2)]),
]
# 옆 그림 기준 가닥(옆통수를 덮는 것). 좌우 대칭으로 양쪽에 만든다. (px, py, 너비px)
TEMPLE_LOCKS = [
    ("temple_front", "light", 0.003, [(230, 20, 50), (185, 120, 60), (165, 230, 56), (165, 330, 50), (180, 420, 40), (195, 500, 26), (205, 570, 5)]),
    ("temple_ear", "light", 0.004, [(255, 15, 50), (250, 110, 64), (240, 200, 60), (232, 270, 40), (238, 330, 14), (245, 360, 3)]),
    ("temple_mid", "light", 0.005, [(280, 10, 60), (330, 100, 70), (372, 200, 70), (392, 320, 70), (402, 450, 60), (406, 560, 46), (406, 650, 5)]),
    ("temple_back", "light", 0.003, [(300, 5, 50), (420, 60, 70), (480, 170, 80), (510, 300, 80), (530, 430, 70), (545, 560, 56), (550, 660, 6)]),
]
# 뒷머리. 뒤 그림에서 잰 좌우 끝 (py, 왼쪽 px, 오른쪽 px). 666 아래는 전신 뒷모습 비율로 이어 붙인 값.
BACK_EDGES = [(0, 190, 360), (20, 150, 395), (50, 118, 420), (100, 103, 432), (200, 100, 435), (300, 95, 440),
              (400, 70, 460), (500, 45, 490), (600, 25, 520), (666, 12, 538), (800, 18, 530), (1000, 50, 505),
              (1350, 90, 470)]
BACK_LOCK_COUNT = 9
BACK_LOCK_END_PY = [1150, 1250, 1300, 1220, 1330, 1260, 1310, 1230, 1140]   # 가닥별 끝(엉덩이 높이 부근)
BACK_LOCK_TONE = ["light"] * 9
BACK_INNER_TONE = "deep"    # 뒷머리 안쪽 면(목 뒤 그늘)
BACK_OVERLAP = 1.3
BACK_SWEEP = 0.12          # 아래로 갈수록 뒤로 흐르는 정도(m/m), 전신 옆모습
# 리본: 매듭 위치(m), 리본 면의 가로축·법선. 조각은 (u mm, v mm, 너비 mm)
RIBBON_KNOT = np.array([0.160, 0.030, 0.126])
RIBBON_H = np.array([0.707, 0.707, 0.0])
RIBBON_N = np.array([0.707, -0.707, 0.0])
RIBBON_PIECES = [
    ("wing_a", "wing", 0.0, [(0, 0, 8), (-14, -12, 24), (-24, -30, 30), (-28, -46, 5)]),
    ("wing_b", "wing", 0.0, [(0, 0, 8), (22, -8, 22), (40, -22, 28), (50, -34, 5)]),
    ("tail_a", "ribbon", 0.6, [(0, 0, 12), (0, -55, 14), (-1, -120, 14), (-2, -182, 13), (-2, -190, 9)]),
    ("tail_b", "ribbon", 1.2, [(2, 0, 10), (20, -40, 12), (42, -90, 13), (64, -128, 12), (68, -135, 7)]),
    ("loop_a", "ribbon", 1.8, [(0, 0, 6), (-8, 20, 22), (-14, 40, 26), (-16, 53, 4)]),
    ("loop_b", "ribbon", 1.8, [(0, 0, 6), (10, 18, 22), (20, 38, 26), (24, 51, 4)]),
    ("knot", "ribbon", 2.6, [(-6, 0, 8), (0, 0, 13), (6, 0, 8)]),
]
# 땋은 옆머리: 옆 그림에서 관자→매듭으로 가는 마디 중심 (px, py), 마디 크기 px
BRAID_BEADS = [(290, 187), (308, 183), (326, 178), (344, 173), (360, 168)]
BRAID_BEAD = dict(length=22.0, width=17.0)

MISS_PUSH_MAX = 0.075      # 머리 실루엣 밖으로 나간 가닥이 뒤로 물러나는 최대 거리(m)
MISS_PUSH_RATE = 2.5
HANG_BLEND = 0.06          # 늘어진 가닥이 적도 아래 이 거리(m)에 걸쳐 y_hang 으로 옮겨 간다
EDGE_MM = 2.2              # 가닥 테두리 먹선 굵기(mm)
EDGE_U = 0.15              # 텍스처에서 테두리 띠가 차지하는 비율

# 아틀라스 배치
AT = 1024
FACE_PAGE = dict(x0=100.0, y0=50.0, scale=2.4)          # 정면 px (100..350, 50..290) -> 아틀라스
TONES = ["light", "mid", "deep", "ribbon", "wing", "plain"]
TONE_X0, TONE_W, TONE_H = 620, 64, 512
SWATCH = {"skin": (20, 640), "mouth": (80, 640), "tongue": (140, 640), "hair": (200, 640)}
EYE_PAGE = {"standin_eye_r": (0, 720), "standin_eye_l": (200, 720)}   # 각 180x110
EYE_PAGE_SCALE = 2.0
EAR_PAGE = (420, 720, 100, 130)


# ------------------------------------------------------------------ 도우미
def interp(table, t, col=1):
    xs = [r[0] for r in table]
    return float(np.interp(t, xs, [r[col] for r in table]))


def auv(x, y):
    return (x / AT, 1.0 - y / AT)


def tone_uv(tone, u, v):
    k = TONES.index(tone)
    return auv(TONE_X0 + k * TONE_W + 3 + u * (TONE_W - 6), 8 + v * (TONE_H - 16))


def swatch_uv(name):
    x, y = SWATCH[name]
    return auv(x + 20, y + 20)


class Mesh:
    def __init__(self):
        self.v, self.f, self.uv = [], [], []

    def add(self, p, uv):
        self.v.append(tuple(float(c) for c in p))
        self.uv.append(uv)
        return len(self.v) - 1


def resample(pts, n):
    from scipy.interpolate import PchipInterpolator
    pts = np.asarray(pts, float)
    d = np.r_[0, np.cumsum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])))]
    t = np.linspace(0, d[-1], n)
    return np.stack([PchipInterpolator(d, pts[:, k])(t) for k in range(pts.shape[1])], 1), t / d[-1]


def cap_depth(spec, view, px, py, off=0.0):
    """그 각도의 화면 픽셀에서 머리 타원체까지의 깊이(m). 적도 아래는 원기둥으로 내려간다."""
    v = partlib.get_view(spec, view)
    o = np.array(partlib.px_to_world(spec, px, py, 0.0, view))
    o[2] += DZ[v["name"]]
    f = np.array(partlib.view_axes(v)[1])
    r = CAP_R + off
    q = (np.array([o[0], o[1], max(o[2], CAP_C[2])]) - CAP_C) / r
    g = f / r
    a, b, c = g @ g, 2 * q @ g, q @ q - 1
    disc = b * b - 4 * a * c
    if disc > 0:
        return (-b - math.sqrt(disc)) / (2 * a)
    # 타원체 밖(실루엣 바깥): 가운데 면에서 시작해 바깥으로 갈수록 뒤(+Y)로 물러난다
    tc = -b / (2 * a)
    qc = q + g * tc
    out = (math.sqrt(qc @ qc) - 1.0) * float(r[0])
    push = min(MISS_PUSH_MAX, MISS_PUSH_RATE * out)
    return tc + push * (-f[1])


def to_world(spec, view, px, py, depth):
    v = partlib.get_view(spec, view)
    p = np.array(partlib.px_to_world(spec, px, py, depth, view))
    p[2] += DZ[v["name"]]
    return p


def emit_lock(m, rings, tone, tone_back=None):
    """rings: [(L, F, R, B, v)] 월드 좌표. 단면 = L-F-R-B 마름모, 각 면의 가장자리 쪽에 먹선 띠."""
    idx = []
    for L, F, R, B, v in rings:
        half = max(np.linalg.norm(R - L) / 2, 1e-6)
        fr = min(0.45, EDGE_MM * 0.001 / half)
        tb_ = tone_back or tone
        ring = [(L, 0.0, tone), (L + (F - L) * fr, EDGE_U, tone), (F, 1.0, tone), (R + (F - R) * fr, EDGE_U, tone),
                (R, 0.0, tone), (R, 0.0, tb_), (R + (B - R) * fr, EDGE_U, tb_), (B, 1.0, tb_),
                (L + (B - L) * fr, EDGE_U, tb_), (L, 0.0, tb_)]
        idx.append([m.add(p, tone_uv(tn, u, v)) for p, u, tn in ring])
    for a, b in zip(idx[:-1], idx[1:]):
        for k in (0, 1, 2, 3, 5, 6, 7, 8):
            m.f.append((a[k], a[k + 1], b[k + 1], b[k]))


def view_lock(spec, m, view, pts, tone, off=0.004, tf=0.006, tb=0.005, nseg=8, tube=False, mirror=False,
              sweep=0.0, y_hang=None, tone_back=None):
    """기준 그림 한 각도에서 잰 중심선으로 가닥을 만든다."""
    s, ts = resample(pts, nseg + 1)
    tan = np.gradient(s[:, :2], axis=0)
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
    nor = np.stack([-tan[:, 1], tan[:, 0]], 1)
    rings = []
    for (px, py, w), n, t in zip(s, nor, ts):
        w = max(w, 0.6)
        dc = cap_depth(spec, view, px, py, off)
        if y_hang is not None:          # 정면 기준 가닥만: 적도 아래에서 정해 둔 깊이로 늘어진다
            zz = to_world(spec, view, px, py, 0.0)[2]
            k_h = min(1.0, max(0.0, (CAP_C[2] - zz) / HANG_BLEND))
            dc = dc + (y_hang - dc) * k_h
        lp, rp = (px - n[0] * w / 2, py - n[1] * w / 2), (px + n[0] * w / 2, py + n[1] * w / 2)
        dl = dc if tube else cap_depth(spec, view, lp[0], lp[1], off)
        dr = dc if tube else cap_depth(spec, view, rp[0], rp[1], off)
        k = min(1.0, w / 12.0)          # 끝으로 갈수록 얇게
        L, R = to_world(spec, view, lp[0], lp[1], dl), to_world(spec, view, rp[0], rp[1], dr)
        F, B = to_world(spec, view, px, py, dc - tf * k), to_world(spec, view, px, py, dc + tb * k)
        ring = [L, F, R, B]
        for p in ring:
            if sweep:
                p[1] += sweep * max(0.0, CAP_C[2] - p[2])
            if mirror:
                p[0] = -p[0]
        rings.append((ring[0], ring[1], ring[2], ring[3], t))
    emit_lock(m, rings, tone, tone_back)


def plane_lock(m, origin, h, n, pts_mm, tone, lift_mm, thick_mm=1.2, nseg=6, mirror=False):
    """리본처럼 한 평면 위에 놓인 띠. pts_mm: (u, v, 너비) mm."""
    up = np.array([0.0, 0.0, 1.0])
    s, ts = resample(pts_mm, nseg + 1)
    tan = np.gradient(s[:, :2], axis=0)
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
    rings = []
    for (u, v, w), tg, t in zip(s, tan, ts):
        c = origin + (h * u + up * v + n * lift_mm) * 0.001
        side = (h * -tg[1] + up * tg[0]) * (w / 2) * 0.001
        ring = [c - side, c + n * thick_mm * 0.001, c + side, c - n * thick_mm * 0.001]
        if mirror:
            ring = [p * np.array([-1.0, 1.0, 1.0]) for p in ring]
        rings.append((ring[0], ring[1], ring[2], ring[3], t))
    emit_lock(m, rings, tone)


# ------------------------------------------------------------------ 텍스처
def draw_atlas():
    from PIL import Image, ImageDraw, ImageFilter
    im = Image.new("RGBA", (AT, AT), C_HAIR_LIGHT_BOT + (255,))
    d = ImageDraw.Draw(im)

    # --- 가닥 톤 띠: 가장자리 먹선 + 세로 그라데이션 + 결 선
    fills = {"light": (C_HAIR_LIGHT_TOP, C_HAIR_LIGHT_BOT), "mid": (C_HAIR_MID, C_HAIR_MID),
             "deep": (C_HAIR_DEEP, C_HAIR_DEEP), "ribbon": (C_RIBBON, C_RIBBON), "wing": (C_WING, C_WING),
             "plain": (C_HAIR_LIGHT_TOP, C_HAIR_LIGHT_BOT)}
    for k, tone in enumerate(TONES):
        x0 = TONE_X0 + k * TONE_W
        top, bot = np.array(fills[tone][0], float), np.array(fills[tone][1], float)
        for y in range(TONE_H):
            c = tuple(int(round(a)) for a in top + (bot - top) * y / (TONE_H - 1))
            d.line([(x0, y), (x0 + TONE_W - 1, y)], fill=c + (255,))
        if tone == "plain":
            continue
        edge = C_RIBBON_EDGE if tone == "ribbon" else C_INK
        ew = int(round(3 + EDGE_U * 0.8 * (TONE_W - 6)))
        d.rectangle([x0, 0, x0 + ew, TONE_H - 1], fill=edge + (255,))
        if tone in ("light", "mid", "deep"):
            streak = C_HAIR_STREAK if tone == "light" else C_HAIR_DEEP if tone == "mid" else C_INK
            d.rectangle([x0 + TONE_W - 4, 60, x0 + TONE_W - 1, TONE_H - 1], fill=streak + (255,))   # 볼록한 능선의 결 선
            d.rectangle([x0 + 34, 150, x0 + 35, 430], fill=streak + (255,))
        if tone == "ribbon":
            d.rectangle([x0 + TONE_W - 14, 40, x0 + TONE_W - 9, 200], fill=(96, 88, 98, 255))       # 리본 윤기

    # --- 단색 견본
    for name, col in (("skin", C_SKIN), ("mouth", C_MOUTH_DARK), ("tongue", C_TONGUE), ("hair", C_HAIR_LIGHT_BOT)):
        x, y = SWATCH[name]
        d.rectangle([x, y, x + 40, y + 40], fill=col + (255,))

    # --- 얼굴 면 (정면 투영)
    fp = FACE_PAGE
    S = fp["scale"]
    fx = lambda px: (px - fp["x0"]) * S
    fy = lambda py: (py - fp["y0"]) * S
    face = Image.new("RGBA", (600, 580), C_SKIN + (255,))
    shade = Image.new("L", face.size, 0)
    ds = ImageDraw.Draw(shade)
    for cx, cy, rx, ry in FACE_SHADES:
        ds.ellipse([fx(cx - rx), fy(cy - ry), fx(cx + rx), fy(cy + ry)], fill=255)
    shade = shade.filter(ImageFilter.GaussianBlur(5))
    face.paste(Image.new("RGBA", face.size, C_SKIN_SHADE + (255,)), (0, 0), shade)
    df = ImageDraw.Draw(face)
    # 턱선 먹선
    left = [(fx(FACE_CX - interp(FACE_HALF_W, py) + 1.0), fy(py - 0.6)) for py in np.arange(185, CHIN_PY + 0.1, 2)]
    right = [(fx(FACE_CX + interp(FACE_HALF_W, py) - 1.0), fy(py - 0.6)) for py in np.arange(185, CHIN_PY + 0.1, 2)]
    df.line(left + right[::-1], fill=C_INK + (255,), width=int(round(1.8 * S)), joint="curve")
    # 코 점, 코 그늘
    n = NOSE
    df.ellipse([fx(n["px"] - 3.5), fy(n["py"] - 9), fx(n["px"] + 3.5), fy(n["py"] - 3)], fill=C_SKIN_SHADE + (255,))
    df.ellipse([fx(n["px"] - 1.3), fy(n["py"] - 1.6), fx(n["px"] + 1.3), fy(n["py"] + 1.6)], fill=C_INK + (255,))
    # 눈 둘레: 위 속눈썹(굵은 먹선), 아래 눈꺼풀(가는 선), 쌍꺼풀 선
    for e in EYES:
        box = [fx(e["cx"] - e["rx"]), fy(e["cy"] - e["ry"]), fx(e["cx"] + e["rx"]), fy(e["cy"] + e["ry"])]
        df.arc(box, 180, 360, fill=C_INK + (255,), width=int(round(4.5 * S)))
        df.arc(box, 0, 180, fill=C_IRIS_RING + (255,), width=int(round(1.4 * S)))
        crease = [box[0] + 6 * S, box[1] - 7 * S, box[2] - 6 * S, box[3] - 7 * S]
        df.arc(crease, 200, 340, fill=C_IRIS_RING + (255,), width=int(round(1.0 * S)))
    # 입꼬리 짧은 선
    mo = MOUTH
    df.line([(fx(mo["cx"] - mo["half_w"]), fy(mo["cy"] + 0.4)), (fx(mo["cx"] - 3), fy(mo["cy"] + 1.0))], fill=C_INK + (255,), width=int(round(1.3 * S)))
    df.line([(fx(mo["cx"] + 3), fy(mo["cy"] + 0.2)), (fx(mo["cx"] + mo["half_w"]), fy(mo["cy"] - 0.4))], fill=C_INK + (255,), width=int(round(1.3 * S)))
    im.paste(face, (0, 0))

    # --- 임시 눈
    for e in EYES:
        ox, oy = EYE_PAGE[e["name"]]
        es = EYE_PAGE_SCALE
        ex = lambda px: ox + (px - (e["cx"] - e["rx"] - 4)) * es
        ey = lambda py: oy + (py - (e["cy"] - e["ry"] - 4)) * es
        d.rectangle([ox, oy, ox + 180, oy + 110], fill=C_SCLERA + (255,))
        d.rectangle([ox, oy, ox + 180, ey(e["cy"] - e["ry"] * 0.45)], fill=C_EYE_SHADE + (255,))
        ix, iy, irx, iry = e["iris"]
        d.ellipse([ex(ix - irx), ey(iy - iry), ex(ix + irx), ey(iy + iry)], fill=C_IRIS_RING + (255,))
        d.ellipse([ex(ix - irx + 2), ey(iy - iry + 2), ex(ix + irx - 2), ey(iy + iry - 2)], fill=C_IRIS + (255,))
        d.ellipse([ex(ix - irx + 2), ey(iy - iry + 2), ex(ix + irx - 2), ey(iy - 3)], fill=C_IRIS_RING + (255,))
        d.ellipse([ex(ix - 4), ey(iy - 6), ex(ix + 4), ey(iy + 6)], fill=C_PUPIL + (255,))
        d.ellipse([ex(ix + 4), ey(iy - 9), ex(ix + 8), ey(iy - 5)], fill=(255, 255, 255, 255))

    # --- 귀
    x0, y0, w, h = EAR_PAGE
    d.rectangle([x0, y0, x0 + w, y0 + h], fill=C_INK + (255,))
    d.ellipse([x0 + 5, y0 + 5, x0 + w - 5, y0 + h - 5], fill=C_SKIN + (255,))
    d.arc([x0 + 28, y0 + 28, x0 + w - 18, y0 + h - 30], 150, 400, fill=C_IRIS_RING + (255,), width=4)
    d.ellipse([x0 + 40, y0 + 60, x0 + 70, y0 + 105], fill=C_SKIN_SHADE + (255,))
    return np.asarray(im)


# ------------------------------------------------------------------ 얼굴
def face_half_w(py):
    return interp(FACE_HALF_W, py)


def face_depth(px, py):
    """정면 픽셀에서 얼굴 곡면의 깊이 y(m)."""
    yc = interp(FACE_PROFILE, py)
    ye = interp(FACE_EDGE_Y, py)
    r = min(1.0, abs(px - FACE_CX) / max(face_half_w(py), 1e-6))
    n = NOSE
    bump = n["height"] * math.exp(-((px - n["px"]) / n["rx"]) ** 2 - ((py - n["py"] + 3) / n["ry"]) ** 2)
    return yc + (ye - yc) * r ** FACE_ROUND_P - bump


def in_eye(px, py, grow=0.0):
    return any(((px - e["cx"]) / (e["rx"] + grow)) ** 2 + ((py - e["cy"]) / (e["ry"] + grow)) ** 2 < 1 for e in EYES)


def mouth_half_h(px):
    mo = MOUTH
    t = (px - mo["cx"]) / mo["half_w"]
    return mo["slit"] * 0.5 * max(0.0, 1 - t * t)


def build_face(spec, mat):
    from scipy.spatial import Delaunay
    mo = MOUTH
    pts, lower = [], []      # lower: 아랫입술 가장자리 점인지
    # 바깥 윤곽
    for py in np.arange(FACE_TOP_PY, CHIN_PY + 0.01, 3.5):
        hw = face_half_w(py)
        pts += [(FACE_CX - hw, py), (FACE_CX + hw, py)]
    for px in np.arange(FACE_CX - 96, FACE_CX + 97, 8):
        pts.append((px, FACE_TOP_PY))
    n_outline = len(pts)
    # 눈구멍 둘레
    for e in EYES:
        for a in np.linspace(0, 2 * math.pi, 36, endpoint=False):
            pts.append((e["cx"] + e["rx"] * math.cos(a), e["cy"] + e["ry"] * math.sin(a)))
    # 입 틈 둘레(윗입술·아랫입술)
    lip_up, lip_lo = [], []
    for px in np.linspace(mo["cx"] - mo["half_w"], mo["cx"] + mo["half_w"], 13):
        hh = mouth_half_h(px)
        if hh < 1e-6:
            pts.append((px, mo["cy"]))
        else:
            lip_up.append(len(pts)); pts.append((px, mo["cy"] - hh))
            lip_lo.append(len(pts)); pts.append((px, mo["cy"] + hh))
    # 안쪽 격자
    for py in np.arange(FACE_TOP_PY + 6, CHIN_PY - 3, 7.0):
        for px in np.arange(FACE_CX - 105, FACE_CX + 106, 7.0):
            if abs(px - FACE_CX) > face_half_w(py) - 3.5 or in_eye(px, py, 3.5):
                continue
            if abs(px - mo["cx"]) < mo["half_w"] + 3 and abs(py - mo["cy"]) < 3.5:
                continue
            pts.append((px, py))
    P = np.array(pts)
    tri = Delaunay(P).simplices
    keep = []
    for t in tri:
        c = P[t].mean(0)
        if abs(c[0] - FACE_CX) > face_half_w(c[1]) or in_eye(c[0], c[1]):
            continue
        if abs(c[1] - mo["cy"]) < mouth_half_h(c[0]):
            continue
        if set(t) <= set(lip_up + lip_lo) and abs(c[1] - mo["cy"]) < mo["slit"]:
            continue
        keep.append(t)
    fp = FACE_PAGE
    verts = [partlib.px_to_world(spec, px, py, face_depth(px, py), "front") for px, py in P]
    uvs = [auv((px - fp["x0"]) * fp["scale"], (py - fp["y0"]) * fp["scale"]) for px, py in P]
    faces = []
    for a, b, c in keep:       # 법선이 앞(-Y)을 보게
        pa, pb, pc = np.array(verts[a]), np.array(verts[b]), np.array(verts[c])
        faces.append((a, b, c) if np.cross(pb - pa, pc - pa)[1] < 0 else (a, c, b))
    # 뒤를 막는 면(양쪽 윤곽을 잇는다) - 옆에서 속이 들여다보이지 않게
    sk = swatch_uv("skin")
    rows = []
    for py in np.arange(FACE_TOP_PY, CHIN_PY + 0.01, 14.0):
        hw = face_half_w(py)
        ye = interp(FACE_EDGE_Y, py) + 0.0008
        i0 = len(verts)
        verts.append(partlib.px_to_world(spec, FACE_CX - hw, py, ye, "front"))
        verts.append(partlib.px_to_world(spec, FACE_CX + hw, py, ye, "front"))
        uvs += [sk, sk]
        rows.append(i0)
    for a, b in zip(rows[:-1], rows[1:]):
        faces.append((a, b, b + 1, a + 1))
    # 귀(양쪽): 살짝 볼록한 타원판
    e = EAR
    ex0, ey0, ew, eh = EAR_PAGE
    for sx in (1, -1):
        c = np.array([sx * e["x"], e["y"], e["z"]])
        ax = np.array([sx * 0.50, 0.866, 0.0])       # 귀판의 가로축(바깥·뒤쪽)
        nrm = np.array([sx * 0.866, -0.50, 0.0])
        ci = len(verts)
        verts.append(tuple(c + nrm * 0.004)); uvs.append(auv(ex0 + ew / 2, ey0 + eh / 2))
        ring = []
        for a in np.linspace(0, 2 * math.pi, 14, endpoint=False):
            p = c + ax * e["half_w"] * math.cos(a) + np.array([0, 0, 1.0]) * e["half_h"] * math.sin(a) \
                + ax * 0.006 * math.sin(a)           # 위쪽이 뒤로 기운 모양
            ring.append(len(verts))
            verts.append(tuple(p)); uvs.append(auv(ex0 + ew / 2 + math.cos(a) * ew / 2, ey0 + eh / 2 - math.sin(a) * eh / 2))
        for k in range(14):
            faces.append((ci, ring[k], ring[(k + 1) % 14]))
        bi = len(verts)                               # 뒤판(머리 쪽)
        verts.append(tuple(c - nrm * 0.012)); uvs.append(sk)
        for k in range(14):
            faces.append((bi, ring[(k + 1) % 14], ring[k]))
    ob = partlib.new_mesh_object("head_face", verts, faces, mat, uvs)
    # 입 벌리기(aa): 입 아래쪽 정점만 아래로 내린다
    ob.shape_key_add(name="Basis")
    key = ob.shape_key_add(name="aa")
    mpp = partlib.get_view(spec, "front")["m_per_px"]
    lo = set(lip_lo)
    for i, (px, py) in enumerate(P):
        below = i in lo or py > mo["cy"] + 1e-6
        if not below or i < 0:
            continue
        t = (px - mo["cx"]) / mo["half_w"]
        dz = mo["open_px"] * max(0.0, 1 - t * t) * math.exp(-((py - mo["cy"]) / mo["fall_px"]) ** 2)
        dz += mo["jaw_px"] * min(1.0, (py - mo["cy"]) / 20.0) * math.exp(-((px - FACE_CX) / 70.0) ** 2)
        co = key.data[i].co
        key.data[i].co = (co[0], co[1], co[2] - dz * mpp)
    key.value = 0.0
    return ob


def build_mouth_inner(spec, mat):
    mo = MOUTH
    verts, faces, uvs = [], [], []

    def disc(cx, cy, rx, ry, back, uv):
        c = len(verts)
        verts.append(partlib.px_to_world(spec, cx, cy, face_depth(cx, cy) + back, "front")); uvs.append(uv)
        ring = []
        for a in np.linspace(0, 2 * math.pi, 16, endpoint=False):
            px, py = cx + rx * math.cos(a), cy + ry * math.sin(a)
            ring.append(len(verts))
            verts.append(partlib.px_to_world(spec, px, py, face_depth(cx, cy) + back + 0.0015, "front")); uvs.append(uv)
        for k in range(16):
            faces.append((c, ring[(k + 1) % 16], ring[k]))

    disc(mo["cx"], mo["cy"] + 4.5, mo["half_w"] + 4, 10.5, 0.0035, swatch_uv("mouth"))
    disc(mo["cx"], mo["cy"] + 9.0, 7.0, 3.6, 0.0028, swatch_uv("tongue"))
    return partlib.new_mesh_object("head_mouth_inner", verts, faces, mat, uvs)


def build_standin_eyes(spec, mat):
    for e in EYES:
        ox, oy = EYE_PAGE[e["name"]]
        x0, y0 = e["cx"] - e["rx"] - 4, e["cy"] - e["ry"] - 4
        nx, ny = 7, 5
        verts, uvs, faces = [], [], []
        for j in range(ny + 1):
            for i in range(nx + 1):
                px = x0 + (2 * e["rx"] + 8) * i / nx
                py = y0 + (2 * e["ry"] + 8) * j / ny
                verts.append(partlib.px_to_world(spec, px, py, face_depth(px, py) + 0.003, "front"))
                uvs.append(auv(ox + (px - x0) * EYE_PAGE_SCALE, oy + (py - y0) * EYE_PAGE_SCALE))
        for j in range(ny):
            for i in range(nx):
                a = j * (nx + 1) + i
                faces.append((a, a + 1, a + nx + 2, a + nx + 1))
        partlib.new_mesh_object(e["name"], verts, faces, mat, uvs)


# ------------------------------------------------------------------ 머리카락
def build_cap(m_front, m_back):
    nt, npi = 28, 12
    r = CAP_R - 0.0015
    grid = {}
    for j in range(npi + 1):
        ph = math.pi * 0.62 * j / npi
        for i in range(nt):
            th = 2 * math.pi * i / nt
            p = CAP_C + r * np.array([math.sin(ph) * math.cos(th), math.sin(ph) * math.sin(th), math.cos(ph)])
            grid[(j, i)] = p
    for j in range(npi):
        for i in range(nt):
            quad = [grid[(j, i)], grid[(j, (i + 1) % nt)], grid[(j + 1, (i + 1) % nt)], grid[(j + 1, i)]]
            c = np.mean(quad, 0)
            if not (c[2] > 0.105 or c[1] > 0.0):
                continue
            m = m_front if c[1] < 0 else m_back
            ids = [m.add(p, tone_uv("plain", 0.5, 0.1 + 0.8 * (CAP_C[2] + r[2] - p[2]) / (1.7 * r[2]))) for p in quad]
            m.f.append(tuple(ids))


def build_under_shell(m):
    """뒤통수 아래(적도~목덜미)를 막는 속머리 통. 옆·뒤 비스듬한 각도에서 얼굴 뒤가 들여다보이지 않게 한다."""
    r = CAP_R - 0.004
    zs = [CAP_C[2] - 0.050, CAP_C[2] - 0.130, CAP_C[2] - 0.230, CAP_C[2] - 0.340]   # 목덜미 아래 등까지
    n = 12
    rows = []
    for z in zs:
        row = []
        for i in range(n + 1):
            th = math.pi * (-0.08 + 1.16 * i / n)          # 귀 조금 앞 ~ 뒤 ~ 반대쪽 귀
            p = (CAP_C[0] + r[0] * math.cos(th), CAP_C[1] + r[1] * math.sin(th), z)
            row.append(m.add(p, tone_uv("deep", 0.6, 0.5)))
        rows.append(row)
    for a, b in zip(rows[:-1], rows[1:]):
        for i in range(n):
            m.f.append((a[i], a[i + 1], b[i + 1], b[i]))


def build_back_locks(spec, m):
    n = BACK_LOCK_COUNT
    for k in range(n):
        end = BACK_LOCK_END_PY[k]
        pys = [0, 20, 50, 100, 200, 300, 400, 500, 600, 666, 800, 1000, end - 120, end]
        pts = []
        for py in pys:
            xl, xr = interp(BACK_EDGES, py, 1), interp(BACK_EDGES, py, 2)
            w = (xr - xl) / n
            cx = xl + w * (k + 0.5)
            pts.append((cx, py, w * BACK_OVERLAP if py < end - 60 else (w * 0.55 if py < end else 3.0)))
        view_lock(spec, m, "back", pts, BACK_LOCK_TONE[k], off=0.003 + 0.003 * (k % 2), tf=0.008, tb=0.012,
                  nseg=12, sweep=BACK_SWEEP, tone_back=BACK_INNER_TONE)


def finish(name, m, mat):
    import bpy
    ob = partlib.new_mesh_object(name, m.v, m.f, mat, m.uv)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    ob.select_set(False)
    return ob


def build(spec):
    atlas = partlib.image_from_array(PART, "head_atlas", draw_atlas())
    mat = partlib.flat_material("head_mat", image=atlas)

    build_face(spec, mat)
    build_mouth_inner(spec, mat)
    build_standin_eyes(spec, mat)

    front, back, side_l, side_r, ribbon = Mesh(), Mesh(), Mesh(), Mesh(), Mesh()
    build_cap(front, back)
    for _, tone, off, pts in FRONT_BANGS:
        view_lock(spec, front, "front", pts, tone, off=off, tf=0.006, tb=0.004, nseg=9)
    for nm, tone, off, pts in SIDE_LOCKS_R:
        view_lock(spec, side_r, "front", pts, tone, off=off, tf=0.012, tb=0.014, nseg=10, tube=True,
                  y_hang=SIDE_HANG_Y.get(nm))
    for nm, tone, off, pts in SIDE_LOCKS_L:
        view_lock(spec, side_l, "front", pts, tone, off=off, tf=0.012, tb=0.014, nseg=10, tube=True,
                  y_hang=SIDE_HANG_Y.get(nm))
    for name, pts in FLYAWAYS:
        view_lock(spec, side_r if "_r" in name else side_l, "front", pts, "light", off=0.002, tf=0.003, tb=0.003,
                  nseg=5, tube=True, y_hang=FLY_HANG_Y)
    for _, tone, off, pts in TEMPLE_LOCKS:
        view_lock(spec, side_l, "side", pts, tone, off=off, tf=0.007, tb=0.006, nseg=9)
        view_lock(spec, side_r, "side", pts, tone, off=off, tf=0.007, tb=0.006, nseg=9, mirror=True)
    build_back_locks(spec, back)
    build_under_shell(back)

    for mirror in (False, True):
        for _, tone, lift, pts in RIBBON_PIECES:
            plane_lock(ribbon, RIBBON_KNOT, RIBBON_H, RIBBON_N, pts, tone, lift, nseg=7 if "tail" in _ else 4,
                       mirror=mirror)
        b = BRAID_BEAD
        for cx, cy in BRAID_BEADS:
            pts = [(cx - b["length"] / 2, cy + 3, 3), (cx, cy, b["width"]), (cx + b["length"] / 2, cy - 3, 3)]
            view_lock(spec, ribbon, "side", pts, "mid", off=0.008, tf=0.005, tb=0.004, nseg=4, mirror=mirror)

    finish("head_hair_front", front, mat)
    finish("head_hair_back", back, mat)
    finish("head_hair_side_l", side_l, mat)
    finish("head_hair_side_r", side_r, mat)
    finish("head_ribbon", ribbon, mat)
