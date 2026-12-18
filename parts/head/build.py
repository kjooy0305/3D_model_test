"""머리 부위(얼굴 + 머리카락 + 리본) 제작 코드. build(spec) 하나를 내놓는다.

3회차: 2회차의 "기준 그림을 띠로 나눠 밝기별 윤곽을 따서 칠하기"를 통째로 버렸다(규칙 6번 금지 2).

형태
- 머리카락 덩어리 = 높이(z)마다 타원 단면을 쌓은 통. 좌·우 끝은 정면 그림(FRONT_HALF_W), 앞·뒤 끝은 옆 그림
  (SIDE_FRONT, SIDE_BACK)의 줄별 외곽 표에서 온다. 그 통을 각도 구간으로 잘라 가닥으로 만든다.
- 앞머리 가닥은 정면 그림에서 잰 좌우 경계와 끝점(BANGS), 옆머리·뒷머리는 각도 표(SIDE_STRIPS, BACK_*).
- 리본은 고리 4 + 매듭 + 끈 2(따로 떨어진 띠) + 땋은 머리 구슬 4개. 전부 옆 그림에서 잰 상수(RIBBON_*)다.

텍스처 (전부 코드가 새로 그린다. 기준 그림 픽셀·자동 윤곽은 머리카락·리본에 쓰지 않는다)
- 머리카락: 가닥마다 UV 를 u = 가닥의 가로(0~1), v = 뿌리→아래 로 두고, 가닥 띠 무늬(STRAND_VARIANTS:
  가장자리 먹선 굵기, 그늘 띠 폭, 결 선 위치)를 상수로 그린다.
- 리본·구슬: 단색 칸(SWATCH)만 쓴다.
- 기준 그림에서 윤곽을 따는 요소는 귀 하나뿐이다(그늘 면 2 + 먹선 면 2, 요소당 4개 한도 안).

세 기준 그림의 원점 높이가 어긋나 있다(정면이 옆·뒤보다 0.052 m 높다. 코·입·턱으로 확인).
머리 규칙("어긋날 때는 정면을 우선")과 2회차 감사 지적 2번대로 정면에 맞추고(DZ front = 0),
옆·뒤 그림에서 잰 것은 ZS 만큼 올려 쓴다. 뒤 그림은 축척도 달라(머리 폭이 정면의 0.6배) 폭은 정면을 따른다.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tools"))
import partlib  # noqa: E402

PART = "head"

# ================================================================== 잰 수치 (상수)
ZS = 0.052                                        # 옆·뒤 그림의 원점이 정면보다 낮은 만큼(m)
DZ = {"front": 0.0, "side": ZS, "back": ZS}       # 각도별 원점 높이 보정(m)

# ---- 색 (기준 그림 대표색, sRGB 0~255)
C_INK = (48, 38, 42)
C_SKIN = (243, 238, 234)
C_SKIN_SHADE = (226, 217, 217)
C_HAIR_DEEP = (171, 163, 168)          # 머리카락 안쪽 면·속머리: 세 그림의 짙은 그늘(밝기 0.45~0.78) 중앙값
C_WING = (244, 243, 242)
C_MOUTH_DARK = (72, 44, 50)
C_TONGUE = (205, 142, 150)
C_SCLERA = (236, 230, 230)
C_EYE_SHADE = (188, 174, 178)
C_IRIS = (172, 158, 163)
C_IRIS_RING = (112, 102, 108)
C_PUPIL = (78, 68, 76)
C_TEETH = (248, 246, 244)
# 머리카락 색: 밝은 면(밝기 0.87 이상) 중앙값, 옅은 그늘(0.78~0.87) 중앙값, 그늘 평균, 먹선 평균
C_HAIR_LIGHT = (232, 228, 228)
C_HAIR_SOFT = (222, 216, 217)
SOFT_W, SOFT_EDGE = 0.38, 0.16          # 옅은 그늘이 가닥 폭에서 차지하는 몫(기준 그림 넓이 비 0.17~0.24 / 머리 면), 번지는 폭
C_HAIR_MID = (196, 187, 189)
C_HAIR_INK = (50, 41, 44)
C_RIBBON = (51, 45, 50)                # 옆 그림 리본 먹색 평균
C_RIBBON_GLOSS = (120, 110, 116)       # 리본 고리의 회색 윤기

# ---- 머리카락 통(단면 표). 픽셀은 그 각도의 기준 그림 좌표.
CY = 0.020                 # 단면 타원의 중심 깊이 y(m)
Z_TOP = 0.189 + ZS         # 정수리 높이(m). 세 그림 모두 위가 잘려 있어 윤곽의 휨으로 이어 그린 값
# 옆 그림: (py, 앞머리 앞끝 px)
SIDE_FRONT = [(0, 181), (20, 115), (40, 91), (60, 77), (80, 68), (100, 56), (120, 44), (140, 35), (160, 27),
              (180, 20), (200, 14), (240, 12), (280, 20), (320, 26), (360, 40), (400, 55)]
# 옆 그림: (py, 뒤통수·뒷머리 뒤끝 px). 400 아래는 그림 밖이라 기울기로 이어 그린 값
SIDE_BACK = [(0, 408), (20, 451), (40, 472), (60, 494), (80, 509), (100, 522), (120, 533), (140, 543), (160, 553),
             (180, 559), (200, 562), (240, 562), (260, 567), (280, 575), (300, 582), (320, 589), (340, 596),
             (360, 603), (380, 605), (400, 603), (440, 597), (460, 594), (480, 597), (500, 603), (520, 608),
             (540, 614), (560, 618), (700, 640), (900, 640), (1300, 580)]
# 옆 그림: (py, 귀 앞 옆머리의 앞끝 px)
SIDE_LOCK_FRONT = [(275, 190), (400, 192), (480, 180), (560, 150), (700, 140), (900, 150)]
# 정면 그림: (py, 머리카락 덩어리의 반폭 px, 가운데 = 원점 x). 잔가닥·리본 제외. 354 아래는 전신 그림 비율로 이어 그린 값
FRONT_HALF_W = [(0, 170), (30, 176), (60, 180), (100, 184), (150, 190), (200, 198), (250, 208), (300, 216),
                (354, 220), (500, 228), (700, 215), (900, 170)]
RXF = 0.190                # 귀 앞 옆머리가 놓이는 가로 반지름의 상한(m): 정면 그림에서 옆머리 바깥 끝(px 30, 420 안팎)
LOCK_Z = 0.060 + ZS        # 이 높이 아래에서 옆머리가 볼 쪽(RXF)으로 붙는다
LOCK_EDGE_DEG = -52.0      # 앞머리와 옆머리가 갈리는 각도(0 = 옆, -90 = 정면, 90 = 뒤): 정면 그림의 얼굴 끝 px 100, 346
RING_Z = [ZS + z for z in (0.186, 0.176, 0.165, 0.150, 0.130, 0.105, 0.080, 0.055, 0.030, 0.005, -0.020,
                           -0.045, -0.075, -0.105, -0.140, -0.185, -0.240, -0.300, -0.380, -0.460, -0.540, -0.620)]
THICK_TOP, THICK_HANG = 0.004, 0.012    # 가닥 두께(m): 머리에 붙은 곳, 늘어진 곳
BULGE = 0.0015                          # 가닥 가운데가 볼록한 정도(m)
TIP_ROWS = (1.0, 0.75, 0.5, 0.3, 0.14)  # 끝이 뾰족해지는 구간의 고리 위치(끝 쪽으로 촘촘히 = 둥근 곡선)
V_LEN_BANG, V_LEN_SIDE, V_LEN_BACK = 0.30, 0.50, 0.90     # 가닥 무늬의 세로 길이(m): 정수리에서 이만큼 내려오면 v = 1

# 앞머리 가닥: (뿌리 왼끝 px, 오른끝 px, 끝점 px, 끝점 py, 무늬 번호). 정면 그림에서 잰 값
BANGS = [(100, 135, 112, 172, 0), (135, 165, 142, 128, 1), (165, 205, 197, 186, 0), (205, 250, 246, 188, 2),
         (250, 290, 268, 128, 1), (290, 320, 306, 140, 3), (320, 346, 338, 172, 0)]
BANG_TAPER = 0.045
# 옆머리 가닥: (이름, 시작각, 끝각, 끝 높이 z m, 뾰족해지는 길이 m, 끝이 쏠리는 쪽 0~1, 무늬 번호)
SIDE_STRIPS = [("lock_a", -60.0, -40.0, -0.215, 0.12, 0.3, 3), ("lock_b", -40.0, -22.0, -0.265, 0.12, 0.6, 2),
               ("lock_c", -22.0, -8.0, -0.170, 0.10, 0.5, 1), ("temple", -8.0, 9.0, 0.050, 0.055, 0.35, 3)]
# 뒷머리 가닥(각도 9~171 을 11등분): 끝 높이, 끝이 쏠리는 쪽, 무늬 번호
BACK_RANGE = (9.0, 171.0)
BACK_END_Z = [-0.45, -0.56, -0.64, -0.52, -0.66, -0.58, -0.66, -0.50, -0.63, -0.55, -0.46]
BACK_TIP = [0.2, 0.7, 0.4, 0.6, 0.5, 0.4, 0.6, 0.3, 0.7, 0.4, 0.8]
BACK_VAR = [4, 5, 6, 7, 5, 4, 6, 7, 4, 5, 6]
BACK_GAP_Z, BACK_GAP = -0.200, 0.70     # 이 높이 아래에서 가닥 폭을 각도 구간의 70% 로 줄여 틈을 낸다
BACK_TAPER = 0.14

# 가닥 띠 무늬. shade = 그늘 띠(쪽, 폭, 시작 v), lines = 선 [(u 위치(0·1 = 가장자리), 반굵기, 시작 v, 끝 v, 색)]
# 0~3 은 앞머리·옆머리용(굵은 먹선), 4~7 은 뒷머리용(가늘고 끊기는 선)
STRAND_VARIANTS = [
    dict(shade=("R", 0.22, 0.25), lines=[(0.0, 0.06, 0.30, 1.2, "ink"), (1.0, 0.04, 0.45, 1.2, "ink")]),
    dict(shade=(None, 0.0, 0.0), lines=[(0.0, 0.05, 0.25, 1.2, "ink"), (0.62, 0.018, 0.50, 0.90, "ink")]),
    dict(shade=("L", 0.30, 0.30), lines=[(1.0, 0.06, 0.30, 1.2, "ink")]),
    dict(shade=(None, 0.0, 0.0), lines=[(0.0, 0.04, 0.50, 1.2, "ink"), (1.0, 0.04, 0.45, 1.2, "ink"),
                                        (0.36, 0.02, 0.50, 1.2, "mid")]),
    dict(shade=("R", 0.10, 0.20), lines=[(0.0, 0.028, 0.10, 0.60, "ink"), (0.45, 0.016, 0.30, 0.85, "mid")]),
    dict(shade=(None, 0.0, 0.0), lines=[(1.0, 0.034, 0.22, 0.95, "ink"), (0.30, 0.016, 0.08, 0.45, "mid")]),
    dict(shade=("L", 0.15, 0.35), lines=[(0.0, 0.026, 0.35, 1.2, "ink"), (0.60, 0.016, 0.12, 0.65, "ink")]),
    dict(shade=(None, 0.0, 0.0), lines=[(0.50, 0.016, 0.18, 0.75, "mid"), (1.0, 0.028, 0.06, 0.40, "ink")]),
]
STRAND_BW, STRAND_BH = 128, 256

# 삐친 가닥(납작한 쐐기): (그림, 깊이 m, 무늬 번호, [(px, py, 너비 px)])
FLYS = [("front", 0.06, 0, [(52, 4, 14), (30, 36, 11), (10, 72, 7), (0, 100, 2)]),
        ("front", 0.07, 1, [(34, 58, 12), (16, 108, 9), (4, 160, 5), (1, 186, 1.5)]),
        ("front", 0.05, 0, [(22, 190, 12), (9, 248, 9), (3, 300, 6), (9, 344, 2)]),
        ("front", 0.06, 1, [(404, 258, 10), (415, 300, 7), (420, 344, 2)]),
        ("side", -0.03, 1, [(520, 120, 7), (570, 180, 5), (600, 210, 3), (618, 222, 1)]),
        ("side", -0.02, 0, [(22, 235, 6), (8, 265, 4), (0, 300, 1.5)])]
FLY_FLAT = 0.2                          # 잔가닥 단면의 두께/너비

# ---- 얼굴. 정면 그림 픽셀 기준
FACE_CX = 228.0
FACE_TOP_PY = 58.0
CHIN_PY = 275.0
FACE_HALF_W = [(58, 100), (100, 108), (140, 107), (170, 104), (200, 99), (222, 90), (245, 68),
               (256, 50), (264, 34), (270, 20), (275, 4)]
# 옆 그림에서 잰 옆얼굴 윤곽 (py, 앞끝 px). 340 위는 앞머리에 가려 이마 기울기로 이어 그린 값
FACE_PROFILE_SIDE = [(200, 100), (250, 93), (300, 88), (340, 84), (368, 81), (376, 79), (384, 71), (392, 62),
                     (400, 64), (408, 71), (416, 80), (424, 85), (432, 88), (440, 94), (448, 101), (464, 115),
                     (480, 129), (496, 138)]
# 코를 뺀 윤곽(얼굴 전체 너비에 쓰는 바탕): 위 표에서 코 구간만 곧게 이은 것
FACE_PROFILE_BASE = [(200, 100), (250, 93), (300, 88), (340, 84), (368, 81), (392, 79), (408, 78), (416, 80),
                     (424, 85), (432, 88), (440, 94), (448, 101), (464, 115), (480, 129), (496, 138)]
NOSE = dict(px=216.0, py=203.0, rx=8.0)         # 코끝의 정면 위치, 콧날 반폭(px)
FACE_EDGE_Y = [(58, 0.025), (160, 0.022), (195, 0.006), (222, -0.018), (245, -0.044), (264, -0.070), (275, -0.086)]
FACE_ROUND_P = 2.5
EYES = [dict(cx=148.0, cy=168.0, rx=36.0, ry=23.0, iris=(155.0, 168.0, 17.0, 19.0), name="standin_eye_r"),
        dict(cx=283.0, cy=160.0, rx=39.0, ry=22.0, iris=(280.0, 160.0, 18.0, 19.0), name="standin_eye_l")]
MOUTH = dict(cx=218.5, cy=237.5, half_w=11.0, slit=1.3, open_px=18.0, fall_px=16.0, jaw_px=7.0)
FACE_SHADES = [(150, 150, 46, 22), (283, 140, 44, 16), (318, 140, 16, 62), (140, 196, 14, 8), (215, 120, 40, 18)]
# 귀: 옆 그림에서 잰 중심과 반지름(px), 얼굴 옆에 붙는 가로 위치(m)
EAR = dict(px=307.0, py=325.0, rx=22.0, ry=46.0, x=0.112)
NECK = dict(z0=-0.100 + ZS, z1=-0.190, y0=0.028, y1=0.045, rx=0.040, ry=0.046)    # 임시 목(standin_neck)

# ---- 리본(옆 그림 픽셀에서 잰 상수). 고리: (중심 px, py, 반길이 px, 반폭 px, 기운 각도(0 = 위, + = 뒤쪽), 끝이 바깥으로 뜨는 m, 안쪽 색)
RIBBON_LOOPS = [(380, 137, 40, 19, -14.0, 0.022, "gloss"), (416, 135, 38, 19, 16.0, 0.022, "gloss"),
                (355, 228, 42, 22, -125.0, 0.014, "wing"), (438, 222, 40, 20, 120.0, 0.014, "wing")]
RIBBON_KNOT = (392, 182, 10, 10, 0.0, 0.0, "gloss")
# 끈: (너비 px, [(px, py, 머리에서 뜬 거리 m)])
RIBBON_TAILS = [(20, [(388, 192, 0.008), (386, 260, 0.006), (388, 340, 0.008), (392, 440, 0.012)]),
                (16, [(398, 192, 0.010), (430, 250, 0.012), (465, 320, 0.010), (497, 388, 0.014)])]
# 땋은 옆머리(구슬): (px, py, 반길이, 반폭, 각도)
BRAID_BEADS = [(300, 177, 14, 9, 60.0), (322, 171, 14, 9, 120.0), (344, 172, 14, 9, 60.0), (366, 176, 13, 9, 120.0)]
RIBBON_OFF = 0.004                      # 리본이 머리카락 겉면에서 뜬 거리(m)
RIBBON_THICK = 0.008                    # 고리의 볼록한 두께(m)
TAIL_THICK = 0.003
TRACE_EPS = 0.7                         # 귀 윤곽 단순화(px)

# ---- 아틀라스 배치
AT = 2048
SSAA = 2
FACE_PAGE = dict(x0=100.0, y0=50.0, scale=2.4, ax=860, ay=1010)
EYE_PAGE = {"standin_eye_r": (1480, 1010), "standin_eye_l": (1680, 1010)}
EYE_PAGE_SCALE = 2.0
SWATCH = {"skin": (1260, 1620), "mouth": (1320, 1620), "tongue": (1380, 1620), "deep": (1260, 1680),
          "ink": (1320, 1680), "shade": (1380, 1680), "light": (1260, 1740), "ribbon": (1320, 1740),
          "gloss": (1380, 1740), "wing": (1260, 1800), "teeth": (1320, 1800)}
UNDER = dict(inset=0.018, z=[ZS + z for z in (0.150, 0.100, 0.050, 0.000, -0.050, -0.100, -0.160, -0.220, -0.300,
                                               -0.372)],
             high=(12.0, 168.0), low=(-10.0, 190.0), low_below=-0.010, seg=12)   # 속머리(목덜미 가림막). 귀 높이에서는 귀 뒤(12도)부터
SKULL = dict(c=(0.0, 0.050, 0.050), r=(0.108, 0.120, 0.130), seg=12, rings=7)    # 머리통(가닥 사이로 반대편이 비치지 않게)


# ================================================================== 도우미
def interp(table, t, col=1):
    xs = [r[0] for r in table]
    return float(np.interp(t, xs, [r[col] for r in table]))


def auv(x, y):
    return (x / AT, 1.0 - y / AT)


def swatch_uv(name):
    x, y = SWATCH[name]
    return auv(x + 20, y + 20)


def p2w(spec, view, px, py, depth=0.0):
    p = np.array(partlib.px_to_world(spec, px, py, depth, view), float)
    p[2] += DZ[view]
    return p


def w2p(spec, view, p):
    return partlib.world_to_px(spec, p[0], p[1], p[2] - DZ[view], view)


def smooth01(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


class Page:
    """기준 그림의 한 상자를 아틀라스의 한 자리에 놓는다."""

    def __init__(self, view, box, scale, at):
        self.view, self.box, self.scale, self.at = view, box, scale, at
        self.w = int(math.ceil((box[2] - box[0]) * scale))
        self.h = int(math.ceil((box[3] - box[1]) * scale))

    def uv(self, px, py):
        x0, y0, x1, y1 = self.box
        px = min(max(px, x0 + 0.6), x1 - 0.6)
        py = min(max(py, y0 + 0.6), y1 - 0.6)
        return auv(self.at[0] + (px - x0) * self.scale, self.at[1] + (py - y0) * self.scale)


PAGES = {"ear": Page("side", (278, 272, 338, 378), 2.0, (1480, 1140))}


def strand_uv(var, u, v):
    return auv(var * STRAND_BW + 4 + min(1.0, max(0.0, u)) * (STRAND_BW - 8), 4 + min(1.0, max(0.0, v)) * (STRAND_BH - 8))


class Mesh:
    """정점은 붙이고(같은 자리 = 같은 정점) UV 는 면의 꼭짓점마다 따로 둔다."""

    def __init__(self):
        self.v, self.f, self.fuv, self.key = [], [], [], {}

    def vid(self, p):
        k = (round(float(p[0]), 5), round(float(p[1]), 5), round(float(p[2]), 5))
        if k not in self.key:
            self.key[k] = len(self.v)
            self.v.append(k)
        return self.key[k]

    def face(self, pts, uvs):
        ids = [self.vid(p) for p in pts]
        keep = [i for i in range(len(ids)) if ids[i] != ids[i - 1]]
        if len(keep) < 3:
            return
        self.f.append([ids[i] for i in keep])
        self.fuv.append([uvs[i] for i in keep])


def make_object(name, m, mat):
    import bpy
    ob = partlib.new_mesh_object(name, m.v, m.f, mat)
    me = ob.data
    layer = me.uv_layers.new(name="UVMap")
    for poly, uvs in zip(me.polygons, m.fuv):
        for li, uv in zip(poly.loop_indices, uvs):
            layer.data[li].uv = uv
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    ob.select_set(False)
    return ob


# ================================================================== 머리카락 통
class Hull:
    def __init__(self, spec):
        def table(view, rows, col):
            zs = [p2w(spec, view, 0, r[0])[2] for r in rows]
            vals = [p2w(spec, view, r[col], r[0]) for r in rows]
            return np.array(zs[::-1]), vals[::-1]

        z, v = table("side", SIDE_FRONT, 1)
        self.zf, self.yf = z, np.array([p[1] for p in v])
        z, v = table("side", SIDE_BACK, 1)
        self.zb, self.yb = z, np.array([p[1] for p in v])
        z, v = table("side", SIDE_LOCK_FRONT, 1)
        self.zl, self.yl = z, np.array([p[1] for p in v])
        mpp = partlib.get_view(spec, "front")["m_per_px"]
        self.zx = np.array([p2w(spec, "front", 0, r[0])[2] for r in FRONT_HALF_W][::-1])
        self.hw = np.array([r[1] * mpp for r in FRONT_HALF_W][::-1])
        self.zx_top = float(self.zx[-1])                      # 정면 그림 위 끝의 높이
        self.z0 = p2w(spec, "side", 0, 0)[2]                  # 옆 그림 위 끝의 높이

    def radii(self, z, bang):
        kx = 1.0 if z <= self.zx_top else math.sqrt(max(0.0, 1 - ((z - self.zx_top) / (Z_TOP - self.zx_top)) ** 2))
        rx = float(np.interp(min(z, self.zx_top), self.zx, self.hw)) * kx
        zz = min(z, self.z0)
        k = 1.0 if z <= self.z0 else math.sqrt(max(0.0, 1 - ((z - self.z0) / (Z_TOP - self.z0)) ** 2))
        ryb = np.interp(zz, self.zb, self.yb) - CY
        ryf = CY - np.interp(zz, self.zf, self.yf)
        if not bang:
            ryl = (CY - np.interp(zz, self.zl, self.yl)) / math.sin(math.radians(-LOCK_EDGE_DEG))
            ryf = ryf + (ryl - ryf) * smooth01((LOCK_Z - 0.04 - z) / 0.04)
        return 0.0, rx, ryf * k, ryb * k

    def point(self, th, z, bang=False, inset=0.0, mirror=False):
        cx, rx, ryf, ryb = self.radii(z, bang)
        c, s = math.cos(math.radians(th)), math.sin(math.radians(th))
        if not bang and th < 0:      # 귀 앞 옆머리는 볼 쪽으로 붙는다
            rx = rx + (min(rx, RXF) - rx) * smooth01((LOCK_Z - z) / 0.06) * min(1.0, -th / 12.0)
        x = (rx - inset) * c
        y = CY + ((ryb if s >= 0 else ryf) - inset) * s
        return np.array([cx + (-x if mirror else x), y, z])

    def side_x(self, y, z):
        """옆에서 본 (y, z) 자리의 통 겉면 가로 위치(+X 쪽)."""
        cx, rx, ryf, ryb = self.radii(z, False)
        s = (y - CY) / max(ryb if y >= CY else ryf, 1e-6)
        return cx + rx * math.sqrt(max(0.05, 1 - s * s))

    def theta_of_x(self, x_m, z):
        """정면에서 본 가로 위치가 앞쪽 겉면의 어느 각도인지."""
        rx = self.radii(z, True)[1]
        return -math.degrees(math.acos(min(1.0, max(-1.0, x_m / rx))))


def out_face(m, pts, uvs, center):
    """겉면 한 장을 바깥을 보게 돌려 넣는다."""
    a = pts[0]
    n = np.cross(pts[1] - a, pts[2] - a)
    if len(pts) == 4 and np.linalg.norm(n) < 1e-12:
        n = np.cross(pts[2] - a, pts[3] - a)
    out = np.mean(pts, 0) - center
    out[2] = 0.0
    if n @ out < 0:
        pts, uvs = pts[::-1], uvs[::-1]
    m.face(pts, uvs)


def build_strip(spec, m, hull, th_a, th_b, z_end, taper, tip_th, bang, mirror, var, vlen, nu=3, gap=False):
    """각도 구간 [th_a, th_b] 의 가닥 하나. 닫힌 초승달 단면, 끝은 tip_th 각도로 모인다."""
    zs = [z for z in RING_Z if z > z_end + taper * 1.05] + [z_end + taper * f for f in TIP_ROWS]
    deep = swatch_uv("deep")
    mid_th, half = (th_a + th_b) / 2, (th_b - th_a) / 2
    outer, inner, vs = [], [], []
    for z in zs:
        w = min(1.0, max(0.0, (z - z_end) / taper)) ** 0.6
        g = 1.0 - (1.0 - BACK_GAP) * smooth01((BACK_GAP_Z + 0.05 - z) / 0.10) if gap else 1.0
        a, b = tip_th + (mid_th - half * g - tip_th) * w, tip_th + (mid_th + half * g - tip_th) * w
        thick = (THICK_TOP + (THICK_HANG - THICK_TOP) * smooth01((LOCK_Z - z) / 0.08)) * min(1.0, w * 1.5)
        if z > hull.z0:
            thick *= 0.3
        ths = [a + (b - a) * j / nu for j in range(nu + 1)]
        o = [hull.point(t, z, bang, -BULGE * math.sin(math.pi * j / nu) * w, mirror) for j, t in enumerate(ths)]
        i = [o[0]] + [hull.point(t, z, bang, thick * math.sin(math.pi * j / nu), mirror)
                      for j, t in enumerate(ths) if 0 < j < nu] + [o[nu]]
        outer.append(o)
        inner.append(i)
        vs.append((Z_TOP - z) / vlen)
    us = [(1 - j / nu) if mirror else j / nu for j in range(nu + 1)]
    center = np.array([0.0, CY, 0.0])
    apex = np.array([0.0, CY, Z_TOP])
    tip = hull.point(tip_th, z_end, bang, 0.0, mirror)
    suv = lambda j, v: strand_uv(var, us[j], v)
    for j in range(nu):
        out_face(m, [apex, outer[0][j], outer[0][j + 1]], [strand_uv(var, 0.5, 0.0), suv(j, vs[0]), suv(j + 1, vs[0])],
                 center)
    for r in range(len(zs) - 1):
        for j in range(nu):
            out_face(m, [outer[r][j], outer[r][j + 1], outer[r + 1][j + 1], outer[r + 1][j]],
                     [suv(j, vs[r]), suv(j + 1, vs[r]), suv(j + 1, vs[r + 1]), suv(j, vs[r + 1])], center)
            m.face([inner[r][j], inner[r + 1][j], inner[r + 1][j + 1], inner[r][j + 1]], [deep] * 4)
    for j in range(nu):
        out_face(m, [outer[-1][j], outer[-1][j + 1], tip], [suv(j, vs[-1]), suv(j + 1, vs[-1]), strand_uv(var, 0.5, 1.0)],
                 center)
        m.face([inner[-1][j + 1], inner[-1][j], tip], [deep] * 3)


def build_under(m, hull):
    """속머리: 통 안쪽에 한 겹 더 둔 어두운 면. 귀 뒤·목 옆 틈으로 반대편이 비쳐 보이지 않게 한다."""
    u = UNDER
    deep = swatch_uv("deep")
    rows = []
    for z in u["z"]:
        a, b = u["low"] if z < u["low_below"] else u["high"]
        rows.append([hull.point(a + (b - a) * i / u["seg"], z, False, u["inset"]) for i in range(u["seg"] + 1)])
    for r0, r1 in zip(rows[:-1], rows[1:]):
        for i in range(u["seg"]):
            m.face([r0[i], r0[i + 1], r1[i + 1], r1[i]], [deep] * 4)


def build_skull(m):
    k = SKULL
    deep = swatch_uv("deep")
    c, r = np.array(k["c"]), np.array(k["r"])
    pt = lambda i, j: c + r * np.array([math.sin(math.pi * j / k["rings"]) * math.cos(2 * math.pi * i / k["seg"]),
                                        math.sin(math.pi * j / k["rings"]) * math.sin(2 * math.pi * i / k["seg"]),
                                        math.cos(math.pi * j / k["rings"])])
    for j in range(k["rings"]):
        for i in range(k["seg"]):
            m.face([pt(i, j), pt(i + 1, j), pt(i + 1, j + 1), pt(i, j + 1)], [deep] * 4)


def build_fly(spec, m, view, depth, var, pts):
    """삐친 가닥: 납작한 마름모 단면 쐐기. 가닥 띠 무늬를 그대로 쓴다."""
    f = np.array(partlib.view_axes(partlib.get_view(spec, view))[1])
    pts = np.array(pts, float)
    rings = []
    for k, (px, py, w) in enumerate(pts):
        a, b = pts[max(k - 1, 0)], pts[min(k + 1, len(pts) - 1)]
        t = np.array([b[0] - a[0], b[1] - a[1]])
        t /= max(np.linalg.norm(t), 1e-9)
        nx, ny = -t[1] * w / 2, t[0] * w / 2
        c = p2w(spec, view, px, py, depth)
        hw = np.linalg.norm(p2w(spec, view, px + nx, py + ny, depth) - c) * FLY_FLAT
        rings.append([p2w(spec, view, px - nx, py - ny, depth), c - f * hw, p2w(spec, view, px + nx, py + ny, depth),
                      c + f * hw])
    us = (0.0, 0.5, 1.0, 0.5)
    n = len(rings)
    for k in range(n - 1):
        v0, v1 = 0.55 + 0.45 * k / (n - 1), 0.55 + 0.45 * (k + 1) / (n - 1)
        for j in range(4):
            j2 = (j + 1) % 4
            m.face([rings[k][j], rings[k][j2], rings[k + 1][j2], rings[k + 1][j]],
                   [strand_uv(var, us[j], v0), strand_uv(var, us[j2], v0), strand_uv(var, us[j2], v1),
                    strand_uv(var, us[j], v1)])


# ================================================================== 기준 그림에서 재기 (귀 하나만)
def top_components(mask, n, min_area):
    from scipy import ndimage as ndi
    lab, k = ndi.label(mask, structure=np.ones((3, 3)))     # 대각선으로 닿은 것도 한 덩어리
    if k == 0:
        return []
    sizes = ndi.sum(mask, lab, np.arange(1, k + 1))
    return [lab == (i + 1) for i in np.argsort(-sizes)[:n] if sizes[i] >= min_area]


def measure(spec):
    ref = partlib.load_ref(spec, "side")
    ink, mid, _ = partlib.class_masks(ref)
    h, w = ink.shape
    yy, xx = np.mgrid[0:h, 0:w]
    ear = ((xx - EAR["px"]) / (EAR["rx"] + 2)) ** 2 + ((yy - EAR["py"]) / (EAR["ry"] + 2)) ** 2 < 1
    return {"side": dict(ink=ink, dark=ink | mid), "ear_zone": ear}


# ================================================================== 텍스처
def paint_component(canvas, comp, color, page):
    """마스크 한 덩어리의 윤곽(구멍 포함, 짝홀 채움)을 따서 한 가지 색으로 칠한다."""
    from PIL import Image, ImageChops, ImageDraw
    ys, xs = np.nonzero(comp)
    if len(xs) == 0:
        return
    bx0, bx1, by0, by1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    k = page.scale * SSAA
    size = (int(math.ceil((bx1 - bx0 + 2) * k)), int(math.ceil((by1 - by0 + 2) * k)))
    acc = Image.new("1", size, 0)
    for c in partlib.contours_of(comp[by0:by1, bx0:bx1], 2, TRACE_EPS):
        tmp = Image.new("1", size, 0)
        ImageDraw.Draw(tmp).polygon([((x + 1.5) * k, (y + 1.5) * k) for x, y in c], fill=1)
        acc = ImageChops.logical_xor(acc, tmp)
    ox = int(round((bx0 - 1 - page.box[0]) * k))
    oy = int(round((by0 - 1 - page.box[1]) * k))
    canvas.paste(tuple(color), (ox, oy), acc)


def new_canvas(page, color):
    from PIL import Image
    return Image.new("RGB", (page.w * SSAA, page.h * SSAA), tuple(color))


def paint_ear_page(M):
    page = PAGES["ear"]
    canvas = new_canvas(page, C_SKIN)
    zone = M["ear_zone"]
    for comp in top_components(M["side"]["dark"] & zone, 2, 10):
        paint_component(canvas, comp, C_SKIN_SHADE, page)
    for comp in top_components(M["side"]["ink"] & zone, 2, 6):
        paint_component(canvas, comp, C_INK, page)
    return canvas


def draw_strand(var):
    """가닥 띠 무늬 한 장(가로 = 가닥의 폭, 세로 = 뿌리→아래). 전부 STRAND_VARIANTS 의 수치로 그린다."""
    sm = lambda t: np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1))
    u = np.clip((np.arange(STRAND_BW) - 4) / (STRAND_BW - 8), 0, 1)[None, :]
    v = np.clip((np.arange(STRAND_BH) - 4) / (STRAND_BH - 8), 0, 1)[:, None]
    light, mid, ink = (np.array(c, float) for c in (C_HAIR_LIGHT, C_HAIR_MID, C_HAIR_INK))
    img = np.ones((STRAND_BH, STRAND_BW, 3)) * light
    side, wd, va = var["shade"]
    # 옅은 그늘: 짙은 그늘 띠의 반대쪽(없으면 오른쪽) 가장자리에서 번져 들어온다
    ts = sm((((SOFT_W - u) if side == "R" else (u - (1 - SOFT_W))) / SOFT_EDGE) + 0.5)
    img = img + (np.array(C_HAIR_SOFT, float) - img) * np.broadcast_to(ts, img.shape[:2])[..., None]
    if side:
        t = sm(((u - (1 - wd)) if side == "R" else (wd - u)) / 0.06 + 0.5) * sm((v - va) / 0.2)
        img = img + (mid - img) * t[..., None]
    for ug, hw, va, vb, key in var["lines"]:
        amp = sm((v - va) / 0.08) * sm((vb - v) / 0.08)
        img[np.broadcast_to(np.abs(u - ug) < hw * amp, img.shape[:2])] = mid if key == "mid" else ink
    return img.astype(np.uint8)


def draw_face_page():
    from PIL import Image, ImageDraw, ImageFilter
    fp = FACE_PAGE
    S = fp["scale"]
    fx = lambda px: (px - fp["x0"]) * S
    fy = lambda py: (py - fp["y0"]) * S
    face = Image.new("RGB", (600, 580), C_SKIN)
    shade = Image.new("L", face.size, 0)
    ds = ImageDraw.Draw(shade)
    for cx, cy, rx, ry in FACE_SHADES:
        ds.ellipse([fx(cx - rx), fy(cy - ry), fx(cx + rx), fy(cy + ry)], fill=255)
    shade = shade.filter(ImageFilter.GaussianBlur(5))
    face.paste(Image.new("RGB", face.size, C_SKIN_SHADE), (0, 0), shade)
    df = ImageDraw.Draw(face)
    left = [(fx(FACE_CX - interp(FACE_HALF_W, py) + 1.0), fy(py - 0.6)) for py in np.arange(185, CHIN_PY + 0.1, 2)]
    right = [(fx(FACE_CX + interp(FACE_HALF_W, py) - 1.0), fy(py - 0.6)) for py in np.arange(185, CHIN_PY + 0.1, 2)]
    df.line(left + right[::-1], fill=C_INK, width=int(round(1.8 * S)), joint="curve")
    n = NOSE
    df.ellipse([fx(n["px"] - 3.5), fy(n["py"] - 9), fx(n["px"] + 3.5), fy(n["py"] - 3)], fill=C_SKIN_SHADE)
    df.ellipse([fx(n["px"] - 1.3), fy(n["py"] - 1.6), fx(n["px"] + 1.3), fy(n["py"] + 1.6)], fill=C_INK)
    for e in EYES:
        box = [fx(e["cx"] - e["rx"]), fy(e["cy"] - e["ry"]), fx(e["cx"] + e["rx"]), fy(e["cy"] + e["ry"])]
        df.arc(box, 180, 360, fill=C_INK, width=int(round(5.5 * S)))
        df.arc(box, 0, 180, fill=C_IRIS_RING, width=int(round(1.4 * S)))
        crease = [box[0] + 6 * S, box[1] - 7 * S, box[2] - 6 * S, box[3] - 7 * S]
        df.arc(crease, 200, 340, fill=C_IRIS_RING, width=int(round(1.0 * S)))
    mo = MOUTH
    df.line([(fx(mo["cx"] - mo["half_w"]), fy(mo["cy"] + 0.4)), (fx(mo["cx"] - 3), fy(mo["cy"] + 1.0))], fill=C_INK,
            width=int(round(1.3 * S)))
    df.line([(fx(mo["cx"] + 3), fy(mo["cy"] + 0.2)), (fx(mo["cx"] + mo["half_w"]), fy(mo["cy"] - 0.4))], fill=C_INK,
            width=int(round(1.3 * S)))
    # 아랫입술 밑 짧은 그늘 선(입을 벌려도 따라 내려간다)
    df.line([(fx(mo["cx"] - 4), fy(mo["cy"] + 5.5)), (fx(mo["cx"] + 4), fy(mo["cy"] + 5.5))], fill=C_SKIN_SHADE,
            width=int(round(1.2 * S)))
    return face


def draw_atlas(M):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (AT, AT), C_HAIR_LIGHT)
    d = ImageDraw.Draw(im)
    for k, var in enumerate(STRAND_VARIANTS):
        im.paste(Image.fromarray(draw_strand(var)), (k * STRAND_BW, 0))
    pg = PAGES["ear"]
    im.paste(paint_ear_page(M).resize((pg.w, pg.h), Image.LANCZOS), pg.at)
    im.paste(draw_face_page(), (FACE_PAGE["ax"], FACE_PAGE["ay"]))
    for name, col in (("skin", C_SKIN), ("mouth", C_MOUTH_DARK), ("tongue", C_TONGUE), ("deep", C_HAIR_DEEP),
                      ("ink", C_HAIR_INK), ("shade", C_SKIN_SHADE), ("light", C_HAIR_LIGHT), ("ribbon", C_RIBBON),
                      ("gloss", C_RIBBON_GLOSS), ("wing", C_WING), ("teeth", C_TEETH)):
        x, y = SWATCH[name]
        d.rectangle([x, y, x + 40, y + 40], fill=col)
    # 임시 눈: 반쯤 감긴 눈(눈동자 위 1/3 이 눈꺼풀 그늘에 가린다)
    for e in EYES:
        ox, oy = EYE_PAGE[e["name"]]
        es = EYE_PAGE_SCALE
        ex = lambda px: ox + (px - (e["cx"] - e["rx"] - 4)) * es
        ey = lambda py: oy + (py - (e["cy"] - e["ry"] - 4)) * es
        d.rectangle([ox, oy, ox + 180, oy + 110], fill=C_SCLERA)
        ix, iy, irx, iry = e["iris"]
        d.ellipse([ex(ix - irx), ey(iy - iry), ex(ix + irx), ey(iy + iry)], fill=C_IRIS_RING)
        d.ellipse([ex(ix - irx + 2), ey(iy - iry + 2), ex(ix + irx - 2), ey(iy + iry - 2)], fill=C_IRIS)
        d.ellipse([ex(ix - irx + 2), ey(iy - iry + 2), ex(ix + irx - 2), ey(iy - 3)], fill=C_IRIS_RING)
        d.ellipse([ex(ix - 4), ey(iy - 6), ex(ix + 4), ey(iy + 6)], fill=C_PUPIL)
        d.rectangle([ox, oy, ox + 180, ey(e["cy"] - e["ry"] * 0.60)], fill=C_EYE_SHADE)
        d.rectangle([ox, oy, ox + 180, ey(e["cy"] - e["ry"] * 0.82)], fill=C_INK)
        d.ellipse([ex(ix + 4), ey(iy - 5), ex(ix + 8), ey(iy - 1)], fill=(255, 255, 255))
    return np.dstack([np.asarray(im), np.full((AT, AT), 255, np.uint8)])


# ================================================================== 얼굴
G = {}


def prepare_face(spec):
    """옆 그림에서 잰 옆얼굴 윤곽을 정면 그림의 py 와 깊이 y(m)로 옮긴다."""
    for key, rows in (("full", FACE_PROFILE_SIDE), ("base", FACE_PROFILE_BASE)):
        out = []
        for ps, px in rows:
            w = p2w(spec, "side", px, ps)
            out.append((w2p(spec, "front", (0.0, 0.0, w[2]))[1], w[1]))
        G[key] = out


def fw(spec, px, py, depth):
    return tuple(p2w(spec, "front", px, py, depth))


def face_half_w(py):
    return interp(FACE_HALF_W, py)


def face_depth(px, py):
    """정면 픽셀에서 얼굴 곡면의 깊이 y(m)."""
    yc = interp(G["base"], py)
    ye = interp(FACE_EDGE_Y, py)
    r = min(1.0, abs(px - FACE_CX) / max(face_half_w(py), 1e-6))
    bump = (interp(G["base"], py) - interp(G["full"], py)) * math.exp(-((px - NOSE["px"]) / NOSE["rx"]) ** 2)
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
    pts = []
    for py in np.arange(FACE_TOP_PY, CHIN_PY + 0.01, 3.5):
        hw = face_half_w(py)
        pts += [(FACE_CX - hw, py), (FACE_CX + hw, py)]
    for px in np.arange(FACE_CX - 96, FACE_CX + 97, 8):
        pts.append((px, FACE_TOP_PY))
    for e in EYES:
        for a in np.linspace(0, 2 * math.pi, 36, endpoint=False):
            pts.append((e["cx"] + e["rx"] * math.cos(a), e["cy"] + e["ry"] * math.sin(a)))
    lip_up, lip_lo = [], []
    for px in np.linspace(mo["cx"] - mo["half_w"], mo["cx"] + mo["half_w"], 13):
        hh = mouth_half_h(px)
        if hh < 1e-6:
            pts.append((px, mo["cy"]))
        else:
            lip_up.append(len(pts)); pts.append((px, mo["cy"] - hh))
            lip_lo.append(len(pts)); pts.append((px, mo["cy"] + hh))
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
    verts = [fw(spec, px, py, face_depth(px, py)) for px, py in P]
    uvs = [auv(fp["ax"] + (px - fp["x0"]) * fp["scale"], fp["ay"] + (py - fp["y0"]) * fp["scale"]) for px, py in P]
    faces = []
    for a, b, c in keep:       # 법선이 앞(-Y)을 보게
        pa, pb, pc = np.array(verts[a]), np.array(verts[b]), np.array(verts[c])
        faces.append((a, b, c) if np.cross(pb - pa, pc - pa)[1] < 0 else (a, c, b))
    # 뒤를 막는 면 - 옆에서 속이 들여다보이지 않게
    sk = swatch_uv("skin")
    rows = []
    for py in np.arange(FACE_TOP_PY, CHIN_PY + 0.01, 14.0):
        hw = face_half_w(py)
        ye = interp(FACE_EDGE_Y, py) + 0.0008
        i0 = len(verts)
        verts.append(fw(spec, FACE_CX - hw, py, ye))
        verts.append(fw(spec, FACE_CX + hw, py, ye))
        uvs += [sk, sk]
        rows.append(i0)
    for a, b in zip(rows[:-1], rows[1:]):
        faces.append((a, b, b + 1, a + 1))
    # 귀(양쪽): 옆 그림에서 잰 자리의 볼록한 타원판. 무늬는 옆 그림 좌표로 투영한다.
    e = EAR
    pg = PAGES["ear"]
    c0 = p2w(spec, "side", e["px"], e["py"])
    hw_m = np.linalg.norm(p2w(spec, "side", e["px"] + e["rx"], e["py"]) - c0)
    hh_m = np.linalg.norm(p2w(spec, "side", e["px"], e["py"] + e["ry"]) - c0)
    for sx in (1, -1):
        c = np.array([sx * e["x"], c0[1], c0[2]])
        ax = np.array([sx * 0.26, 0.966, 0.0])          # 귀판의 가로축(뒤쪽으로 15도 벌어짐)
        nrm = np.array([sx * 0.966, -0.26, 0.0])
        euv = lambda p: pg.uv(*w2p(spec, "side", p))
        ci = len(verts)
        p = c + nrm * 0.006
        verts.append(tuple(p)); uvs.append(euv(p))
        ring = []
        for a in np.linspace(0, 2 * math.pi, 14, endpoint=False):
            p = c + ax * hw_m / 0.966 * math.cos(a) + np.array([0, 0, 1.0]) * hh_m * math.sin(a)
            ring.append(len(verts))
            verts.append(tuple(p)); uvs.append(euv(p))
        for k in range(14):
            faces.append((ci, ring[k], ring[(k + 1) % 14]))
        bi = len(verts)
        verts.append(tuple(c - nrm * 0.014)); uvs.append(sk)
        for k in range(14):
            faces.append((bi, ring[(k + 1) % 14], ring[k]))
    ob = partlib.new_mesh_object("head_face", verts, faces, mat, uvs)
    # 입 벌리기(aa): 입 아래쪽 정점만 아래로 내린다
    ob.shape_key_add(name="Basis")
    key = ob.shape_key_add(name="aa")
    mpp = partlib.get_view(spec, "front")["m_per_px"]
    lo = set(lip_lo)
    for i, (px, py) in enumerate(P):
        if not (i in lo or py > mo["cy"] + 1e-6):
            continue
        t = (px - mo["cx"]) / mo["half_w"]
        dz = mo["open_px"] * max(0.0, 1 - t * t) ** 0.6 * math.exp(-((py - mo["cy"]) / mo["fall_px"]) ** 2)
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
        verts.append(fw(spec, cx, cy, face_depth(cx, cy) + back)); uvs.append(uv)
        ring = []
        for a in np.linspace(0, 2 * math.pi, 16, endpoint=False):
            px, py = cx + rx * math.cos(a), cy + ry * math.sin(a)
            ring.append(len(verts))
            verts.append(fw(spec, px, py, max(face_depth(px, py), face_depth(cx, cy)) + back + 0.0015)); uvs.append(uv)
        for k in range(16):
            faces.append((c, ring[(k + 1) % 16], ring[k]))

    disc(mo["cx"], mo["cy"] + 5.5, mo["half_w"] + 4, 12.5, 0.0035, swatch_uv("mouth"))
    disc(mo["cx"], mo["cy"] + 13.0, 7.0, 4.2, 0.0028, swatch_uv("tongue"))
    disc(mo["cx"], mo["cy"] + 2.2, mo["half_w"] - 2.0, 2.6, 0.0020, swatch_uv("teeth"))      # 윗니 흰 띠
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
                verts.append(fw(spec, px, py, face_depth(px, py) + 0.003))
                uvs.append(auv(ox + (px - x0) * EYE_PAGE_SCALE, oy + (py - y0) * EYE_PAGE_SCALE))
        for j in range(ny):
            for i in range(nx):
                a = j * (nx + 1) + i
                faces.append((a, a + 1, a + nx + 2, a + nx + 1))
        partlib.new_mesh_object(e["name"], verts, faces, mat, uvs)


def build_standin_neck(mat):
    n = NECK
    sk, sh = swatch_uv("skin"), swatch_uv("shade")
    verts, faces, uvs = [], [], []
    seg = 12
    for z, y in ((n["z0"], n["y0"]), ((n["z0"] + n["z1"]) / 2, (n["y0"] + n["y1"]) / 2), (n["z1"], n["y1"])):
        for i in range(seg):
            a = 2 * math.pi * i / seg
            verts.append((n["rx"] * math.cos(a), y + n["ry"] * math.sin(a), z))
            uvs.append(sh if z == n["z0"] else sk)        # 턱 밑은 그늘
    for r in range(2):
        for i in range(seg):
            a, b = r * seg + i, r * seg + (i + 1) % seg
            faces.append((a, b, b + seg, a + seg))
    partlib.new_mesh_object("standin_neck", verts, faces, mat, uvs)


# ================================================================== 리본
def ribbon_point(spec, hull, sx, px, py, d):
    """옆 그림 픽셀을 머리카락 겉면에서 d(m) 만큼 뜬 자리로."""
    p = p2w(spec, "side", px, py)
    return np.array([sx * (hull.side_x(p[1], p[2]) + RIBBON_OFF + d), p[1], p[2]])


def build_petal(spec, m, hull, sx, cx, cy, hl, hw, ang, lift, inner, rim="ribbon", thick=RIBBON_THICK, n=12):
    """고리·매듭·구슬: 타원 윤곽의 볼록한 덩어리. 끝(ang 방향)이 lift 만큼 바깥으로 뜬다."""
    a = math.radians(ang)
    dx, dy = math.sin(a), -math.cos(a)
    ex, ey = math.cos(a), math.sin(a)
    rim_uv, in_uv = swatch_uv(rim), swatch_uv(inner)
    rim_pts, in_pts = [], []
    for k in range(n):
        t = 2 * math.pi * k / n
        c, s = math.cos(t), math.sin(t)
        lf = lift * (c + 1) / 2
        rim_pts.append(ribbon_point(spec, hull, sx, cx + c * hl * dx + s * hw * ex, cy + c * hl * dy + s * hw * ey, lf + 0.001))
        in_pts.append(ribbon_point(spec, hull, sx, cx + 0.55 * (c * hl * dx + s * hw * ex),
                                   cy + 0.55 * (c * hl * dy + s * hw * ey), lift * (0.55 * c + 1) / 2 + thick * 0.8))
    top = ribbon_point(spec, hull, sx, cx, cy, lift / 2 + thick)
    bot = ribbon_point(spec, hull, sx, cx, cy, lift / 2)
    for k in range(n):
        k2 = (k + 1) % n
        m.face([top, in_pts[k], in_pts[k2]], [in_uv] * 3)
        m.face([in_pts[k], rim_pts[k], rim_pts[k2], in_pts[k2]], [rim_uv] * 4)
        m.face([bot, rim_pts[k2], rim_pts[k]], [rim_uv] * 3)


def build_tail(spec, m, hull, sx, width, pts):
    """늘어진 끈: 네모 단면의 따로 떨어진 띠."""
    uv = [swatch_uv("ribbon")] * 4
    pts = np.array(pts, float)
    rings = []
    for k, (px, py, d) in enumerate(pts):
        a, b = pts[max(k - 1, 0)], pts[min(k + 1, len(pts) - 1)]
        t = np.array([b[0] - a[0], b[1] - a[1]])
        t /= max(np.linalg.norm(t), 1e-9)
        nx, ny = -t[1] * width / 2, t[0] * width / 2
        rings.append([ribbon_point(spec, hull, sx, px - nx, py - ny, d), ribbon_point(spec, hull, sx, px + nx, py + ny, d),
                      ribbon_point(spec, hull, sx, px + nx, py + ny, d + TAIL_THICK),
                      ribbon_point(spec, hull, sx, px - nx, py - ny, d + TAIL_THICK)])
    for r0, r1 in zip(rings[:-1], rings[1:]):
        for j in range(4):
            j2 = (j + 1) % 4
            m.face([r0[j], r0[j2], r1[j2], r1[j]], uv)
    m.face(rings[0][::-1], uv)
    m.face(rings[-1], uv)


def build_ribbons(spec, m, hull):
    for sx in (1.0, -1.0):
        for cx, cy, hl, hw, ang, lift, inner in RIBBON_LOOPS + [RIBBON_KNOT]:
            build_petal(spec, m, hull, sx, cx, cy, hl, hw, ang, lift, inner)
        for width, pts in RIBBON_TAILS:
            build_tail(spec, m, hull, sx, width, pts)
        for cx, cy, hl, hw, ang in BRAID_BEADS:
            build_petal(spec, m, hull, sx, cx, cy, hl, hw, ang, 0.0, "light", rim="ink", thick=0.007, n=8)


# ================================================================== 조립
def build(spec):
    M = measure(spec)
    prepare_face(spec)
    atlas = partlib.image_from_array(PART, "head_atlas", draw_atlas(M))
    mat = partlib.flat_material("head_mat", image=atlas)

    build_face(spec, mat)
    build_mouth_inner(spec, mat)
    build_standin_eyes(spec, mat)
    build_standin_neck(mat)

    hull = Hull(spec)
    front, back, side_l, side_r, ribbon = Mesh(), Mesh(), Mesh(), Mesh(), Mesh()
    mpp = partlib.get_view(spec, "front")["m_per_px"]
    ox = partlib.get_view(spec, "front")["origin_px"][0]
    z_ref = p2w(spec, "front", 0, 100)[2]
    for xa, xb, tx, tpy, var in BANGS:
        th = [hull.theta_of_x((x - ox) * mpp, z_ref) for x in (xa, xb, tx)]
        build_strip(spec, front, hull, th[0], th[1], p2w(spec, "front", 0, tpy)[2], BANG_TAPER, th[2], True, False, var,
                    V_LEN_BANG, nu=4)
    for _, ta, tb, z_end, taper, tipf, var in SIDE_STRIPS:
        tip = ta + tipf * (tb - ta)
        build_strip(spec, side_l, hull, ta, tb, z_end, taper, tip, False, False, var, V_LEN_SIDE)
        build_strip(spec, side_r, hull, ta, tb, z_end, taper, tip, False, True, var, V_LEN_SIDE)
    n = len(BACK_END_Z)
    b0, b1 = BACK_RANGE
    for k in range(n):
        ta, tb = b0 + (b1 - b0) * k / n, b0 + (b1 - b0) * (k + 1) / n
        build_strip(spec, back, hull, ta, tb, BACK_END_Z[k], BACK_TAPER, ta + BACK_TIP[k] * (tb - ta), False, False,
                    BACK_VAR[k], V_LEN_BACK, gap=True)
    for view, depth, var, pts in FLYS:
        build_fly(spec, front if (view == "side" and pts[0][0] < 200) else back, view, depth, var, pts)
    build_ribbons(spec, ribbon, hull)
    build_under(back, hull)
    build_skull(back)

    make_object("head_hair_front", front, mat)
    make_object("head_hair_back", back, mat)
    make_object("head_hair_side_l", side_l, mat)
    make_object("head_hair_side_r", side_r, mat)
    make_object("head_ribbon", ribbon, mat)
