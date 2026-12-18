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
C_HAIR_DEEP = (190, 181, 185)          # 머리카락 안쪽 면(목 뒤 그늘)
C_WING = (244, 243, 242)
C_MOUTH_DARK = (72, 44, 50)
C_TONGUE = (205, 142, 150)
C_SCLERA = (236, 230, 230)
C_EYE_SHADE = (188, 174, 178)
C_IRIS = (172, 158, 163)
C_IRIS_RING = (112, 102, 108)
C_PUPIL = (78, 68, 76)
C_TEETH = (248, 246, 244)
# 머리카락 색(정면 그림): 밝은 면 중앙값, 그늘 평균, 먹선 평균
C_HAIR_LIGHT = (237, 232, 230)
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
FRONT_HALF_W = [(0, 182), (30, 190), (60, 195), (100, 199), (150, 203), (200, 207), (250, 212), (300, 216),
                (354, 220), (500, 228), (700, 215), (900, 170)]
RXF = 0.150                # 귀 앞 옆머리가 놓이는 가로 반지름(m): 정면 그림에서 옆머리 바깥 끝(px 70, 370 안팎)
LOCK_Z = 0.060 + ZS        # 이 높이 아래에서 옆머리가 볼 쪽(RXF)으로 붙는다
LOCK_EDGE_DEG = -52.0      # 앞머리와 옆머리가 갈리는 각도(0 = 옆, -90 = 정면, 90 = 뒤): 정면 그림의 얼굴 끝 px 100, 346
RING_Z = [ZS + z for z in (0.186, 0.182, 0.176, 0.165, 0.150, 0.130, 0.105, 0.080, 0.055, 0.030, 0.005, -0.020,
                           -0.045, -0.075, -0.105, -0.140, -0.185, -0.240, -0.300, -0.380, -0.460, -0.540, -0.620)]
THICK_TOP, THICK_HANG = 0.004, 0.012    # 가닥 두께(m): 머리에 붙은 곳, 늘어진 곳
BULGE = 0.0015                          # 가닥 가운데가 볼록한 정도(m)
TIP_ROWS = (1.0, 0.75, 0.5, 0.3, 0.14)  # 끝이 뾰족해지는 구간의 고리 위치(끝 쪽으로 촘촘히 = 둥근 곡선)
STRAND_V_LEN = 0.30                     # 가닥 무늬의 세로 길이(m): 정수리에서 이만큼 내려오면 v = 1

# 앞머리 가닥: (뿌리 왼끝 px, 오른끝 px, 끝점 px, 끝점 py, 무늬 번호). 정면 그림에서 잰 값
BANGS = [(100, 135, 112, 172, 0), (135, 165, 142, 128, 1), (165, 205, 197, 186, 0), (205, 250, 246, 188, 2),
         (250, 290, 268, 128, 1), (290, 320, 306, 140, 3), (320, 346, 338, 172, 0)]
BANG_TAPER = 0.060
# 옆머리 가닥: (이름, 시작각, 끝각, 끝 높이 z m, 뾰족해지는 길이 m, 끝이 쏠리는 쪽 0~1, 무늬 번호)
SIDE_STRIPS = [("lock_a", -52.0, -36.0, -0.215, 0.12, 0.3, 0), ("lock_b", -36.0, -22.0, -0.265, 0.12, 0.6, 2),
               ("lock_c", -22.0, -8.0, -0.170, 0.10, 0.5, 1), ("temple", -8.0, 9.0, 0.050, 0.055, 0.35, 3)]
# 뒷머리 가닥(각도 9~171 을 11등분): 끝 높이, 끝이 쏠리는 쪽, 무늬 번호
BACK_RANGE = (9.0, 171.0)
BACK_END_Z = [-0.45, -0.56, -0.64, -0.52, -0.66, -0.58, -0.66, -0.50, -0.63, -0.55, -0.46]
BACK_TIP = [0.2, 0.7, 0.4, 0.6, 0.5, 0.4, 0.6, 0.3, 0.7, 0.4, 0.8]
BACK_VAR = [0, 4, 2, 1, 4, 3, 4, 2, 1, 4, 0]
BACK_GAP_Z, BACK_GAP = -0.200, 0.70     # 이 높이 아래에서 가닥 폭을 각도 구간의 70% 로 줄여 틈을 낸다
BACK_TAPER = 0.14

# 가닥 띠 무늬: 먹선 굵기(가닥 폭에 대한 비율, 왼·오른), 먹선이 시작되는 v, 그늘 띠(쪽, 폭), 결 선 [(u, 반폭, 색)]
STRAND_VARIANTS = [
    dict(ink=(0.07, 0.05), v0=0.28, shade=("R", 0.22), grain=[]),
    dict(ink=(0.06, 0.00), v0=0.22, shade=(None, 0.0), grain=[(0.62, 0.018, "ink")]),
    dict(ink=(0.00, 0.06), v0=0.30, shade=("L", 0.30), grain=[]),
    dict(ink=(0.04, 0.04), v0=0.45, shade=(None, 0.0), grain=[(0.36, 0.02, "mid")]),
    dict(ink=(0.03, 0.00), v0=0.20, shade=("R", 0.12), grain=[(0.45, 0.015, "mid"), (0.70, 0.012, "ink")]),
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
EYES = [dict(cx=148.0, cy=168.0, rx=36.0, ry=21.0, iris=(155.0, 168.0, 17.0, 19.0), name="standin_eye_r"),
        dict(cx=283.0, cy=160.0, rx=39.0, ry=20.0, iris=(280.0, 160.0, 18.0, 19.0), name="standin_eye_l")]
MOUTH = dict(cx=218.5, cy=237.5, half_w=11.0, slit=1.3, open_px=13.0, fall_px=16.0, jaw_px=3.0)
FACE_SHADES = [(150, 150, 46, 22), (283, 140, 44, 16), (318, 140, 16, 62), (140, 196, 14, 8), (215, 120, 40, 18)]
# 귀: 옆 그림에서 잰 중심과 반지름(px), 얼굴 옆에 붙는 가로 위치(m)
EAR = dict(px=307.0, py=325.0, rx=22.0, ry=46.0, x=0.112)
NECK = dict(z0=-0.100, z1=-0.215, y0=0.028, y1=0.045, rx=0.040, ry=0.046)    # 임시 목(standin_neck)

# ---- 리본(옆 그림 픽셀에서 잰 상수). 고리: (중심 px, py, 반길이 px, 반폭 px, 기운 각도(0 = 위, + = 뒤쪽), 끝이 바깥으로 뜨는 m, 안쪽 색)
RIBBON_LOOPS = [(380, 137, 40, 15, -12.0, 0.030, "gloss"), (415, 135, 38, 15, 14.0, 0.030, "gloss"),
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
             span=(12.0, 168.0), seg=12)   # 속머리(목덜미 가림막). 귀 뒤(12도)부터 둘러 귀가 옆에서 보이게 한다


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
        z, v = table("back", BACK_EDGES, 1)
        z2, v2 = table("back", BACK_EDGES, 2)
        self.zx = z
        self.x_hi, self.x_lo = np.array([p[0] for p in v]), np.array([p[0] for p in v2])
        self.z0 = min(p2w(spec, "side", 0, 0)[2], p2w(spec, "back", 0, 0)[2])     # 그림 위 끝의 높이

    def radii(self, z, bang):
        zz = min(z, self.z0)
        k = 1.0 if z <= self.z0 else math.sqrt(max(0.0, 1 - ((z - self.z0) / (Z_TOP - self.z0)) ** 2))
        hi, lo = np.interp(zz, self.zx, self.x_hi), np.interp(zz, self.zx, self.x_lo)
        cx, rx = (hi + lo) / 2, (hi - lo) / 2
        ryb = np.interp(zz, self.zb, self.yb) - CY
        ryf = CY - np.interp(zz, self.zf, self.yf)
        if not bang:
            ryl = (CY - np.interp(zz, self.zl, self.yl)) / math.sin(math.radians(-LOCK_EDGE_DEG))
            ryf = ryf + (ryl - ryf) * smooth01((0.02 - z) / 0.04)
        return cx, rx * k, ryf * k, ryb * k

    def point(self, th, z, bang=False, inset=0.0, mirror=False):
        cx, rx, ryf, ryb = self.radii(z, bang)
        c, s = math.cos(math.radians(th)), math.sin(math.radians(th))
        if not bang and th < 0:
            rx = rx + (max(rx, RXF) - rx) * smooth01((0.06 - z) / 0.06) * min(1.0, -th / 12.0)
        x = (rx - inset) * c
        y = CY + ((ryb if s >= 0 else ryf) - inset) * s
        return np.array([cx + (-x if mirror else x), y, z])

    def side_x(self, y, z):
        """옆에서 본 (y, z) 자리의 통 겉면 가로 위치(+X 쪽)."""
        cx, rx, ryf, ryb = self.radii(z, False)
        s = (y - CY) / (ryb if y >= CY else ryf)
        return cx + rx * math.sqrt(max(0.05, 1 - s * s))


def page_for(n):
    # 옆 그림은 +X 쪽만 그린 것이다. 옆 카메라가 못 보는 -X 쪽 면은 정면·뒤 그림을 넓게 쓴다.
    lim_f, lim_b = (PAGE_FRONT_NY, PAGE_BACK_NY) if n[0] >= 0 else (-PAGE_FAR_NY, PAGE_FAR_NY)
    if n[1] < lim_f:
        return "front"
    if n[1] > lim_b:
        return "back"
    return "side"


def hair_face(spec, m, pts, center, z_cap=None):
    """겉면 한 장: 바깥을 보게 돌리고, 법선이 향하는 각도의 면에 투영한다.
    그림 위로 잘려 나간 정수리(z_cap 위)는 잰 것이 없으므로 밝은 머리색 한 가지로 둔다."""
    if z_cap is not None and min(p[2] for p in pts) >= z_cap - 1e-6:
        m.face(pts if np.cross(pts[1] - pts[0], pts[2] - pts[0])[2] > 0 else pts[::-1], [swatch_uv("light")] * len(pts))
        return
    a, b, c = pts[0], pts[1], pts[2]
    n = np.cross(b - a, c - a)
    if len(pts) == 4 and np.linalg.norm(n) < 1e-12:
        n = np.cross(pts[2] - a, pts[3] - a)
    ctr = np.mean(pts, 0)
    out = ctr - center
    out[2] = 0.0
    if n @ out < 0:
        pts, n = pts[::-1], -n
    ln = np.linalg.norm(n)
    n = n / ln if ln > 0 else np.array([1.0, 0, 0])
    if n[2] > UP_PLAIN:          # 거의 위를 보는 면: 어느 각도의 그림에도 제대로 찍히지 않아 줄무늬로 번진다
        m.face(pts, [swatch_uv("light")] * len(pts))
        return
    pg = PAGES[page_for(n)]
    m.face(pts, [pg.uv(*w2p(spec, pg.view, p)) for p in pts])


def build_strip(spec, m, hull, th_a, th_b, z_end, taper, tipf, bang, mirror, nu=3):
    zs = [z for z in RING_Z if z > z_end + taper * 1.08] + [z_end + taper * f for f in (1.0, 0.6, 0.25)]
    tt = th_a + tipf * (th_b - th_a)
    deep = swatch_uv("deep")
    outer, inner = [], []
    for z in zs:
        w = min(1.0, max(0.0, (z - z_end) / taper)) ** 0.8
        a, b = tt + (th_a - tt) * w, tt + (th_b - tt) * w
        thick = (THICK_TOP + (THICK_HANG - THICK_TOP) * smooth01((0.06 - z) / 0.08)) * min(1.0, w * 1.5)
        if z > hull.z0:
            thick *= 0.3
        ths = [a + (b - a) * j / nu for j in range(nu + 1)]
        o = [hull.point(t, z, bang, -BULGE * math.sin(math.pi * j / nu) * w, mirror) for j, t in enumerate(ths)]
        i = [o[0]] + [hull.point(t, z, bang, thick * math.sin(math.pi * j / nu), mirror)
                      for j, t in enumerate(ths) if 0 < j < nu] + [o[nu]]
        outer.append(o)
        inner.append(i)
    cx = hull.radii(0.0, bang)[0]
    center = np.array([cx, CY, 0.0])
    apex = np.array([hull.radii(hull.z0, bang)[0], CY, Z_TOP])
    tip = hull.point(tt, z_end, bang, 0.0, mirror)
    for j in range(nu):
        hair_face(spec, m, [apex, outer[0][j], outer[0][j + 1]], center, hull.z0)
    for r in range(len(zs) - 1):
        for j in range(nu):
            hair_face(spec, m, [outer[r][j], outer[r][j + 1], outer[r + 1][j + 1], outer[r + 1][j]], center, hull.z0)
            q = [inner[r][j], inner[r + 1][j], inner[r + 1][j + 1], inner[r][j + 1]]
            m.face(q, [deep] * 4)
    for j in range(nu):
        hair_face(spec, m, [outer[-1][j], outer[-1][j + 1], tip], center)
        m.face([inner[-1][j + 1], inner[-1][j], tip], [deep] * 3)


def build_under(m, hull):
    """속머리: 통 안쪽에 한 겹 더 둔 어두운 면. 귀 뒤·목 옆 틈으로 반대편이 비쳐 보이지 않게 한다."""
    u = UNDER
    deep = swatch_uv("deep")
    rows = []
    for z in u["z"]:
        a, b = u["wide"] if z >= u["narrow_below"] else u["narrow"]
        rows.append([hull.point(a + (b - a) * i / u["seg"], z, False, u["inset"]) for i in range(u["seg"] + 1)])
    for r0, r1 in zip(rows[:-1], rows[1:]):
        for i in range(u["seg"]):
            m.face([r0[i], r0[i + 1], r1[i + 1], r1[i]], [deep] * 4)


def build_fly(spec, m, view, depth, pts):
    """가는 잔가닥: 마름모 단면 대롱."""
    ink = swatch_uv("ink")
    f = np.array(partlib.view_axes(partlib.get_view(spec, view))[1])
    pts = np.array(pts, float)
    rings = []
    for k, (px, py, w) in enumerate(pts):
        a, b = pts[max(k - 1, 0)], pts[min(k + 1, len(pts) - 1)]
        t = np.array([b[0] - a[0], b[1] - a[1]])
        t /= max(np.linalg.norm(t), 1e-9)
        nx, ny = -t[1] * w / 2, t[0] * w / 2
        c = p2w(spec, view, px, py, depth)
        hw = np.linalg.norm(p2w(spec, view, px + nx, py + ny, depth) - c)
        hw *= FLY_FLAT                                   # 납작한 단면: 다른 각도에서 굵은 세로 막대로 보이지 않게
        rings.append([p2w(spec, view, px - nx, py - ny, depth), c - f * hw, p2w(spec, view, px + nx, py + ny, depth),
                      c + f * hw])
    for r0, r1 in zip(rings[:-1], rings[1:]):
        for j in range(4):
            m.face([r0[j], r0[(j + 1) % 4], r1[(j + 1) % 4], r1[j]], [ink] * 4)


# ================================================================== 기준 그림에서 재기
def poly_mask(shape, polys):
    from PIL import Image, ImageDraw
    im = Image.new("1", (shape[1], shape[0]), 0)
    d = ImageDraw.Draw(im)
    for p in polys:
        d.polygon([tuple(q) for q in p], fill=1)
    return np.asarray(im, bool)


def top_components(mask, n, min_area):
    from scipy import ndimage as ndi
    lab, k = ndi.label(mask, structure=np.ones((3, 3)))     # 대각선으로 닿은 것도 한 덩어리
    if k == 0:
        return []
    sizes = ndi.sum(mask, lab, np.arange(1, k + 1))
    return [lab == (i + 1) for i in np.argsort(-sizes)[:n] if sizes[i] >= min_area]


def ribbon_blob(ink, box):
    """상자 안의 가장 큰 먹선 덩어리(구멍을 메운 것)."""
    from scipy import ndimage as ndi
    x0, y0, x1, y1 = box
    m = np.zeros(ink.shape, bool)
    m[y0:y1, x0:x1] = ink[y0:y1, x0:x1]
    m = ndi.binary_closing(m, iterations=1)
    comps = top_components(m, 1, 100)
    return ndi.binary_fill_holes(comps[0]) if comps else m


def measure(spec):
    from scipy import ndimage as ndi
    M = {}
    for v in ("front", "side", "back"):
        ref = partlib.load_ref(spec, v)
        ink, mid, _ = partlib.class_masks(ref)
        M[v] = dict(ref=ref, ink=ink, dark=ink | mid)
    M["ribbon_side"] = ribbon_blob(M["side"]["ink"], RIBBON_BOX_SIDE)
    M["ribbon_back_l"] = ribbon_blob(M["back"]["ink"], RIBBON_BOX_BACK_L)
    M["ribbon_back_r"] = ribbon_blob(M["back"]["ink"], RIBBON_BOX_BACK_R)
    for k in ("ribbon_side", "ribbon_back_l", "ribbon_back_r"):
        M[k + "_c"] = partlib.contours_of(M[k], 60, RIBBON_EPS)[0] + 0.5
    h, w = M["side"]["ink"].shape
    yy, xx = np.mgrid[0:h, 0:w]
    ear = ((xx - EAR["px"]) / (EAR["rx"] + 2)) ** 2 + ((yy - EAR["py"]) / (EAR["ry"] + 2)) ** 2 < 1
    M["ear_zone"] = ear
    # 각도별 머리카락 띠(요소) 마스크
    zones = {}
    for v, rows_l, rows_r, not_hair, extra in (
            ("side", SIDE_FRONT, SIDE_BACK, SIDE_NOT_HAIR, ndi.binary_dilation(M["ribbon_side"], iterations=3) | ear),
            ("back", BACK_EDGES, BACK_EDGES, BACK_NOT_HAIR,
             ndi.binary_dilation(M["ribbon_back_l"] | M["ribbon_back_r"], iterations=3)),
            ("front", None, None, FRONT_NOT_HAIR, None)):
        h, w = M[v]["ink"].shape
        yy, xx = np.mgrid[0:h, 0:w]
        if rows_l is None:
            xl, xr = np.zeros(h), np.full(h, float(w))
        else:
            ys = np.arange(h)
            xl = np.interp(ys, [r[0] for r in rows_l], [r[1] for r in rows_l])
            xr = np.interp(ys, [r[0] for r in rows_r], [r[2 if v == "back" else 1] for r in rows_r])
        frac = (xx - xl[:, None]) / np.maximum(xr - xl, 1.0)[:, None]
        ok = ~poly_mask((h, w), not_hair)
        if extra is not None:
            ok &= ~extra
        n = ZONES[v]
        # 양 끝 띠는 표의 끝보다 ZONE_MARGIN 만큼 바깥까지(외곽 먹선이 표의 끝에 걸쳐 있다)
        zones[v] = [ok & (frac >= (k / n if k else -ZONE_MARGIN)) & (frac < ((k + 1) / n if k < n - 1 else 1 + ZONE_MARGIN))
                    for k in range(n)]
    M["zones"] = zones
    return M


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


def poly_px(page, pts):
    k = page.scale * SSAA
    return [((x - page.box[0]) * k, (y - page.box[1]) * k) for x, y in pts]


def paint_hair_page(M, view):
    page = PAGES[view]
    canvas = new_canvas(page, C_HAIR_LIGHT[view])
    for zone in M["zones"][view]:
        for comp in top_components(M[view]["dark"] & zone, N_SHADE, MIN_SHADE_PX):
            paint_component(canvas, comp, C_HAIR_MID[view], page)
    for zone in M["zones"][view]:
        for comp in top_components(M[view]["ink"] & zone, N_INKFACE, MIN_INK_PX):
            paint_component(canvas, comp, C_HAIR_INK[view], page)
    return canvas


def paint_ribbon_page(M, name, view):
    from PIL import ImageDraw
    page = PAGES[name]
    canvas = new_canvas(page, C_RIBBON[view])
    blob = M[name]
    ImageDraw.Draw(canvas).polygon(poly_px(page, M[name + "_c"]), fill=C_RIBBON[view])
    for comp in top_components(blob & ~M[view]["ink"], 4, 8):          # 안감·윤기 면(4개까지)
        col = tuple(int(round(c * 255)) for c in np.median(M[view]["ref"][comp], 0))
        paint_component(canvas, comp, col, page)
    return canvas


def paint_ear_page(M):
    from PIL import ImageDraw
    page = PAGES["ear"]
    canvas = new_canvas(page, C_SKIN)
    zone = M["ear_zone"]
    for comp in top_components(M["side"]["dark"] & zone, 2, 10):
        paint_component(canvas, comp, C_SKIN_SHADE, page)
    for comp in top_components(M["side"]["ink"] & zone, 2, 6):
        paint_component(canvas, comp, C_INK, page)
    return canvas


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
    im = Image.new("RGB", (AT, AT), C_HAIR_LIGHT["side"])
    d = ImageDraw.Draw(im)

    def put(name, canvas):
        pg = PAGES[name]
        im.paste(canvas.resize((pg.w, pg.h), Image.LANCZOS), pg.at)

    for v in ("side", "back", "front"):
        put(v, paint_hair_page(M, v))
    put("ribbon_side", paint_ribbon_page(M, "ribbon_side", "side"))
    put("ribbon_back_l", paint_ribbon_page(M, "ribbon_back_l", "back"))
    put("ribbon_back_r", paint_ribbon_page(M, "ribbon_back_r", "back"))
    put("ear", paint_ear_page(M))
    im.paste(draw_face_page(), (FACE_PAGE["ax"], FACE_PAGE["ay"]))
    for name, col in (("skin", C_SKIN), ("mouth", C_MOUTH_DARK), ("tongue", C_TONGUE), ("deep", C_HAIR_DEEP),
                      ("ink", C_HAIR_INK["side"]), ("shade", C_SKIN_SHADE), ("light", C_HAIR_LIGHT["side"])):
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
        d.rectangle([ox, oy, ox + 180, ey(e["cy"] - e["ry"] * 0.35)], fill=C_EYE_SHADE)
        d.rectangle([ox, oy, ox + 180, ey(e["cy"] - e["ry"] * 0.62)], fill=C_INK)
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
    disc(mo["cx"], mo["cy"] + 11.0, 7.0, 3.8, 0.0028, swatch_uv("tongue"))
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
def build_ribbon_plate(spec, m, M, name, to_world, normal):
    """윤곽 다각형을 두 겹(겉·속)으로 세우고 테두리를 잇는다."""
    from mathutils import Vector
    from mathutils.geometry import tessellate_polygon
    pg = PAGES[name]
    pts = [tuple(p) for p in M[name + "_c"]]
    if np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    front = [to_world(px, py) for px, py in pts]
    back = [p - normal * RIBBON_THICK for p in front]
    uv = [pg.uv(px, py) for px, py in pts]
    for a, b, c in tessellate_polygon([[Vector((px, py, 0)) for px, py in pts]]):
        m.face([front[a], front[b], front[c]], [uv[a], uv[b], uv[c]])
        m.face([back[c], back[b], back[a]], [uv[c], uv[b], uv[a]])
    n = len(pts)
    for i in range(n):
        j = (i + 1) % n
        m.face([front[i], front[j], back[j], back[i]], [uv[i], uv[j], uv[j], uv[i]])


def build_ribbons(spec, m, M, hull):
    for sx in (1.0, -1.0):
        def side_world(px, py, sx=sx):
            p = p2w(spec, "side", px, py)
            return np.array([sx * max(RIBBON_SIDE_X, hull.side_x(p[1], p[2]) + 0.0025), p[1], p[2]])
        build_ribbon_plate(spec, m, M, "ribbon_side", side_world, np.array([sx, 0.0, 0.0]))
    for name in ("ribbon_back_l", "ribbon_back_r"):
        def back_world(px, py):
            p = p2w(spec, "back", px, py)
            return np.array([p[0], RIBBON_BACK_Y, p[2]])
        build_ribbon_plate(spec, m, M, name, back_world, np.array([0.0, 1.0, 0.0]))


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
    # 앞머리: 화면 왼쪽(-X, 각도 -140)부터 오른쪽(-40)까지 7가닥
    nb = len(BANG_END_PY)
    a0, a1 = -180.0 - LOCK_EDGE_DEG, LOCK_EDGE_DEG
    for k in range(nb):
        z_end = p2w(spec, "front", 0, BANG_END_PY[k])[2]
        build_strip(spec, front, hull, a0 + (a1 - a0) * k / nb, a0 + (a1 - a0) * (k + 1) / nb, z_end, 0.028,
                    BANG_TIP[k], True, False)
    for _, ta, tb, z_end, taper, tipf in SIDE_STRIPS:
        build_strip(spec, side_l, hull, ta, tb, z_end, taper, tipf, False, False)
        build_strip(spec, side_r, hull, ta, tb, z_end, taper, tipf, False, True)
    n = len(BACK_END_Z)
    b0, b1 = BACK_RANGE
    for k in range(n):
        build_strip(spec, back, hull, b0 + (b1 - b0) * k / n, b0 + (b1 - b0) * (k + 1) / n, BACK_END_Z[k], 0.12,
                    BACK_TIP[k], False, False)
    for depth, pts in FLY_SIDE:
        build_fly(spec, front if pts[0][0] < 200 else back, "side", depth, pts)
    for depth, pts in FLY_BACK:
        build_fly(spec, back, "back", depth, pts)
    build_ribbons(spec, ribbon, M, hull)
    build_under(back, hull)

    make_object("head_hair_front", front, mat)
    make_object("head_hair_back", back, mat)
    make_object("head_hair_side_l", side_l, mat)
    make_object("head_hair_side_r", side_r, mat)
    make_object("head_ribbon", ribbon, mat)
