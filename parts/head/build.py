"""머리 부위(얼굴 + 머리카락 + 리본) 제작 코드. build(spec) 하나를 내놓는다.

2회차: 1회차의 "눈으로 읽은 가닥 중심선 + 타원체 광선" 방식을 버리고 방법을 바꿨다.

형태
- 머리카락 덩어리 = 높이(z)마다 타원 단면을 쌓은 통. 단면의 앞·뒤 끝은 옆 그림, 좌·우 끝은 뒤 그림의
  외곽(줄마다 잰 왼끝·오른끝 표: SIDE_FRONT, SIDE_BACK, BACK_EDGES)에서 온다.
- 그 통을 각도(theta) 구간으로 잘라 가닥(strip)으로 만든다. 가닥마다 닫힌 초승달 단면, 끝 높이와 뾰족한 끝.
  앞머리 7, 옆머리 한쪽 3(늘어진 2 + 귀 위 짧은 1), 뒷머리 9.
- 얼굴: 정면에서 잰 턱선 반폭 표 + 옆 그림에서 잰 옆얼굴 윤곽(FACE_PROFILE_SIDE)의 높이장 곡면. 눈구멍·입 틈은 진짜 구멍.
- 리본: 옆 그림과 뒤 그림에서 리본 덩어리의 바깥 윤곽을 1개씩 따서 두 판을 직각으로 세운다.

텍스처 (전부 코드가 새로 그린다. 기준 그림 픽셀은 들어가지 않는다)
- 머리카락은 각도별 면(옆·뒤·정면)에 그 각도의 기준 그림 좌표로 투영한다(면의 법선으로 어느 면을 쓸지 정함).
- 기준 그림에서 따는 윤곽은 아래가 전부다(요소당 바깥 1개 + 안쪽 면 4개 이하, RULES 6번).
    요소                         바깥 윤곽                 안쪽 면
    머리 가닥 띠(각도별 면을 N등분) 따지 않음(표의 좌우 끝)   그늘 면 2(밝기<0.87 의 큰 덩어리) + 먹선 면 2(밝기<0.45)
    리본(옆 1, 뒤 왼·오른 1씩)     먹선 덩어리 1(구멍 메움)  안감·윤기 면 4 이하
    귀                           따지 않음(타원 상수)       그늘 면 2 + 먹선 면 2
    얼굴·눈·입                    따지 않음                 따지 않음(전부 상수로 그림)
- 밝기 경계는 채점 도구와 같은 2단(0.45 / 0.87)뿐이다. 색은 기준 그림에서 잰 대표색 상수.

세 기준 그림의 원점 높이가 어긋나 있다(정면이 옆·뒤보다 0.052 m 높다. 코·입·턱으로 확인).
1회차 감사 지적 1번대로 옆·뒤 그림에 맞추고(DZ=0), 정면에서 잰 것은 DZ["front"] 만큼 내려 쓴다.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tools"))
import partlib  # noqa: E402

PART = "head"

# ================================================================== 잰 수치 (상수)
DZ = {"front": -0.052, "side": 0.0, "back": 0.0}   # 각도별 원점 높이 보정(m)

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
# 각도별 머리카락 색: 밝은 면 중앙값, 그늘 평균, 먹선 평균
C_HAIR_LIGHT = {"front": (237, 232, 230), "side": (232, 228, 229), "back": (232, 228, 228)}
C_HAIR_MID = {"front": (196, 187, 189), "side": (204, 198, 200), "back": (200, 193, 196)}
C_HAIR_INK = {"front": (50, 41, 44), "side": (58, 52, 56), "back": (74, 63, 70)}
C_RIBBON = {"side": (51, 45, 50), "back": (76, 62, 72)}

# ---- 머리카락 통(단면 표). 픽셀은 그 각도의 기준 그림 좌표.
CY = 0.020                 # 단면 타원의 중심 깊이 y(m)
Z_TOP = 0.189              # 정수리 높이(m). 옆·뒤 그림 모두 위가 잘려 있어 윤곽의 휨으로 이어 그린 값
# 옆 그림: (py, 앞머리 앞끝 px)
SIDE_FRONT = [(0, 181), (20, 115), (40, 91), (60, 77), (80, 68), (100, 56), (120, 44), (140, 35), (160, 27),
              (180, 20), (200, 14), (240, 12), (280, 20), (320, 26), (360, 40), (400, 55)]
# 옆 그림: (py, 뒤통수·뒷머리 뒤끝 px). 400 아래는 그림 밖이라 기울기로 이어 그린 값
SIDE_BACK = [(0, 408), (20, 451), (40, 472), (60, 494), (80, 509), (100, 522), (120, 533), (140, 543), (160, 553),
             (180, 559), (200, 562), (240, 562), (260, 567), (280, 575), (300, 582), (320, 589), (340, 596),
             (360, 603), (380, 612), (400, 620), (480, 648), (560, 676), (700, 700), (900, 690), (1300, 600)]
# 옆 그림: (py, 귀 앞 옆머리의 앞끝 px)
SIDE_LOCK_FRONT = [(275, 190), (400, 192), (480, 180), (560, 150), (700, 140), (900, 150)]
# 뒤 그림: (py, 왼끝 px, 오른끝 px). 리본·잔가닥·옷을 뺀 머리카락만. 666 아래는 전신 뒷모습 비율로 이어 그린 값
BACK_EDGES = [(0, 170, 351), (20, 142, 375), (40, 125, 398), (60, 109, 413), (80, 100, 425), (100, 96, 430),
              (140, 93, 434), (200, 92, 436), (260, 88, 440), (300, 80, 448), (340, 66, 462), (380, 52, 476),
              (420, 40, 488), (460, 30, 498), (500, 19, 510), (540, 8, 522), (580, 0, 535), (620, -8, 545),
              (666, -15, 553), (800, -10, 548), (1000, 20, 520), (1300, 70, 470)]
RXF = 0.125                # 귀 앞 옆머리가 놓이는 가로 반지름(m): 정면 그림에서 옆머리 안쪽 끝이 볼에 닿는 자리
LOCK_EDGE_DEG = -40.0      # 앞머리와 옆머리가 갈리는 각도(0 = 옆, -90 = 정면, 90 = 뒤)
RING_Z = [0.186, 0.182, 0.176, 0.165, 0.150, 0.130, 0.105, 0.080, 0.055, 0.030, 0.005, -0.020, -0.045, -0.075,
          -0.105, -0.140, -0.185, -0.220, -0.253, -0.320, -0.400, -0.480, -0.560]
THICK_TOP, THICK_HANG = 0.004, 0.012    # 가닥 두께(m): 머리에 붙은 곳, 늘어진 곳
BULGE = 0.0015                          # 가닥 가운데가 볼록한 정도(m)

# 가닥: (이름, 물체, 시작각, 끝각, 끝 높이 z m, 뾰족해지는 길이 m, 끝이 쏠리는 쪽 0~1, 종류)
# 앞머리 끝 높이는 정면 그림에서 잰 끝 py(212,150,182,150,188,135,200)를 옮긴 값
BANG_END_PY = [212, 150, 182, 150, 188, 135, 200]
BANG_TIP = [0.8, 0.3, 0.7, 0.5, 0.6, 0.3, 0.2]
BACK_END_Z = [-0.50, -0.58, -0.62, -0.55, -0.64, -0.57, -0.62, -0.58, -0.50]
BACK_TIP = [0.3, 0.7, 0.4, 0.6, 0.5, 0.4, 0.6, 0.3, 0.7]
BACK_RANGE = (7.0, 173.0)
SIDE_STRIPS = [("side_main_a", -40.0, -26.0, -0.300, 0.10, 0.4), ("side_main_b", -26.0, -12.0, -0.255, 0.09, 0.6),
               ("side_temple", -12.0, 7.0, -0.004, 0.055, 0.35)]

# 잔가닥(가는 대롱): (그 각도에서의 깊이 m, [(px, py, 굵기 px)])
FLY_SIDE = [(-0.03, [(520, 120, 3), (570, 180, 2.5), (600, 210, 2), (618, 222, 1)]),
            (-0.02, [(22, 235, 3), (8, 265, 2), (0, 300, 1)]),
            (0.02, [(15, 320, 3), (4, 345, 2), (0, 362, 1)])]
FLY_BACK = [(-0.10, [(55, 330, 3), (20, 370, 2.5), (2, 420, 2), (8, 455, 1)]),
            (-0.10, [(498, 330, 3), (528, 380, 2.5), (533, 430, 2), (520, 470, 1)]),
            (-0.09, [(505, 360, 2), (540, 385, 1.5), (551, 400, 1)])]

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

# ---- 리본·그림에서 머리카락이 아닌 곳 (픽셀 상자·다각형)
RIBBON_BOX_SIDE = (272, 85, 510, 450)
RIBBON_BOX_BACK_L = (0, 55, 115, 365)        # 뒤 그림 왼쪽 = 캐릭터의 왼쪽(+X)
RIBBON_BOX_BACK_R = (390, 55, 525, 365)
RIBBON_SIDE_X = 0.121                         # 옆 리본 판이 놓이는 가로 위치(m)
RIBBON_BACK_Y = 0.085                         # 뒤 리본 판이 놓이는 깊이(m)
RIBBON_THICK = 0.003
RIBBON_EPS = 1.3                              # 리본 윤곽 단순화(px)
SIDE_NOT_HAIR = [[(0, 400), (55, 390), (95, 300), (118, 292), (190, 292), (197, 400), (185, 480), (160, 530),
                  (148, 561), (0, 561)],
                 [(268, 375), (335, 375), (345, 470), (352, 561), (255, 561), (262, 470)]]
BACK_NOT_HAIR = [[(440, 545), (561, 520), (561, 666), (455, 666)], [(0, 560), (60, 600), (40, 666), (0, 666)]]
FRONT_NOT_HAIR = [[(120, 215), (150, 216), (165, 150), (196, 182), (222, 150), (251, 188), (280, 140), (312, 132),
                   (330, 150), (338, 215), (325, 250), (290, 275), (228, 285), (165, 275), (128, 245)],
                  [(128, 245), (228, 285), (325, 250), (340, 300), (345, 354), (100, 354), (112, 290)],
                  [(345, 0), (422, 0), (422, 250), (385, 250), (350, 110)]]
ZONES = {"side": 10, "back": 9, "front": 12}     # 각도별 면을 나누는 띠 수(= 요소 수)
N_SHADE, N_INKFACE = 2, 2                        # 띠 하나에서 따는 그늘 면·먹선 면 수 (합 4)
MIN_SHADE_PX, MIN_INK_PX = 30, 12
TRACE_EPS = 0.7                                  # 윤곽 단순화(px)

# ---- 아틀라스 배치
AT = 2048
SSAA = 2
FRONT_TOP = -90            # 정면 머리카락 면은 그림 위쪽(잘린 정수리)으로 이만큼 더 둔다
FACE_PAGE = dict(x0=100.0, y0=50.0, scale=2.4, ax=860, ay=1010)
EYE_PAGE = {"standin_eye_r": (1480, 1010), "standin_eye_l": (1680, 1010)}
EYE_PAGE_SCALE = 2.0
SWATCH = {"skin": (1260, 1620), "mouth": (1320, 1620), "tongue": (1380, 1620), "deep": (1260, 1680),
          "ink": (1320, 1680), "shade": (1380, 1680)}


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


PAGES = {
    "side": Page("side", (0, 0, 619, 561), 1.6, (0, 0)),
    "back": Page("back", (0, 0, 561, 666), 1.5, (1000, 0)),
    "front": Page("front", (0, FRONT_TOP, 422, 354), 2.0, (0, 1010)),
    "ribbon_side": Page("side", RIBBON_BOX_SIDE, 1.6, (1650, 1140)),
    "ribbon_back_l": Page("back", RIBBON_BOX_BACK_L, 1.4, (860, 1600)),
    "ribbon_back_r": Page("back", RIBBON_BOX_BACK_R, 1.4, (1040, 1600)),
    "ear": Page("side", (278, 272, 338, 378), 2.0, (1480, 1140)),
}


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


def page_for(n, front_ok=True):
    if front_ok and n[1] < -0.55:
        return "front"
    if n[1] > 0.60:
        return "back"
    return "side"


def hair_face(spec, m, pts, center):
    """겉면 한 장: 바깥을 보게 돌리고, 법선이 향하는 각도의 면에 투영한다."""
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
    pg = PAGES[page_for(n)]
    m.face(pts, [pg.uv(*w2p(spec, pg.view, p)) for p in pts])


def build_strip(spec, m, hull, th_a, th_b, z_end, taper, tipf, bang, mirror, nu=4):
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
        hair_face(spec, m, [apex, outer[0][j], outer[0][j + 1]], center)
    for r in range(len(zs) - 1):
        for j in range(nu):
            hair_face(spec, m, [outer[r][j], outer[r][j + 1], outer[r + 1][j + 1], outer[r + 1][j]], center)
            q = [inner[r][j], inner[r + 1][j], inner[r + 1][j + 1], inner[r][j + 1]]
            m.face(q, [deep] * 4)
    for j in range(nu):
        hair_face(spec, m, [outer[-1][j], outer[-1][j + 1], tip], center)
        m.face([inner[-1][j + 1], inner[-1][j], tip], [deep] * 3)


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
    lab, k = ndi.label(mask)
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
    m = ndi.binary_closing(m, iterations=2)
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
        zones[v] = [ok & (frac >= k / n) & (frac < (k + 1) / n) for k in range(n)]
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
                      ("ink", C_HAIR_INK["side"]), ("shade", C_SKIN_SHADE)):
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
            verts.append(fw(spec, px, py, face_depth(cx, cy) + back + 0.0015)); uvs.append(uv)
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


def build_ribbons(spec, m, M):
    for sx in (1.0, -1.0):
        def side_world(px, py, sx=sx):
            p = p2w(spec, "side", px, py)
            return np.array([sx * RIBBON_SIDE_X, p[1], p[2]])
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
        build_strip(spec, front, hull, a0 + (a1 - a0) * k / nb, a0 + (a1 - a0) * (k + 1) / nb, z_end, 0.035,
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
    build_ribbons(spec, ribbon, M)

    make_object("head_hair_front", front, mat)
    make_object("head_hair_back", back, mat)
    make_object("head_hair_side_l", side_l, mat)
    make_object("head_hair_side_r", side_r, mat)
    make_object("head_ribbon", ribbon, mat)
