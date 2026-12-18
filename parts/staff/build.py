"""지팡이(rigid). 모든 치수는 기준 그림(reference/staff_front.png)에서 잰 픽셀 값이다.

설계 좌표 "px3" = (그림 x, 그림 y(아래로 +), 깊이 px(앞이 -)).  px3 -> 월드는 partlib.px_to_world 만 쓴다.
지팡이 축은 그림에서 약 3.5도 기울어 있다. 회전체는 이 축을 중심으로 돌리고,
물체 원점은 쥐는 자리(HOLD_T), 물체의 로컬 Z 가 지팡이 축이 되게 물체를 회전시켜 둔다.
텍스처는 아래 상수(색, 띠, 타원)로 코드가 새로 그린다. 기준 그림 픽셀은 쓰지 않는다.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import partlib  # noqa: E402

# ------------------------------------------------------------------ 잰 수치 (픽셀)
# 축: 구슬·마디·자루·끝 마개의 행별 중심 9곳에 맞춘 직선(최대 오차 2.7px)
AXIS_X0, AXIS_T0, AXIS_SLOPE = 135.5, 120.0, 0.0623
HOLD_T = 900.0          # 쥐는 자리(끈 꼬리 아래의 민자루). 물체 원점
GRIP_T = 1310.0         # 아래 손잡이 감개 중심(다른 쥐는 자리 후보)

# 머리
HEAD_T = 121.0                      # 구슬·고리 중심의 축 위 위치
ORB_R = 60.0
ORB_RIM = (61.0, 1.8)               # 구슬 테두리 고리 (반지름, 굵기 반)
RING_A = (105.5, 105.5, 8.5, -1.0, 0.0)   # 바깥 고리 (가로 반지름, 세로 반지름, 굵기 반, 중심 가로 밀림, 중심 위로 밀림)
RING_B = (80.0, 85.0, 9.0, 0.0, 6.0)      # 안쪽 고리(세로로 조금 긴 타원, 위쪽에서 바깥 고리와 닿는다)
RING_C = (190.0, 89.0, 7.0, 4.0)    # 구슬 아래 가로 고리 (축 위 위치, 반지름, 굵기 반, 앞으로 숙인 각도)
# 가시: (각도 도(오른쪽 0, 위 90), 시작 반지름, 원통 끝 반지름, 끝점 반지름, 굵기 반)
SPIKES = [(3, 58, 114, 126, 7.5), (180, 58, 114, 125.5, 7.5),
          (47, 98, 122, 138, 7.0), (136, 98, 120, 135, 7.0),
          (225, 98, 110, 121, 6.5), (315, 98, 110, 121, 6.5)]
CLAW = (196.0, 14.0, 20.0, 158.0, 47.0)   # 구슬 앞뒤 발톱: 밑 t, 밑 반지름, 밑 깊이, 끝 t, 끝 깊이
# 머리 회전체 윤곽 (축 위 위치 t, 반지름)
FINIAL = [(-10, 0), (-8, 22), (-2, 43), (5, 40), (10, 26), (14, 22), (24, 18), (36, 15), (43, 14), (48, 11.5), (66, 11.5)]
SOCKET = [(178, 0), (179, 12), (186, 15), (195, 14), (205, 15), (212, 18), (218, 32), (224, 33), (229, 23), (234, 20)]
# 장식 마디 회전체
ORNAMENT = [(232, 20), (239, 21.5), (253, 22), (262, 20), (277, 16.5), (290, 17), (297, 19),
            (302, 30), (309, 27.5), (316, 22), (324, 19.5), (330, 26.5), (337, 23.5), (344, 19), (351, 14.5),
            (358, 17.5), (366, 18.5), (379, 16), (440, 16.5), (484, 16), (492, 11.5)]
# 장식 고리(마디를 감싼 긴 타원 고리) 중심선: (축에서 가로 거리, 그림 y), 오른쪽 절반. 왼쪽은 대칭
LOOP_HALF = [(0, 252), (28, 259), (38, 275), (44, 295), (49, 316), (48.5, 337), (47, 358), (40, 374), (27, 386),
             (0, 394)]
LOOP_R = 7.0
LOOP_DX = -2.5          # 고리 중심이 맞춘 축 직선에서 벗어난 가로 거리(잰 값)
# 자루와 손잡이·끝 마개 회전체
SHAFT = [(470, 11.5), (1196, 11.5), (1202, 13), (1208, 15.5), (1216, 16), (1221, 20), (1227, 22), (1238, 21.5),
         (1245, 20), (1251, 17.5), (1257, 16), (1280, 17.5), (1304, 17), (1316, 18.5), (1328, 17),
         (1358, 15.5), (1370, 14.5), (1384, 15), (1394, 16.5), (1401, 15.5), (1408, 13.5), (1416, 12),
         (1424, 8), (1430, 0)]
# 끈: 마디 아래를 감은 부분(나선) + 왼쪽으로 내려와 자루 앞을 가로질러 오른쪽으로 늘어진 꼬리
COIL = (392.0, 486.0, 3.25, 19.0, 14.0, 4.5)   # 시작 t, 끝 t, 바퀴 수, 반지름, 폭 반, 두께 반
# (그림 x, 그림 y, 깊이, 폭 반)
RIBBON_PATH = [(146, 510, -5, 5.5), (144.5, 533, -2, 5.5), (141, 554, 0, 5.5), (138.5, 575, 0, 5.5),
               (140.5, 596, -2, 6), (143, 607, -6, 6.5), (149, 618, -12, 7), (157, 631, -16, 7), (166, 645, -17, 7),
               (176, 659, -17, 7), (188, 673, -14, 7.5), (197, 684, -10, 7.5), (206.5, 701, -6, 7.5),
               (211.5, 715, -4, 8), (215.5, 729, -3, 8.5), (218.5, 743, -3, 8.5), (219.5, 757, -4, 9),
               (218, 771, -6, 9), (214, 785, -9, 8.5), (211.5, 795, -11, 5.5), (212.5, 803, -12, 1.5)]
RIBBON_T = 3.5

# ------------------------------------------------------------------ 잰 색
C_EDGE = "#19161a"        # 먹선
C_METAL = "#3a3338"       # 어두운 금속 면
C_FACET = "#887f84"       # 금속 면의 밝은 조각
C_RING, C_RING_HI = "#332e32", "#958c8f"
C_ORB_TOP, C_ORB_BOT, C_CLOUD, C_CLOUD2 = "#f5f6f6", "#eeedf1", "#b9b7be", "#c3c1c6"
C_RIB, C_RIB_EDGE, C_RIB_HI = "#3a2f33", "#1d191c", "#9a9696"
# 자루 면 색 그라데이션 (t, 색) 과 가운데 빛줄 색 (t, 색)
SHAFT_GRAD = [(640, "#40393f"), (760, "#4b4147"), (870, "#665b61"), (910, "#7c7176"), (950, "#998d90"),
              (1100, "#aa9da0"), (1196, "#ab9ea1"), (1204, "#3a3338")]
SHAFT_LINE = [(640, "#83787d"), (760, "#94898f"), (830, "#b1a5a9"), (910, "#d3c9ca"), (1196, "#d6cdce")]
SHAFT_LINE_T = (640, 1198)
RING_HI_HALF = 0.022     # 고리 대롱 둘레(0~1) 중 밝은 띠의 반폭. 0.7 = 정면을 보는 면의 가운데
EDGE_SIN = 0.88          # |sin(각)| 이 이보다 크면 먹선 띠(정면에서 양옆 2px 테두리)
LINE_HALF_RAD = 0.12     # 가운데 빛줄 반폭(라디안)
# 금속 면의 밝은 조각: (t, 축에서 가로 거리, t 반지름, 가로 반지름, 그 자리 회전체 반지름)
FACETS = [(239, 0, 4, 5, 21.5), (278, 5, 6, 3, 16.5), (300, 0, 5, 6, 25), (319, -2, 6, 6, 21), (337, -3, 4, 4, 23.5),
          (337, 9, 4, 3, 23.5), (400, 3, 9, 4, 16), (466, 5, 5, 3, 16), (1223, 1, 3, 3, 20), (1285, 3, 8, 2.5, 17.5),
          (1378, 3, 4, 3, 15)]
# 구슬 무늬: (경도 도, 위도 도, 경도 반, 위도 반, 색). 경도 0 = 정면
CLOUDS = [(5, -50, 70, 20, C_CLOUD), (56, -3, 22, 17, C_CLOUD), (-43, -3, 13, 4.5, C_CLOUD2), (-60, -62, 8, 6, C_ORB_BOT)]

# ------------------------------------------------------------------ 텍스처 배치 (512 x 2048 한 장)
TW, TH = 512, 2048
LATHE_T0, LATHE_T1 = -12.0, 1432.0      # x 0..255 : 회전체 띠(가로 = 각도, 세로 = 축 위 위치)
ORB_BOX = (256, 0, 512, 256)            # 구슬(가로 = 경도, 세로 = 위도)
RING_BOX = (256, 300, 512, 364)         # 고리(세로 = 대롱 둘레 각)
RIB_BOX = (256, 400, 512, 464)          # 끈(세로 = 단면 둘레 각). 가로 왼쪽 = 감긴 부분, 오른쪽 = 꼬리
RIB_HI_FROM, RIB_U_COIL, RIB_U_TAIL = 128, 300, 470


def _rgb(h):
    return np.array(partlib.hex_rgb(h)) * 255


def _grad(stops, t):
    ts = [s[0] for s in stops]
    cols = np.array([_rgb(s[1]) for s in stops])
    return np.stack([np.interp(t, ts, cols[:, c]) for c in range(3)], -1)


def make_texture():
    img = np.zeros((TH, TW, 4), float)
    img[..., 3] = 255
    img[..., :3] = _rgb(C_RING)
    # --- 회전체 띠
    rows = np.arange(TH)
    t = LATHE_T0 + (rows + 0.5) / TH * (LATHE_T1 - LATHE_T0)
    th = -math.pi + (np.arange(256) + 0.5) / 256 * 2 * math.pi
    T, A = np.meshgrid(t, th, indexing="ij")
    base = np.where((t[:, None] > SHAFT_GRAD[0][0]), _grad(SHAFT_GRAD, t), _rgb(C_METAL))      # (TH,3)
    strip = np.repeat(base[:, None, :], 256, 1)
    for ft, fdx, fht, fhx, frad in FACETS:
        for back in (0.0, math.pi):
            a0 = math.asin(max(-1, min(1, fdx / frad))) + back
            da = np.angle(np.exp(1j * (A - a0)))
            strip[((T - ft) / fht) ** 2 + (da / (fhx / frad)) ** 2 <= 1] = _rgb(C_FACET)
    line = (np.minimum(np.abs(A), math.pi - np.abs(A)) < LINE_HALF_RAD) & (T > SHAFT_LINE_T[0]) & (T < SHAFT_LINE_T[1])
    strip[line] = np.repeat(_grad(SHAFT_LINE, t)[:, None, :], 256, 1)[line]
    strip[np.abs(np.sin(A)) > EDGE_SIN] = _rgb(C_EDGE)
    img[:, :256, :3] = strip
    # --- 구슬
    x0, y0, x1, y1 = ORB_BOX
    lon = -180 + (np.arange(x1 - x0) + 0.5) / (x1 - x0) * 360
    lat = 90 - (np.arange(y1 - y0) + 0.5) / (y1 - y0) * 180
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    orb = _grad([(-90, C_ORB_BOT), (90, C_ORB_TOP)], lat)[:, None, :].repeat(x1 - x0, 1)
    for clo, cla, hlo, hla, col in CLOUDS:
        for back in (0, 180):
            d = (LO - clo - back + 180) % 360 - 180
            orb[(d / hlo) ** 2 + ((LA - cla) / hla) ** 2 <= 1] = _rgb(col)
    img[y0:y1, x0:x1, :3] = orb
    # --- 고리: 대롱 둘레 한 곳에 밝은 띠
    x0, y0, x1, y1 = RING_BOX
    f = (np.arange(y1 - y0) + 0.5) / (y1 - y0)
    band = np.where((np.abs(f - 0.7) < RING_HI_HALF)[:, None], _rgb(C_RING_HI), _rgb(C_RING))
    img[y0:y1, x0:x1, :3] = band[:, None, :]
    img[y0 - 20:y0, x0:x1, :3] = _rgb(C_RING)
    img[y1:y1 + 20, x0:x1, :3] = _rgb(C_RING)
    # --- 끈: 양 모서리 먹선, 가운데 면, 앞면에 가는 빛줄
    x0, y0, x1, y1 = RIB_BOX
    f = (np.arange(y1 - y0) + 0.5) / (y1 - y0)          # 0, 0.5, 1 = 모서리 / 0.25, 0.75 = 넓은 면 가운데
    edge = np.minimum(np.abs(f - 0.5), np.minimum(f, 1 - f)) < 0.07
    hi = np.abs(f - 0.75) < 0.02
    hi = hi[:, None] & (np.arange(x1 - x0) >= RIB_HI_FROM)[None, :]      # 빛줄은 늘어진 꼬리 쪽에만
    img[y0:y1, x0:x1, :3] = np.where(edge[:, None, None], _rgb(C_RIB_EDGE), np.where(hi[..., None], _rgb(C_RIB_HI), _rgb(C_RIB)))
    img[y0 - 20:y0, x0:x1, :3] = _rgb(C_RIB_EDGE)
    img[y1:y1 + 20, x0:x1, :3] = _rgb(C_RIB_EDGE)
    return np.clip(img, 0, 255).astype(np.uint8)


def uvpix(x, y):
    return (x / TW, 1 - y / TH)


# ------------------------------------------------------------------ 형태 도우미 (px3 공간)
_N = math.hypot(AXIS_SLOPE, 1.0)
E_AX = np.array([AXIS_SLOPE / _N, 1 / _N, 0.0])     # 축(아래쪽)
E_R = np.array([1 / _N, -AXIS_SLOPE / _N, 0.0])     # 축에 수직, 화면 오른쪽
E_D = np.array([0.0, 0.0, 1.0])                     # 깊이(뒤쪽)


def axis_pt(t):
    return np.array([AXIS_X0 + (t - AXIS_T0) * AXIS_SLOPE, t, 0.0])


class Mesh:
    def __init__(self):
        self.v, self.f, self.uv = [], [], []

    def add(self, p, uv):
        self.v.append(np.asarray(p, float))
        self.uv.append(uv)
        return len(self.v) - 1

    def grid(self, rows, closed_rows=False):
        """rows: 같은 길이의 정점 번호 줄들. 이웃한 줄 사이를 사각형으로 잇는다(퇴화한 면은 삼각형/생략)."""
        n = len(rows)
        for i in range(n if closed_rows else n - 1):
            a, b = rows[i], rows[(i + 1) % n]
            for k in range(len(a) - 1):
                q = [a[k], a[k + 1], b[k + 1], b[k]]
                pts, keep = [], []
                for idx in q:
                    if not any(np.allclose(self.v[idx], p, atol=1e-6) for p in pts):
                        pts.append(self.v[idx])
                        keep.append(idx)
                if len(keep) >= 3:
                    self.f.append(tuple(keep))


def lathe(mesh, profile, n):
    """축을 중심으로 돌린 회전체. 각 0 = 정면(-깊이). 각이 ±90도인 정점이 있어 정면 폭이 정확하다."""
    rows = []
    for t, r in profile:
        row = []
        for j in range(n + 1):
            a = -math.pi + 2 * math.pi * j / n
            p = axis_pt(t) + r * (math.sin(a) * E_R - math.cos(a) * E_D)
            row.append(mesh.add(p, uvpix(256 * j / n, (t - LATHE_T0) / (LATHE_T1 - LATHE_T0) * TH)))
        rows.append(row)
    mesh.grid(rows)


def tube(mesh, pts, wdirs, tdirs, hws, hts, ns, box, closed=False, phase=0.0, us=None):
    """경로를 따라 단면(타원/마름모)을 두른다. 단면 둘레 각이 텍스처 box 의 세로에 놓인다."""
    x0, y0, x1, y1 = box
    rows = []
    for i, p in enumerate(pts):
        row = []
        for k in range(ns + 1):
            a = phase + 2 * math.pi * k / ns
            q = np.asarray(p, float) + math.cos(a) * hws[i] * wdirs[i] + math.sin(a) * hts[i] * tdirs[i]
            row.append(mesh.add(q, uvpix(us[i] if us else (x0 + x1) / 2, y0 + (y1 - y0) * k / ns)))
        rows.append(row)
    mesh.grid(rows, closed_rows=closed)


def ring(mesh, center, e1, e2, normal, R, r, nseg, ns):
    pts, wd = [], []
    for i in range(nseg):
        a = 2 * math.pi * i / nseg
        d = math.cos(a) * e1 + math.sin(a) * e2
        if isinstance(R, tuple):                       # 타원 고리: (e1 쪽 반지름, e2 쪽 반지름)
            pts.append(center + R[0] * math.cos(a) * e1 + R[1] * math.sin(a) * e2)
            d = R[1] * math.cos(a) * e1 + R[0] * math.sin(a) * e2
            d = d / np.linalg.norm(d)
        else:
            pts.append(center + R * d)
        wd.append(d)
    tube(mesh, pts, wd, [normal] * nseg, [r] * nseg, [r] * nseg, ns, RING_BOX, closed=True, phase=math.pi / ns)


def cone(mesh, p0, p1, r0, ns, p_mid=None):
    """p0(반지름 r0) 에서 p1(뾰족한 끝) 로. p_mid 를 주면 p0~p_mid 는 같은 굵기의 원통."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    ax = (p1 - p0) / np.linalg.norm(p1 - p0)
    u = np.cross(ax, E_D if abs(ax[2]) < 0.9 else E_R)
    u /= np.linalg.norm(u)
    w = np.cross(ax, u)
    uv = uvpix(384, RING_BOX[1] + 4)
    stations = [(p0, r0)] + ([(np.asarray(p_mid, float), r0)] if p_mid is not None else []) + [(p1, 0.0)]
    rows = []
    for p, r in stations:
        rows.append([mesh.add(p + r * (math.cos(2 * math.pi * k / ns) * u + math.sin(2 * math.pi * k / ns) * w), uv)
                     for k in range(ns + 1)])
    mesh.grid(rows)


def sphere(mesh, center, R, nlon, nlat):
    x0, y0, x1, y1 = ORB_BOX
    rows = []
    for i in range(nlat + 1):
        lat = math.pi / 2 - math.pi * i / nlat
        row = []
        for j in range(nlon + 1):
            lon = -math.pi + 2 * math.pi * j / nlon
            d = math.cos(lat) * (math.sin(lon) * E_R - math.cos(lon) * E_D) - math.sin(lat) * E_AX
            row.append(mesh.add(center + R * d, uvpix(x0 + (x1 - x0) * j / nlon, y0 + (y1 - y0) * i / nlat)))
        rows.append(row)
    mesh.grid(rows)


# ------------------------------------------------------------------ 부품
def make_shaft():
    m = Mesh()
    lathe(m, SHAFT, 8)
    return m


def make_orb():
    m = Mesh()
    sphere(m, axis_pt(HEAD_T), ORB_R, 14, 8)
    return m


def make_head():
    m = Mesh()
    c = axis_pt(HEAD_T)
    ex, ey = np.array([1.0, 0, 0]), np.array([0, -1.0, 0])
    for (rx, rz, rr, dx, up), nseg in ((RING_A, 22), (RING_B, 20)):
        ring(m, c + dx * ex + up * ey, ex, ey, E_D, (rx, rz), rr, nseg, 5)
    ring(m, c, ex, ey, E_D, ORB_RIM[0], ORB_RIM[1], 18, 3)
    ca, sa = math.cos(math.radians(RING_C[3])), math.sin(math.radians(RING_C[3]))
    ring(m, axis_pt(RING_C[0]), E_R, ca * E_D - sa * E_AX, ca * E_AX + sa * E_D, RING_C[1], RING_C[2], 20, 4)
    for deg, r0, rm, r1, rad in SPIKES:
        d = math.cos(math.radians(deg)) * ex + math.sin(math.radians(deg)) * ey
        cone(m, c + r0 * d, c + r1 * d, rad, 5, p_mid=(c + rm * d) if rm > r0 else None)
    t0, r0, d0, t1, d1 = CLAW
    for s in (-1, 1):
        cone(m, axis_pt(t0) + s * d0 * E_D, axis_pt(t1) + s * d1 * E_D, r0, 6)
    lathe(m, FINIAL, 8)
    lathe(m, SOCKET, 8)
    return m


def make_ornament():
    m = Mesh()
    lathe(m, ORNAMENT, 8)
    half = LOOP_HALF
    pts2 = half + [(-dx, y) for dx, y in half[-2:0:-1]]
    pts = [axis_pt(y) + (dx + LOOP_DX) * E_R for dx, y in pts2]
    n = len(pts)
    wd = []
    for i in range(n):
        tg = pts[(i + 1) % n] - pts[i - 1]
        w = np.cross(tg, E_D)
        wd.append(w / np.linalg.norm(w))
    tube(m, pts, wd, [E_D] * n, [LOOP_R] * n, [LOOP_R] * n, 5, RING_BOX, closed=True, phase=math.pi / 5)
    return m


def make_ribbon():
    m = Mesh()
    t0, t1, turns, R, hw, ht = COIL
    pts, wd, td, hws, hts = [], [], [], [], []
    steps = int(round(turns * 6))
    for i in range(steps + 1):
        f = i / steps
        a = -math.pi / 2 - 2 * math.pi * turns * (1 - f)       # 왼쪽(-90도)에서 끝난다
        rad = math.sin(a) * E_R - math.cos(a) * E_D
        pts.append(axis_pt(t0 + (t1 - t0) * f) + R * rad)
        wd.append(E_AX)
        td.append(rad)
        hws.append(hw if 0 < i else 2.0)
        hts.append(ht)
    path = [np.array([x, y, d]) for x, y, d, _ in RIBBON_PATH]
    for i, p in enumerate(path):
        tg = path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]
        w = np.cross(tg, E_D)
        w[2] = 0
        pts.append(p)
        wd.append(w / np.linalg.norm(w))
        td.append(-E_D)                       # 단면 각 270도(텍스처의 빛줄 자리)가 앞을 본다
        hws.append(RIBBON_PATH[i][3])
        hts.append(RIBBON_T)
    # 나선 구간은 단면 각 270도가 바깥을 보도록 두께 방향을 뒤집는다
    for i in range(steps + 1):
        td[i] = -td[i]
    us = [RIB_U_COIL] * (steps + 1) + [RIB_U_TAIL] * len(path)
    tube(m, pts, wd, td, hws, hts, 4, RIB_BOX, us=us)
    return m


# ------------------------------------------------------------------ 조립
def build(spec):
    import bmesh
    import bpy
    from mathutils import Matrix, Vector

    mpp = partlib.get_view(spec)["m_per_px"]
    to_world = lambda p: Vector(partlib.px_to_world(spec, p[0], p[1], depth=p[2] * mpp))
    hold = to_world(axis_pt(HOLD_T))
    tilt = math.atan2(-AXIS_SLOPE, 1.0)                       # 로컬 Z 를 지팡이 축(위쪽)에 맞춘다
    frame = Matrix.Translation(hold) @ Matrix.Rotation(tilt, 4, "Y")
    inv = frame.inverted()

    img = partlib.image_from_array(spec["part"], "staff_atlas", make_texture())
    mat = partlib.flat_material("staff_mat", image=img)

    objs = {}
    for name, maker in (("staff_shaft", make_shaft), ("staff_head", make_head), ("staff_orb", make_orb),
                        ("staff_ornament", make_ornament), ("staff_ribbon", make_ribbon)):
        m = maker()
        ob = partlib.new_mesh_object(name, [tuple(inv @ to_world(p)) for p in m.v], m.f, mat, m.uv)
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(ob.data)
        bm.free()
        objs[name] = ob
    root = objs["staff_shaft"]
    root.matrix_world = frame
    for name, ob in objs.items():
        if ob is not root:
            ob.parent = root
    bpy.context.view_layer.update()
    return objs
