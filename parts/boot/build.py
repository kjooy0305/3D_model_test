"""부츠 1짝 (rigid). build(spec) 하나를 내놓는다.

만드는 법 요약
- 형태: 옆 그림의 외곽에서 높이별 앞뒤 끝(Y), 앞·뒤 그림의 외곽에서 높이별 좌우 끝(X)을 재서
  높이마다 둥근 네모(슈퍼타원) 단면을 쌓는다. 앞 그림과 뒤 그림은 폭이 서로 달라(뒤 그림은 비스듬히 그려짐)
  X_BLEND 비율로 섞는다.
- 텍스처: 한 장(2048x1024)에 옆/앞/뒤 세 판과 리본 판을 코드가 그린다. 면은 법선 방향에 따라 세 판 중 하나에
  투영된다. 기준 그림 픽셀은 붙이지 않는다. 재는 것은 (1) 요소 바깥 윤곽, (2) 요소당 4개까지의 밝은 면 윤곽,
  (3) 대표색뿐이고, 나머지 선·띠·버클은 아래 상수로 그린다.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import partlib as P  # noqa: E402

# ------------------------------------------------------------------ 상수 (px = 각 기준 그림의 픽셀)
N_RING = 20            # 단면 한 바퀴의 점 수(4의 배수)
SUPER_N = 2.8          # 단면 둥근 네모의 지수(2 = 타원, 클수록 네모)
ROW_EPS_PX = 1.3       # 높이 단을 고를 때 허용하는 외곽 오차
MAX_ROWS = 25
X_BLEND_FRONT = 1.0    # 좌우 폭: 앞 그림 비율(나머지는 뒤 그림). 뒤 그림은 비스듬히 그려져 폭이 1.8배라 앞 그림만 쓴다
PANEL_HALF_DEG = 36    # 단면 각도로 앞(270도)·뒤(90도) 가운데에서 이 각도 안쪽인 면만 앞/뒤 판을 쓴다(나머지는 옆 판)
DARK_MAX = 0.15        # 이보다 어두운 넓은 면 = 그늘 면
DARK_OPEN_PX = 3       # 그늘 면을 고를 때 이 반지름보다 가는 먹선은 버린다

SIDE_RIM_PY = 39       # 발목 입구 테두리 높이(옆 그림)
SIDE_BOTTOM_PY = 428   # 밑창 바닥(톱니 위)
SIDE_TREAD_PY = 434    # 톱니 바닥
SIDE_ARCH_PY = 396      # 이 아래 줄은 앞 밑창과 굽 사이가 비어 있어 양 끝을 통째로 쓴다
TREAD_GAP_Y_MM = (8.4, 29.9)   # 앞 밑창과 굽 사이 빈 곳(옆에서 본 앞뒤 위치, mm)
FRONT_TOP_CLAMP_PY = 70        # 앞 그림: 이 위는 입구가 둥글게 보이는 원근이라 이 줄의 폭을 쓴다
BACK_TOP_CLAMP_PY = 78
BOTTOM_CLAMP_Z = -0.084        # 이 아래는 폭을 고정(바닥은 평평)
RIBBON_ROWS_PY = (148, 230)    # 옆 그림에서 리본이 뒤로 튀어나온 줄(몸통 외곽은 위아래를 이어서 쓴다)

RIM_INSET = 0.004      # 입구 테두리 두께
RIM_DEPTH = 0.045      # 입구 안쪽 통 깊이
ANKLE_CENTER = (0.004, 0.036, 0.015)   # 물체 원점(발목 중심), 월드 좌표 m

# 띠: (가운데 선이 지나는 옆 그림 두 점, 폭 px, 감기는 각도 범위[도], 띄움 m)
STRAP_OFF = 0.0009
STRAPS = [
    {"name": "ankle", "a": (200, 182), "b": (300, 182), "w": 40, "arc": (0, 360)},
    {"name": "instepA", "a": (190, 249), "b": (255, 265), "w": 22, "arc": (180, 354)},
    {"name": "instepB", "a": (150, 286), "b": (225, 302), "w": 22, "arc": (180, 354)},
]
BACK_STRIP_W = 0.012           # 뒤축 세로 덧댐 띠 폭
BACK_STRIP_Z = (0.078, -0.050)
LOOP_HALF_W = 0.012            # 뒤 고리 반폭
LOOP_SIDE_PY = (10, 40)        # 옆 그림에서 고리가 보이는 줄
LOOP_MIN_Y_MM = 60.0
LACE_X_MM = 4.0                # 앞 가운데 끈 띠의 중심(앞 그림에서 잰 값)
LACE_W = 0.011
LACE_Z = (0.078, 0.004)
LACE_BARS = 7                  # 끈 가로줄 수
RIBBON_CELL_PX = 9
RIBBON_OFF = 0.0018
RIBBON_KNOT_PX = (305, 175)    # 리본 매듭(옆 그림) = 리본 물체 원점

# 옆 그림의 선(시작·끝·굵기 px)
SOLE_LINE_SIDE = [(2, 386), (30, 392), (60, 397), (150, 402), (230, 400), (280, 388), (300, 372), (320, 356),
                  (350, 352), (418, 343)]
TOE_SEAM_SIDE = [(127, 342), (150, 352), (168, 372), (177, 398)]
HEEL_SEAM_SIDE = [(337, 262), (330, 310), (320, 354)]
# 광택 선: (점들, 굵기 px, 색) 색은 그 자리에서 잰 값
SHINES = {
    "side": [([(22, 382), (24, 352), (42, 331)], 7, (214, 212, 216)), ([(401, 246), (403, 334)], 5, (178, 173, 180)),
             ([(411, 358), (412, 416)], 3, (212, 207, 210))],
    "front": [],
    "back": [([(30, 275), (30, 362)], 9, (197, 192, 198)), ([(18, 383), (18, 431)], 4, (191, 184, 191))],
}
# 색 구역: 그 판에서 다각형(px) 안의 평균색으로 칠한다
ZONES = {
    "side": [[(0, 0), (444, 0), (444, 163), (0, 163)],
             [(0, 300), (120, 300), (127, 342), (150, 352), (168, 372), (177, 400), (0, 400)],
             [(337, 240), (337, 262), (330, 310), (320, 354), (444, 345), (444, 240)]],
    "front": [[(0, 0), (176, 0), (176, 150), (0, 150)], [(0, 215), (176, 215), (176, 335), (0, 335)],
              [(0, 335), (176, 335), (176, 432), (0, 432)]],
    "back": [[(0, 0), (222, 0), (222, 172), (0, 172)], [(0, 215), (222, 215), (222, 372), (0, 372)]],
}
SOLE_LINE_BACK = [(14, 372), (120, 372), (222, 386)]
HEEL_SEAM_BACK = [(66, 250), (70, 366)]
CENTER_SEAM_FRONT = [(80, 252), (72, 330), (70, 430)]
TOE_BAND_FRONT = [(38, 332), (70, 346), (112, 330)]
LINE_W = 3.0
OUTLINE_W = 3.2
# 버클(옆 그림): 중심, 반폭, 반높이, 기울기(도)
BUCKLES_SIDE = [((277, 180), 22, 19, 4), ((250, 264), 9, 10, -25), ((218, 302), 11, 13, -25)]
BUCKLE_BACK = ((108, 190), 9, 17, 0)

INK = (11, 8, 10)
INNER_COL = (38, 34, 38)
ATLAS_W, ATLAS_H, TS = 2048, 1024, 2
MAX_FACES_PER_ELEMENT = 4
MIN_FACE_AREA_PX = 60


# ------------------------------------------------------------------ 재기
def _row_interval(row):
    xs = np.nonzero(row)[0]
    if len(xs) == 0:
        return None
    cuts = np.nonzero(np.diff(xs) > 1)[0]
    starts = np.r_[xs[0], xs[cuts + 1]]
    ends = np.r_[xs[cuts], xs[-1]]
    i = int(np.argmax(ends - starts))
    return float(starts[i]), float(ends[i] + 1)


def _red_mask(rgb):
    return (rgb[..., 0] > rgb[..., 1] * 1.5) & (rgb[..., 0] > 0.25)


def _extents(spec, name, exclude=None, span_below=None):
    """그 각도 그림에서 줄마다 가장 긴 구간의 화면 좌표(m). {py: (u0, u1)}"""
    v = P.get_view(spec, name)
    fig = P.figure_mask(P.load_ref(spec, v))
    if exclude is not None:
        fig = fig & ~exclude
    out = {}
    for py in range(fig.shape[0]):
        iv = _row_interval(fig[py])
        if iv and span_below is not None and py >= span_below:
            xs = np.nonzero(fig[py])[0]
            iv = (float(xs[0]), float(xs[-1] + 1))
        if iv:
            out[py] = ((iv[0] - v["origin_px"][0]) * v["m_per_px"], (iv[1] - v["origin_px"][0]) * v["m_per_px"])
    return out


def _z_of(spec, name, py):
    v = P.get_view(spec, name)
    return (v["origin_px"][1] - py) * v["m_per_px"]


def _py_of(spec, name, z):
    v = P.get_view(spec, name)
    return v["origin_px"][1] - z / v["m_per_px"]


class Shape:
    """높이 z 마다 단면의 X·Y 범위를 돌려준다."""

    def __init__(self, spec):
        from scipy import ndimage as ndi
        self.spec = spec
        side_rgb = P.load_ref(spec, "side")
        side = _extents(spec, "side", span_below=SIDE_ARCH_PY)
        front = _extents(spec, "front")
        back = _extents(spec, "back")
        mpp = P.get_view(spec, "side")["m_per_px"]
        z_top, z_bot = _z_of(spec, "side", SIDE_RIM_PY), _z_of(spec, "side", SIDE_BOTTOM_PY)
        self.z_top, self.z_bot = z_top, z_bot
        zs = np.arange(z_bot, z_top + 1e-9, mpp)
        y0, y1, x0, x1, k0, k1 = [], [], [], [], [], []
        ra, rb = RIBBON_ROWS_PY
        for z in zs:
            py = int(round(_py_of(spec, "side", z)))
            a, b = side[py]
            if ra < py < rb:      # 리본 줄: 뒤 외곽을 위아래에서 잇는다
                t = (py - ra) / (rb - ra)
                b = min(b, side[ra][1] * (1 - t) + side[rb][1] * t)
            y0.append(a), y1.append(b)
            zc = max(z, BOTTOM_CLAMP_Z)
            pf = min(max(int(round(_py_of(spec, "front", zc))), FRONT_TOP_CLAMP_PY), max(front))
            pb = min(max(int(round(_py_of(spec, "back", zc))), BACK_TOP_CLAMP_PY), max(back))
            f, bk = front[pf], back[pb]
            w = X_BLEND_FRONT
            x0.append(w * f[0] + (1 - w) * (-bk[1]))
            x1.append(w * f[1] + (1 - w) * (-bk[0]))
            k0.append(bk[0]), k1.append(bk[1])
        sm = lambda a, k: ndi.uniform_filter1d(ndi.median_filter(np.array(a), size=k, mode="nearest"), 5, mode="nearest")
        self.zs = zs
        self.y0, self.y1 = np.array(y0), np.array(y1)
        self.x0, self.x1 = sm(x0, 9), sm(x1, 9)
        self.bk0, self.bk1 = sm(k0, 15), sm(k1, 15)    # 뒤 그림에서 잰 좌우 끝(화면 좌표)
        self.side_ext = side

    def panel_px(self, p, panel):
        """월드 좌표가 그 판의 기준 그림 픽셀 어디에 해당하는지.
        뒤 판은 그림이 형태보다 넓게 그려져 있어, 높이마다 그림의 좌우 끝을 형태의 좌우 끝에 맞춰 늘려 쓴다."""
        view = PANELS[panel][0]
        px, py = P.world_to_px(self.spec, p[0], p[1], p[2], view)
        if panel == "back":
            v = P.get_view(self.spec, view)
            z = min(max(p[2], self.z_bot), self.z_top)
            f = lambda a: float(np.interp(z, self.zs, a))
            g0, g1, b0, b1 = -f(self.x1), -f(self.x0), f(self.bk0), f(self.bk1)
            t = (-p[0] - g0) / max(g1 - g0, 1e-6)
            px = v["origin_px"][0] + (b0 + t * (b1 - b0)) / v["m_per_px"]
        return px, py

    def param_deg(self, p):
        cx, cy, ax, ay = self.at(p[2])
        u, v = (p[0] - cx) / ax, (p[1] - cy) / ay
        e = SUPER_N / 2
        return math.degrees(math.atan2(math.copysign(abs(v) ** e, v), math.copysign(abs(u) ** e, u))) % 360

    def at(self, z):
        z = min(max(z, self.z_bot), self.z_top)
        f = lambda a: float(np.interp(z, self.zs, a))
        x0, x1, y0, y1 = f(self.x0), f(self.x1), f(self.y0), f(self.y1)
        return (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2

    def rows(self):
        """외곽이 꺾이는 높이만 골라낸다(4개 곡선을 함께 본 Douglas-Peucker)."""
        mpp = P.get_view(self.spec, "side")["m_per_px"]
        data = np.stack([self.x0, self.x1, self.y0, self.y1], 1) / mpp
        eps = ROW_EPS_PX
        while True:
            keep = {0, len(self.zs) - 1}
            stack = [(0, len(self.zs) - 1)]
            while stack:
                a, b = stack.pop()
                if b <= a + 1:
                    continue
                t = (np.arange(a + 1, b) - a)[:, None] / (b - a)
                d = np.abs(data[a + 1:b] - (data[a] * (1 - t) + data[b] * t)).max(1)
                i = int(np.argmax(d))
                if d[i] > eps:
                    keep.add(a + 1 + i)
                    stack += [(a, a + 1 + i), (a + 1 + i, b)]
            if len(keep) <= MAX_ROWS:
                return [float(self.zs[i]) for i in sorted(keep)]
            eps *= 1.15

    @staticmethod
    def _sp(c):
        return math.copysign(abs(c) ** (2.0 / SUPER_N), c)

    def point(self, deg, z, off=0.0):
        cx, cy, ax, ay = self.at(z)
        t = math.radians(deg)
        return (cx + (ax + off) * self._sp(math.cos(t)), cy + (ay + off) * self._sp(math.sin(t)), z)

    def ring(self, z, off=0.0, n=N_RING):
        return [self.point(360.0 * i / n, z, off) for i in range(n)]

    def y_on(self, x, z, back=True, off=0.0):
        cx, cy, ax, ay = self.at(z)
        u = min(abs((x - cx) / ax), 1.0)
        d = (ay + off) * (1 - u ** SUPER_N) ** (1 / SUPER_N)
        return cy + d if back else cy - d

    def x_on(self, y, z):
        cx, cy, ax, ay = self.at(z)
        u = min(abs((y - cy) / ay), 1.0)
        return cx, ax * (1 - u ** SUPER_N) ** (1 / SUPER_N)


# ------------------------------------------------------------------ 메시 모으기
class MeshBuf:
    def __init__(self, name):
        self.name, self.verts, self.faces, self.tags = name, [], [], []

    def add(self, pts, tag="auto"):
        """pts: 한 면의 월드 좌표들(바깥에서 봤을 때 반시계). tag: 판 고르는 법."""
        idx = []
        for p in pts:
            key = tuple(round(c, 6) for c in p)
            if key not in self._map():
                self._m[key] = len(self.verts)
                self.verts.append(tuple(p))
            idx.append(self._m[key])
        if len(set(idx)) >= 3:
            self.faces.append(idx)
            self.tags.append(tag)

    def _map(self):
        if not hasattr(self, "_m"):
            self._m = {}
        return self._m

    def normal(self, f):
        p = np.array([self.verts[i] for i in f])
        n = np.zeros(3)
        for i in range(len(p)):
            a, b = p[i], p[(i + 1) % len(p)]
            n += np.cross(a, b)
        return n

    def band(self, r0, r1, tag="auto", closed=True):
        n = len(r0)
        for i in range(n if closed else n - 1):
            j = (i + 1) % n
            self.add([r0[i], r0[j], r1[j], r1[i]], tag)

    def fan(self, ring, up=True, tag="auto"):
        c = tuple(np.mean(np.array(ring), 0))
        n = len(ring)
        for i in range(n):
            j = (i + 1) % n
            self.add([c, ring[i], ring[j]] if up else [c, ring[j], ring[i]], tag)


PANELS = {}   # name -> (view name, atlas x0)


def _panel_of(sh, center):
    d = sh.param_deg(center)
    if abs(d - 270) <= PANEL_HALF_DEG:
        return "front"
    if abs(d - 90) <= PANEL_HALF_DEG:
        return "back"
    return "side"


def _uv(sh, p, panel, swatch=None):
    if swatch is not None:
        return ((swatch[0] + 0.5) / ATLAS_W, 1 - (swatch[1] + 0.5) / ATLAS_H)
    x0 = PANELS[panel][1]
    px, py = sh.panel_px(p, panel)
    return ((x0 + px * TS) / ATLAS_W, 1 - (py * TS) / ATLAS_H)


def _make_object(sh, buf, material, origin, swatches):
    import bpy
    me = bpy.data.meshes.new(buf.name)
    o = np.array(origin)
    me.from_pydata([tuple(np.array(v) - o) for v in buf.verts], [], buf.faces)
    me.update()
    layer = me.uv_layers.new(name="UVMap")
    for poly, f, tag in zip(me.polygons, buf.faces, buf.tags):
        panel = _panel_of(sh, np.mean(np.array([buf.verts[i] for i in f]), 0)) if tag == "auto" else tag
        for li, vi in zip(poly.loop_indices, f):
            sw = swatches.get(panel)
            layer.data[li].uv = _uv(sh, buf.verts[vi], panel, sw)
    ob = bpy.data.objects.new(buf.name, me)
    ob.location = tuple(origin)
    bpy.context.scene.collection.objects.link(ob)
    me.materials.append(material)
    return ob


# ------------------------------------------------------------------ 형태
def _sole_z(spec, y):
    """밑창 윗선의 높이(옆 그림의 SOLE_LINE_SIDE)."""
    v = P.get_view(spec, "side")
    xs = [(p[0] - v["origin_px"][0]) * v["m_per_px"] for p in SOLE_LINE_SIDE]
    zs = [(v["origin_px"][1] - p[1]) * v["m_per_px"] for p in SOLE_LINE_SIDE]
    return float(np.interp(y, xs, zs))


def build_body_and_sole(spec, sh):
    body, sole = MeshBuf("boot_body"), MeshBuf("boot_sole")
    zs = sh.rows()
    rings = [sh.ring(z) for z in zs]
    for k in range(len(zs) - 1):
        for i in range(N_RING):
            j = (i + 1) % N_RING
            quad = [rings[k][i], rings[k][j], rings[k + 1][j], rings[k + 1][i]]
            c = np.mean(np.array(quad), 0)
            (sole if c[2] < _sole_z(spec, c[1]) else body).add(quad)
    # 발목 입구: 테두리 윗면 + 안쪽 통 + 바닥
    top = rings[-1]
    zt = zs[-1]
    inner_top = sh.ring(zt, -RIM_INSET)
    inner_bot = sh.ring(zt - RIM_DEPTH, -RIM_INSET - 0.001)
    body.band(top, inner_top, "inner")
    body.band(inner_bot, inner_top, "inner")       # 안쪽을 보는 면
    body.fan(inner_bot, True, "inner")
    # 밑창 바닥과 톱니 덩어리(앞, 굽)
    zb, zt2 = zs[0], _z_of(spec, "side", SIDE_TREAD_PY)
    sole.fan(rings[0], False, "solecol")
    cx, cy, ax, ay = sh.at(zb)
    for ya, yb in ((cy - ay, TREAD_GAP_Y_MM[0] / 1000), (TREAD_GAP_Y_MM[1] / 1000, cy + ay - 0.004)):
        n = 12
        c2, a2 = (ya + yb) / 2, (yb - ya) / 2
        pts = lambda z, s: [(cx + ax * s * Shape._sp(math.cos(2 * math.pi * i / n)),
                             c2 + a2 * (0.98 if s < 1 else 1) * Shape._sp(math.sin(2 * math.pi * i / n)), z) for i in range(n)]
        r_top, r_bot = pts(zb, 1.0), pts(zt2, 0.97)
        sole.band(r_bot, r_top)
        sole.fan(r_bot, False, "solecol")
    return body, sole, zs


def _strap_z(spec, sh, st, deg, edge):
    """띠의 가운데 선(옆 그림의 두 점을 지나는 기운 평면) 위에서 각도 deg 의 높이."""
    v = P.get_view(spec, "side")
    ya, za = (st["a"][0] - v["origin_px"][0]) * v["m_per_px"], (v["origin_px"][1] - st["a"][1]) * v["m_per_px"]
    yb, zb = (st["b"][0] - v["origin_px"][0]) * v["m_per_px"], (v["origin_px"][1] - st["b"][1]) * v["m_per_px"]
    k = (zb - za) / (yb - ya)
    z = za
    for _ in range(6):
        y = sh.point(deg, z)[1]
        z = za + k * (y - ya) + edge * st["w"] * v["m_per_px"] / 2
    return z


def build_straps(spec, sh):
    buf = MeshBuf("boot_straps")
    polys = []   # 텍스처에 칠할 띠 면(월드 좌표 사각형)
    for st in STRAPS:
        a0, a1 = st["arc"]
        full = a1 - a0 >= 360
        step = 360.0 / N_RING
        degs = [a0 + step * i for i in range(int(round((a1 - a0) / step)) + (0 if full else 1))]
        if not full and degs[-1] < a1 - 1e-6:
            degs.append(a1)
        lo = [sh.point(d, _strap_z(spec, sh, st, d, -1), STRAP_OFF) for d in degs]
        hi = [sh.point(d, _strap_z(spec, sh, st, d, +1), STRAP_OFF) for d in degs]
        for i in range(len(degs) if full else len(degs) - 1):
            j = (i + 1) % len(degs)
            q = [lo[i], lo[j], hi[j], hi[i]]
            buf.add(q)
            polys.append(("strap", q))
    # 뒤축 세로 덧댐 띠
    zs = np.linspace(BACK_STRIP_Z[0], BACK_STRIP_Z[1], 9)
    cx_top = sh.at(BACK_STRIP_Z[0])[0]
    prev = None
    for z in zs:
        cx = sh.at(z)[0] * 0.5 + cx_top * 0.5
        l = (cx + BACK_STRIP_W / 2, sh.y_on(cx + BACK_STRIP_W / 2, z, True, STRAP_OFF), z)
        r = (cx - BACK_STRIP_W / 2, sh.y_on(cx - BACK_STRIP_W / 2, z, True, STRAP_OFF), z)
        if prev:
            q = [prev[0], prev[1], r, l]
            buf.add(q, "back")
            polys.append(("strip", q))
        prev = (l, r)
    # 뒤 고리(입구 위로 솟은 손잡이): 옆 그림 외곽에서 높이별 앞뒤 끝
    v = P.get_view(spec, "side")
    rows = []
    for py in range(LOOP_SIDE_PY[0], LOOP_SIDE_PY[1] + 1, 6):
        fig_row = sh.loop_rows.get(py)
        if fig_row:
            rows.append((_z_of(spec, "side", py), fig_row[0], fig_row[1]))
    rows.sort()
    prev = None
    for z, ya, yb in rows:
        xa, xb = cx_top + 0.002 - LOOP_HALF_W, cx_top + 0.002 + LOOP_HALF_W
        ring = [(xb, ya, z), (xb, yb, z), (xa, yb, z), (xa, ya, z)]
        if prev:
            for i, tag in enumerate(("side", "back", "side", "front")):   # 고리는 면이 보는 쪽 판을 쓴다
                q = [prev[i], prev[(i + 1) % 4], ring[(i + 1) % 4], ring[i]]
                buf.add(q, tag)
                polys.append(("loop", q))
        prev = ring
    if prev:
        buf.add(prev[::-1] if False else [prev[0], prev[1], prev[2], prev[3]], "side")
    return buf, polys


def build_laces(spec, sh):
    buf = MeshBuf("boot_laces")
    polys = []
    cx = LACE_X_MM / 1000
    zs = np.linspace(LACE_Z[0], LACE_Z[1], 8)
    prev = None
    for z in zs:
        l = (cx - LACE_W / 2, sh.y_on(cx - LACE_W / 2, z, False, STRAP_OFF * 1.6), z)
        r = (cx + LACE_W / 2, sh.y_on(cx + LACE_W / 2, z, False, STRAP_OFF * 1.6), z)
        if prev:
            q = [prev[0], prev[1], r, l]
            buf.add(q, "front")
            polys.append(("lace", q))
        prev = (l, r)
    return buf, polys


def ribbon_shape(spec):
    """옆 그림의 붉은 면에서 리본의 바깥 윤곽 1개와 그늘 면(4개까지)을 잰다."""
    from scipy import ndimage as ndi
    rgb = P.load_ref(spec, "side")
    red = ndi.binary_opening(_red_mask(rgb), iterations=1)
    joined = ndi.binary_closing(np.pad(red, 8), iterations=4)[8:-8, 8:-8]    # 먹선으로 갈라진 조각을 잇는다
    lab, n = ndi.label(joined)
    big = 1 + int(np.argmax(ndi.sum(joined, lab, range(1, n + 1))))
    mask = ndi.binary_fill_holes(ndi.binary_dilation(lab == big, iterations=1))
    outline = P.contours_of(mask, 50, 0.8)[0]
    redin = red & mask
    col = np.median(rgb[redin], 0)
    lum = P.luminance(rgb)
    dark = redin & (lum < np.median(lum[redin]) * 0.72)
    dl, dn = ndi.label(ndi.binary_opening(dark))
    shades = []
    if dn:
        ar = ndi.sum(dark, dl, range(1, dn + 1))
        for i in np.argsort(-ar)[:MAX_FACES_PER_ELEMENT]:
            if ar[i] < 25:
                continue
            m = dl == i + 1
            shades.append((P.contours_of(m, 10, 0.8)[0], np.median(rgb[m], 0)))
    ys, xs = np.nonzero(mask)
    bbox = (xs.min() - 3, ys.min() - 3, xs.max() + 4, ys.max() + 4)
    return {"mask": mask, "outline": outline, "color": col, "shades": shades, "bbox": bbox}


def build_ribbon(spec, sh, rb):
    """리본: 몸통 옆면을 따라 휜 천 한 겹(윤곽은 텍스처의 경계 자르기)."""
    from scipy import ndimage as ndi
    buf = MeshBuf("boot_ribbon")
    v = P.get_view(spec, "side")
    x0, y0, x1, y1 = rb["bbox"]
    c = RIBBON_CELL_PX
    near = ndi.binary_dilation(rb["mask"], iterations=2)

    def world(px, py):
        y = (px - v["origin_px"][0]) * v["m_per_px"]
        z = (v["origin_px"][1] - py) * v["m_per_px"]
        cx, half = sh.x_on(y, z)
        ax = sh.at(z)[2]
        return (cx + max(half, 0.55 * ax) + RIBBON_OFF, y, z)

    for gy in range(y0, y1, c):
        for gx in range(x0, x1, c):
            if not near[gy:gy + c + 1, gx:gx + c + 1].any():
                continue
            a, b, d, e = world(gx, gy + c), world(gx + c, gy + c), world(gx + c, gy), world(gx, gy)
            buf.add([a, b, d, e], "ribbon")
    return buf


# ------------------------------------------------------------------ 텍스처
def _col(rgb01):
    return tuple(int(round(float(c) * 255)) for c in rgb01[:3])


def _median_color(rgb, mask):
    return _col(np.median(rgb[mask], 0))


def _mean_color(rgb, mask):
    return _col(rgb[mask].mean(0))


def _rot_rect(c, hw, hh, deg):
    t = math.radians(deg)
    ct, s = math.cos(t), math.sin(t)
    return [(c[0] + dx * ct - dy * s, c[1] + dx * s + dy * ct) for dx, dy in ((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh))]


def paint_atlas(spec, sh, elem_polys, rb):
    """세 판과 리본 판을 그린다. elem_polys: [(종류, 월드 사각형)]"""
    from PIL import Image, ImageDraw
    from scipy import ndimage as ndi
    img = Image.new("RGBA", (ATLAS_W, ATLAS_H), (0, 0, 0, 255))
    d = ImageDraw.Draw(img)
    cam_dir = {"side": (1, 0, 0), "front": (0, -1, 0), "back": (0, 1, 0)}   # 카메라가 있는 쪽
    meta = {}
    for name, (view, x0) in PANELS.items():
        if name == "ribbon":
            continue
        v = P.get_view(spec, view)
        w, h = v["ref_size"]
        rgb = P.load_ref(spec, v)
        fig = P.figure_mask(rgb)
        ink, mid, light = P.class_masks(rgb)
        red = ndi.binary_dilation(_red_mask(rgb), iterations=2)
        lum = P.luminance(rgb)
        T = lambda p: (x0 + p[0] * TS, p[1] * TS)
        fill = (lum >= 0.15) & ink & fig & ~red          # 먹선이 아닌 어두운 가죽 면
        base = _mean_color(rgb, ink & fig & ~red)        # 먹선까지 합친 평균(가는 선은 따로 안 그리므로)
        d.rectangle([x0, 0, x0 + w * TS - 1, ATLAS_H], fill=base + (255,))
        for zpoly in ZONES[name]:
            tmp = Image.new("1", (w, h))
            ImageDraw.Draw(tmp).polygon(zpoly, fill=1)
            zm = np.asarray(tmp) & ink & fig & ~red
            if zm.sum() > 50:
                d.polygon([T(p) for p in zpoly], fill=_mean_color(rgb, zm) + (255,))
        label = np.zeros((h, w), np.uint8)    # 0 body 1 sole 2 strap 3 lace
        lab_img = Image.fromarray(label)
        ld = ImageDraw.Draw(lab_img)

        # 밑창 면
        sole_line = {"side": SOLE_LINE_SIDE, "back": SOLE_LINE_BACK}.get(name)
        if sole_line:
            poly = [(-5, sole_line[0][1])] + list(sole_line) + [(w + 5, sole_line[-1][1]), (w + 5, h + 5), (-5, h + 5)]
            m = np.zeros((h, w), bool)
            tmp = Image.new("1", (w, h))
            ImageDraw.Draw(tmp).polygon(poly, fill=1)
            m = np.asarray(tmp)
            sole_col = _mean_color(rgb, ink & fig & ~red & m)
            d.polygon([T(p) for p in poly], fill=sole_col + (255,))
            ld.polygon(poly, fill=1)
            meta[name + "_sole"] = sole_col

        # 띠·끈·고리(형태를 그 판에 비춰서 칠한다)
        proj = []
        for kind, q in elem_polys:
            qa = np.array(q)
            n = np.cross(qa[1] - qa[0], qa[2] - qa[0]) + np.cross(qa[2] - qa[0], qa[3] - qa[0])
            if np.dot(n, cam_dir[name]) <= 1e-12:
                continue
            proj.append((kind, [sh.panel_px(p, name) for p in q]))
        kinds = {}
        for kind, pp in proj:
            tmp = Image.new("1", (w, h))
            ImageDraw.Draw(tmp).polygon(pp, fill=1)
            kinds.setdefault(kind, np.zeros((h, w), bool))
            kinds[kind] |= np.asarray(tmp)
            ld.polygon(pp, fill=3 if kind == "lace" else 2)
        for kind, m in kinds.items():
            mm = m & fig & ~red
            light_part = (mm & ~ink).sum() / max(mm.sum(), 1)
            src = (mm & ~ink) if light_part > (0.25 if kind == "lace" else 0.5) else (mm & ink)
            if src.sum() < 20:
                src = fill
            kcol = _mean_color(rgb, src)
            for k2, pp in proj:
                if k2 == kind:
                    d.polygon([T(p) for p in pp], fill=kcol + (255,))
        # 띠 가장자리 선(둘레 방향 변만)
        for kind, pp in proj:
            for a, b in ((pp[0], pp[1]), (pp[3], pp[2])) if kind in ("strap",) else ((pp[1], pp[2]), (pp[3], pp[0])):
                d.line([T(a), T(b)], fill=INK + (255,), width=int(LINE_W * TS * 0.8))
        if name == "front":      # 끈 가로줄
            lace = [pp for k2, pp in proj if k2 == "lace"]
            if lace:
                ys = [p[1] for pp in lace for p in pp]
                xs = [p[0] for pp in lace for p in pp]
                for i in range(1, LACE_BARS + 1):
                    y = min(ys) + (max(ys) - min(ys)) * i / (LACE_BARS + 1)
                    d.line([T((min(xs), y)), T((max(xs), y))], fill=INK + (255,), width=int(LINE_W * TS * 0.7))

        # 뚜렷한 면(밝은 면, 넓은 그늘 면): 요소당 합쳐서 4개까지, 면마다 대표색 하나
        label = np.asarray(lab_img)
        cands = []
        dark_faces = ndi.binary_opening(fig & (lum < DARK_MAX) & ~red, iterations=DARK_OPEN_PX)
        for src in (fig & ~ink & ~red, dark_faces):
            comp, n = ndi.label(src)
            if n:
                area = ndi.sum(np.ones_like(comp), comp, range(1, n + 1))
                cands += [(area[i], comp == i + 1) for i in range(n) if area[i] >= MIN_FACE_AREA_PX]
        cands.sort(key=lambda t: -t[0])
        used = {}
        for _, m in cands:
            el = int(np.bincount(label[m], minlength=4).argmax())
            if used.get(el, 0) >= MAX_FACES_PER_ELEMENT:
                continue
            used[el] = used.get(el, 0) + 1
            colr = _median_color(rgb, m)
            for cnt in P.contours_of(m, 15, 0.7)[:1]:
                d.polygon([T(p) for p in cnt], fill=colr + (255,))

        # 버클(사각 고리)
        buckles = BUCKLES_SIDE if name == "side" else ([BUCKLE_BACK] if name == "back" else [])
        for c, hw, hh, deg in buckles:
            bm = np.zeros((h, w), bool)
            bm[int(c[1] - hh):int(c[1] + hh), int(c[0] - hw):int(c[0] + hw)] = True
            bcol = _median_color(rgb, bm & ~ink) if (bm & ~ink).sum() > 10 else (200, 195, 196)
            r = [T(p) for p in _rot_rect(c, hw, hh, deg)]
            d.line(r + [r[0]], fill=INK + (255,), width=int(TS * 7), joint="curve")
            d.line(r + [r[0]], fill=bcol + (255,), width=int(TS * 3.4), joint="curve")

        for pts, wd, colr in SHINES[name]:
            d.line([T(p) for p in pts], fill=tuple(colr) + (255,), width=int(wd * TS), joint="curve")
        # 선
        lines = {"side": [SOLE_LINE_SIDE, TOE_SEAM_SIDE, HEEL_SEAM_SIDE],
                 "back": [SOLE_LINE_BACK, HEEL_SEAM_BACK],
                 "front": [CENTER_SEAM_FRONT, TOE_BAND_FRONT]}[name]
        for ln in lines:
            d.line([T(p) for p in ln], fill=INK + (255,), width=int(LINE_W * TS), joint="curve")
        # 바깥 먹선: 만든 형태의 외곽을 따라
        zs = sh.zs
        if name == "side":
            a = [sh.panel_px((0, y, z), name) for y, z in zip(sh.y0, zs)]
            b = [sh.panel_px((0, y, z), name) for y, z in zip(sh.y1, zs)]
        else:
            a = [sh.panel_px((x, 0, z), name) for x, z in zip(sh.x0, zs)]
            b = [sh.panel_px((x, 0, z), name) for x, z in zip(sh.x1, zs)]
        ow = int(OUTLINE_W * TS * 2)    # 선의 절반은 형태 밖이라 두 배로 긋는다
        for ln in (a, b, [a[0], b[0]], [a[-1], b[-1]]):
            d.line([T(p) for p in ln], fill=INK + (255,), width=ow, joint="curve")
        meta[name] = base

    # 리본 판
    bx0, by0, bx1, by1 = rb["bbox"]
    x0 = PANELS["ribbon"][1] + bx0 * TS
    side_x0 = PANELS["side"][1]
    T = lambda p: (x0 + (p[0] - bx0) * TS, (p[1] - by0) * TS)
    d.rectangle([x0, 0, ATLAS_W - 1, (by1 - by0) * TS + 8], fill=_col(rb["color"]) + (0,))
    d.polygon([T(p) for p in rb["outline"]], fill=_col(rb["color"]) + (255,))
    for cnt, colr in rb["shades"]:
        d.polygon([T(p) for p in cnt], fill=_col(colr) + (255,))
    pts = [T(p) for p in rb["outline"]]
    d.line(pts + [pts[0]], fill=INK + (255,), width=int(LINE_W * TS * 0.9), joint="curve")
    # 색 견본(안쪽 통, 밑창 바닥)
    sw = {"inner": (ATLAS_W - 40, ATLAS_H - 40), "solecol": (ATLAS_W - 120, ATLAS_H - 40)}
    d.rectangle([ATLAS_W - 80, ATLAS_H - 80, ATLAS_W - 1, ATLAS_H - 1], fill=INNER_COL + (255,))
    d.rectangle([ATLAS_W - 160, ATLAS_H - 80, ATLAS_W - 81, ATLAS_H - 1], fill=meta.get("side_sole", INNER_COL) + (255,))
    return np.asarray(img), sw


# ------------------------------------------------------------------ build
def build(spec):
    import bpy
    sv, fv, bv = (P.get_view(spec, n) for n in ("side", "front", "back"))
    PANELS.clear()
    PANELS["side"] = ("side", 0)
    PANELS["front"] = ("front", sv["ref_size"][0] * TS)
    PANELS["back"] = ("back", (sv["ref_size"][0] + fv["ref_size"][0]) * TS)
    rib_x0 = (sv["ref_size"][0] + fv["ref_size"][0] + bv["ref_size"][0]) * TS

    sh = Shape(spec)
    # 고리: 옆 그림 입구 위쪽 줄에서 뒤쪽 구간
    side_fig = P.figure_mask(P.load_ref(spec, "side"))
    sh.loop_rows = {}
    for py in range(LOOP_SIDE_PY[0], LOOP_SIDE_PY[1] + 1):
        row = side_fig[py].copy()
        row[:int(sv["origin_px"][0] + LOOP_MIN_Y_MM / 1000 / sv["m_per_px"])] = False
        iv = _row_interval(row)
        if iv and iv[1] - iv[0] > 8:
            sh.loop_rows[py] = ((iv[0] - sv["origin_px"][0]) * sv["m_per_px"], (iv[1] - sv["origin_px"][0]) * sv["m_per_px"])

    rb = ribbon_shape(spec)
    # 리본 판은 옆 그림 좌표를 리본 상자만큼 옮겨 쓴다
    PANELS["ribbon"] = ("side", rib_x0 - rb["bbox"][0] * TS)

    body, sole, zs = build_body_and_sole(spec, sh)
    straps, polys = build_straps(spec, sh)
    laces, lpolys = build_laces(spec, sh)
    ribbon = build_ribbon(spec, sh, rb)

    arr, sw = paint_atlas(spec, sh, polys + lpolys, rb)
    image = P.image_from_array(spec["part"], "boot_atlas", arr)
    mat = P.flat_material("boot_mat", image=image)
    mat_cut = P.flat_material("boot_ribbon_mat", image=image, use_alpha=True)

    # 리본 판의 세로 위치 보정: 리본 상자의 위쪽이 판의 0 이 되도록 UV 를 직접 계산한다
    by0 = rb["bbox"][1]

    obs = {}
    for buf, m in ((body, mat), (sole, mat), (straps, mat), (laces, mat)):
        obs[buf.name] = _make_object(sh, buf, m, ANKLE_CENTER, sw)
    knot = P.px_to_world(spec, RIBBON_KNOT_PX[0], RIBBON_KNOT_PX[1], 0.0, "side")
    kx = sh.at(knot[2])[0] + sh.at(knot[2])[2]
    rib_origin = (kx, knot[1], knot[2])
    ob = _make_object(sh, ribbon, mat_cut, rib_origin, sw)
    layer = ob.data.uv_layers[0]
    for l in layer.data:      # 리본 판은 위로 by0 만큼 당겨 그렸다
        l.uv = (l.uv[0], l.uv[1] + by0 * TS / ATLAS_H)
    obs[ribbon.name] = ob
    # 몸통에 매단다(월드 위치는 그대로)
    bpy.context.view_layer.update()
    for name, o in obs.items():
        if name != "boot_body":
            o.parent = obs["boot_body"]
            o.matrix_parent_inverse = obs["boot_body"].matrix_world.inverted()
    bpy.context.view_layer.update()
    return obs
