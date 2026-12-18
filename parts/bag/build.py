"""크로스백 제작 코드.  build(spec) 하나를 내놓는다.  (위치만 움직이는 부위 = rigid)

만드는 방법 (RULES 6번을 지키는 방식)
1. 기준 그림 두 장(앞·옆)에서 **재는 것**: 몸통의 좌우 끝(앞 그림)과 앞뒤 끝(옆 그림)을 높이별로 읽은 표,
   손잡이·옆 고리의 바깥/안쪽 선 위의 점, 참의 높이별 폭(바깥 윤곽 1개), 요소별 대표색.
2. 형태: 몸통은 높이마다 "앞 그림의 폭 x 옆 그림의 두께"인 둥근 네모 고리를 쌓는다(두 각도 모두 맞는 입체).
   참은 높이마다 "앞 그림의 폭 x 옆 그림의 폭"인 마름모 단면을 쌓는다.
3. 텍스처: 아래 상수(다각형, 선, 타원, 그라데이션 색)로 코드가 새로 그린다. 기준 그림의 픽셀은 쓰지 않는다.
   앞 그림 좌표로 그린 판(FRONT)과 옆 그림 좌표로 그린 판(SIDE)을 한 장에 넣고, 면이 향하는 쪽에 따라 고른다.

좌표: 아래 숫자는 기준 그림의 픽셀 번호. (fx, fy) = 앞 그림, (sx, sy) = 옆 그림. 두 그림의 높이는
      origin_px 차이(DY)만큼 어긋난다. 월드 좌표는 partlib.px_to_world 로만 바꾼다.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import partlib  # noqa: E402

PART = "bag"

# ------------------------------------------------------------------ 몸통 (앞 그림 + 옆 그림에서 잰 표)
# 앞 그림에서 몸통은 기울어 있다: 윗변·아랫변의 왼쪽 끝 높이와 오른쪽 끝 높이(fy).
# 옆 그림의 몸통 높이(sy 100~532 = fy 119~551)와 어긋나서 두 그림의 중간값으로 잡았다.
TOP_L, TOP_R = 131.0, 150.0
BOT_L, BOT_R = 552.0, 586.0
# t(0=윗변, 1=아랫변) 별 앞 그림 좌우 끝 fx
BODY_X = [(0.00, 115, 478), (0.03, 86, 500), (0.08, 70, 508), (0.20, 62, 513), (0.40, 57, 512),
          (0.60, 49, 508), (0.80, 43, 507), (0.93, 43, 507), (0.98, 50, 500), (1.00, 62, 485)]
# t 별 옆 그림 앞뒤 끝 sx (왼쪽 = 앞). 아래가 두껍고 위가 얇다.
BODY_Y = [(0.00, 40, 124), (0.03, 30, 134), (0.06, 26, 139), (0.10, 21, 147), (0.20, 14, 154),
          (0.33, 7, 166), (0.45, 3, 174), (0.60, 0, 184), (0.72, 1, 190), (0.80, 1, 190),
          (0.86, 1, 174), (0.89, 9, 167), (0.93, 12, 157), (0.96, 16, 148), (1.00, 32, 134)]
BODY_T = [0.0, 0.03, 0.08, 0.20, 0.33, 0.45, 0.60, 0.72, 0.80, 0.86, 0.93, 0.98, 1.0]
RING_N = 16            # 고리 한 바퀴의 점 수
RING_P = 0.30          # 둥근 네모의 둥글기(작을수록 네모)

# 덮개: 몸통 위쪽 3분의 1 을 덮는 껍질. 아랫변의 왼쪽/오른쪽 끝 높이(fy), 몸통보다 부푼 두께(px)
FLAP_BOT_L, FLAP_BOT_R = 252.0, 290.0
FLAP_PUFF = 3.0
FLAP_S = [0.0, 0.05, 0.14, 0.35, 0.65, 1.0]

# ------------------------------------------------------------------ 띠·버클·장식 (앞 그림)
STRAP_L_LEFT = [(143, 128), (125, 255), (103, 420), (98, 580)]      # 왼쪽 세로 띠의 왼변
STRAP_L_RIGHT = [(187, 128), (160, 260), (146, 420), (158, 584)]    # 오른변
STRAP_L_FY = [126, 160, 200, 255, 300, 360, 420, 480, 530, 557]
STRAP_R = dict(x0=334, x1=374, fy0=395, fy1=566)                    # 오른쪽 짧은 띠
PLATE = [(118, 262), (162, 262), (143, 425), (102, 425)]            # 은색 버클 판(사다리꼴)
PLATE_GAP = (124, 282, 152, 302)                                    # 버클 틀 안의 빈 칸
PLATE_MARKS = [(118, 326, 146, 340), (113, 345, 141, 358), (113, 364, 141, 375), (112, 378, 140, 387)]
DIAMOND = [(240, 405), (288, 460), (241, 518), (193, 452)]          # 가운데 마름모 장식
DIAMOND_C = (240, 458)
DIAMOND_RING = (0.88, 0.66)     # 은색 테의 바깥·안쪽(마름모 크기에 대한 비율). 그 밖은 먹선
LOCK = (342, 395, 378, 440)                                         # 붉은 자물쇠
CROSS_BAR = [(342, 352), (362, 344), (392, 352), (388, 362), (366, 358), (346, 364)]   # 오른쪽 버클의 가로 날개
CROSS_SPIKE = [(366, 292), (372, 292), (374, 350), (362, 350)]
CLASP = dict(cx=247, cy=355, rx=10, ry=22)                          # 가운데 잠금 고리
RIVETS = [(143, 245, 5), (258, 255, 5), (452, 250, 5)]

# ------------------------------------------------------------------ 손잡이 (앞 그림의 바깥 선·안쪽 선 위의 점)
HANDLE = [((150, 165), (213, 165)), ((150, 135), (213, 135)), ((155, 105), (205, 105)), ((168, 72), (205, 65)),
          ((180, 48), (208, 50)), ((192, 26), (214, 35)), ((207, 13), (232, 34)), ((270, 3), (270, 38)),
          ((330, 2), (330, 44)), ((390, 2), (395, 47)), ((440, 13), (432, 46)), ((463, 33), (447, 60)),
          ((473, 62), (445, 75)), ((473, 95), (436, 95)), ((468, 125), (421, 125)), ((465, 168), (415, 168))]
HANDLE_SQUASH = 0.935       # 옆 그림의 손잡이가 더 낮아서 fy 140 을 기준으로 세로를 줄인다
HANDLE_LIGHT = (5, 7)       # 밝게 빛나는 구간(점 번호)
HANDLE_DARK = (7, 11)       # 검은 구간
HANDLE_FOOT = (2, 14)       # 이 번호 앞/뒤의 다리 밑동은 버클이라 어둡다
OUTLINE_W = 8.0             # 바깥 먹선 굵기(절반은 형태 밖으로 나가 안 보인다)
HANDLE_BASE = [(158, 203), (428, 466)]   # 손잡이 밑 받침(옆 그림 sy 80~100 의 회색 덩어리) fx 범위
HANDLE_BASE_FY, HANDLE_BASE_SX = (100, 126), (66, 96)
# 옆 그림에서 잰 손잡이 두 개의 앞뒤 위치: (fy 99 에서의 sx 중심, 위로 갈수록 기우는 정도 sx/px, 반 두께)
HANDLE_FRONT = dict(c=43.0, lean=10.0 / 60.0, half=17.0)
HANDLE_BACK = dict(c=122.0, lean=-4.0 / 60.0, half=16.0)
# 옆 고리(끈): 앞 그림에서의 가운데 선, 굵기. 옆 그림에서의 중심 sx 와 반 폭.
LOOP_L = dict(pts=[(62, 240), (30, 260), (14, 292), (6, 335), (6, 385), (10, 408), (50, 424)], w=20.0)
LOOP_R = dict(pts=[(505, 282), (538, 294), (545, 335), (550, 365), (556, 395), (554, 430), (545, 455), (505, 474)],
              w=24.0)
LOOP_SX, LOOP_HALF = 80.0, 13.0
# 어깨끈 꼬투리(의상 하네스와 이어질 자리). 앞 그림에서는 오른쪽 위로, 옆 그림에서는 앞쪽으로 나간다.
STUB = dict(a=(455, 41, 33), b=(602, 44, -14), h=22.0, thick=6.0)   # (fx, fy, sx)

# ------------------------------------------------------------------ 참 (아래로 달린 것)
CHARM_SX = 160.0                                                    # 옆 그림에서 참이 달린 앞뒤 위치
CHARM_L = dict(pivot=(30, 425), chain_to=(33, 564), chain_w=14.0, rows=(562, 697), win=(0, 62))
CHARM_R = dict(pivot=(512, 468), chain_to=(489, 590), chain_w=9.0, rows=(590, 692), win=(468, 508),
               side_rows=(541, 658), side_win=(138, 184), model=(575, 684))
CHARM_LEVELS = 14

# ------------------------------------------------------------------ 색 (기준 그림 영역별 중앙값)
C_LEATHER_TOP = (88, 81, 85)
C_LEATHER_MID = (84, 76, 81)
C_LEATHER_LOW = (84, 75, 79)
C_STRAP_LOW = (71, 58, 64)
C_INK = (24, 20, 22)
C_HANDLE_MID = (169, 150, 151)
C_HANDLE_EDGE = (62, 51, 53)
C_HANDLE_TOP = (99, 87, 94)
C_SILVER = (219, 212, 212)
C_CAP = (105, 96, 100)
C_SILVER_MID = (182, 172, 170)
C_LOCK = (104, 64, 73)
C_HL = (241, 232, 231)
C_HL_MID = (188, 178, 177)
C_NEARWHITE = (250, 249, 249)
C_CHARM_MID = (187, 171, 166)
C_CHARM_CORE = (244, 242, 240)
C_CHARM_INK = (38, 32, 29)
C_STUB = (135, 120, 122)
C_RIVET = (201, 163, 163)
C_SIDE_LOW = (88, 79, 82)
C_SIDE_TOP = (80, 73, 77)
C_SIDE_STRAP = (90, 79, 82)
C_SIDE_HANDLE = (73, 66, 70)

# 덮개의 빛 받는 면(앞 그림)
FLAP_HL = [((100, 140), (140, 138), (140, 158), (96, 160)),
           ((192, 160), (205, 142), (275, 140), (326, 146), (326, 157), (250, 161))]
FLAP_HL_MID = [((326, 148), (470, 158), (470, 163), (326, 157)),
               ((82, 165), (88, 165), (79, 236), (74, 236)),
               ((430, 163), (472, 163), (466, 195), (458, 240), (450, 240), (452, 195), (440, 180)),
               ((150, 130), (183, 130), (181, 150), (146, 150))]
FLAP_BLOB = dict(cx=88, cy=240, rx=9, ry=7)
FLAP_EDGE = [(72, 250), (150, 262), (300, 280), (450, 292), (464, 272)]
POCKET_LINE = [(162, 388), (235, 404), (330, 410), (470, 414)]

# 옆 그림의 옆면 장식
SIDE_STRAP = (62, 100, 98, 345)
SIDE_LADDER = dict(x0=68, x1=88, ys=[220, 227, 234, 241, 248, 255], h=3.5, rail_y=(218, 272))
SIDE_DOTS = [(78, 135, 4, 4, "mid"), (79, 197, 7, 6, "hi"), (78, 208, 4, 4, "hi"), (78, 355, 5, 4, "hi")]
SIDE_BARS = [(92, 300, 97, 335, "hi"), (57, 290, 60, 330, "mid"), (73, 362, 80, 385, "hi"),
             (95, 345, 100, 360, "mid"), (4, 362, 9, 432, "hi"), (153, 345, 166, 372, "hi"),
             (155, 330, 162, 342, "hi")]
SIDE_CHAIN = (157, 372, 165, 452)

# ------------------------------------------------------------------ 텍스처 배치
S = 2                   # 기준 그림 1px = 2 텍셀
SS = 2                  # 그릴 때 한 번 더 키웠다가 줄인다
ATLAS_W, ATLAS_H = 2048, 1536
SIDE_OFF = (1240, 0)    # 옆 판이 놓이는 자리(텍셀)
SWATCH = (1800, 100)    # 무늬 없는 가죽색 자리(텍셀)


# ================================================================== 도우미
def lerp_table(table, t):
    ts = [r[0] for r in table]
    return [float(np.interp(t, ts, [r[k] for r in table])) for k in range(1, len(table[0]))]


def poly_interp(pts, fy):
    """(fx, fy) 꺾은선에서 높이 fy 의 fx."""
    return float(np.interp(fy, [p[1] for p in pts], [p[0] for p in pts]))


class Geo:
    """앞 그림 좌표 (fx, fy) + 옆 그림 좌표 sx -> 월드 좌표."""

    def __init__(self, spec):
        self.spec = spec
        self.vf = partlib.get_view(spec, "front")
        self.vs = partlib.get_view(spec, "side")
        self.m = self.vf["m_per_px"]
        self.dy = self.vf["origin_px"][1] - self.vs["origin_px"][1]     # sy = fy - dy

    def w(self, fx, fy, sx):
        depth = (sx - self.vs["origin_px"][0]) * self.vs["m_per_px"]
        return partlib.px_to_world(self.spec, fx, fy, depth, "front")

    def body_t(self, fy):
        return float(np.clip((fy - (TOP_L + TOP_R) / 2) / ((BOT_L + BOT_R) / 2 - (TOP_L + TOP_R) / 2), 0, 1))

    def front_sx(self, fy):
        """몸통(덮개 포함) 앞면의 sx."""
        sx = lerp_table(BODY_Y, self.body_t(fy))[0]
        if fy < (FLAP_BOT_L + FLAP_BOT_R) / 2:
            sx -= FLAP_PUFF
        return sx


class Canvas:
    def __init__(self, w, h, base):
        from PIL import Image, ImageDraw
        self.k = S * SS
        self.size = (w, h)
        self.im = Image.new("RGB", (w * self.k, h * self.k), base)
        self.d = ImageDraw.Draw(self.im)

    def _p(self, pts):
        return [(x * self.k, y * self.k) for x, y in pts]

    def vgrad(self, stops):
        """세로 그라데이션: [(y, 색), ...]"""
        w, h = self.size
        ys = np.arange(h * self.k) / self.k
        arr = np.stack([np.interp(ys, [s[0] for s in stops], [s[1][c] for s in stops]) for c in range(3)], -1)
        from PIL import Image, ImageDraw
        self.im = Image.fromarray(np.repeat(arr[:, None, :], w * self.k, 1).astype(np.uint8), "RGB")
        self.d = ImageDraw.Draw(self.im)

    def poly(self, pts, color):
        self.d.polygon(self._p(pts), fill=color)

    def line(self, pts, color, width):
        self.d.line(self._p(pts), fill=color, width=int(round(width * self.k)), joint="curve")

    def rect(self, r, color):
        x0, y0, x1, y1 = r
        self.d.rectangle([x0 * self.k, y0 * self.k, x1 * self.k, y1 * self.k], fill=color)

    def ellipse(self, cx, cy, rx, ry, color):
        self.d.ellipse([(cx - rx) * self.k, (cy - ry) * self.k, (cx + rx) * self.k, (cy + ry) * self.k], fill=color)

    def array(self):
        from PIL import Image
        w, h = self.size
        return np.asarray(self.im.resize((w * S, h * S), Image.LANCZOS))


# ================================================================== 기준 그림에서 참의 폭 재기(바깥 윤곽)
def row_extent(spec, view, rows, win, n):
    """참의 바깥 윤곽: 높이 n 단계마다 왼쪽 끝·오른쪽 끝 픽셀."""
    ref = partlib.load_ref(spec, view)
    fig = ref.min(-1) < 0.975
    out = []
    for y in np.linspace(rows[0], rows[1], n):
        band = fig[max(0, int(y) - 1):int(y) + 2, win[0]:win[1]].any(0)
        xs = np.nonzero(band)[0]
        if len(xs) == 0:
            c = (win[0] + win[1]) / 2
            out.append((y, c - 1.0, c + 1.0))
        else:
            out.append((y, win[0] + xs.min(), win[0] + xs.max() + 1.0))
    return out


# ================================================================== 텍스처 그리기
def handle_stations():
    out = []
    for o, i in HANDLE:
        sq = lambda p: (p[0], 140 - (140 - p[1]) * HANDLE_SQUASH if p[1] < 140 else p[1])
        out.append((sq(o), sq(i)))
    return out


def loop_edges(loop):
    pts = np.asarray(loop["pts"], float)
    outer, inner = [], []
    cx = pts[:, 0].mean()
    for k in range(len(pts)):
        a, b = pts[max(k - 1, 0)], pts[min(k + 1, len(pts) - 1)]
        t = (b - a) / np.hypot(*(b - a))
        n = np.array([t[1], -t[0]])
        if k in (0, len(pts) - 1):
            n = np.array([0.0, -1.0 if k == 0 else 1.0])       # 몸통에 붙는 끝은 세로로 자른다
        elif (pts[k, 0] - 290) * n[0] < 0:
            n = -n                                              # 바깥쪽 = 가방에서 멀어지는 쪽
        if k in (0, len(pts) - 1) and False:
            pass
        outer.append(tuple(pts[k] + n * loop["w"] / 2))
        inner.append(tuple(pts[k] - n * loop["w"] / 2))
    return outer, inner


def charm_paint(cv, prof):
    """참 한 개: 바깥 윤곽 다각형을 중간색으로, 가운데를 밝게, 테두리를 먹선으로."""
    left = [(l, y) for y, l, r in prof]
    right = [(r, y) for y, l, r in prof]
    cv.poly(left + right[::-1], C_CHARM_MID)
    core_l = [((l + r) / 2 - (r - l) * 0.15, y) for y, l, r in prof]
    core_r = [((l + r) / 2 + (r - l) * 0.15, y) for y, l, r in prof]
    cv.poly(core_l + core_r[::-1], C_CHARM_CORE)
    cv.line(left + right[::-1] + [left[0]], C_CHARM_INK, 5)


def paint_front(spec, charm_l, charm_r):
    w, h = partlib.get_view(spec, "front")["ref_size"]
    cv = Canvas(w, h, C_LEATHER_MID)
    cv.vgrad([(130, C_LEATHER_TOP), (300, C_LEATHER_MID), (590, C_LEATHER_LOW)])
    # 몸통 바깥 먹선, 옆 고리 먹선
    ts = np.linspace(0, 1, 30)
    left = [(lerp_table(BODY_X, t)[0], TOP_L + t * (BOT_L - TOP_L)) for t in ts]
    right = [(lerp_table(BODY_X, t)[1], TOP_R + t * (BOT_R - TOP_R)) for t in ts]
    cv.line(left + right[::-1] + [left[0]], C_INK, OUTLINE_W)
    for loop in (LOOP_L, LOOP_R):
        for edge in loop_edges(loop):
            cv.line(edge, C_INK, OUTLINE_W)
    # 덮개의 빛
    for p in FLAP_HL:
        cv.poly(p, C_HL)
    for p in FLAP_HL_MID:
        cv.poly(p, C_HL_MID)
    cv.ellipse(FLAP_BLOB["cx"], FLAP_BLOB["cy"], FLAP_BLOB["rx"], FLAP_BLOB["ry"], C_HL)
    cv.line(FLAP_EDGE, C_INK, 4)
    cv.line(POCKET_LINE, C_INK, 3)
    # 왼쪽 세로 띠
    lo = [p for p in STRAP_L_LEFT if p[1] >= 420] + [p for p in STRAP_L_RIGHT if p[1] >= 420][::-1]
    cv.poly(lo, C_STRAP_LOW)
    cv.line(STRAP_L_LEFT, C_INK, 3)
    cv.line(STRAP_L_RIGHT, C_INK, 3)
    # 은색 버클 판
    cv.poly(PLATE, C_SILVER)
    cv.line(PLATE + [PLATE[0]], C_INK, 3)
    cv.rect(PLATE_GAP, C_INK)
    for i, r in enumerate(PLATE_MARKS):
        cv.rect(r, C_LEATHER_MID if i == 1 else C_INK)
    # 오른쪽 띠, 자물쇠, 날개 버클
    s = STRAP_R
    cv.rect((s["x0"], s["fy0"], s["x1"], s["fy1"]), C_LEATHER_LOW)
    cv.line([(s["x0"], s["fy0"]), (s["x0"], s["fy1"]), (s["x1"], s["fy1"]), (s["x1"], s["fy0"])], C_INK, 3)
    cv.rect(LOCK, C_LOCK)
    cv.line([(LOCK[0], LOCK[1]), (LOCK[2], LOCK[1]), (LOCK[2], LOCK[3]), (LOCK[0], LOCK[3]), (LOCK[0], LOCK[1])],
            C_INK, 2)
    cv.poly(CROSS_BAR, C_SILVER)
    cv.poly(CROSS_SPIKE, C_SILVER_MID)
    cv.line([(354, 362), (354, 392)], C_SILVER, 4)
    cv.line([(378, 362), (378, 390)], C_SILVER, 4)
    # 마름모 장식: 은색 테두리, 어두운 안쪽, 가운데에서 꼭짓점으로 가는 선
    cv.poly(DIAMOND, C_INK)
    c = np.asarray(DIAMOND_C, float)
    sc = lambda k: [tuple(c + (np.asarray(p) - c) * k) for p in DIAMOND]
    cv.poly(sc(DIAMOND_RING[0]), C_SILVER)
    cv.poly(sc(DIAMOND_RING[1]), C_LEATHER_LOW)
    for p in sc(DIAMOND_RING[1]):
        cv.line([DIAMOND_C, p], C_SILVER, 3)
    # 가운데 잠금 고리, 징
    cv.ellipse(CLASP["cx"], CLASP["cy"], CLASP["rx"], CLASP["ry"], C_SILVER_MID)
    cv.ellipse(CLASP["cx"], CLASP["cy"] - 4, CLASP["rx"] - 3.5, CLASP["ry"] - 12, C_INK)
    for x, y, r in RIVETS:
        cv.ellipse(x, y, r, r, C_RIVET)
    # 손잡이: 다리는 회색, 위는 검정, 왼쪽 위는 빛
    st = handle_stations()
    for k in range(len(st) - 1):
        col = C_HANDLE_MID
        if HANDLE_LIGHT[0] <= k < HANDLE_LIGHT[1]:
            col = C_NEARWHITE
        elif HANDLE_DARK[0] <= k < HANDLE_DARK[1]:
            col = C_HANDLE_TOP
        elif k < HANDLE_FOOT[0] or k >= HANDLE_FOOT[1]:
            col = C_LEATHER_TOP
        cv.poly([st[k][0], st[k + 1][0], st[k + 1][1], st[k][1]], col)
    cv.line([o for o, _ in st], C_INK, OUTLINE_W)
    cv.line([i for _, i in st], C_INK, OUTLINE_W)
    for foot in ((153, 110, 207, 130), (424, 122, 470, 140)):     # 손잡이 밑 고리
        x0, y0, x1, y1 = foot
        cv.line([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], C_SILVER_MID, 2.5)
    # 어깨끈 꼬투리
    a, b = STUB["a"], STUB["b"]
    hh = STUB["h"] / 2
    cv.poly([(a[0] + 12, a[1] - hh), (522, 42 - hh), (522, 42 + hh), (a[0] + 12, a[1] + hh)], C_NEARWHITE)
    cv.poly([(522, 42 - hh), (b[0], b[1] - hh), (b[0], b[1] + hh), (522, 42 + hh)], C_STUB)
    cv.line([(a[0] + 12, a[1] - hh), (b[0], b[1] - hh)], C_INK, 3)
    cv.line([(a[0] + 12, a[1] + hh), (b[0], b[1] + hh)], C_INK, 3)
    # 옆 고리는 가죽색 그대로(바탕). 참과 사슬
    for ch, prof in ((CHARM_L, charm_l), (CHARM_R, charm_r)):
        p, q, cw = ch["pivot"], ch["chain_to"], ch["chain_w"]
        cv.line([p, q], C_CHARM_INK, cw)
        cv.line([p, q], C_CHARM_MID, cw - 5)
        charm_paint(cv, prof)
    return cv.array()


def paint_side(spec, charm_side):
    w, h = partlib.get_view(spec, "side")["ref_size"]
    cv = Canvas(w, h, C_SIDE_LOW)
    cv.vgrad([(100, C_SIDE_TOP), (250, C_SIDE_TOP), (450, C_SIDE_LOW)])
    dy = partlib.get_view(spec, "front")["origin_px"][1] - partlib.get_view(spec, "side")["origin_px"][1]
    ts = np.linspace(0, 1, 30)
    top, bot = (TOP_L + TOP_R) / 2 - dy, (BOT_L + BOT_R) / 2 - dy
    fr = [(lerp_table(BODY_Y, t)[0], top + t * (bot - top)) for t in ts]
    bk = [(lerp_table(BODY_Y, t)[1], top + t * (bot - top)) for t in ts]
    cv.line(fr + bk[::-1] + [fr[0]], C_INK, OUTLINE_W)
    cv.rect((0, 0, w, 96), C_SIDE_HANDLE)                           # 손잡이 높이
    cv.rect((HANDLE_BASE_SX[0], 78, HANDLE_BASE_SX[1], 100), C_CAP)
    for hx, hy in ((42, 68), (48, 66)):
        cv.ellipse(hx, hy, 2.5, 6, C_SILVER)
    cv.rect((0, 8, 24, 34), C_SIDE_HANDLE)
    cv.rect((8, 15, 24, 26), C_STUB)
    col = {"hi": C_SILVER, "mid": C_SILVER_MID}
    x0, y0, x1, y1 = SIDE_STRAP
    cv.rect(SIDE_STRAP, C_SIDE_STRAP)
    cv.line([(x0, y0), (x0, y1)], C_INK, 3)
    cv.line([(x1, y0), (x1, y1)], C_INK, 3)
    lad = SIDE_LADDER
    cv.rect((lad["x0"] - 4, lad["rail_y"][0], lad["x1"] + 5, lad["rail_y"][1]), C_INK)
    for y in lad["ys"]:
        cv.rect((lad["x0"], y, lad["x1"], y + lad["h"]), C_SILVER)
    for x, y, rx, ry, c in SIDE_DOTS:
        cv.ellipse(x, y, rx, ry, col[c])
    for bx0, by0, bx1, by1, c in SIDE_BARS:
        cv.rect((bx0, by0, bx1, by1), col[c])
    cx0, cy0, cx1, cy1 = SIDE_CHAIN
    cv.rect((cx0 - 3, cy0, cx1 + 3, cy1), C_CHARM_INK)
    cv.rect((cx0, cy0, cx1, cy1), C_CHARM_MID)
    charm_paint(cv, charm_side)
    return cv.array()


# ================================================================== 메시 도우미
class UV:
    def __init__(self, geo):
        self.geo = geo
        self.fw, self.fh = geo.vf["ref_size"]
        self.sw, self.sh = geo.vs["ref_size"]

    def front(self, co):
        px, py = partlib.world_to_px(self.geo.spec, co[0], co[1], co[2], "front")
        px, py = np.clip(px, 0.5, self.fw - 0.5), np.clip(py, 0.5, self.fh - 0.5)
        return (px * S / ATLAS_W, 1 - py * S / ATLAS_H)

    def side(self, co):
        px, py = partlib.world_to_px(self.geo.spec, co[0], co[1], co[2], "side")
        px, py = np.clip(px, 0.5, self.sw - 0.5), np.clip(py, 0.5, self.sh - 0.5)
        return ((SIDE_OFF[0] + px * S) / ATLAS_W, 1 - (SIDE_OFF[1] + py * S) / ATLAS_H)

    def plain(self, co):
        return ((SWATCH[0] + 20) / ATLAS_W, 1 - (SWATCH[1] + 20) / ATLAS_H)


def make_object(name, verts, faces, mat, uv, mode="auto", back="plain", pivot=None, parent=None):
    """mode: auto = 면이 향하는 쪽으로 앞 판/옆 판을 고른다. front = 모두 앞 판.
    back: 뒤를 보는 면에 쓸 것(plain = 무늬 없는 가죽, front = 앞 판과 같은 그림)."""
    import bmesh
    verts = np.asarray(verts, float)
    piv = np.zeros(3) if pivot is None else np.asarray(pivot, float)
    ob = partlib.new_mesh_object(name, verts - piv, faces, mat)
    ob.location = tuple(piv)
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    me.update()
    layer = me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
        n = poly.normal
        if mode == "front":
            fn = uv.front
        elif abs(n.z) > 0.85:
            fn = uv.plain
        elif n.y < 0 and abs(n.y) >= abs(n.x):
            fn = uv.front
        elif abs(n.x) > 0.3:
            fn = uv.side
        elif back == "front":
            fn = uv.front
        else:
            fn = uv.plain
        for li in poly.loop_indices:
            co = np.asarray(me.vertices[me.loops[li].vertex_index].co) + piv
            layer.data[li].uv = fn(co)
    if parent is not None:
        ob.parent = parent
    return ob


class Mesh:
    def __init__(self):
        self.v, self.f = [], []

    def add(self, verts, faces):
        o = len(self.v)
        self.v += [tuple(p) for p in verts]
        self.f += [tuple(i + o for i in f) for f in faces]

    def box_strip(self, stations):
        """stations: [(a_front, b_front, a_back, b_back)] 네 점씩. 이웃한 것끼리 네모 통으로 잇고 양 끝을 막는다."""
        o = len(self.v)
        for s in stations:
            self.v += [tuple(p) for p in s]
        n = len(stations)
        for k in range(n - 1):
            a, b = o + 4 * k, o + 4 * (k + 1)
            for i, j in ((0, 1), (1, 3), (3, 2), (2, 0)):
                self.f.append((a + i, a + j, b + j, b + i))
        self.f.append((o, o + 1, o + 3, o + 2))
        e = o + 4 * (n - 1)
        self.f.append((e, e + 2, e + 3, e + 1))


def ring(geo, fy_l, fy_r, xl, xr, y0, y1):
    cx, hw = (xl + xr) / 2, (xr - xl) / 2
    cy, hd = (y0 + y1) / 2, (y1 - y0) / 2
    out = []
    for k in range(RING_N):
        a = 2 * np.pi * k / RING_N
        c, s = np.cos(a), np.sin(a)
        fx = cx + hw * np.sign(c) * abs(c) ** RING_P
        sx = cy + hd * np.sign(s) * abs(s) ** RING_P
        fy = fy_l + (fx - xl) / (xr - xl) * (fy_r - fy_l)
        out.append(geo.w(fx, fy, sx))
    return out


def ring_stack(rings, cap_top=True, cap_bottom=True):
    m = Mesh()
    n = RING_N
    for r in rings:
        m.v += r
    for k in range(len(rings) - 1):
        for i in range(n):
            a, b = k * n + i, k * n + (i + 1) % n
            m.f.append((a, b, b + n, a + n))
    if cap_top:
        m.f.append(tuple(range(n)))
    if cap_bottom:
        o = (len(rings) - 1) * n
        m.f.append(tuple(o + i for i in range(n))[::-1])
    return m


# ================================================================== 요소별 형태
def body_ring(geo, t, puff=0.0):
    xl, xr = lerp_table(BODY_X, t)
    y0, y1 = lerp_table(BODY_Y, t)
    return (TOP_L + t * (BOT_L - TOP_L), TOP_R + t * (BOT_R - TOP_R), xl - puff, xr + puff, y0 - puff, y1 + puff)


def build_body(geo):
    return ring_stack([ring(geo, *body_ring(geo, t)) for t in BODY_T])


def build_flap(geo):
    rings = []
    for s in FLAP_S:
        fy_l = TOP_L - FLAP_PUFF + s * (FLAP_BOT_L - TOP_L + FLAP_PUFF)
        fy_r = TOP_R - FLAP_PUFF + s * (FLAP_BOT_R - TOP_R + FLAP_PUFF)
        t = geo.body_t((fy_l + fy_r) / 2 + FLAP_PUFF)
        _, _, xl, xr, y0, y1 = body_ring(geo, t, FLAP_PUFF)
        rings.append(ring(geo, fy_l, fy_r, xl, xr, y0, y1))
    # 아래 끝은 몸통 쪽으로 접어 넣어 틈을 막는다
    t = geo.body_t((FLAP_BOT_L + FLAP_BOT_R) / 2)
    _, _, xl, xr, y0, y1 = body_ring(geo, t, -2.0)
    rings.append(ring(geo, FLAP_BOT_L, FLAP_BOT_R, xl, xr, y0, y1))
    return ring_stack(rings, cap_top=True, cap_bottom=False)


def plate_box(geo, m, pts, lift, sink=6.0):
    """앞면 위에 얇게 띄운 판(다각형 px). lift = 앞면에서 띄우는 px."""
    n = len(pts)
    front = [geo.w(x, y, geo.front_sx(y) - lift) for x, y in pts]
    back = [geo.w(x, y, geo.front_sx(y) + sink) for x, y in pts]
    faces = [tuple(range(n))] + [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    m.add(front + back, faces)


def build_straps(geo):
    m = Mesh()
    st = []
    for fy in STRAP_L_FY:
        xa, xb = poly_interp(STRAP_L_LEFT, fy), poly_interp(STRAP_L_RIGHT, fy)
        d = geo.front_sx(fy)
        st.append((geo.w(xa, fy, d - 3), geo.w(xb, fy, d - 3), geo.w(xa, fy, d + 6), geo.w(xb, fy, d + 6)))
    m.box_strip(st)
    s = STRAP_R
    st = []
    for fy in np.linspace(s["fy0"], s["fy1"], 5):
        d = geo.front_sx(fy)
        st.append((geo.w(s["x0"], fy, d - 3), geo.w(s["x1"], fy, d - 3),
                   geo.w(s["x0"], fy, d + 6), geo.w(s["x1"], fy, d + 6)))
    m.box_strip(st)
    plate_box(geo, m, PLATE, 7.0)
    plate_box(geo, m, DIAMOND, 4.0)
    plate_box(geo, m, CROSS_BAR, 6.0)
    plate_box(geo, m, CROSS_SPIKE, 5.0)
    plate_box(geo, m, [(LOCK[0], LOCK[1]), (LOCK[2], LOCK[1]), (LOCK[2], LOCK[3]), (LOCK[0], LOCK[3])], 6.0)
    return m


def band(geo, m, outer, inner, c_fn, half):
    st = []
    for o, i in zip(outer, inner):
        co, ci = c_fn(o[1]), c_fn(i[1])
        st.append((geo.w(o[0], o[1], co - half), geo.w(i[0], i[1], ci - half),
                   geo.w(o[0], o[1], co + half), geo.w(i[0], i[1], ci + half)))
    m.box_strip(st)


def build_handle(geo):
    m = Mesh()
    st = handle_stations()
    for h in (HANDLE_FRONT, HANDLE_BACK):
        c_fn = lambda fy, h=h: h["c"] - (99 - min(fy, 99)) * h["lean"] + max(fy - 99, 0) * 0.15 * np.sign(80 - h["c"])
        band(geo, m, [o for o, _ in st], [i for _, i in st], c_fn, h["half"])
    for loop in (LOOP_L, LOOP_R):
        outer, inner = loop_edges(loop)
        band(geo, m, outer, inner, lambda fy: LOOP_SX, LOOP_HALF)
    for x0, x1 in HANDLE_BASE:                                   # 손잡이 밑 받침(앞에서는 다리 뒤에 가린다)
        st = []
        for fy in HANDLE_BASE_FY:
            st.append((geo.w(x0, fy, HANDLE_BASE_SX[0]), geo.w(x1, fy, HANDLE_BASE_SX[0]),
                       geo.w(x0, fy, HANDLE_BASE_SX[1]), geo.w(x1, fy, HANDLE_BASE_SX[1])))
        m.box_strip(st)
    # 어깨끈 꼬투리
    a, b = np.asarray(STUB["a"], float), np.asarray(STUB["b"], float)
    d = np.array([b[0] - a[0], b[2] - a[2]])
    n = np.array([-d[1], d[0]]) / np.hypot(*d) * STUB["thick"] / 2
    hh = STUB["h"] / 2
    st = []
    for p in (a, b):
        st.append((geo.w(p[0] - n[0], p[1] - hh, p[2] - n[1]), geo.w(p[0] - n[0], p[1] + hh, p[2] - n[1]),
                   geo.w(p[0] + n[0], p[1] - hh, p[2] + n[1]), geo.w(p[0] + n[0], p[1] + hh, p[2] + n[1])))
    m.box_strip(st)
    return m


def build_charm(geo, ch, prof_x, prof_y):
    """prof_x: [(fy, 왼쪽 fx, 오른쪽 fx)], prof_y: [(fy, 앞 sx, 뒤 sx)] 같은 높이들. 마름모 단면을 쌓는다."""
    m = Mesh()
    p, q, cw = ch["pivot"], ch["chain_to"], ch["chain_w"]
    st = []
    for (x, y) in (p, q):
        st.append((geo.w(x - cw / 2, y, CHARM_SX - 3), geo.w(x + cw / 2, y, CHARM_SX - 3),
                   geo.w(x - cw / 2, y, CHARM_SX + 3), geo.w(x + cw / 2, y, CHARM_SX + 3)))
    m.box_strip(st)
    st = []
    for (fy, xl, xr), (_, y0, y1) in zip(prof_x, prof_y):
        xc, yc = (xl + xr) / 2, (y0 + y1) / 2
        st.append((geo.w(xl, fy, yc), geo.w(xc, fy, y0), geo.w(xc, fy, y1), geo.w(xr, fy, yc)))
    m.box_strip(st)
    return m


# ================================================================== build
def build(spec):
    geo = Geo(spec)
    n = CHARM_LEVELS

    # 참의 바깥 윤곽(높이별 폭)을 기준 그림에서 잰다
    cl = row_extent(spec, "front", CHARM_L["rows"], CHARM_L["win"], n)
    cl_y = [(y, CHARM_SX - max(2.5, (r - l) * 0.18), CHARM_SX + max(2.5, (r - l) * 0.18)) for y, l, r in cl]
    cr_f = row_extent(spec, "front", CHARM_R["rows"], CHARM_R["win"], n)
    cr_s = row_extent(spec, "side", CHARM_R["side_rows"], CHARM_R["side_win"], n)
    my = np.linspace(CHARM_R["model"][0], CHARM_R["model"][1], n)       # 두 그림의 높이 차를 중간으로 맞춘다
    cr = [(my[k], cr_f[k][1], cr_f[k][2]) for k in range(n)]
    cr_y = [(my[k], cr_s[k][1], cr_s[k][2]) for k in range(n)]
    cr_side_paint = [(my[k] - geo.dy, cr_s[k][1], cr_s[k][2]) for k in range(n)]

    # 텍스처 한 장
    atlas = np.zeros((ATLAS_H, ATLAS_W, 4), np.uint8)
    atlas[..., :3] = C_LEATHER_MID
    atlas[..., 3] = 255
    fa = paint_front(spec, cl, cr)
    sa = paint_side(spec, cr_side_paint)
    atlas[:fa.shape[0], :fa.shape[1], :3] = fa
    atlas[SIDE_OFF[1]:SIDE_OFF[1] + sa.shape[0], SIDE_OFF[0]:SIDE_OFF[0] + sa.shape[1], :3] = sa
    img = partlib.image_from_array(PART, "bag_atlas", atlas)
    mat = partlib.flat_material("bag_mat", image=img)
    uv = UV(geo)

    m = build_body(geo)
    body = make_object("bag_body", m.v, m.f, mat, uv)                  # 원점 = 월드 원점(가방 그림 중심)
    m = build_flap(geo)
    make_object("bag_flap", m.v, m.f, mat, uv, parent=body)
    m = build_straps(geo)
    make_object("bag_straps", m.v, m.f, mat, uv, mode="front", parent=body)
    m = build_handle(geo)
    make_object("bag_handle", m.v, m.f, mat, uv, back="front", parent=body)
    # 참: 매달린 위쪽 끝이 물체 원점
    m = build_charm(geo, CHARM_L, cl, cl_y)
    make_object("bag_charms_l", m.v, m.f, mat, uv, back="front", parent=body,
                pivot=geo.w(CHARM_L["pivot"][0], CHARM_L["pivot"][1], CHARM_SX))
    m = build_charm(geo, CHARM_R, cr, cr_y)
    make_object("bag_charms_r", m.v, m.f, mat, uv, back="front", parent=body,
                pivot=geo.w(CHARM_R["pivot"][0], CHARM_R["pivot"][1], CHARM_SX))
