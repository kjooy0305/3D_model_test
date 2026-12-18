"""팔: 붕대 쪽 (붕대 감은 아래팔 + 버클 띠 2개 + 장갑 손 + 손가락 5개).  build(spec) 하나를 내놓는다.

만드는 방법 (RULES 6번을 지키는 방식)
1. 형태: 기준 그림에서 줄마다 물체의 왼쪽 끝·오른쪽 끝을 재서(바깥 윤곽 1개) 그 폭을 지름으로 하는
   타원 단면 통을 세운다. 띠는 윗변·아랫변 꺾은선(아래 상수)을 팔 둘레로 감은 고리,
   손가락은 중심선·반지름(아래 상수)을 따라가는 통이고 마디 2곳에 고리가 있다.
2. 텍스처: 기준 그림 한 장과 같은 좌표계(정면 투영)의 그림을 코드가 새로 그린다.
   - 면 채우기(붕대 밝은 면, 장갑, 띠), 선(붕대 결, 손가락 사이 선, 버클 막대)은 전부 아래 상수.
   - 요소 안의 뚜렷한 면(붕대 그늘, 장갑 반사광, 드러난 손가락 살)만 요소당 4개까지 윤곽을 따서
     대표색 한 가지로 칠한다. 기준 그림의 픽셀은 붙이지 않는다.
3. UV 는 정면 투영이라 뒷면에도 같은 무늬가 돈다(붕대가 감긴 것처럼 보인다).

좌표: 아래 숫자는 모두 기준 그림의 픽셀(x, y). 월드 좌표는 partlib.px_to_world 로만 바꾼다.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import partlib  # noqa: E402

PART = "arm_bandage"

# ------------------------------------------------------------------ 색 (기준 그림에서 잰 대표색, sRGB 0~255)
C_LIGHT = (238, 233, 232)    # 붕대 밝은 면
C_SHADE = (202, 193, 194)    # 붕대 옅은 그늘(윤곽을 못 딴 곳의 기본값)
C_GREY = (140, 135, 140)     # 띠 밑 붕대의 짙은 그늘
C_GLOVE = (73, 67, 73)       # 장갑·위쪽 검은 띠·소매
C_STRAP = (82, 76, 78)       # 버클 띠
C_INK = (16, 13, 15)         # 먹선
C_SKIN = (212, 194, 195)     # 손가락 살
C_METAL = (225, 220, 220)    # 버클 금속

# ------------------------------------------------------------------ 팔·손 통: 고리를 놓는 줄(y)
ARM_YS = [22, 28, 40, 60, 80, 100, 120, 150, 180, 215, 250, 288, 330, 370, 400, 432, 470]
HAND_YS = [470, 500, 520, 545, 575, 610, 640, 658]
# 팔의 가장자리를 그림에서 그대로 잴 수 있는 줄 범위(띠에 가린 줄은 위아래에서 이어 붙인다)
ARM_LEFT_OK = [(22, 288), (358, 432), (504, 658)]
ARM_RIGHT_OK = [(22, 318), (392, 436), (504, 658)]
ARM_SIDES, HAND_SIDES, FINGER_SIDES = 10, 10, 6
ARM_DEPTH_RATIO = 0.82       # 팔 단면: 앞뒤 반지름 / 좌우 반지름
HAND_DEPTH_RATIO = 0.48      # 손등은 납작하다
WRIST_Y = 470                # 손목 분할(팔 통의 끝 = 손 통의 시작)

# ------------------------------------------------------------------ 띠(윗변, 아랫변 꺾은선과 세로줄 위치)
STRAPS = [
    dict(name="mid",
         top=[(32, 297), (45, 294), (70, 295), (112, 299), (150, 313), (168, 323), (176, 328), (178, 337)],
         bot=[(32, 350), (75, 349), (95, 352), (113, 360), (128, 372), (140, 385), (150, 382), (160, 376),
              (165, 367), (170, 356), (178, 346)],
         cols=[32, 50, 75, 105, 135, 152, 165, 172, 178]),
    dict(name="wrist",
         top=[(18, 442), (22, 438), (40, 436), (80, 442), (118, 445), (123, 450), (126, 458)],
         bot=[(16, 488), (22, 498), (60, 499), (100, 500), (117, 498), (121, 476), (126, 462)],
         cols=[17, 24, 45, 75, 100, 117, 122, 126]),
]
STRAP_DEPTH_RATIO = 0.86     # 띠 고리의 앞뒤 반지름 / 좌우 반지름 (팔보다 조금 크게)
# 버클 막대(밝은 선): (x0, y0, x1, y1, 굵기)
BUCKLE_BARS = [
    (80, 299, 75, 337, 2.0), (86, 300, 82, 338, 2.0),
    (119, 306, 113, 347, 2.2), (129, 308, 123, 350, 2.2), (141, 313, 135, 355, 2.2),
    (71, 449, 71, 490, 5.0),
]
BUCKLE_FRAME = dict(rect=(48, 452, 65, 486), width=3.0, inner=(104, 98, 102))   # 손목 버클 네모 고리
STRAP_TAB = [(24, 489), (54, 487), (55, 495), (30, 497)]                         # 손목 띠 밑의 밝은 조각

# ------------------------------------------------------------------ 위쪽 검은 띠(커프)와 소매 경계
CUFF_LINE = [(88, 108), (96, 101), (106, 95), (120, 91), (150, 88), (168, 92), (185, 103), (205, 120),
             (222, 138), (238, 160), (244, 172)]         # 이 선 위·오른쪽이 검은 띠
CUFF_MARKS = [                                            # 흰 점무늬: (종류, 수치)
    ("rect", (133, 61, 146, 67)),
    ("arc", (176, 58, 200, 78, 95, 200, 3.0)),            # 타원 상자, 시작각, 끝각, 굵기
    ("line", (181, 73, 200, 80, 1.6)),
]
SLEEVE_LINE = [(36, 374), (75, 377), (100, 377), (122, 368), (145, 372)]   # 이 선 아래는 검은 소매
UNDER_STRAP_GREY = [(40, 352), (75, 352), (75, 376), (38, 374)]            # 띠 밑 붕대의 그늘 조각
SLEEVE_SLITS = [                                          # 소매의 터진 틈으로 보이는 붕대
    [(41, 417), (57, 407), (64, 410), (46, 419)],
    [(96, 408), (106, 406), (122, 424), (118, 428)],
]
SLEEVE_DOTS = [(68, 378, 3.0, 4.5), (72, 388, 3.0, 5.0), (80, 382, 3.0, 2.5), (79, 435, 2.5, 5.0)]  # cx, cy, rx, ry

# ------------------------------------------------------------------ 붕대 결(먹선): 꺾은선과 굵기
WRAP_LINES = [          # 손으로 잡은 선을 그림의 가장 어두운 자리로 옮겨 다시 잰 값
    ([(87.5, 110.0), (102.0, 110.3), (116.6, 114.1), (130.5, 108.0), (144.7, 110.0), (158.8, 112.4), (172.8, 115.3),
      (186.9, 118.0), (202.3, 116.3)], 2.5),
    ([(86.0, 139.0), (99.2, 132.9), (112.8, 127.7), (126.4, 122.0), (154.7, 112.0), (169.6, 114.0)], 2.5),
    ([(135.6, 145.2), (145.7, 152.1), (162.1, 158.7)], 3.0),
    ([(80.2, 145.2), (92.7, 153.1)], 3.5),
    ([(68.1, 174.8), (82.9, 176.1), (96.1, 171.6), (109.4, 167.3), (151.5, 158.2), (166.0, 161.8), (177.1, 173.3),
      (186.6, 185.5), (199.1, 191.4), (211.6, 197.2)], 3.0),
    ([(67.5, 184.2), (91.1, 204.9), (105.4, 197.8), (118.5, 194.2), (131.8, 192.0), (145.1, 189.4), (158.3, 186.8),
      (171.9, 186.6), (185.4, 188.4), (198.8, 191.8), (210.6, 198.7), (218.9, 211.2)], 4.0),
    ([(110.6, 197.2), (121.2, 206.8), (132.1, 216.0), (141.0, 227.2), (149.5, 238.6), (158.9, 249.5), (172.4, 259.2)], 3.5),
    ([(164.1, 187.1), (166.0, 200.9), (171.6, 213.0), (175.9, 225.6), (180.0, 238.3), (183.3, 251.2), (194.7, 261.8)], 3.0),
    ([(189.9, 188.9), (182.9, 207.6), (203.2, 225.2), (205.9, 237.6)], 2.2),
    ([(60.0, 229.0), (73.1, 222.3)], 3.0),
    ([(56.9, 260.7), (70.0, 256.8), (83.3, 252.9), (96.8, 249.8), (110.8, 251.2), (152.3, 254.8)], 3.5),
    ([(63.0, 290.9), (76.4, 289.9), (88.4, 280.0), (101.5, 282.2), (114.2, 286.7), (142.7, 281.9), (155.1, 287.2),
      (164.0, 300.3)], 3.0),
    ([(75.2, 242.0), (88.7, 242.0), (113.2, 245.4), (126.5, 244.1), (140.3, 245.1)], 2.5),
    ([(143.1, 245.4), (152.9, 256.4), (156.0, 270.9), (159.1, 285.5)], 3.5),
]
# 윤곽 4개에 못 든 붕대 그늘 면(손으로 잰 다각형)
SHADE_POLYS = [
    [(168, 196), (226, 204), (212, 235), (197, 268), (186, 296), (172, 296), (180, 250), (172, 215)],
    [(62, 200), (80, 203), (68, 250), (64, 290), (52, 290), (56, 240)],
]
# 손등·손가락 사이 선
HAND_LINES = [
    ([(46, 512), (43, 560), (41, 600), (27, 640), (26, 655)], 1.8),
    ([(47, 560), (45, 610), (45, 650)], 1.8),
    ([(48, 520), (58, 590), (70, 635), (80, 655)], 2.0),
    ([(88, 590), (104, 600), (110, 612)], 1.6),
    ([(20, 530), (30, 570), (12, 578)], 1.6),
]
HATCH = dict(x0=118, x1=160, y_top=697, y_bot=718, step=6.0, lean=8.0, width=1.2)   # 검지 끝의 빗금

# ------------------------------------------------------------------ 손가락: 중심선 (x, y, 반지름) 4점 = 뿌리, 마디1, 마디2, 끝
#   depth = 각 점이 손등 중심보다 카메라 쪽으로 나온 거리(px). 손가락이 앞으로 말려 있다.
FINGERS = [
    dict(name="pinky", pts=[(13, 645, 13), (23, 680, 12), (32, 702, 12.5), (46, 738, 13)], depth=[0, 4, 12, 22]),
    dict(name="ring", pts=[(35, 645, 10), (49, 680, 13), (58, 702, 12.5), (66, 735, 10)], depth=[0, 5, 14, 24]),
    dict(name="middle", pts=[(60, 645, 16), (76, 680, 13), (88, 714, 14), (128, 735, 12)], depth=[0, 6, 15, 26]),
    dict(name="index", pts=[(98, 645, 21), (115, 675, 11), (122, 705, 11), (154, 708, 12)], depth=[0, 6, 14, 20]),
    dict(name="thumb", pts=[(112, 652, 10), (124, 676, 10), (134, 686, 12), (157, 667, 12)], depth=[14, 18, 22, 26]),
]

FACE_SMOOTH = 1.6           # 면 윤곽을 따기 전에 마스크를 흐리는 정도(px)
OUTLINE_BANDAGE = 4.6       # 붕대·커프 쪽 바깥 먹선 굵기(y < OUTLINE_SPLIT_Y)
OUTLINE_SPLIT_Y = 300
CUFF_SHINE = dict(line=[(108, 47), (104, 70), (101, 93)], width=2.6, color=(176, 170, 176))   # 커프 왼쪽 모서리 반사광
S = 2       # 텍스처 배율(기준 그림 1px = 2 텍셀)
SS = 2      # 그릴 때 한 번 더 키웠다가 줄인다(계단 방지)
OUTLINE_W = 3.2


# ================================================================== 재기
def _largest_run(row):
    d = np.diff(np.r_[0, row.astype(int), 0])
    s, e = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    if len(s) == 0:
        return None
    i = int(np.argmax(e - s))
    return float(s[i]), float(e[i])


def measure_edges(ref):
    """줄마다 물체의 왼쪽 끝·오른쪽 끝(px). 띠에 가린 줄은 위아래 값을 이어서 채운다."""
    fig = partlib.figure_mask(ref)
    h = fig.shape[0]
    ys = np.arange(h)
    left, right = np.full(h, np.nan), np.full(h, np.nan)
    for y in ys:
        r = _largest_run(fig[y])
        if r:
            left[y], right[y] = r
    out = []
    for arr, ok in ((left, ARM_LEFT_OK), (right, ARM_RIGHT_OK)):
        keep = np.zeros(h, bool)
        for a, b in ok:
            keep[a:b + 1] = True
        keep &= ~np.isnan(arr)
        out.append(lambda y, k=keep, a=arr: float(np.interp(y, ys[k], a[k])))
    return out


def _poly_y(poly, x):
    p = np.asarray(poly, float)
    o = np.argsort(p[:, 0], kind="stable")
    return float(np.interp(x, p[o, 0], p[o, 1]))


def inner_faces(ref, mask, n=4, min_area=120, eps=1.5):
    """요소 안의 뚜렷한 면: 윤곽 n 개까지와 각 면의 대표색."""
    from PIL import Image, ImageDraw
    from scipy import ndimage as ndi
    m = ndi.gaussian_filter(mask.astype(float), FACE_SMOOTH) > 0.5      # 잔선·잡티를 지우고 큰 면만 남긴다
    out = []
    for c in partlib.contours_of(m, min_area_px=min_area, simplify_px=eps)[:n]:
        im = Image.new("L", (ref.shape[1], ref.shape[0]), 0)
        ImageDraw.Draw(im).polygon([tuple(p) for p in c], fill=1)
        sel = (np.asarray(im) > 0) & mask
        if sel.sum() < 30:
            continue
        col = tuple(int(v) for v in (ref[sel].mean(0) * 255).round())
        out.append((c, col))
    return out


# ================================================================== 텍스처
class Canvas:
    def __init__(self, w, h):
        from PIL import Image, ImageDraw
        self.k = S * SS
        self.size = (w, h)
        self.im = Image.new("RGB", (w * self.k, h * self.k), C_GLOVE)
        self.d = ImageDraw.Draw(self.im)

    def _p(self, pts):
        return [(x * self.k, y * self.k) for x, y in pts]

    def poly(self, pts, fill, outline=None, width=0.0):
        self.d.polygon(self._p(pts), fill=fill)
        if outline:
            self.line(list(pts) + [pts[0]], outline, width)

    def line(self, pts, fill, width):
        w = max(1, int(round(width * self.k)))
        p = self._p(pts)
        self.d.line(p, fill=fill, width=w, joint="curve")
        r = w / 2
        for x, y in (p[0], p[-1]):
            self.d.ellipse([x - r, y - r, x + r, y + r], fill=fill)

    def ellipse(self, cx, cy, rx, ry, fill):
        k = self.k
        self.d.ellipse([(cx - rx) * k, (cy - ry) * k, (cx + rx) * k, (cy + ry) * k], fill=fill)

    def arc(self, box, a0, a1, fill, width):
        k = self.k
        self.d.arc([v * k for v in box], a0, a1, fill=fill, width=int(round(width * k)))

    def result(self):
        from PIL import Image
        w, h = self.size
        im = self.im.resize((w * S, h * S), Image.LANCZOS)
        return np.dstack([np.asarray(im), np.full((h * S, w * S), 255, np.uint8)])


def paint(spec, ref, L, R):
    h, w = ref.shape[:2]
    lum = partlib.luminance(ref)
    fig = partlib.figure_mask(ref)
    yy, xx = np.mgrid[0:h, 0:w]
    cv = Canvas(w, h)

    # --- 붕대: 밝은 바탕 + 그늘 면(윤곽 4개까지, 대표색)
    cv.poly([(0, 80), (w, 80), (w, 378), (0, 378)], C_LIGHT)
    cuff_y = np.array([_poly_y(CUFF_LINE, x) if CUFF_LINE[0][0] <= x <= CUFF_LINE[-1][0] else
                       (1e9 if x > CUFF_LINE[-1][0] else CUFF_LINE[0][1]) for x in range(w)])
    strap_top = np.array([_poly_y(STRAPS[0]["top"], x) for x in range(w)])
    band = fig & (yy > cuff_y[None, :] + 3) & (yy < strap_top[None, :] - 3)
    shade = band & (lum >= partlib.INK_MAX) & (lum < partlib.MID_MAX)
    for c, col in inner_faces(ref, shade, n=4):
        cv.poly(c, col)
    for p in SHADE_POLYS:
        cv.poly(p, C_SHADE)
    cv.poly(UNDER_STRAP_GREY, C_GREY)

    # --- 붕대 결
    for pts, wd in WRAP_LINES:
        cv.line(pts, C_INK, wd)

    # --- 위쪽 검은 띠(커프)와 흰 점무늬
    cv.poly(CUFF_LINE + [(w, 172), (w, 0), (0, 0), (0, CUFF_LINE[0][1])], C_GLOVE)
    cv.line(CUFF_LINE, C_INK, OUTLINE_BANDAGE)
    cv.line(CUFF_SHINE["line"], CUFF_SHINE["color"], CUFF_SHINE["width"])
    for kind, v in CUFF_MARKS:
        if kind == "rect":
            cv.poly([(v[0], v[1]), (v[2], v[1]), (v[2], v[3]), (v[0], v[3])], C_METAL, C_INK, 1.2)
        elif kind == "arc":
            cv.arc(v[:4], v[4], v[5], C_METAL, v[6])
        else:
            cv.line([(v[0], v[1]), (v[2], v[3])], C_INK, v[4])

    # --- 검은 소매와 터진 틈
    cv.poly(SLEEVE_LINE + [(w, 372), (w, 520), (0, 520), (0, 374)], C_GLOVE)
    cv.line(SLEEVE_LINE, C_INK, 2.5)
    for p in SLEEVE_SLITS:
        cv.poly(p, C_LIGHT)
    for cx, cy, rx, ry in SLEEVE_DOTS:
        cv.ellipse(cx, cy, rx, ry, C_SHADE)

    # --- 손가락: 통의 테두리 먹선 + 장갑색
    for f in FINGERS:
        pts = f["pts"]
        for (x0, y0, r0), (x1, y1, r1) in zip(pts[:-1], pts[1:]):
            cv.line([(x0, y0), (x1, y1)], C_INK, r0 + r1)
        for (x0, y0, r0), (x1, y1, r1) in zip(pts[:-1], pts[1:]):
            cv.line([(x0, y0), (x1, y1)], C_GLOVE, r0 + r1 - 2 * OUTLINE_W)

    # --- 손등(장갑) 바탕과 반사광 면
    hand = [(L(y), y) for y in range(500, 652, 4)] + [(R(y), y) for y in range(648, 498, -4)]
    cv.poly(hand, C_GLOVE)
    glove_hi = fig & (yy > 500) & (yy < 640) & (xx > 12) & (xx < 100) & (lum >= partlib.INK_MAX)
    for c, col in inner_faces(ref, glove_hi, n=4, min_area=40, eps=1.0):
        cv.poly(c, col)
    for pts, wd in HAND_LINES:
        cv.line(pts, C_INK, wd)

    # --- 드러난 손가락 살(윤곽 4개까지, 대표색) + 테두리
    skin = (ref.min(-1) < 0.975) & (yy > 650) & (xx > 24) & (lum >= 0.55)
    for c, col in inner_faces(ref, skin, n=4, min_area=120, eps=1.2):
        cv.poly(c, col, C_INK, 2.4)
    hx = HATCH["x0"]
    while hx < HATCH["x1"]:
        cv.line([(hx + HATCH["lean"], HATCH["y_top"]), (hx, HATCH["y_bot"])], C_INK, HATCH["width"])
        hx += HATCH["step"]

    # --- 팔·손 바깥 테두리
    upper = [y for y in ARM_YS if y < OUTLINE_SPLIT_Y] + [OUTLINE_SPLIT_Y]
    lower = [OUTLINE_SPLIT_Y] + [y for y in ARM_YS[:-1] if y > OUTLINE_SPLIT_Y] + list(range(480, 660, 6))
    for ys, wd in ((upper, OUTLINE_BANDAGE), (lower, OUTLINE_W)):
        ins = wd / 2 - 0.3
        cv.line([(L(y) + ins, y) for y in ys], C_INK, wd)
        cv.line([(R(y) - ins, y) for y in ys], C_INK, wd)
    ins = OUTLINE_BANDAGE / 2 - 0.3
    cv.line([(L(ARM_YS[1]), ARM_YS[1]), (L(ARM_YS[0]), ARM_YS[0] + ins), (R(ARM_YS[0]), ARM_YS[0] + ins),
             (R(ARM_YS[1]), ARM_YS[1])], C_INK, OUTLINE_BANDAGE)

    # --- 띠와 버클
    for st in STRAPS:
        cv.poly(st["top"] + st["bot"][::-1], C_STRAP, C_INK, OUTLINE_W)
    fr = BUCKLE_FRAME
    x0, y0, x1, y1 = fr["rect"]
    cv.poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], fr["inner"], C_METAL, fr["width"])
    for x0, y0, x1, y1, wd in BUCKLE_BARS:
        cv.line([(x0, y0), (x1, y1)], C_METAL, wd)
    cv.poly(STRAP_TAB, C_LIGHT)
    return cv.result()


# ================================================================== 메시
def _uv(spec, v):
    w, h = spec["ref_size"]
    px, py = partlib.world_to_px(spec, *v)
    return (px / w, 1 - py / h)


def tube(spec, rings, sides, cap_start=True, cap_end=True, tip_out=0.0):
    """rings: [(중심(월드 3), 화면 가로 반지름 벡터(월드 3), 앞뒤 반지름(m))]. 고리마다 sides 개 정점."""
    verts, faces = [], []
    for c, u, ry in rings:
        c, u = np.asarray(c, float), np.asarray(u, float)
        for i in range(sides):
            a = 2 * math.pi * i / sides
            verts.append(c + math.cos(a) * u + np.array([0.0, -math.sin(a) * ry, 0.0]))
    n = len(rings)
    for r in range(n - 1):
        for i in range(sides):
            j = (i + 1) % sides
            faces.append((r * sides + i, r * sides + j, (r + 1) * sides + j, (r + 1) * sides + i))
    if cap_start:
        verts.append(np.asarray(rings[0][0], float))
        k = len(verts) - 1
        faces += [(k, (i + 1) % sides, i) for i in range(sides)]
    if cap_end:
        c0, c1 = np.asarray(rings[-2][0], float), np.asarray(rings[-1][0], float)
        d = c1 - c0
        d = d / (np.linalg.norm(d) or 1.0)
        verts.append(c1 + d * tip_out)
        k = len(verts) - 1
        b = (n - 1) * sides
        faces += [(k, b + i, b + (i + 1) % sides) for i in range(sides)]
    uvs = [_uv(spec, v) for v in verts]
    return verts, faces, uvs


def row_rings(spec, ys, L, R, ratio, y_center):
    rings = []
    for y in ys:
        xl, xr = L(y), R(y)
        c = np.array(partlib.px_to_world(spec, (xl + xr) / 2, y, y_center))
        rx = partlib.px_len(spec, (xr - xl) / 2)
        rings.append((c, np.array([rx, 0, 0]), rx * ratio))
    return rings


def add_groups(ob, groups):
    for name, idx in groups.items():
        g = ob.vertex_groups.new(name=name)
        g.add([int(i) for i in idx], 1.0, "REPLACE")


def set_origin(ob, origin):
    """물체 원점을 붙는 자리로 옮긴다(정점의 월드 위치는 그대로)."""
    from mathutils import Vector
    o = Vector(origin)
    for v in ob.data.vertices:
        v.co -= o
    ob.location = o


def _parent(child, parent):
    """자리를 유지한 채 부모를 건다(둘 다 이동만 있는 물체)."""
    from mathutils import Matrix
    child.parent = parent
    child.matrix_parent_inverse = Matrix.Translation(-parent.location)


def build_strap(spec, st, mat):
    cols = st["cols"]
    cx, rx = (cols[0] + cols[-1]) / 2, (cols[-1] - cols[0]) / 2
    ry = partlib.px_len(spec, rx) * STRAP_DEPTH_RATIO
    verts, faces = [], []
    for x in cols:
        s = math.sqrt(max(0.0, 1 - ((x - cx) / rx) ** 2))
        yt, yb = _poly_y(st["top"], x), _poly_y(st["bot"], x)
        for y, dep in ((yt, -s * ry), (yb, -s * ry), (yb, s * ry), (yt, s * ry)):   # 앞위, 앞아래, 뒤아래, 뒤위
            verts.append(partlib.px_to_world(spec, x, y, dep))
    for i in range(len(cols) - 1):
        a, b = i * 4, (i + 1) * 4
        for k in range(4):
            k2 = (k + 1) % 4
            faces.append((a + k, a + k2, b + k2, b + k))
    return verts, faces, [_uv(spec, v) for v in verts]


def build(spec):
    import bpy
    ref = partlib.load_ref(spec)
    L, R = measure_edges(ref)
    img = partlib.image_from_array(PART, "arm_bandage_tex", paint(spec, ref, L, R))
    mat = partlib.flat_material("arm_bandage_mat", image=img)
    m = spec["views"][0]["m_per_px"]

    # --- 아래팔
    rings = row_rings(spec, ARM_YS, L, R, ARM_DEPTH_RATIO, 0.0)
    v, f, uv = tube(spec, rings, ARM_SIDES)
    arm = partlib.new_mesh_object("arm_bandage_arm", v, f, mat, uv)
    add_groups(arm, {"forearm": range(len(v))})
    elbow = partlib.px_to_world(spec, (L(40) + R(40)) / 2, 40, 0.0)
    wrist = partlib.px_to_world(spec, (L(WRIST_Y) + R(WRIST_Y)) / 2, WRIST_Y, 0.0)
    set_origin(arm, elbow)

    # --- 띠
    sv, sf, suv = [], [], []
    for st in STRAPS:
        v, f, uv = build_strap(spec, st, mat)
        sf += [tuple(i + len(sv) for i in face) for face in f]
        sv += v
        suv += uv
    straps = partlib.new_mesh_object("arm_bandage_straps", sv, sf, mat, suv)
    set_origin(straps, elbow)
    _parent(straps, arm)

    # --- 장갑 손
    rings = row_rings(spec, HAND_YS, L, R, HAND_DEPTH_RATIO, 0.0)
    v, f, uv = tube(spec, rings, HAND_SIDES)
    hand = partlib.new_mesh_object("arm_bandage_hand", v, f, mat, uv)
    add_groups(hand, {"hand": range(len(v))})
    set_origin(hand, wrist)

    # --- 손가락 (마디 2곳에 고리, 세 토막마다 버텍스 그룹)
    fv, ff, fuv, groups = [], [], [], {}
    for fg in FINGERS:
        pts = [np.array(partlib.px_to_world(spec, x, y, -d * m)) for (x, y, _), d in zip(fg["pts"], fg["depth"])]
        rings = []
        for i, p in enumerate(pts):
            t = pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]
            t = t / np.linalg.norm(t)
            u = np.cross(t, np.array([0.0, 1.0, 0.0]))
            u = u / np.linalg.norm(u)
            r = fg["pts"][i][2] * m
            rings.append((p, u * r, r * 0.9))
        v, f, uv = tube(spec, rings, FINGER_SIDES, cap_start=False, cap_end=True, tip_out=rings[-1][2] * 0.5)
        base = len(fv)
        ff += [tuple(i + base for i in face) for face in f]
        fv += v
        fuv += uv
        n = FINGER_SIDES
        groups[fg["name"] + "_1"] = range(base, base + n)                       # 뿌리 토막
        groups[fg["name"] + "_2"] = range(base + n, base + 2 * n)               # 마디1 아래
        groups[fg["name"] + "_3"] = range(base + 2 * n, base + len(v))          # 마디2 아래(끝)
    fingers = partlib.new_mesh_object("arm_bandage_fingers", fv, ff, mat, fuv)
    add_groups(fingers, groups)
    set_origin(fingers, wrist)
    _parent(fingers, hand)
    _parent(hand, arm)
    bpy.context.view_layer.update()
