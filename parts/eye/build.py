"""눈(캐릭터 기준 왼쪽 눈) 제작 코드.  build(spec) 하나를 내놓는다.

2회차: 1회차의 "밝기 5단 등고선 벡터화"(RULES 6번 금지 2)를 버리고 방법을 바꿨다.

기준 그림에서 따는 윤곽은 아래 표가 전부다(요소당 바깥 1개 + 안쪽 면 4개 이하).
  요소          바깥 윤곽(구멍 포함) 1개              안쪽 면(윤곽 4개 이하)
  eye_lash_upper 속눈썹 덩어리(밝기<0.87)            먹선 면 1 + 가장 어두운 결 3
  eye_brow       눈썹 덩어리(밝기<0.87)              먹선 가닥 4
  eye_lash_lower 눈꼬리로 올라가는 띠(밝기<0.66)      눈꺼풀 선+잔선 빗 1, 이음매 1, 띠의 먹선 1, 빗의 먹선 1
  standin_skin   (사각 판 — 따지 않음)               눈밑 그늘 1, 쌍꺼풀 선 1, 쌍꺼풀 먹선 1, 눈썹 밑 짧은 선 1
  eye_sclera / eye_iris / eye_highlight   윤곽을 따지 않는다. 전부 아래 상수로 그린다.
윤곽 안쪽의 색·명암·무늬는 모두 이 파일 위쪽의 이름 붙은 상수(색, 타원, 꺾은선, 그라데이션)로 새로 그린다.
기준 그림의 픽셀 값은 텍스처에 들어가지 않는다(색 상수는 기준 그림에서 재서 손으로 옮겨 적은 값).

좌표: 아래 숫자는 모두 기준 그림의 픽셀 번호(ix, iy). 월드 좌표는 partlib.px_to_world 로만 바꾼다.
색: 0~255 sRGB.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import partlib  # noqa: E402

# ================================================================== 요소를 가르는 안내 곡선 (기준 그림에서 잰 값)
# 눈동자 타원: 흰자와 만나는 좌우 경계 80여 점에 맞춘 값(오차 1px 안). 위쪽은 속눈썹에, 아래 끝은 눈꺼풀에 가린다.
IRIS = dict(cx=280.86, cy=254.29, rx=101.17, ry=116.31)

# 쌍꺼풀 선과 위 속눈썹을 가르는 선(이 선 아래부터 속눈썹)
GUIDE_SEP = [(0, 240), (40, 236), (70, 222), (90, 210), (110, 195), (130, 180), (160, 170), (220, 158),
             (280, 158), (340, 170), (380, 167), (400, 181), (440, 191), (480, 196), (550, 215)]
# 위 속눈썹 아랫변(이 선 아래부터 눈구멍·눈꼬리 밑)
GUIDE_UNDER = [(0, 300), (65, 288), (70, 286), (80, 282), (90, 277), (100, 272), (110, 266), (120, 260),
               (130, 253), (140, 247), (150, 242), (160, 237), (170, 233), (180, 229), (200, 227), (210, 222),
               (220, 219), (230, 218), (250, 216), (280, 216), (300, 216), (320, 218), (340, 221), (350, 223),
               (365, 226), (380, 229), (400, 236), (410, 238), (420, 241), (430, 245), (440, 248), (450, 252),
               (465, 254), (480, 256), (490, 255), (500, 252), (510, 249), (520, 246), (530, 242), (540, 239),
               (550, 237)]
# 눈구멍 위 경계(보이는 쪽). 안쪽 눈구석에서는 속눈썹 그늘의 왼쪽 변을 따른다.
GUIDE_OPEN_TOP = [(100, 318), (113, 286), (120, 261)]          # 그 오른쪽은 GUIDE_UNDER 를 따른다
# 눈구멍 아래 경계 = 아래 눈꺼풀 선의 가운데. 오른쪽 끝은 눈꼬리로 올라가는 선의 안쪽 변.
GUIDE_LID = [(100, 318), (120, 340), (140, 356), (160, 354), (200, 359), (240, 360), (280, 363), (320, 362),
             (350, 361), (380, 356), (395, 350), (405, 346), (415, 339), (425, 330), (432, 318), (438, 305),
             (443, 290), (446, 275), (448, 262), (452, 251)]
# 눈썹 영역 아래 한계
GUIDE_BROW = [(0, 125), (100, 100), (200, 75), (300, 60), (550, 60)]
# 아래 속눈썹(눈꺼풀 선·잔선·눈꼬리로 올라가는 띠)이 있는 영역
ZONE_LOWER = [(452, 249), (486, 256), (476, 290), (461, 325), (446, 350), (430, 374), (380, 394), (130, 394),
              (130, 350)]

HOLE_X0, HOLE_X1 = 100, 452
# 피부 구멍과 위 속눈썹이 함께 쓰는 세로줄 위치
HOLE_COLS = [100, 113, 120, 128, 140, 160, 180, 200, 240, 280, 320, 350, 380, 395, 405, 415, 425, 432, 438,
             443, 448, 452]
LASH_IN = 7.0          # 피부 구멍 윗변을 속눈썹 아랫변보다 이만큼(px) 안쪽에 숨긴다

INK, MID = 0.45, 0.87  # 채점 도구의 먹선/중간톤 경계와 같은 밝기
OUTLINE_LEVEL = 0.84   # 바깥 윤곽을 따는 밝기(가장자리가 번진 만큼 0.87 보다 조금 안쪽)
S = 2                  # 텍스처 배율(기준 그림 1px = 2 텍셀)
SS = 2                 # 그릴 때 한 번 더 키웠다가 줄인다(계단 방지)
ATLAS = 2048

# 깊이(얼굴 곡면 기준, m). 음수 = 앞.
D_LASH_U, D_LASH_L, D_BROW = -0.0008, -0.0004, -0.0004
D_HL, D_IRIS, D_SCLERA = 0.0007, 0.0010, 0.0018

# ================================================================== 피부(standin_skin) 텍스처 상수
SKIN_COLOR = (241, 239, 239)
# 눈밑 그늘: 아래 눈꺼풀 선(GUIDE_LID)에서 멀어질수록 옅어지고, 왼쪽으로 갈수록 피부색에 가까워진다.
SHADE_DIST_STOPS = [(0, (207, 187, 192)), (30, (213, 199, 200)), (46, (222, 210, 211))]   # (선에서의 거리 px, 색)
SHADE_FADE_X = [(215, 0.62), (250, 0.40), (290, 0.15), (320, 0.0)]                       # (x, 피부색을 섞는 양)
SHADE_FEATHER_PX = 2.5                  # 윤곽 밖으로 번지는 폭
SHADE_OPEN_PX = 4.5                     # 윤곽을 따기 전에 이보다 가는 돌기(잔선)를 지운다
# 눈구석: 흰자 그늘이 눈구멍 밖으로 조금 이어지는 곳
CORNER_SHADE = [(121, 257), (117, 268), (113, 276), (111.5, 284), (116, 284), (124, 262)]
CORNER_SHADE_COLOR = (204, 197, 199)
# 쌍꺼풀 선: 가로 위치에 따라 색이 바뀐다(왼쪽 진하고 눈꼬리 쪽으로 흐려짐)
CREASE_STOPS = [(75, (200, 190, 192)), (125, (172, 158, 161)), (250, (188, 174, 177)), (375, (182, 170, 174)),
                (425, (203, 191, 192)), (480, (219, 210, 211))]
CREASE_INK_COLOR = (108, 96, 102)
SHORT_STROKE_COLOR = (203, 194, 195)    # 눈썹 밑 짧은 선

# ================================================================== 흰자(eye_sclera) 텍스처 상수
SCLERA_WHITE = (240, 238, 238)
# 위 속눈썹이 드리운 그늘의 아랫변(왼쪽 → 오른쪽). 눈동자 뒤는 좌우를 직선으로 잇는다.
SCLERA_SHADOW_EDGE = [(60, 280), (120, 279), (136, 276), (146, 270), (182, 270), (380, 274), (400, 278),
                      (416, 281), (440, 284), (490, 286)]
SCLERA_SHADOW_STOPS = [(236, (188, 181, 184)), (256, (203, 196, 198)), (280, (212, 206, 208))]   # 세로 그라데이션
# 눈동자 오른쪽 아래의 옅은 그늘: 가운데가 가장 진하고 타원 가장자리로 갈수록 사라진다
SCLERA_TINT_COLOR = (229, 223, 225)
SCLERA_TINT = dict(cx=374.0, cy=300.0, rx=44.0, ry=28.0)

# ================================================================== 눈동자(eye_iris) 텍스처 상수
# 바탕: 아래로 갈수록 밝아지는 분홍빛 회색
IRIS_BASE_STOPS = [(268, (181, 160, 169)), (290, (192, 171, 179)), (302, (198, 179, 185)), (312, (210, 197, 201)),
                   (326, (219, 209, 211)), (345, (222, 213, 214))]
IRIS_EDGE_SHADE = (150, 134, 143)       # 테두리 쪽으로 갈수록 이 색이 섞인다
IRIS_EDGE_START, IRIS_EDGE_GAIN = 0.68, 1.8      # 반지름 비율 0.68 부터, 섞는 양 = (r-0.68)*1.8
# 위 속눈썹 그림자(어두운 회색)의 아랫변
IRIS_SHADOW_EDGE = [(170, 284), (190, 278), (200, 274), (215, 265), (230, 262), (245, 259.5), (262, 259.5),
                    (298, 268), (305, 267), (313, 263.5), (322, 264.5), (335, 269.5), (350, 270.5), (366, 276),
                    (392, 282)]
IRIS_SHADOW_STOPS = [(216, (98, 92, 100)), (245, (100, 93, 101)), (262, (106, 98, 106))]
# 그림자 바로 아래의 중간 띠(왼쪽, 오른쪽). 윗변은 그림자에 덮인다.
IRIS_BAND_COLOR = (151, 130, 140)
IRIS_BAND_L = [(170, 250), (241, 250), (241, 268), (230, 271), (215, 277), (200, 286), (170, 294)]
IRIS_BAND_R = [(296, 250), (392, 250), (392, 303), (366, 300), (350, 296), (335, 294), (320, 290), (296, 287)]
IRIS_WEDGE_R = [(338, 294), (368, 299), (368, 313), (352, 305)]      # 오른쪽 띠 밑의 한 단 밝은 쐐기
IRIS_WEDGE_COLOR = (172, 153, 159)
# 동공 주위의 고리: 바깥 고리(잔 모양 선)와 안쪽 원판, 동공
IRIS_RING_LINE = [(238, 255), (238.5, 266), (240, 277), (245, 290), (257, 302), (271, 309.5), (283, 313),
                  (295, 309), (308, 300), (317, 290), (322, 277), (323, 266)]
IRIS_RING_WIDTH = 3.0
IRIS_RING_COLOR = (137, 119, 129)
IRIS_DISC = dict(cx=276.5, cy=264.75, rx=19.5, ry=33.0)
IRIS_DISC_COLOR_TOP = (96, 87, 95)      # 그림자 안
IRIS_DISC_COLOR = (118, 100, 110)       # 그림자 밖
IRIS_DISC_EDGE_COLOR = (92, 77, 88)
IRIS_DISC_EDGE_PX = 2.0
PUPIL = dict(cx=279.2, cy=271.5, rx=9.3, ry=19.5)
PUPIL_COLOR = (26, 23, 28)
# 테두리: 바깥 타원에서 안쪽으로 이 두께(px)
IRIS_RIM_WIDTH_STOPS = [(200, 12.0), (288, 12.0), (306, 8.0), (330, 5.5), (372, 4.5)]
IRIS_RIM_STOPS = [(200, (33, 30, 35)), (256, (36, 32, 37)), (266, (74, 64, 72)), (300, (88, 74, 83)),
                  (335, (100, 83, 92))]
# 오른쪽 테두리의 얼룩 둘과 그 위의 틈
IRIS_RIM_GAP = dict(cx=370.0, cy=247.0, rx=6.5, ry=4.5)
IRIS_RIM_BLOBS = [dict(cx=373.5, cy=232.0, rx=9.0, ry=12.0), dict(cx=371.9, cy=257.8, rx=9.0, ry=6.0), dict(cx=370.6, cy=271.0, rx=7.5, ry=6.2)]
IRIS_RIM_BLOB_COLOR = (40, 35, 41)
# 왼쪽 아래의 옅은 반사(두 줄)와 잔 점
IRIS_REFLECT_COLOR = (226, 214, 218)
IRIS_REFLECT_STROKE = [(187, 294.5), (200, 289.5), (213, 283.5)]
IRIS_REFLECT_STROKE_WIDTH = 8.0
IRIS_REFLECT_ELLIPSE = dict(cx=200.5, cy=301.5, rx=14.0, ry=5.2, deg=-14)
IRIS_LIGHT_R = [(298, 288), (320, 291), (336, 296), (352, 305), (374, 319), (360, 324), (330, 316), (298, 312)]
IRIS_LIGHT_R_COLOR = (209, 196, 200)    # 오른쪽 아래의 한 단 밝은 면
IRIS_DASHES = [((222, 309), (229, 303)), ((323, 301), (327, 308)), ((331, 314), (336, 316))]
IRIS_DASH_COLOR = (172, 152, 161)
IRIS_DASH_WIDTH = 2.2

# ================================================================== 하이라이트(eye_highlight) 상수
HL_COLOR = (242, 237, 241)
HL_BIG = dict(cx=316.0, cy=229.7, rx=10.0, ry=6.7, deg=-27)        # 동공 오른쪽 위의 큰 타원
HL_SMALL = dict(cx=278.9, cy=252.0, rx=7.8, ry=11.0)               # 동공 위의 작은 점(반타원, 아래가 평평)
HL_SMALL_FLAT_Y = 252.5
HL_LEFT = dict(cx=188.8, cy=251.5, rx=8.2, ry=4.6, deg=-27)        # 왼쪽 테두리의 옅은 반사
HL_LEFT_COLOR = (216, 210, 216)
HL_BOX = (176, 216, 330, 262)

# ================================================================== 속눈썹·눈썹 색 상수
LASH_MID_COLOR = (180, 168, 172)        # 가장자리·가닥 끝(중간톤)
LASH_INK_COLOR = (101, 90, 97)          # 먹선 면
LASH_DARK_COLOR = (60, 49, 56)          # 가장 어두운 결
LASH_DARK_LEVEL = 0.30
LASH_PIN_HEAD = dict(cx=277.5, cy=163.5, rx=3.4, ry=4.6)       # 속눈썹 위로 솟은 가닥 끝의 점
LASH_PIN_STEM = ([(277.5, 166.0), (277.5, 177.0)], 2.2)          # 그 가닥(꺾은선, 굵기)
BROW_MID_STOPS = [(30, (169, 160, 164)), (150, (171, 161, 167)), (270, (156, 145, 152)), (360, (167, 158, 163)),
                  (450, (176, 168, 170)), (510, (208, 201, 203))]
BROW_INK_COLOR = (98, 86, 93)
LOWER_MID_COLOR = (158, 141, 146)
LOWER_INK_COLOR = (98, 81, 87)
LOWER_LEVEL = 0.66
# 눈꼬리 쪽 아래 눈꺼풀의 두꺼운 띠(흰자와 만나는 안쪽 변). 바깥 변은 GUIDE_LID.
LOWER_BAND_INNER = [(380, 353), (392, 344), (398, 340), (404, 335), (410, 329), (416, 320), (422, 311), (428, 303),
                    (434, 293), (440, 281), (446, 262), (450, 252)]
LOWER_BAND_COLOR = (186, 169, 174)
# 윤곽으로 따지 않은 아래 속눈썹 잔선: (꺾은선, 굵기 px)
LOWER_STROKES = [
    ([(145, 352), (160, 353), (171, 354.5)], 2.4),                   # 눈꺼풀 선 왼쪽의 잔선(위)
    ([(139, 358.5), (146, 356.5), (158, 356)], 2.0),                 # 잔선(아래)
    ([(166, 358), (168, 359.5)], 2.0),
]

# ================================================================== 깜빡임
# 감았을 때 위 속눈썹 아랫변이 놓이는 선: 아래로 볼록한 완만한 호(양 끝도 함께 내려온다)
BLINK_LINE = [(0, 318), (45, 326), (100, 338), (160, 351), (240, 359), (320, 359), (400, 349), (450, 327),
              (500, 298), (550, 272)]
BLINK_THICKNESS = 0.5   # 감았을 때 속눈썹 두께 비율


# ------------------------------------------------------------------ 재기
def _curve(guide, xs):
    g = np.asarray(guide, float)
    return np.interp(xs, g[:, 0], g[:, 1])


def under_y(xs):
    return _curve(GUIDE_UNDER, xs)


def open_top_y(xs):
    xs = np.asarray(xs, float)
    return np.where(xs < 120, _curve(GUIDE_OPEN_TOP, xs), under_y(xs))


def lid_y(xs):
    return _curve(GUIDE_LID, xs)      # 범위 밖은 양 끝 값으로 이어진다


def hole_top_y(xs):
    """피부 구멍의 윗변: 속눈썹 속에 숨긴다. 양 끝에서는 아랫변과 만난다."""
    xs = np.asarray(xs, float)
    inside = np.clip((xs - 120) / 8.0, 0, 1) * np.clip((HOLE_X1 - xs) / 12.0, 0, 1)
    return np.minimum(open_top_y(xs) - LASH_IN * inside, lid_y(xs))


def _poly_mask(pts, shape):
    from PIL import Image, ImageDraw
    im = Image.new("L", (shape[1], shape[0]), 0)
    ImageDraw.Draw(im).polygon([(float(x), float(y)) for x, y in pts], fill=255)
    return np.asarray(im) > 0


def _trace(field, level, min_area=8.0, simplify=0.5):
    """field < level 인 곳의 윤곽들(넓이 큰 순). 픽셀보다 고운 등고선."""
    return partlib.contours_of(0.5 + (level - field), min_area_px=min_area, simplify_px=simplify)


def _inside(pt, loop):
    x, y = pt
    p = np.asarray(loop)
    x1, y1 = p[:, 0], p[:, 1]
    x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
    hit = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / np.where(y2 == y1, 1e-9, y2 - y1) + x1)
    return bool(hit.sum() % 2)


def outer_with_holes(field, level, min_hole=6.0):
    """바깥 윤곽 1개와 그 안의 구멍들."""
    loops = _trace(field, level, min_area=min_hole)
    outer = loops[0]
    return [outer] + [lp for lp in loops[1:] if _inside(lp[len(lp) // 2], outer)]


def lower_band_poly():
    g = [p for p in GUIDE_LID if p[0] >= 380]
    return list(LOWER_BAND_INNER) + [(453, 250)] + g[::-1]


def measure(spec):
    """기준 그림을 요소별 구역으로 나누고, 표에 적은 윤곽(요소당 바깥 1 + 안쪽 4 이하)만 딴다."""
    from scipy import ndimage as ndi
    ref = partlib.load_ref(spec)
    lum = partlib.luminance(ref)
    h, w = lum.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    soft = ndi.gaussian_filter(lum, 1.0)

    opening = (xx >= HOLE_X0) & (xx <= HOLE_X1) & (yy > open_top_y(xx)) & (yy < lid_y(xx) - 1.5)
    sep = _curve(GUIDE_SEP, xx)
    brow_zone = yy < _curve(GUIDE_BROW, xx)
    lash_zone = (yy >= sep) & (yy <= under_y(xx))
    zone_l = _poly_mask(ZONE_LOWER, lum.shape) | ((xx >= 130) & (xx <= HOLE_X1) & (yy >= lid_y(xx) - 1.5) &
                                                    (yy <= lid_y(xx) + 4))
    band = _poly_mask(lower_band_poly(), lum.shape)
    zone_l = ((zone_l & ~opening) | band) & ~lash_zone
    ignore = np.zeros((h, w), bool)
    for x0, y0, x1, y1 in spec.get("ignore_rects", []):      # 눈이 아닌 낙서 선은 그리지 않는다
        ignore[max(0, y0 - 6):y1, max(0, x0 - 6):x1 + 6] = True

    out = {"shape": (h, w)}

    # ---- 위 속눈썹: 구역 밖 3px 까지 톤을 이어 두고, 그릴 때 안내 곡선 다각형으로 잘라 가장자리를 매끈하게 한다
    dist, idx = ndi.distance_transform_edt(~lash_zone, return_indices=True)
    lash_f = np.where(dist <= 3.0, lum[idx[0], idx[1]], 1.5)
    gx = np.arange(0, w + 1, 5.0)
    lash_clip = [(x, y) for x, y in zip(gx, _curve(GUIDE_SEP, gx) - 0.5)] + \
                [(x, y) for x, y in zip(gx[::-1], under_y(gx[::-1]) + 0.5)]
    ink = _trace(lash_f, INK)[:1]
    dark = _trace(lash_f, LASH_DARK_LEVEL)[:3]
    out["lash_upper"] = dict(outer=outer_with_holes(lash_f, OUTLINE_LEVEL), ink=ink, dark=dark, clip=lash_clip)

    # ---- 눈썹
    brow_f = np.where(brow_zone, lum, 1.5)
    out["brow"] = dict(outer=outer_with_holes(brow_f, OUTLINE_LEVEL), ink=_trace(brow_f, INK)[:4])

    # ---- 아래 속눈썹: 띠(바깥 1) + 빗·이음매(안쪽 2) + 먹선 면 2
    low_f = np.where(zone_l, lum, 1.5)
    mids = _trace(low_f, LOWER_LEVEL)[:3]
    out["lash_lower"] = dict(outer=mids[:1], faces=mids[1:], ink=_trace(low_f, INK)[:2])

    # ---- 피부: 쌍꺼풀 선, 쌍꺼풀 먹선, 눈썹 밑 짧은 선, 눈밑 그늘 (안쪽 면 4개)
    crease_zone = ~brow_zone & (yy < sep - 1.0) & ~ignore
    crease_f = np.where(crease_zone, soft, 1.5)
    lines = _trace(crease_f, OUTLINE_LEVEL, min_area=40.0)
    crease = lines[0]
    short = next(lp for lp in lines[1:] if np.asarray(lp)[:, 0].max() < 150 and np.asarray(lp)[:, 1].max() < 180)
    crease_ink = _trace(np.where(crease_zone, lum, 1.5), INK, min_area=40.0)[:1]
    under_zone = ~opening & (yy > under_y(xx) - 3.0) & (xx > 170) & (yy > 240) & ~ignore
    shade = under_zone & (ndi.gaussian_filter(lum, 1.5) < MID)
    r = int(np.ceil(SHADE_OPEN_PX))
    disk = (np.mgrid[-r:r + 1, -r:r + 1] ** 2).sum(0) <= SHADE_OPEN_PX ** 2
    shade = ndi.binary_opening(shade, structure=disk)            # 잔선 돌기를 지운다
    shade_f = 1.0 - ndi.gaussian_filter(shade.astype(float), 2.5)
    out["skin"] = dict(crease=[crease], crease_ink=crease_ink, short=[short],
                       shade=_trace(shade_f, 0.5, min_area=200.0, simplify=0.8)[:1])
    out["zones"] = dict(opening=opening)
    return out


# ------------------------------------------------------------------ 그리기 도구
def rgb(c):
    return np.asarray(c, np.float32) / 255.0


class Canvas:
    """기준 그림의 box 구역을 S*SS 배로 그리는 판. 좌표는 모두 기준 그림 픽셀 번호."""

    def __init__(self, box, color):
        self.box = box
        x0, y0, x1, y1 = box
        self.sc = S * SS
        self.W, self.H = (x1 - x0) * self.sc, (y1 - y0) * self.sc
        gy, gx = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
        self.x = (gx + 0.5) / self.sc + x0 - 0.5
        self.y = (gy + 0.5) / self.sc + y0 - 0.5
        self.img = np.empty((self.H, self.W, 3), np.float32)
        self.img[:] = rgb(color)
        self.alpha = None

    def _to_canvas(self, pts):
        x0, y0 = self.box[:2]
        return [((float(x) - x0 + 0.5) * self.sc - 0.5, (float(y) - y0 + 0.5) * self.sc - 0.5) for x, y in pts]

    def poly(self, pts):
        from PIL import Image, ImageDraw
        im = Image.new("L", (self.W, self.H), 0)
        ImageDraw.Draw(im).polygon(self._to_canvas(pts), fill=255)
        return np.asarray(im) > 0

    def loops(self, loops):
        """윤곽 여러 개를 짝홀(XOR)로 채운다(구멍 뚫린 도형)."""
        acc = np.zeros((self.H, self.W), bool)
        for lp in loops:
            acc ^= self.poly(lp)
        return acc

    def ellipse(self, cx, cy, rx, ry, deg=0.0, grow=0.0):
        a = np.radians(deg)
        dx, dy = self.x - cx, self.y - cy
        u = dx * np.cos(a) + dy * np.sin(a)
        v = -dx * np.sin(a) + dy * np.cos(a)
        return (u / (rx + grow)) ** 2 + (v / (ry + grow)) ** 2 <= 1.0

    def stroke(self, pts, width):
        """꺾은선을 굵기 width(px) 로. 끝은 둥글다."""
        acc = np.zeros((self.H, self.W), bool)
        r = width / 2.0
        x0, y0 = self.box[:2]
        for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
            i0 = max(int((min(ax, bx) - r - x0) * self.sc) - 1, 0)
            i1 = min(int((max(ax, bx) + r - x0 + 1) * self.sc) + 2, self.W)
            j0 = max(int((min(ay, by) - r - y0) * self.sc) - 1, 0)
            j1 = min(int((max(ay, by) + r - y0 + 1) * self.sc) + 2, self.H)
            if i1 <= i0 or j1 <= j0:
                continue
            px, py = self.x[j0:j1, i0:i1] - ax, self.y[j0:j1, i0:i1] - ay
            vx, vy = bx - ax, by - ay
            t = np.clip((px * vx + py * vy) / max(vx * vx + vy * vy, 1e-9), 0, 1)
            acc[j0:j1, i0:i1] |= (px - t * vx) ** 2 + (py - t * vy) ** 2 <= r * r
        return acc

    def above(self, curve):
        return self.y < _curve(curve, self.x)

    def grad_y(self, stops):
        ys = [s[0] for s in stops]
        return np.dstack([np.interp(self.y, ys, [s[1][k] / 255.0 for s in stops]) for k in range(3)]).astype(np.float32)

    def grad_x(self, stops):
        xs = [s[0] for s in stops]
        return np.dstack([np.interp(self.x, xs, [s[1][k] / 255.0 for s in stops]) for k in range(3)]).astype(np.float32)

    def fill(self, mask, color):
        if isinstance(color, np.ndarray) and color.ndim == 3:
            self.img[mask] = color[mask]
        else:
            self.img[mask] = rgb(color)

    def mix(self, t, color):
        """t(0~1, 판 크기) 만큼 color 를 섞는다."""
        c = color if (isinstance(color, np.ndarray) and color.ndim == 3) else rgb(color)
        self.img += (c - self.img) * t[..., None]

    def finish(self):
        a = np.ones((self.H, self.W), np.float32) if self.alpha is None else self.alpha.astype(np.float32)
        rgba = np.dstack([np.clip(self.img, 0, 1), a])
        rgba = rgba.reshape(self.H // SS, SS, self.W // SS, SS, 4).mean((1, 3))   # 줄여서 가장자리를 부드럽게
        if self.alpha is not None:                     # 투명한 곳의 색은 가장자리 색으로(어두운 테 방지)
            from scipy import ndimage as ndi
            known = rgba[..., 3] > 0.5
            if known.any():
                idx = ndi.distance_transform_edt(~known, return_indices=True)[1]
                rgba[..., :3] = np.where(known[..., None], rgba[..., :3], rgba[idx[0], idx[1], :3])
        return (rgba * 255 + 0.5).astype(np.uint8)


# ------------------------------------------------------------------ 요소별 그리기
def paint_skin(m, box):
    from scipy import ndimage as ndi
    c = Canvas(box, SKIN_COLOR)
    k = m["skin"]
    # 눈밑 그늘: 윤곽 밖으로 번지고 안으로 진해진다
    shade = c.loops(k["shade"])
    ys, xs = np.nonzero(shade)
    pad = int(SHADE_FEATHER_PX * c.sc) + 4
    win = (slice(max(ys.min() - pad, 0), ys.max() + pad), slice(max(xs.min() - pad, 0), xs.max() + pad))
    sub = shade[win]
    outside = ndi.distance_transform_edt(~sub).astype(np.float32) / c.sc
    lid = c.stroke(GUIDE_LID, 1.0)[win]
    d_lid = ndi.distance_transform_edt(~lid).astype(np.float32) / c.sc
    ds = [st[0] for st in SHADE_DIST_STOPS]
    col = np.dstack([np.interp(d_lid, ds, [st[1][i] / 255.0 for st in SHADE_DIST_STOPS]) for i in range(3)])
    fade = np.interp(c.x[win], [f[0] for f in SHADE_FADE_X], [f[1] for f in SHADE_FADE_X])[..., None]
    col = (col + (rgb(SKIN_COLOR) - col) * fade).astype(np.float32)
    part = c.img[win]
    halo = (0.5 * np.clip(1 - outside / SHADE_FEATHER_PX, 0, 1) ** 2)[..., None]
    part += (col - part) * halo
    part[sub] = col[sub]
    c.fill(c.poly(CORNER_SHADE), CORNER_SHADE_COLOR)
    # 쌍꺼풀 선과 눈썹 밑 짧은 선
    for loops, color in ((k["crease"], c.grad_x(CREASE_STOPS)), (k["short"], SHORT_STROKE_COLOR)):
        c.fill(c.loops(loops), color)
    c.fill(c.loops(k["crease_ink"]), CREASE_INK_COLOR)
    return c.finish()


def paint_sclera(box):
    c = Canvas(box, SCLERA_WHITE)
    t = SCLERA_TINT
    r = np.sqrt(((c.x - t["cx"]) / t["rx"]) ** 2 + ((c.y - t["cy"]) / t["ry"]) ** 2)
    c.mix(np.clip(1.0 - r, 0, 1).astype(np.float32) ** 0.7, SCLERA_TINT_COLOR)
    c.fill(c.above(SCLERA_SHADOW_EDGE), c.grad_y(SCLERA_SHADOW_STOPS))
    return c.finish()


def paint_iris(box):
    c = Canvas(box, IRIS_BASE_STOPS[0][1])
    e = IRIS
    r = np.sqrt(((c.x - e["cx"]) / e["rx"]) ** 2 + ((c.y - e["cy"]) / e["ry"]) ** 2)
    c.img[:] = c.grad_y(IRIS_BASE_STOPS)
    c.mix(np.clip((r - IRIS_EDGE_START) * IRIS_EDGE_GAIN, 0, 1).astype(np.float32), IRIS_EDGE_SHADE)
    c.fill(c.poly(IRIS_LIGHT_R), IRIS_LIGHT_R_COLOR)
    c.fill(c.poly(IRIS_WEDGE_R), IRIS_WEDGE_COLOR)
    c.fill(c.poly(IRIS_BAND_L) | c.poly(IRIS_BAND_R), IRIS_BAND_COLOR)
    c.fill(c.stroke(IRIS_RING_LINE, IRIS_RING_WIDTH), IRIS_RING_COLOR)
    for a, b in IRIS_DASHES:
        c.fill(c.stroke([a, b], IRIS_DASH_WIDTH), IRIS_DASH_COLOR)
    shadow = c.above(IRIS_SHADOW_EDGE)
    c.fill(shadow, c.grad_y(IRIS_SHADOW_STOPS))
    d = IRIS_DISC
    disc = c.ellipse(d["cx"], d["cy"], d["rx"], d["ry"])
    c.fill(disc & ~shadow, IRIS_DISC_COLOR)
    c.fill(disc & shadow, IRIS_DISC_COLOR_TOP)
    c.fill(disc & ~c.ellipse(d["cx"], d["cy"], d["rx"], d["ry"], grow=-IRIS_DISC_EDGE_PX) & ~shadow,
           IRIS_DISC_EDGE_COLOR)
    c.fill(c.ellipse(PUPIL["cx"], PUPIL["cy"], PUPIL["rx"], PUPIL["ry"]), PUPIL_COLOR)
    # 테두리(아래로 갈수록 가늘고 옅다)
    th = np.interp(c.y, [s[0] for s in IRIS_RIM_WIDTH_STOPS], [s[1] for s in IRIS_RIM_WIDTH_STOPS])
    rim = ((c.x - e["cx"]) / (e["rx"] - th)) ** 2 + ((c.y - e["cy"]) / (e["ry"] - th)) ** 2 > 1.0
    g = IRIS_RIM_GAP
    rim &= ~c.ellipse(g["cx"], g["cy"], g["rx"], g["ry"])
    c.fill(rim, c.grad_y(IRIS_RIM_STOPS))
    for b in IRIS_RIM_BLOBS:
        c.fill(c.ellipse(b["cx"], b["cy"], b["rx"], b["ry"]), IRIS_RIM_BLOB_COLOR)
    c.fill(c.stroke(IRIS_REFLECT_STROKE, IRIS_REFLECT_STROKE_WIDTH) | c.ellipse(**IRIS_REFLECT_ELLIPSE),
           IRIS_REFLECT_COLOR)
    return c.finish()


def paint_highlight(box):
    c = Canvas(box, HL_COLOR)
    big = c.ellipse(**HL_BIG)
    small = c.ellipse(**HL_SMALL) & (c.y <= HL_SMALL_FLAT_Y)
    left = c.ellipse(**HL_LEFT)
    c.fill(left, HL_LEFT_COLOR)
    c.alpha = big | small | left
    return c.finish()


def paint_lash_upper(m, box):
    c = Canvas(box, LASH_MID_COLOR)
    k = m["lash_upper"]
    c.fill(c.loops(k["ink"]), LASH_INK_COLOR)
    c.fill(c.loops(k["dark"]), LASH_DARK_COLOR)
    head = c.ellipse(**LASH_PIN_HEAD)
    c.fill(head, LASH_INK_COLOR)
    c.alpha = (c.loops(k["outer"]) & c.poly(k["clip"])) | head | c.stroke(*LASH_PIN_STEM)
    return c.finish()


def paint_brow(m, box):
    c = Canvas(box, SKIN_COLOR)
    k = m["brow"]
    c.img[:] = c.grad_x(BROW_MID_STOPS)
    c.fill(c.loops(k["ink"]), BROW_INK_COLOR)
    c.alpha = c.loops(k["outer"])
    return c.finish()


def paint_lash_lower(m, box):
    c = Canvas(box, LOWER_MID_COLOR)
    k = m["lash_lower"]
    band = c.poly(lower_band_poly())
    c.fill(band, LOWER_BAND_COLOR)
    faces = c.loops(k["outer"]) | c.loops(k["faces"])
    c.fill(faces, LOWER_MID_COLOR)
    shape = band | faces
    for pts, width in LOWER_STROKES:
        shape |= c.stroke(pts, width)
    c.fill(c.loops(k["ink"]), LOWER_INK_COLOR)
    c.alpha = shape
    return c.finish()


def _loops_box(loops, pad, w, h, extra=()):
    p = np.concatenate([np.asarray(lp) for lp in loops] + [np.asarray(e, float) for e in extra])
    return (max(int(np.floor(p[:, 0].min())) - pad, 0), max(int(np.floor(p[:, 1].min())) - pad, 0),
            min(int(np.ceil(p[:, 0].max())) + 1 + pad, w), min(int(np.ceil(p[:, 1].max())) + 1 + pad, h))


def paint_all(spec):
    """요소마다 (RGBA 텍스처, box) 를 새로 그려 돌려준다."""
    m = measure(spec)
    h, w = m["shape"]
    e = IRIS
    boxes = {
        "skin": (0, 0, w, h),
        "iris": (int(e["cx"] - e["rx"]) - 3, max(int(e["cy"] - e["ry"]) - 3, 0),
                 int(e["cx"] + e["rx"]) + 4, min(int(e["cy"] + e["ry"]) + 4, h)),
        "sclera": (HOLE_X0 - 32, 176, HOLE_X1 + 32, 398),
        "highlight": HL_BOX,
        "brow": _loops_box(m["brow"]["outer"], 4, w, h),
        "lash_upper": _loops_box(m["lash_upper"]["outer"], 4, w, h),
        "lash_lower": _loops_box(m["lash_lower"]["outer"] + m["lash_lower"]["faces"], 4, w, h,
                                 extra=[s[0] for s in LOWER_STROKES] + [LOWER_BAND_INNER]),
    }
    tex = {
        "skin": paint_skin(m, boxes["skin"]),
        "iris": paint_iris(boxes["iris"]),
        "highlight": paint_highlight(boxes["highlight"]),
        "sclera": paint_sclera(boxes["sclera"]),
        "brow": paint_brow(m, boxes["brow"]),
        "lash_upper": paint_lash_upper(m, boxes["lash_upper"]),
        "lash_lower": paint_lash_lower(m, boxes["lash_lower"]),
    }
    return m, boxes, tex


def alpha_mask(tex, box, shape):
    """알파 텍스처가 덮는 곳을 기준 그림 크기의 마스크로(메시 범위를 정하는 데 쓴다)."""
    a = tex[..., 3] > 127
    a = a.reshape(a.shape[0] // S, S, a.shape[1] // S, S).any((1, 3))
    out = np.zeros(shape, bool)
    out[box[1]:box[3], box[0]:box[2]] = a
    return out


class Atlas:
    """요소 텍스처들을 한 장에 모은다(선반식 배치)."""

    def __init__(self, size):
        self.size = size
        self.arr = np.zeros((size, size, 4), np.uint8)
        self.x = self.y = self.row_h = 0
        self.slots = {}

    def add(self, name, rgba, box, pad=8):
        h, w = rgba.shape[:2]
        if self.x + w + pad > self.size:
            self.x, self.y, self.row_h = 0, self.y + self.row_h + pad, 0
        assert self.y + h <= self.size, "atlas full"
        self.arr[self.y:self.y + h, self.x:self.x + w] = rgba
        self.slots[name] = (self.x, self.y, box)
        self.x += w + pad
        self.row_h = max(self.row_h, h)

    def uv(self, name, px, py):
        ox, oy, (x0, y0, x1, y1) = self.slots[name]
        px = min(max(px, x0 + 0.25), x1 - 0.25)
        py = min(max(py, y0 + 0.25), y1 - 0.25)
        return ((ox + (px - x0) * S) / self.size, 1.0 - (oy + (py - y0) * S) / self.size)


# ------------------------------------------------------------------ 메시
def world(spec, px, py, offset):
    x, _, z = partlib.px_to_world(spec, px, py)
    return (x, partlib.surface_y(x, z) + offset, z)


def strip_columns(mask, cols, margin=3.0):
    """세로줄마다 도형의 위·아래 끝(이웃 줄 사이 구간까지 덮게)."""
    ys, xs = np.nonzero(mask)
    tops, bots = [], []
    for i, c in enumerate(cols):
        a = cols[max(i - 1, 0)]
        b = cols[min(i + 1, len(cols) - 1)]
        sel = (xs >= a - 1) & (xs <= b + 1)
        if sel.any():
            tops.append(ys[sel].min() - margin)
            bots.append(ys[sel].max() + 1 + margin)
        else:
            tops.append(np.nan)
            bots.append(np.nan)
    tops, bots = np.array(tops), np.array(bots)
    ok = ~np.isnan(tops)
    idx = np.arange(len(cols))
    tops = np.interp(idx, idx[ok], tops[ok])
    bots = np.interp(idx, idx[ok], bots[ok])
    return tops, bots


def strip_object(spec, atlas, name, slot, mask, cols, offset, mat, rows=3):
    tops, bots = strip_columns(mask, cols)
    pix, faces = [], []
    for c, t, b in zip(cols, tops, bots):
        for r in range(rows):
            pix.append((float(c), float(t + (b - t) * r / (rows - 1))))
    for i in range(len(cols) - 1):
        for r in range(rows - 1):
            a = i * rows + r
            faces.append((a, a + rows, a + rows + 1, a + 1))
    verts = [world(spec, px, py, offset) for px, py in pix]
    uvs = [atlas.uv(slot, px, py) for px, py in pix]
    return partlib.new_mesh_object(name, verts, faces, mat, uvs), pix


def add_blink(ob, spec, pix, moved, offset):
    ob.shape_key_add(name="Basis")
    key = ob.shape_key_add(name="blink")
    key.value = 0.0
    for i, ((px, py), ny) in enumerate(zip(pix, moved)):
        if abs(ny - py) > 1e-6:
            key.data[i].co = world(spec, px, ny, offset)


def blink_y(xs):
    return _curve(BLINK_LINE, xs)


def build(spec):
    import bpy
    w, h = spec["ref_size"]
    m, boxes, tex = paint_all(spec)
    e = IRIS

    atlas = Atlas(ATLAS)
    for name in ("skin", "iris", "highlight", "sclera", "brow", "lash_upper", "lash_lower"):
        atlas.add(name, tex[name], boxes[name])
    img = partlib.image_from_array(spec["part"], "eye_atlas", atlas.arr)
    mat_o = partlib.flat_material("eye_opaque", image=img)
    mat_a = partlib.flat_material("eye_alpha", image=img, use_alpha=True)
    vis = {n: alpha_mask(tex[n], boxes[n], (h, w)) for n in ("brow", "lash_upper", "lash_lower")}

    # ---- standin_skin: 눈구멍이 뚫린 피부. 세로줄마다 [위끝, 이마쪽, 속눈썹 윗변, 구멍 위, 구멍 아래, 볼쪽, 아래끝]
    cols = [-30.0, 35.0, 75.0] + [float(c) for c in HOLE_COLS] + [485.0, 520.0, w + 30.0]
    hx = np.clip(cols, HOLE_X0, HOLE_X1)
    top_e, bot_e = hole_top_y(hx), lid_y(hx)
    pix, moved, faces = [], [], []
    for c, t, b in zip(cols, top_e, bot_e):
        sep = min(float(_curve(GUIDE_SEP, min(max(c, 0.0), w))), float(t) - 4.0)   # 속눈썹 윗변(쌍꺼풀 선 아래)
        rows = [-30.0, 110.0, sep, float(t), float(b), float((b + h + 30) / 2), h + 30.0]
        # 감을 때: 구멍 윗변이 아랫변까지 내려온다. 늘어나는 곳은 속눈썹에 가려 있던 맨살뿐이라 쌍꺼풀 선은 그대로다.
        # 눈꼬리 쪽은 아랫변이 감은 선(BLINK_LINE)보다 위에 있으므로 위·아래 변을 함께 감은 선까지 내려
        # 이음매가 완만한 호를 따르고, 눈꼬리 밑 그늘이 감은 속눈썹 위에 떠 있지 않게 한다.
        seam = max(float(b), float(blink_y(c)) + 3.0) if 425.0 < c <= w else float(b)
        close = [0.0, 0.0, 0.0, seam - float(t), seam - float(b), 0.0, 0.0]
        for r, dy in zip(rows, close):
            pix.append((c, r))
            moved.append(r + dy)
    for i in range(len(cols) - 1):
        for r in (0, 1, 2, 4, 5):                                # 3-4 사이(구멍)는 면이 없다
            a = i * 7 + r
            faces.append((a, a + 7, a + 8, a + 1))
    skin = partlib.new_mesh_object("standin_skin", [world(spec, px, py, 0.0) for px, py in pix], faces, mat_o,
                                   [atlas.uv("skin", px, py) for px, py in pix])
    add_blink(skin, spec, pix, moved, 0.0)

    # ---- eye_sclera
    x0, y0, x1, y1 = boxes["sclera"]
    nx, ny = 7, 4
    pix = [(x0 + (x1 - x0) * i / nx, y0 + (y1 - y0) * j / ny) for j in range(ny + 1) for i in range(nx + 1)]
    faces = [(j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i)
             for j in range(ny) for i in range(nx)]
    partlib.new_mesh_object("eye_sclera", [world(spec, px, py, D_SCLERA) for px, py in pix], faces, mat_o,
                            [atlas.uv("sclera", px, py) for px, py in pix])

    # ---- eye_iris: 타원 원판. 원점을 눈동자 가운데에 두어 location 만 옮기면 시선이 된다.
    cpx, cpy = e["cx"] + 0.5, e["cy"] + 0.5
    origin = np.array(world(spec, cpx, cpy, D_IRIS))
    seg = 40
    pix = [(cpx, cpy)] + [(cpx + e["rx"] * np.cos(a), cpy + e["ry"] * np.sin(a))
                          for a in np.linspace(0, 2 * np.pi, seg, endpoint=False)]
    faces = [(0, 1 + (i + 1) % seg, 1 + i) for i in range(seg)]
    iris = partlib.new_mesh_object("eye_iris", [np.array(world(spec, px, py, D_IRIS)) - origin for px, py in pix],
                                   faces, mat_o, [atlas.uv("iris", px, py) for px, py in pix])
    iris.location = origin

    # ---- eye_highlight: 눈동자의 자식
    x0, y0, x1, y1 = boxes["highlight"]
    nx, ny = 3, 2
    pix = [(x0 + (x1 - x0) * i / nx, y0 + (y1 - y0) * j / ny) for j in range(ny + 1) for i in range(nx + 1)]
    faces = [(j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i)
             for j in range(ny) for i in range(nx)]
    hl = partlib.new_mesh_object("eye_highlight", [np.array(world(spec, px, py, D_HL)) - origin for px, py in pix],
                                 faces, mat_a, [atlas.uv("highlight", px, py) for px, py in pix])
    hl.parent = iris

    # ---- eye_lash_upper: 감을 때 모든 세로줄이 BLINK_LINE(완만한 호)으로 내려오고 두께가 준다.
    #      양 끝·갈라진 가닥도 같은 식으로 옮기므로 본체에서 떨어지지 않는다.
    lcols = [40.0, 60.0, 80.0] + [float(c) for c in HOLE_COLS] + [465.0, 480.0, 500.0, 525.0, float(w)]
    lash, pix = strip_object(spec, atlas, "eye_lash_upper", "lash_upper", vis["lash_upper"], lcols,
                             D_LASH_U, mat_a)
    moved = [float(blink_y(px)) + 3.0 + BLINK_THICKNESS * (py - float(under_y(px))) for px, py in pix]
    add_blink(lash, spec, pix, moved, D_LASH_U)

    # ---- eye_lash_lower: 감을 때 눈꼬리로 올라가는 띠가 감은 선 위로 솟지 않게 눌러 준다
    low, pix = strip_object(spec, atlas, "eye_lash_lower", "lash_lower", vis["lash_lower"],
                            [130.0, 160, 200, 240, 280, 320, 350, 380, 400, 415, 425, 435, 445, 455, 470, 490],
                            D_LASH_L, mat_a)
    moved = []
    for px, py in pix:
        line = float(blink_y(px)) + 3.0
        moved.append(line - 0.15 * (line - py) if py < line else py)
    add_blink(low, spec, pix, moved, D_LASH_L)

    # ---- eye_brow
    bx0, _, bx1, _ = boxes["brow"]
    strip_object(spec, atlas, "eye_brow", "brow", vis["brow"],
                 [float(v) for v in np.linspace(bx0, bx1, 13)], D_BROW, mat_a)
    bpy.context.view_layer.update()
