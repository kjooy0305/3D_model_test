"""부츠 1짝 (rigid). build(spec) 하나를 내놓는다.

만드는 법 요약
- 형태: 옆 그림의 외곽에서 높이별 앞뒤 끝(Y), 앞 그림의 외곽에서 높이별 좌우 끝(X)을 재서
  높이마다 둥근 네모(슈퍼타원) 단면을 쌓는다. 밑창 아래쪽은 앞 밑창·굽 두 덩어리로 갈라 사이를 판다.
- 텍스처: 한 장(2048x2048)에 옆(바깥 +X)/앞/뒤/옆(안쪽 -X) 네 판과 리본 판, 끈 띠 판을 코드가 그린다. 면은 단면 각도에 따라
  판 하나에 투영된다. 기준 그림 픽셀은 붙이지 않고, 기준 그림에서 자동으로 따는 윤곽은 리본 바깥 윤곽 1개뿐이다.
  나머지는 전부 아래 상수(색, 다각형 꼭짓점, 선의 점·굵기, 타원, 네모, 네모 고리)로 그린다. 다각형 꼭짓점은 격자를 얹은
  확대 그림에서 사람이 읽어 적은 수치이고, 밝기 문턱값으로 딴 것이 아니다.
- 안쪽 옆면(-X) 판은 바깥 옆면 그림에서 버클(DRAW["side_outer"])만 뺀 것이다.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import partlib as P  # noqa: E402

# ------------------------------------------------------------------ 상수 (px = 각 기준 그림의 픽셀)
N_RING = 20            # 단면 한 바퀴의 점 수(4의 배수)
SUPER_N = 2.4          # 단면 둥근 네모의 지수(2 = 타원, 클수록 네모) - 뒤꿈치 쪽 절반
SUPER_N_TOE = 2.0      # 발끝 쪽 절반은 타원(둥근 앞코)
ROW_EPS_PX = 1.3       # 높이 단을 고를 때 허용하는 외곽 오차
MAX_ROWS = 28
SOLE_BLOCK_N = 7       # 앞 밑창·굽 덩어리의 한쪽 옆선 점 수
PANEL_FAR_DEG = 54     # 옆 카메라에서 안 보이는 -X 쪽은 이 각도까지 앞/뒤 판을 쓴다(앞·뒤 그림의 내용이 보이도록)
X_BLEND_FRONT = 1.0    # 좌우 폭: 앞 그림 비율(나머지는 뒤 그림). 뒤 그림은 비스듬히 그려져 폭이 1.8배라 앞 그림만 쓴다
PANEL_FAR_BACK_DEG = 18   # -X 쪽 뒤 판은 한 칸만(뒤 그림은 비스듬한 그림이라 넓게 써도 점수가 안 나오고, 안쪽 옆면만 얼룩진다)
PANEL_NEAR_DEG = 18    # 옆 카메라가 보는 +X 쪽: 단면 각도가 앞(270도)·뒤(90도)에서 이 안쪽인 면만 앞/뒤 판(나머지 옆 판)
NEAR_SHAFT_DEG = 36    # 접힌 깃(NEAR_SHAFT_Z 위)은 +X 쪽도 앞/뒤 판을 한 칸 더 준다(정면 가운데 이음매를 옆으로. 옆 -0.4, 앞 +0.6)
NEAR_SHAFT_Z = 0.058   # 접힌 깃 높이만(그 아래 흰 안감 줄은 옆 그림 것이 정면 쪽 칸까지 와야 옆에서 안감이 좁아지지 않는다)
NEAR_TOE_DEG = 18      # 앞코 높이(NEAR_TOE_Z 아래)의 +X 쪽 앞 끝 칸. -1(옆 판)로 하면 옆 +1.3, 앞 -1.6 / 36 이면 옆 -7.8, 앞 +2.6 (4회차에 재 봄)
NEAR_TOE_Z = -0.050
BACK_CX_PX = 80        # 뒤 그림에서 발목 통의 가운데(통이 5~150px 에 그려져 있다). 뒤 판은 이 줄을 형태의 x=0 에 맞춘다
RIM_DROP = 0.016       # 입구 테두리가 안쪽 앞(-X, 앞) 대각선으로 이만큼 낮다(옆·앞 윤곽은 그대로, 비스듬히 보면 통 안이 보인다)
RIM_DROP_DEG = 225
RIM_DROP_POW = 8       # 클수록 낮아지는 구간이 좁다(정면 가운데는 1.3mm 만 내려가 옆 그림의 깃 윗선이 안 깎인다)
RIM_DROP_SPAN = 0.040  # 테두리에서 이 높이 아래까지 줄을 나눠 내린다
# 바깥 옆(+X) 테두리의 파임: 옆 그림에서 깃 자락 사이로 안쪽 흰 안감이 보이는 자리(옆 그림 305~342, 38~60px).
# (단면 각도, 내리는 깊이 m). 사이는 곧게 잇는다. 파인 자리로 보이는 건너편 안벽은 옆 판 그림을 그대로 받으므로
# 옆 렌더는 한 픽셀도 안 바뀌고, 비스듬히 보면 통이 뚫려 있는 것이 보인다.
RIM_NOTCH = ((-36.0, 0.0), (-18.0, 0.004), (0.0, 0.0085), (18.0, 0.0105), (36.0, 0.005), (54.0, 0.0))
TONGUE_HALF_W = 0.008  # 혀: 입구 안 앞쪽에 선 판
TONGUE_Z = (-0.030, -0.001)     # 테두리 높이 기준 아래·위 끝
RIBBON_EDGE_PX = 8     # 리본 가장자리에서 이 거리 안쪽부터 다 부푼다(가장자리는 몸통에 붙어 베개 모양)

SIDE_RIM_PY = 34       # 발목 입구 테두리 높이(옆 그림)
SIDE_BOTTOM_PY = 412   # 몸통을 쌓는 맨 아래 줄(이 아래는 앞 밑창·굽 두 덩어리)
SIDE_TREAD_PY = 435    # 밑창 바닥
SIDE_ARCH_PY = 410     # 이 아래 줄은 앞 밑창과 굽 사이가 비어 있어 양 끝을 통째로 쓴다
TREAD_GAP_PX = (264, 266)      # 앞 밑창 뒤끝과 굽 앞면(옆 그림의 가로 픽셀). 굽 앞면은 곧게 선다
TREAD_RAMP_PX = (238, 251)     # 앞 밑창 바닥이 굽 쪽으로 비스듬히 올라가기 시작하는 곳과 그 중간(옆 그림 바닥 외곽에서 잼)
# 밑창 옆면을 내려가며 앞 그림에서 잰 폭 쪽으로 좁히는 단: (내려간 정도 0~1, 앞 밑창에서 좁히는 비율, 굽에서 좁히는 비율)
# 굽은 뒤 그림에서 네모난 덩어리라 조금만 깎는다
SOLE_BEVEL = ((0.55, 0.45, 0.05), (1.0, 1.0, 0.15))
SOLE_BEVEL_MAX_PY = 426        # 앞 그림에서 폭을 읽는 맨 아래 줄
FRONT_TOP_CLAMP_PY = 46        # 앞 그림: 이 위는 입구가 둥글게 보이는 원근이라 이 줄의 폭을 쓴다(5회차: 70 → 46, 46~70 줄은 그림 폭대로 좁아진다)
BACK_TOP_CLAMP_PY = 78
BOTTOM_CLAMP_Z = -0.084        # 이 아래는 폭을 고정(바닥은 평평)
RIBBON_ROWS_PY = (148, 230)    # 옆 그림에서 리본이 뒤로 튀어나온 줄(몸통 외곽은 위아래를 이어서 쓴다)

RIM_INSET = 0.004      # 입구 테두리 두께
RIM_DEPTH = 0.045      # 입구 안쪽 통 깊이
ANKLE_CENTER = (0.004, 0.036, 0.015)   # 물체 원점(발목 중심), 월드 좌표 m

# 띠: 가운데 선이 지나는 옆 그림 두 점, 폭 px, 감기는 각도 범위[도](0=+X, 90=뒤, 180=-X, 270=앞), 옆 판에 칠할 색
STRAP_OFF = 0.0006
STRAPS = [
    {"name": "ankle", "a": (200, 182), "b": (300, 182), "w": 41, "arc": (0, 360), "col": (63, 57, 63)},
    {"name": "instepA", "a": (195, 242), "b": (250, 268), "w": 28, "arc": (198, 342), "col": (106, 98, 103)},
    {"name": "instepB", "a": (150, 283), "b": (222, 306), "w": 26, "arc": (198, 342), "col": (78, 72, 78)},
]
BACK_STRIP_W = 0.009           # 뒤축 세로 덧댐 띠 폭(아래쪽, 뒤 그림 60~78px)
BACK_STRIP_W_TOP = 0.022       # 고리로 이어지는 위쪽 폭(뒤 그림 28~78px)
BACK_STRIP_TAPER_Z = 0.045     # 이 높이 위에서 넓어진다(뒤 그림 120px 줄)
BACK_STRIP_Z = (0.078, -0.050)
LOOP_HALF_W = 0.011            # 뒤 고리 반폭
LOOP_SIDE_PY = (10, 40)        # 옆 그림에서 고리가 보이는 줄
LOOP_MIN_Y_MM = 60.0
LACE_X_MM = 4.0                # 입구 안쪽 혀 판의 중심
# 끈 띠 판의 높이별 좌우 끝(mm): 앞 그림의 혀 띠 양옆 먹선에서 잰 것(DRAW['laces'] 의 다각형과 같은 자리)
# 맨 위의 오른쪽 끝은 그림에서 18.4mm 이지만 몸통 곡면에서 3.6mm 뜨므로 14mm 에서 자른다
LACE_EDGES_MM = [(80.0, 0.0, 14.0), (66.0, 0.4, 14.0), (31.0, -1.0, 8.8), (17.0, -2.6, 5.2), (2.0, -3.4, 4.3)]
LACE_OFF = 0.00096         # 끈 띠를 몸통 앞면에서 띄우는 거리(몸통 고리의 꺾인 모서리보다 앞에 오게)
RIBBON_CELL_PX = 12
RIBBON_OFF = 0.0012
RIBBON_KNOT_PX = (305, 175)    # 리본 매듭(옆 그림) = 리본 물체 원점
# 리본을 몸통에서 띄우는 혹: (옆 그림 중심 px, 반지름 px, 띄움 m)
RIBBON_LIFTS = [((372, 186), 42, 0.0060), ((324, 250), 40, 0.0025), ((308, 178), 14, 0.0040)]

# ---- 색 (기준 그림의 해당 자리에서 잰 대표색)
INK = (11, 8, 10)
INNER_COL = (38, 34, 38)
C_RIM = (26, 22, 26)           # 입구 테두리 윗면(먹선에 가까운 가죽 단면)
C_LEATHER = (80, 73, 80)       # 옆: 가죽 바탕
C_CUFF = (93, 83, 91)          # 옆: 접힌 발목 깃
C_SHADOW = (40, 35, 40)        # 깊은 그늘
C_FLAP2 = (75, 68, 75)         # 옆: 깃의 두 번째 자락
C_BUCKLE_IN = (20, 18, 22)     # 옆: 버클 안의 검은 띠 끝
C_BUCKLE_MID = (95, 88, 92)    # 옆: 아래 버클 안쪽
C_WHITE = (240, 238, 235)      # 흰 면
C_HI = (208, 205, 209)         # 광택(밝음)
C_GREY = (166, 153, 157)       # 광택(중간), 안감
C_VAMP = (100, 89, 93)         # 옆: 발등 밝은 가죽
C_VAMP_HI = (150, 137, 141)    # 옆: 발등 번들거림
C_STRAP_HI = (136, 128, 133)   # 옆: 발등 띠 윗면의 밝은 곳
C_SOLE = (72, 66, 73)          # 밑창
C_ARCH = (46, 42, 48)          # 굽 앞면 그늘
C_STRIP = (82, 75, 81)         # 뒤축 덧댐 띠(뒤 그림 60~76, 110~360 에서 잼. 4회차 값 118,104,108 은 너무 밝았다)
C_STRIP_SIDE = (118, 104, 108)  # 뒤축 덧댐 띠가 옆 판에 비치는 가장자리(옆 그림 뒤축 끝의 번들거림 쪽 색)
C_LOOP = (70, 62, 70)          # 뒤 고리
C_RIB = (104, 54, 70)          # 리본
C_RIB_SH = (45, 25, 31)        # 리본 주름 그늘
C_F_BOWL = (92, 83, 91)        # 앞: 발목 통·발등
C_F_LACE = (170, 146, 149)     # 앞: 혀·끈 띠
C_F_TONGUE = (148, 134, 141)   # 앞: 깃 아래 혀 끝
C_F_COLLAR = (216, 205, 206)   # 앞: 흰 깃(왼쪽 그늘 쪽)
C_F_PINK = (166, 146, 151)     # 앞: 깃 아래 왼쪽 면
C_F_TOE = (152, 136, 140)      # 앞: 앞코 덧댐
C_F_DARK = (44, 39, 45)        # 앞: 앞코 띠 그늘
C_B_BASE = (78, 71, 78)        # 뒤: 바탕
C_B_SHAFT = (96, 86, 94)       # 뒤: 발목 통
C_B_BUCKLE = (141, 139, 142)   # 뒤: 버클 은색
C_B_LINING = (229, 224, 228)   # 뒤: 띠 아래 흰 안감
C_B_EDGE = (175, 168, 174)     # 뒤: 뒤꿈치 왼쪽 가장자리의 밝은 띠(뒤 그림 18~34, 270~350)

# ---- 옆 그림에서 잰 선(px)
SOLE_LINE_SIDE = [(2, 386), (30, 392), (60, 397), (150, 402), (230, 400), (280, 388), (300, 372), (320, 356),
                  (350, 352), (418, 343)]
SOLE_LINE_BACK = [(14, 372), (120, 372), (222, 386)]
LINE_W = 3.0
OUTLINE_W = 3.2

# ---- 판마다 그리는 것. 순서대로 덧그린다.
#   ("band", py0, py1, 색)                가로 띠 바탕
#   ("poly", [점...], 색)                 다각형 면 (요소당 4개 이하)
#   ("line", [점...], 굵기, 색)           꺾은선
#   ("ell", 중심, 가로반지름, 세로반지름, 기울기도, 색)
#   ("ring", 중심, 반폭, 반높이, 기울기도, 굵기, 색)   먹선 테를 두른 네모 고리(버클)
#   ("box", 중심, 반폭, 반높이, 기울기도, 색)          기울어진 네모 면(버클 안쪽)
DRAW = {
    "side": [
        ("band", 0, 86, C_CUFF),
        # body 면 1: 발목의 흰 면 / body 면 2: 발등의 밝은 가죽
        ("poly", [(203, 88), (254, 90), (262, 104), (278, 159), (262, 162), (228, 159), (215, 112)], C_WHITE),
        # 깃의 두 번째 자락(어두운 면), 입구 안쪽의 밝은 쐐기(위는 흰 안감, 아래는 분홍빛 그늘), 발목 띠 아래로 비치는 흰 안감
        ("poly", [(263, 48), (298, 42), (322, 158), (281, 160), (267, 90)], C_FLAP2),
        ("line", [(302, 40), (309, 62), (315, 94)], 11, C_GREY),
        ("line", [(346, 40), (338, 64)], 9, C_VAMP_HI),
        ("poly", [(312, 60), (334, 60), (324, 82), (321, 99), (316, 80)], C_GREY),
        ("poly", [(308, 38), (340, 38), (334, 60), (312, 60)], C_WHITE),
        ("poly", [(270, 214), (292, 210), (298, 232), (284, 226)], C_WHITE),
        ("line", [(262, 221), (282, 230), (300, 236)], 6, C_GREY),
        ("line", [(247, 211), (255, 226)], 5, C_GREY),
        # 리본 아래, 발등과 뒤축 덧댐 사이의 깊은 그늘(아래로 좁아진다)
        ("poly", [(298, 264), (320, 264), (323, 300), (316, 348), (302, 366), (292, 336), (290, 300)], C_SHADOW),
        ("poly", [(176, 332), (200, 318), (240, 300), (276, 291), (274, 330), (264, 372), (242, 392), (180, 400),
                  (172, 365)], C_VAMP),
        # sole 면 2: 굽 앞면 그늘
        ("poly", [(262, 398), (290, 394), (292, 428), (266, 426)], C_ARCH),
        # 발목 통의 그늘 골, 안감
        ("line", [(300, 98), (308, 160)], 15, C_SHADOW),
        ("line", [(236, 214), (298, 240)], 10, C_SHADOW),
        ("line", [(188, 246), (205, 244)], 9, C_STRAP_HI),
        ("line", [(205, 241), (222, 238)], 4, C_STRAP_HI),
        ("line", [(180, 263), (200, 270)], 3, C_GREY),
        ("line", [(240, 238), (252, 254), (262, 258)], 3, C_GREY),
        ("line", [(243, 120), (247, 132), (250, 124)], 2, C_SHADOW),
        ("line", [(262, 108), (261, 126)], 2, C_SHADOW),
        ("line", [(180, 398), (215, 393)], 2, C_GREY),
        # 먹선: 깃, 주름
        ("line", [(190, 86), (205, 87), (258, 91)], 5, INK),
        ("line", [(182, 47), (252, 38), (262, 46)], 5, INK),
        ("line", [(262, 46), (300, 41)], 4, INK),
        ("line", [(262, 46), (266, 88), (280, 160)], 4, INK),
        ("line", [(292, 45), (304, 95)], 3, INK),
        ("line", [(338, 40), (326, 70), (321, 96), (318, 156)], 4, INK),
        ("line", [(368, 50), (352, 105), (332, 156)], 3, INK),
        ("line", [(398, 47), (375, 115), (346, 160)], 3, INK),
        ("line", [(228, 159), (262, 164), (278, 161)], 3, INK),
        # 먹선: 뒤축 덧댐, 앞코 덧댐, 발등 가장자리, 밑창 홈
        ("line", [(388, 222), (356, 258), (340, 300), (322, 354)], 4, INK),
        ("line", [(346, 268), (335, 352)], 3, INK),
        ("line", [(46, 328), (100, 339), (140, 344), (162, 356), (174, 378), (178, 398)], 4, INK),
        ("line", [(140, 331), (180, 318), (240, 297)], 3, INK),
        ("line", [(230, 386), (290, 369), (330, 358)], 2, INK),
        ("line", [(8, 404), (60, 413), (150, 419), (236, 415)], 2, INK),
        # 먹선: 밑창 바닥과 굽 앞 파임
        ("line", [(14, 427), (40, 433), (238, 433)], 5, INK),
        ("line", [(238, 433), (251, 421), (264, 413)], 5, INK),
        ("line", [(266, 412), (266, 428), (290, 431), (372, 433), (410, 426)], 5, INK),
        # 광택
        ("ell", (233, 335), 50, 5, -17, C_VAMP_HI),
        ("ell", (242, 311), 16, 8, -25, C_VAMP_HI),
        ("line", [(196, 360), (232, 346), (268, 331)], 3, C_HI),
        ("line", [(186, 350), (215, 344)], 3, C_GREY),
        ("line", [(19, 382), (20, 362), (29, 343), (42, 331)], 11, C_HI),
        ("line", [(52, 326), (88, 322)], 3, C_HI),
        ("line", [(13, 389), (32, 390)], 4, C_GREY),
        ("line", [(393, 246), (399, 285), (403, 336)], 5, C_GREY),
        ("line", [(411, 345), (412, 418)], 5, C_HI),
    ],
    # 바깥 옆면(+X)에만 그리는 것. 버클: 발목 띠의 은색 고리, 발등 띠의 작은 고리 둘
    "side_outer": [
        ("line", [(300, 166), (262, 166), (257, 171), (257, 197), (262, 202), (300, 201)], 7, INK),
        ("line", [(258, 170), (258, 198)], 6, C_HI),
        ("line", [(293, 168), (292, 200)], 5, C_HI),
        # 위 발등 띠: 검은 띠 끝 + 은색 ㄱ자 테 + 흰 구멍쇠 2개
        ("box", (236, 262), 13, 12, -30, C_BUCKLE_IN),
        ("line", [(238, 241), (226, 250), (217, 263)], 3, C_GREY),
        ("line", [(236, 246), (240, 241), (252, 256)], 3, C_HI),
        ("box", (257, 260), 6.5, 6.5, -25, INK), ("box", (257, 260), 5, 5, -25, C_WHITE), ("ell", (258, 261), 1.8, 1.8, 0, INK),
        ("box", (245, 272), 6.5, 6.5, -25, INK), ("box", (245, 272), 5, 5, -25, C_WHITE), ("ell", (246, 273), 1.8, 1.8, 0, INK),
        # 아래 발등 띠: 회색 ㄷ자 테 + 무늬 있는 안쪽 + 흰 구멍쇠 2개
        ("line", [(214, 281), (205, 276), (192, 286), (203, 306)], 7, INK),
        ("box", (207, 291), 9, 9, -30, C_BUCKLE_MID),
        ("line", [(214, 281), (205, 276), (192, 286), (203, 306)], 4, C_GREY),
        ("box", (221, 296), 6.5, 6.5, -25, INK), ("box", (221, 296), 5, 5, -25, C_WHITE), ("ell", (222, 297), 1.8, 1.8, 0, INK),
        ("box", (209, 309), 6.5, 6.5, -25, INK), ("box", (209, 309), 5, 5, -25, C_WHITE), ("ell", (210, 310), 1.8, 1.8, 0, INK),
    ],
    "front": [
        # body 면 3: 흰 깃 / body 면 4: 앞코 덧댐
        ("poly", [(30, 160), (60, 170), (90, 174), (120, 167), (136, 157), (128, 200), (112, 226), (88, 219),
                  (60, 207), (40, 186)], C_F_COLLAR),
        ("line", [(100, 182), (128, 172)], 22, C_WHITE),
        ("line", [(38, 196), (40, 238)], 20, C_F_PINK),
        ("line", [(24, 250), (22, 275)], 5, C_WHITE),
        ("poly", [(22, 336), (40, 346), (70, 360), (100, 350), (126, 330), (128, 346), (118, 400), (100, 426),
                  (50, 426), (22, 400), (14, 360)], C_F_TOE),
        ("line", [(42, 331), (70, 343), (105, 329)], 14, C_F_DARK),
        # 먹선
        ("line", [(30, 142), (60, 156), (90, 160), (120, 154), (142, 138)], 9, INK),
        ("line", [(30, 160), (40, 186), (60, 207), (88, 220), (112, 227), (128, 200), (136, 157)], 4, INK),
        ("line", [(22, 242), (50, 229), (82, 222)], 4, INK),
        ("line", [(80, 224), (80, 290), (78, 330)], 2, INK),
        ("line", [(100, 296), (120, 290)], 2, INK),
        ("line", [(14, 300), (12, 330)], 8, INK),
        ("line", [(22, 336), (50, 355), (70, 362), (98, 352), (126, 332)], 4, INK),
        ("line", [(70, 362), (70, 430)], 3, INK),
    ],
    # 끈 띠 판(boot_laces 와 뒤 고리 앞면만 쓴다): 앞 판 그림 위에 혀·끈을 더 그린 것.
    # 몸통 앞면에는 이 분홍 띠를 그리지 않는다(옆에서 볼 때 앞 가장자리에 분홍 줄로 비치던 것).
    "laces": [
        ("poly", [(90, 12), (128, 18), (118, 66), (106, 146), (88, 146), (91, 66)], C_F_LACE),
        ("poly", [(84, 178), (98, 178), (96, 212), (82, 210)], C_F_TONGUE),
        ("line", [(90, 12), (91, 66), (88, 146)], 4, INK),
        ("line", [(128, 18), (118, 66), (106, 146)], 4, INK),
        ("line", [(92, 68), (116, 68)], 3, INK),
        ("line", [(93, 80), (113, 80)], 2, INK),
        ("line", [(93, 90), (112, 90)], 2, INK),
        ("line", [(92, 102), (111, 102)], 3, INK),
        ("line", [(84, 178), (82, 210), (96, 212), (98, 178)], 3, INK),
    ],
    "back": [
        ("band", 0, 165, C_B_SHAFT),
        # 뒤 고리의 세로 구멍과 가로 살(고리는 형태, 구멍은 그림)
        ("line", [(74, 22), (74, 40)], 13, C_SHADOW),
        ("ring", (74, 31), 7, 10, 0, 2, C_STRIP),
        ("line", [(65, 48), (83, 48)], 3, INK),
        ("line", [(65, 66), (83, 66)], 3, INK),
        ("line", [(66, 84), (82, 84)], 3, INK),
        ("line", [(67, 102), (81, 102)], 3, INK),
        ("line", [(40, 262), (60, 238), (100, 233), (135, 270), (148, 330), (150, 370)], 4, INK),
        ("line", [(40, 264), (30, 300), (28, 345), (32, 362)], 8, C_B_EDGE),
        ("line", [(18, 383), (18, 431)], 3, C_HI),
        ("line", [(85, 42), (125, 60), (140, 95), (146, 140)], 4, C_GREY),
        # 발목 띠의 넓은 은색 버클(기준 48~118, 172~206), 그 오른쪽 끝의 흰 번들거림
        ("box", (73, 189), 24, 15, -1, C_SHADOW),
        ("ring", (73, 189), 24, 15, -1, 4, C_B_BUCKLE),
        ("line", [(100, 173), (119, 172), (119, 205), (100, 206), (100, 173)], 3, INK),
        ("box", (109, 189), 8, 14, 0, C_WHITE),
        # 띠 아래로 비치는 흰 안감, 뒤꿈치 덮개의 세로 봉제선 두 줄
        ("poly", [(38, 222), (60, 226), (98, 219), (114, 246), (96, 233), (60, 233), (40, 242)], C_B_LINING),
        ("line", [(66, 240), (66, 366)], 2, INK),
        ("line", [(76, 240), (76, 366)], 2, INK),
        ("line", [(71, 244), (71, 362)], 4, C_STRIP),
    ],
}
# 리본 판(옆 그림 좌표): ribbon 그늘 면 3개와 주름선
DRAW_RIBBON = [
    ("poly", [(303, 166), (313, 165), (317, 200), (306, 201)], C_RIB_SH),
    ("poly", [(323, 214), (328, 216), (327, 256), (323, 250)], C_RIB_SH),
    ("poly", [(344, 176), (366, 186), (374, 198), (352, 190)], C_RIB_SH),
    ("line", [(318, 170), (323, 200), (318, 232)], 3, INK),
    ("line", [(331, 205), (346, 262)], 3, INK),
    ("line", [(330, 168), (350, 200), (376, 204)], 3, INK),
    ("line", [(396, 170), (401, 196)], 2, C_RIB_SH),
    ("line", [(312, 262), (318, 300)], 2, C_RIB_SH),
]
ATLAS_W, ATLAS_H, TS = 2048, 2048, 2
PANEL_H = 1024                      # 판 한 칸의 세로 크기(텍스처 px)
SIDE_IN_Y = 1024                    # 안쪽 옆면(-X) 판을 놓는 세로 자리
LACES_CROP_PX = (70, 0, 140, 232)   # 끈 띠 판으로 쓰는 앞 그림 구역
LACES_ATLAS_Y = 340                 # 끈 띠 판을 놓는 텍스처 세로 자리(리본 판 아래)
LACES_ON_BODY = False               # True 면 몸통 앞면에도 혀·끈 띠를 그린다(옆에서 볼 때 앞 가장자리에 분홍 줄이 비친다). 끈 띠 판이 정면을 보고 서 있어 필요 없다
PANEL_Y0 = {}                       # 판 이름 -> 텍스처 세로 밀림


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
        self.front_ext = front

    def panel_px(self, p, panel):
        """월드 좌표가 그 판의 기준 그림 픽셀 어디에 해당하는지.
        뒤 판은 그림이 형태보다 넓게 그려져 있어, 높이마다 그림의 좌우 끝을 형태의 좌우 끝에 맞춰 늘려 쓴다."""
        view = PANELS[panel][0]
        px, py = P.world_to_px(self.spec, p[0], p[1], p[2], view)
        if panel == "back":      # 그림이 옆으로 밀려 그려져 있어 통의 가운데 줄(BACK_CX_PX)을 x=0 에 맞춘다(늘리지 않는다)
            px = BACK_CX_PX - p[0] / P.get_view(self.spec, view)["m_per_px"]
        return px, py

    def front_x(self, z):
        """앞 그림의 그 높이 줄에서 잰 좌우 끝(m). 밑창 옆면을 좁히는 데 쓴다."""
        py = int(round(_py_of(self.spec, "front", z)))
        py = min(max(py, min(self.front_ext)), min(max(self.front_ext), SOLE_BEVEL_MAX_PY))
        return self.front_ext[py]

    def deg_of(self, x, z, back):
        """단면에서 x 자리의 각도(0=+X, 90=뒤, 270=앞)."""
        cx, cy, ax, ay = self.at(z)
        n = SUPER_N if back else SUPER_N_TOE
        u = min(max((x - cx) / ax, -1.0), 1.0)
        t = math.degrees(math.acos(math.copysign(abs(u) ** (n / 2.0), u)))
        return t if back else 360.0 - t

    def rim_z(self, deg, z):
        """입구 테두리 기울임: 안쪽 앞 대각선(RIM_DROP_DEG)으로 갈수록 위쪽 줄들을 내린다."""
        lo = self.z_top - RIM_DROP_SPAN
        if z <= lo:
            return z
        k = max(0.0, math.cos(math.radians(deg - RIM_DROP_DEG))) ** RIM_DROP_POW
        d = (deg + 180.0) % 360.0 - 180.0
        notch = float(np.interp(d, [a for a, _ in RIM_NOTCH], [b for _, b in RIM_NOTCH], left=0.0, right=0.0))
        return z - (RIM_DROP * k + notch) * (z - lo) / (self.z_top - lo)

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
    def _sp(c, n=SUPER_N):
        return math.copysign(abs(c) ** (2.0 / n), c)

    def point(self, deg, z, off=0.0):
        cx, cy, ax, ay = self.at(z)
        t = math.radians(deg)
        n = SUPER_N_TOE if math.sin(t) < 0 else SUPER_N      # 발끝 쪽 절반은 더 둥글게
        return (cx + (ax + off) * self._sp(math.cos(t), n), cy + (ay + off) * self._sp(math.sin(t), n), z)

    def ring(self, z, off=0.0, n=N_RING):
        return [self.point(360.0 * i / n, z, off) for i in range(n)]

    def y_on(self, x, z, back=True, off=0.0):
        cx, cy, ax, ay = self.at(z)
        n = SUPER_N if back else SUPER_N_TOE
        u = min(abs((x - cx) / ax), 1.0)
        d = (ay + off) * (1 - u ** n) ** (1 / n)
        return cy + d if back else cy - d

    def x_on(self, y, z):
        cx, cy, ax, ay = self.at(z)
        n = SUPER_N if y >= cy else SUPER_N_TOE
        u = min(abs((y - cy) / ay), 1.0)
        return cx, ax * (1 - u ** n) ** (1 / n)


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


def _panel_of(sh, c):
    """면 중심이 단면의 어느 각도에 있는지로 판을 고른다(0=+X, 90=뒤, 180=-X, 270=앞)."""
    cx, cy, ax, ay = sh.at(c[2])
    d = math.degrees(math.atan2((c[1] - cy) / ay, (c[0] - cx) / ax)) % 360
    for mid, name in ((270, "front"), (90, "back")):
        off = d - mid
        near = off >= 0 if name == "front" else off <= 0     # +X 쪽인가
        near_deg = NEAR_SHAFT_DEG if c[2] > NEAR_SHAFT_Z else PANEL_NEAR_DEG
        if name == "front" and c[2] < NEAR_TOE_Z:
            near_deg = NEAR_TOE_DEG
        far_deg = PANEL_FAR_DEG if name == "front" else PANEL_FAR_BACK_DEG
        if abs(off) <= (near_deg if near else far_deg):
            return name
    return "side" if (d < 90 or d > 270) else "side_in"


def _uv(sh, p, panel, swatch=None):
    if swatch is not None:
        return ((swatch[0] + 0.5) / ATLAS_W, 1 - (swatch[1] + 0.5) / ATLAS_H)
    x0 = PANELS[panel][1]
    px, py = sh.panel_px(p, panel)
    return ((x0 + px * TS) / ATLAS_W, 1 - (PANEL_Y0.get(panel, 0) + py * TS) / ATLAS_H)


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


def _bottom_profile(spec):
    """옆 그림 외곽의 맨 아래 줄(가로 픽셀마다) -> y(m) 에 대한 바닥 높이 z(m) 함수."""
    v = P.get_view(spec, "side")
    fig = P.figure_mask(P.load_ref(spec, v))
    ys, zs = [], []
    for px in range(fig.shape[1]):
        col = np.nonzero(fig[:, px])[0]
        if len(col):
            ys.append((px + 0.5 - v["origin_px"][0]) * v["m_per_px"])
            zs.append((v["origin_px"][1] - (col.max() + 1)) * v["m_per_px"])
    z_floor = _z_of(spec, "side", SIDE_TREAD_PY)
    return lambda y: max(float(np.interp(y, ys, zs)), z_floor)


def build_body_and_sole(spec, sh):
    body, sole = MeshBuf("boot_body"), MeshBuf("boot_sole")
    zs = sh.rows()
    tilt = lambda ring: [(p[0], p[1], sh.rim_z(360.0 * i / len(ring), p[2])) for i, p in enumerate(ring)]
    rings = [tilt(sh.ring(z)) for z in zs]
    for k in range(len(zs) - 1):
        for i in range(N_RING):
            j = (i + 1) % N_RING
            quad = [rings[k][i], rings[k][j], rings[k + 1][j], rings[k + 1][i]]
            c = np.mean(np.array(quad), 0)
            (sole if c[2] < _sole_z(spec, c[1]) else body).add(quad)
    # 발목 입구: 테두리 윗면 + 안쪽 통 + 바닥 (다리가 들어가는 빈 통)
    top = rings[-1]
    zt = zs[-1]
    inner_top = tilt(sh.ring(zt, -RIM_INSET))
    inner_bot = sh.ring(zt - RIM_DEPTH, -RIM_INSET - 0.001)
    body.band(top, inner_top, "rim")
    for i in range(N_RING):                        # 안쪽을 보는 면
        j = (i + 1) % N_RING
        mid = 360.0 * (i + 0.5) / N_RING
        # 건너편(-X 쪽) 안벽은 옆 판 그림을 받는다: 바깥 옆 테두리의 파임(RIM_NOTCH) 너머로 옆 카메라에 보이는 면
        body.add([inner_bot[i], inner_bot[j], inner_top[j], inner_top[i]], "side" if 90 < mid < 270 else "inner")
    body.fan(inner_bot, True, "inner")
    # 혀: 입구 안 앞쪽에 선 판(끈 띠 뒤). 테두리 위로 조금 올라온다
    tx = LACE_X_MM / 1000
    ty = lambda x: sh.y_on(x, zt, False, -RIM_INSET - 0.003)
    xa, xb = tx - TONGUE_HALF_W, tx + TONGUE_HALF_W
    body.add([(xa, ty(xa), zt + TONGUE_Z[0]), (xb, ty(xb), zt + TONGUE_Z[0]),
              (xb, ty(xb), zt + TONGUE_Z[1]), (xa, ty(xa), zt + TONGUE_Z[1])], "tongue")
    # 밑창 아래쪽: 앞 밑창과 굽 두 덩어리. 사이(TREAD_GAP_PX)는 파여 있다. 바닥 높이는 옆 그림 외곽을 따른다.
    v = P.get_view(spec, "side")
    zb = zs[0]
    bottom = _bottom_profile(spec)
    sole.fan(rings[0], False, "solecol")
    cx, cy, ax, ay = sh.at(zb)
    gap = [(g - v["origin_px"][0]) * v["m_per_px"] for g in TREAD_GAP_PX]
    ramp = [(g - v["origin_px"][0]) * v["m_per_px"] for g in TREAD_RAMP_PX]
    z_floor = _z_of(spec, "side", SIDE_TREAD_PY)
    for bi, (ya, yb) in enumerate(((cy - ay, gap[0]), (gap[1], cy + ay))):
        # 몸통 맨 아래 단면을 그대로 앞뒤로 잘라 내려서, 앞코·뒤축에서 밑창이 몸통 밖으로 턱지지 않게 한다
        y_end = ramp[0] if bi == 0 else yb
        ys = [ya + (y_end - ya) * (0.5 - 0.5 * math.cos(math.pi * k / (SOLE_BLOCK_N - 1))) for k in range(SOLE_BLOCK_N)]
        if bi == 0:      # 앞 밑창의 뒤끝은 바닥이 비스듬히 올라가 굽 앞에서 끝난다
            ys += [ramp[1], yb]
        hw = [sh.x_on(y, zb)[1] for y in ys]
        xy = [(cx + h, y) for h, y in zip(hw, ys)] + [(cx - h, y) for h, y in zip(hw[::-1], ys[::-1])]
        if bi == 0:
            zlow = lambda y: min(bottom(max(y, ya + 0.003)), zb - 0.002)
        else:
            zlow = lambda y: min(bottom(min(max(y, ya + 0.003), yb - 0.003)), zb - 0.002)
        prev = [(x, y, zb) for x, y in xy]
        for t, *mix in SOLE_BEVEL:   # 내려가며 앞 그림에서 잰 폭 쪽으로 좁힌다(밑창 모서리가 둥글다)
            fl, fr = sh.front_x(z_floor)
            fl, fr = (cx - ax) + mix[bi] * (fl - (cx - ax)), (cx + ax) + mix[bi] * (fr - (cx + ax))
            ring = [(fl + (x - (cx - ax)) / (2 * ax) * (fr - fl), y, zb + t * (zlow(y) - zb)) for x, y in xy]
            sole.band(ring, prev)
            prev = ring
        sole.fan(prev, False, "solecol")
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
    polys = []   # 텍스처에 칠할 띠 면: (종류, 색, 월드 좌표 사각형)
    for st in STRAPS:
        a0, a1 = st["arc"]
        full = a1 - a0 >= 360
        step = 360.0 / N_RING
        if full:
            degs = [a0 + step * i for i in range(N_RING)]
        else:
            degs = [a0] + [d for d in (step * i for i in range(N_RING + 1)) if a0 + 1 < d < a1 - 1] + [a1]
        lo = [sh.point(d, _strap_z(spec, sh, st, d, -1), STRAP_OFF) for d in degs]
        hi = [sh.point(d, _strap_z(spec, sh, st, d, +1), STRAP_OFF) for d in degs]
        for i in range(len(degs) if full else len(degs) - 1):
            j = (i + 1) % len(degs)
            q = [lo[i], lo[j], hi[j], hi[i]]
            buf.add(q)
            polys.append(("strap", st["col"], q))
    # 뒤축 세로 덧댐 띠
    zs = sorted(set(np.linspace(BACK_STRIP_Z[0], BACK_STRIP_Z[1], 9)) | {BACK_STRIP_TAPER_Z}, reverse=True)
    cx_top = sh.at(BACK_STRIP_Z[0])[0]
    prev = None
    for z in zs:
        cx = sh.at(z)[0] * 0.5 + cx_top * 0.5
        k = min(max((z - BACK_STRIP_TAPER_Z) / (BACK_STRIP_Z[0] - BACK_STRIP_TAPER_Z), 0.0), 1.0)
        hw = (BACK_STRIP_W + (BACK_STRIP_W_TOP - BACK_STRIP_W) * k) / 2
        l = (cx + hw, sh.y_on(cx + hw, z, True, STRAP_OFF), z)
        r = (cx - hw, sh.y_on(cx - hw, z, True, STRAP_OFF), z)
        if prev:
            q = [prev[1], prev[0], l, r]     # 바깥(뒤, +Y)에서 봤을 때 반시계
            buf.add(q, "back")
            polys.append(("strip", C_STRIP, q))
        prev = (l, r)
    # 뒤 고리(입구 위로 솟은 손잡이): 옆 그림 외곽에서 높이별 앞뒤 끝
    rows = []
    for py in range(LOOP_SIDE_PY[0], LOOP_SIDE_PY[1] + 1, 6):
        fig_row = sh.loop_rows.get(py)
        if fig_row:
            rows.append((_z_of(spec, "side", py), fig_row[0], fig_row[1]))
    rows.sort()
    prev = None
    for z, ya, yb in rows:
        xa, xb = cx_top - LOOP_HALF_W, cx_top + LOOP_HALF_W
        ring = [(xb, ya, z), (xb, yb, z), (xa, yb, z), (xa, ya, z)]
        if prev:
            for i, tag in enumerate(("side", "back", "side", "laces")):   # 고리는 면이 보는 쪽 판을 쓴다
                q = [prev[i], prev[(i + 1) % 4], ring[(i + 1) % 4], ring[i]]
                buf.add(q, tag)
                polys.append(("loop", C_LOOP, q))
        prev = ring
    if prev:
        buf.add([prev[0], prev[1], prev[2], prev[3]], "side")
    return buf, polys


def build_laces(spec, sh, body_zs):
    """앞 가운데 끈 띠(혀): 몸통 앞 끝보다 조금 앞에 정면을 보고 선 얇은 판. 무늬는 끈 띠 판 텍스처.
    줄마다 깊이(Y)가 한 값이라 옆에서 보면 날만 보인다(몸통 곡면을 따라 감으면 옆 그림에 분홍 줄이 8~13px 비친다).
    세로 줄은 몸통의 높이 단과 같은 자리에 두어, 깃이 튀어나오고 안감이 들어간 앞 윤곽을 그대로 따라간다."""
    buf = MeshBuf("boot_laces")
    zk = [e[0] / 1000 for e in LACE_EDGES_MM][::-1]
    zs = sorted({zk[0], zk[-1]} | {z for z in body_zs if zk[0] < z < zk[-1]}, reverse=True)
    prev = None
    for z in zs:
        xl = float(np.interp(z, zk, [e[1] for e in LACE_EDGES_MM][::-1])) / 1000
        xr = float(np.interp(z, zk, [e[2] for e in LACE_EDGES_MM][::-1])) / 1000
        cx, cy, ax, ay = sh.at(z)
        y = cy - ay - LACE_OFF
        zz = sh.rim_z(270.0, z)
        row = [(xl, y, zz), (xr, y, zz)]
        if prev:
            buf.add([prev[0], prev[1], row[1], row[0]], "laces")
        prev = row
    return buf


def ribbon_shape(spec):
    """옆 그림의 붉은 면에서 리본의 바깥 윤곽 1개를 잰다(안쪽 그늘은 DRAW_RIBBON 상수로 그린다)."""
    from scipy import ndimage as ndi
    rgb = P.load_ref(spec, "side")
    red = ndi.binary_opening(_red_mask(rgb), iterations=1)
    joined = ndi.binary_closing(np.pad(red, 8), iterations=4)[8:-8, 8:-8]    # 먹선으로 갈라진 조각을 잇는다
    lab, n = ndi.label(joined)
    big = 1 + int(np.argmax(ndi.sum(joined, lab, range(1, n + 1))))
    mask = ndi.binary_fill_holes(ndi.binary_dilation(lab == big, iterations=1))
    outline = P.contours_of(mask, 50, 0.8)[0]
    ys, xs = np.nonzero(mask)
    bbox = (xs.min() - 3, ys.min() - 3, xs.max() + 4, ys.max() + 4)
    return {"mask": mask, "outline": outline, "bbox": bbox}


def build_ribbon(spec, sh, rb):
    """리본: 몸통 옆면 바깥에 뜬 천 한 겹(윤곽은 텍스처의 경계 자르기). 고리와 늘어진 끝은 RIBBON_LIFTS 만큼 부풀린다."""
    from scipy import ndimage as ndi
    buf = MeshBuf("boot_ribbon")
    v = P.get_view(spec, "side")
    x0, y0, x1, y1 = rb["bbox"]
    c = RIBBON_CELL_PX
    near = ndi.binary_dilation(rb["mask"], iterations=2)
    edt = ndi.distance_transform_edt(rb["mask"])

    def world(px, py):
        y = (px - v["origin_px"][0]) * v["m_per_px"]
        z = (v["origin_px"][1] - py) * v["m_per_px"]
        cx, half = sh.x_on(y, z)
        ax = sh.at(z)[2]
        lift = sum(h * math.exp(-((px - c0[0]) ** 2 + (py - c0[1]) ** 2) / (2 * (r / 2) ** 2)) for c0, r, h in RIBBON_LIFTS)
        e = edt[min(max(int(py), 0), edt.shape[0] - 1), min(max(int(px), 0), edt.shape[1] - 1)]
        lift *= min(1.0, e / RIBBON_EDGE_PX)
        return (cx + max(half, 0.55 * ax) + RIBBON_OFF + lift, y, z)

    for gy in range(y0, y1, c):
        for gx in range(x0, x1, c):
            if not near[gy:gy + c + 1, gx:gx + c + 1].any():
                continue
            a, b, d, e = world(gx, gy + c), world(gx + c, gy + c), world(gx + c, gy), world(gx, gy)
            buf.add([a, b, d, e], "ribbon")
    return buf


# ------------------------------------------------------------------ 텍스처
def _rot_rect(c, hw, hh, deg):
    t = math.radians(deg)
    ct, s = math.cos(t), math.sin(t)
    return [(c[0] + dx * ct - dy * s, c[1] + dx * s + dy * ct) for dx, dy in ((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh))]


def _draw_prims(d, T, prims, w_px):
    """DRAW 상수 목록을 그린다. T: 기준 그림 px -> 텍스처 px."""
    for pr in prims:
        kind = pr[0]
        if kind == "band":
            _, y0, y1, col = pr
            d.rectangle([T((0, y0)), T((w_px, y1))], fill=tuple(col) + (255,))
        elif kind == "poly":
            d.polygon([T(p) for p in pr[1]], fill=tuple(pr[2]) + (255,))
        elif kind == "line":
            _, pts, wd, col = pr
            d.line([T(p) for p in pts], fill=tuple(col) + (255,), width=max(1, int(round(wd * TS))), joint="curve")
        elif kind == "ell":
            _, c, rx, ry, deg, col = pr
            t = math.radians(deg)
            pts = [(c[0] + rx * math.cos(a) * math.cos(t) - ry * math.sin(a) * math.sin(t),
                    c[1] + rx * math.cos(a) * math.sin(t) + ry * math.sin(a) * math.cos(t))
                   for a in np.linspace(0, 2 * math.pi, 28, endpoint=False)]
            d.polygon([T(p) for p in pts], fill=tuple(col) + (255,))
        elif kind == "box":
            _, c, hw, hh, deg, col = pr
            d.polygon([T(p) for p in _rot_rect(c, hw, hh, deg)], fill=tuple(col) + (255,))
        elif kind == "ring":
            _, c, hw, hh, deg, wd, col = pr
            r = [T(p) for p in _rot_rect(c, hw, hh, deg)]
            d.line(r + [r[0], r[1]], fill=INK + (255,), width=int(round((wd + 3.5) * TS)), joint="curve")
            d.line(r + [r[0], r[1]], fill=tuple(col) + (255,), width=int(round(wd * TS)), joint="curve")


def paint_atlas(spec, sh, elem_polys, rb):
    """세 판과 리본 판을 그린다. elem_polys: [(종류, 색, 월드 사각형)]"""
    from PIL import Image, ImageDraw
    img = Image.new("RGBA", (ATLAS_W, ATLAS_H), (0, 0, 0, 255))
    d = ImageDraw.Draw(img)
    cam_dir = {"side": (1, 0, 0), "side_in": (-1, 0, 0), "front": (0, -1, 0), "back": (0, 1, 0)}   # 면이 보는 쪽
    base_col = {"side": C_LEATHER, "side_in": C_LEATHER, "front": C_F_BOWL, "back": C_B_BASE}
    for name, (view, x0) in PANELS.items():
        if name in ("ribbon", "laces"):
            continue
        v = P.get_view(spec, view)
        w, h = v["ref_size"]
        ty0 = PANEL_Y0.get(name, 0)
        T = lambda p, x0=x0, ty0=ty0: (x0 + p[0] * TS, ty0 + p[1] * TS)
        d.rectangle([x0, ty0, x0 + w * TS - 1, ty0 + PANEL_H - 1], fill=base_col[name] + (255,))
        # 안쪽 옆면(-X)은 바깥 옆면과 같은 그림에서 버클만 뺀 것(리본은 따로 떨어진 물체라 판에 없다)
        prims = DRAW["side" if name == "side_in" else name] + (DRAW["side_outer"] if name == "side" else [])
        prims = prims + (DRAW["laces"] if name == "front" and LACES_ON_BODY else [])
        _draw_prims(d, T, [p for p in prims if p[0] == "band"], w)

        # sole 면 1(옆)·3(뒤): 밑창 윗선 아래
        sole_line = {"side": SOLE_LINE_SIDE, "side_in": SOLE_LINE_SIDE, "back": SOLE_LINE_BACK}.get(name)
        if sole_line:
            poly = [(-5, sole_line[0][1])] + list(sole_line) + [(w + 5, sole_line[-1][1]), (w + 5, h + 5), (-5, h + 5)]
            d.polygon([T(p) for p in poly], fill=C_SOLE + (255,))

        # 띠·덧댐 띠·고리: 형태를 그 판에 비춰서 칠한다(앞 판은 DRAW 상수만 쓴다)
        if name != "front":
            proj = []
            for kind, col, q in elem_polys:
                qa = np.array(q)
                n = np.cross(qa[1] - qa[0], qa[2] - qa[0]) + np.cross(qa[2] - qa[0], qa[3] - qa[0])
                if np.dot(n, cam_dir[name]) <= 1e-12:
                    continue
                proj.append((kind, col, [sh.panel_px(p, name) for p in q]))
            for kind, col, pp in proj:
                if kind == "strip" and name != "back":
                    col = C_STRIP_SIDE
                d.polygon([T(p) for p in pp], fill=tuple(col) + (255,))
            for kind, col, pp in proj:     # 가장자리 선(길이 방향 변만)
                for a, b in ((pp[0], pp[1]), (pp[3], pp[2])) if kind == "strap" else ((pp[1], pp[2]), (pp[3], pp[0])):
                    d.line([T(a), T(b)], fill=INK + (255,), width=int(LINE_W * TS), joint="curve")

        _draw_prims(d, T, [p for p in prims if p[0] != "band"], w)
        if sole_line:
            d.line([T(p) for p in sole_line], fill=INK + (255,), width=int((LINE_W + 1.5) * TS), joint="curve")
        # 바깥 먹선: 만든 형태의 외곽을 따라
        zs = sh.zs
        if name in ("side", "side_in"):
            a = [sh.panel_px((0, y, z), name) for y, z in zip(sh.y0, zs)]
            b = [sh.panel_px((0, y, z), name) for y, z in zip(sh.y1, zs)]
        else:
            a = [sh.panel_px((x, 0, z), name) for x, z in zip(sh.x0, zs)]
            b = [sh.panel_px((x, 0, z), name) for x, z in zip(sh.x1, zs)]
        ow = int(OUTLINE_W * TS * 2)    # 선의 절반은 형태 밖이라 두 배로 긋는다
        for ln in (a, b, [a[-1], b[-1]]) + (() if name in ("side", "side_in") else ([a[0], b[0]],)):
            d.line([T(p) for p in ln], fill=INK + (255,), width=ow, joint="curve")

    # 끈 띠 판: 앞 판 그림 + 혀·끈
    fw, fh = P.get_view(spec, "front")["ref_size"]
    tmp = Image.new("RGBA", (fw * TS, fh * TS), C_F_BOWL + (255,))
    Tl = lambda p: (p[0] * TS, p[1] * TS)
    _draw_prims(ImageDraw.Draw(tmp), Tl, DRAW["front"] + DRAW["laces"], fw)
    cx0, cy0, cx1, cy1 = LACES_CROP_PX
    img.paste(tmp.crop((cx0 * TS, cy0 * TS, cx1 * TS, cy1 * TS)),
              (PANELS["laces"][1] + cx0 * TS, LACES_ATLAS_Y + cy0 * TS))
    # 리본 판
    bx0, by0, bx1, by1 = rb["bbox"]
    x0 = PANELS["ribbon"][1] + bx0 * TS
    T = lambda p: (x0 + (p[0] - bx0) * TS, (p[1] - by0) * TS)
    d.rectangle([x0, 0, ATLAS_W - 1, min((by1 - by0) * TS + 8, LACES_ATLAS_Y - 1)], fill=C_RIB + (0,))
    d.polygon([T(p) for p in rb["outline"]], fill=C_RIB + (255,))
    _draw_prims(d, T, DRAW_RIBBON, bx1 - bx0)
    pts = [T(p) for p in rb["outline"]]
    d.line(pts + [pts[0]], fill=INK + (255,), width=int(LINE_W * TS * 0.9), joint="curve")
    # 리본 바깥은 다시 투명하게(선이 윤곽 밖으로 번진 만큼은 남긴다)
    # 색 견본(안쪽 통, 밑창 바닥)
    sw = {"inner": (ATLAS_W - 40, ATLAS_H - 40), "solecol": (ATLAS_W - 120, ATLAS_H - 40),
          "rim": (ATLAS_W - 200, ATLAS_H - 40), "tongue": (ATLAS_W - 280, ATLAS_H - 40)}
    d.rectangle([ATLAS_W - 240, ATLAS_H - 80, ATLAS_W - 161, ATLAS_H - 1], fill=C_RIM + (255,))
    d.rectangle([ATLAS_W - 320, ATLAS_H - 80, ATLAS_W - 241, ATLAS_H - 1], fill=C_F_LACE + (255,))
    d.rectangle([ATLAS_W - 80, ATLAS_H - 80, ATLAS_W - 1, ATLAS_H - 1], fill=INNER_COL + (255,))
    d.rectangle([ATLAS_W - 160, ATLAS_H - 80, ATLAS_W - 81, ATLAS_H - 1], fill=C_SOLE + (255,))
    return np.asarray(img), sw


# ------------------------------------------------------------------ build
def prepare(spec):
    """블렌더 없이 되는 부분: 형태 재기, 면 모으기, 텍스처 그리기. (미리 보기에도 쓴다)"""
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

    PANELS["side_in"] = ("side", 0)
    PANEL_Y0["side_in"] = SIDE_IN_Y
    PANELS["laces"] = ("front", rib_x0 - LACES_CROP_PX[0] * TS)
    PANEL_Y0["laces"] = LACES_ATLAS_Y
    rb = ribbon_shape(spec)
    PANELS["ribbon"] = ("side", rib_x0 - rb["bbox"][0] * TS)   # 리본 판은 옆 그림 좌표를 리본 상자만큼 옮겨 쓴다
    body, sole, zs = build_body_and_sole(spec, sh)
    straps, polys = build_straps(spec, sh)
    laces = build_laces(spec, sh, zs)
    ribbon = build_ribbon(spec, sh, rb)
    arr, sw = paint_atlas(spec, sh, polys, rb)
    return {"sh": sh, "rb": rb, "bufs": (body, sole, straps, laces), "ribbon": ribbon, "atlas": arr, "swatches": sw}


def build(spec):
    import bpy
    pr = prepare(spec)
    sh, rb, sw = pr["sh"], pr["rb"], pr["swatches"]
    image = P.image_from_array(spec["part"], "boot_atlas", pr["atlas"])
    mat = P.flat_material("boot_mat", image=image)
    mat_cut = P.flat_material("boot_ribbon_mat", image=image, use_alpha=True)

    obs = {}
    for buf in pr["bufs"]:
        obs[buf.name] = _make_object(sh, buf, mat, ANKLE_CENTER, sw)
    knot = P.px_to_world(spec, RIBBON_KNOT_PX[0], RIBBON_KNOT_PX[1], 0.0, "side")
    kx = sh.at(knot[2])[0] + sh.at(knot[2])[2]
    rib_origin = (kx, knot[1], knot[2])
    ob = _make_object(sh, pr["ribbon"], mat_cut, rib_origin, sw)
    layer = ob.data.uv_layers[0]
    by0 = rb["bbox"][1]
    for l in layer.data:      # 리본 판은 위로 by0 만큼 당겨 그렸다
        l.uv = (l.uv[0], l.uv[1] + by0 * TS / ATLAS_H)
    obs[pr["ribbon"].name] = ob
    # 몸통에 매단다(월드 위치는 그대로)
    bpy.context.view_layer.update()
    for name, o in obs.items():
        if name != "boot_body":
            o.parent = obs["boot_body"]
            o.matrix_parent_inverse = obs["boot_body"].matrix_world.inverted()
    bpy.context.view_layer.update()
    return obs
