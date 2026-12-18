"""팔: 붕대 쪽 (붕대 감은 아래팔 + 버클 띠 2개 + 장갑 손 + 손가락 5개).  build(spec) 하나를 내놓는다.

만드는 방법 (RULES 6번을 지키는 방식)
1. 형태: 기준 그림에서 줄마다 물체의 왼쪽 끝·오른쪽 끝을 재서(바깥 윤곽 1개) 그 폭을 지름으로 하는
   타원 단면 통을 세운다. 띠는 윗변·아랫변 꺾은선(아래 상수)을 팔 둘레로 감은 볼록한 고리,
   손가락은 중심선·반지름(아래 상수)을 따라가는 통이고 마디 2곳마다 받침 고리 2개가 있다.
2. 텍스처: 기준 그림 한 장과 같은 좌표계(정면 투영)의 그림을 코드가 새로 그린다.
   - 면(다각형), 세로 그라데이션, 흐린 그늘, 곡선(굵기가 끝에서 가늘어지는 스플라인)은 전부 아래 상수.
   - 드러난 손가락 살도 상수다(SKIN_PATCHES: 원을 이은 사슬 = 중심·반지름, 세로 그라데이션 색).
     실행 때 기준 그림에서 읽는 것은 팔 실루엣의 왼쪽·오른쪽 끝뿐이다. 기준 그림의 픽셀은 붙이지 않는다.
3. UV: 앞면은 정면 투영. 옆면·뒷면은 텍스처 오른쪽에 덧붙인 칸(PAD)을 찍는다. 그 칸에는 세로로만 변하는
   바탕색과 가로 결, 띠 뒷면 조각, 손가락 살색이 그려져 있다(앞면 무늬가 옆으로 늘어지거나 뒤에 비치지 않는다).
   고리 정점은 반 칸 돌려 놓아 정면 실루엣에 옆면이 서지 않는다.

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
C_LIGHT = (234, 230, 229)    # 붕대 밝은 면 (아래쪽 감김)
C_GREY = (140, 136, 141)     # 띠 밑 붕대의 짙은 그늘
C_GLOVE = (79, 73, 80)       # 장갑 손
C_CUFF = (72, 67, 73)        # 위쪽 검은 띠(커프)
C_CUFF_DARK = (57, 53, 59)   # 커프 오른쪽 어두운 면
C_SLEEVE = (76, 70, 76)      # 손목 위 검은 소매
C_STRAP = (66, 61, 67)       # 가운데 버클 띠
C_STRAP_END = (57, 52, 58)   # 가운데 띠 왼쪽 끝 면
C_WRIST = (86, 79, 86)       # 손목 띠
C_PLATE = (115, 103, 107)    # 손목 띠 오른쪽 밝은 판
C_PLATE_DARK = (62, 55, 59)  # 손목 띠 오른쪽 어두운 판
C_INK = (16, 13, 15)         # 먹선
C_METAL = (232, 228, 228)    # 버클 금속·흰 조각
C_FRAME_IN = (116, 108, 111) # 손목 버클 고리 안쪽
C_SHINE = (232, 227, 228)    # 장갑 반사광
C_SHINE_DIM = (140, 130, 134)  # 장갑 반사광 바깥의 흐린 줄
C_GAP = (172, 165, 173)      # 새끼손가락 쪽 옆면의 세모 틈
C_DOT = (215, 208, 210)      # 소매의 밝은 점
C_LINE_SOFT = (128, 119, 121)  # 붕대의 옅은 결(먹선보다 흐린 선)
C_LINE_MID = (84, 76, 77)       # 먹선과 옅은 결 사이(선 위 밝기 0.35~0.45)
C_LINE_FAINT = (165, 156, 157)  # 가장 옅은 결(선 위 밝기 0.55 이상)
C_SKIN = (212, 195, 196)        # 드러난 손가락 살(뒷면 칸에 쓴다)
C_FRAME = (200, 195, 197)       # 손목 버클 고리 테

# ------------------------------------------------------------------ 팔·손 통: 고리를 놓는 줄(y)
ARM_TOP = dict(left=(104, 42), right=(198, 25))   # 커프 윗변은 기울어 있다: 첫 고리를 이 두 점을 잇는 기운 고리로 놓는다
ARM_YS = [50, 98, 120, 150, 180, 215, 250, 288, 370, 432, 470]
# 커프 윗면의 둥근 마개(돌기): (중심 x, y, 반지름) 고리 3개. 팔 물체에 같이 들어간다
KNOB_RINGS = [(184, 54, 21), (184, 31, 21), (184, 24.5, 17)]   # 낮은 둔덕(꼭대기는 KNOB_TIP 만큼 더 올라간 꼭짓점)
KNOB_TIP = 2.5
KNOB_SIDES = 10
HAND_YS = [464, 500, 520, 545, 575, 610, 640, 656]
HAND_RATIOS = [0.78, 0.70, 0.62, 0.56, 0.50, 0.44, 0.40, 0.36]   # 손 단면: 앞뒤 반지름 / 좌우 반지름(손가락 쪽으로 납작해진다)
HAND_FIRST_SCALE = 0.96      # 손 통의 첫 고리는 팔 통 안으로 들어가 있다(손목을 굽혀도 벌어지지 않게)
# 팔의 가장자리를 그림에서 그대로 잴 수 있는 줄 범위(띠에 가린 줄은 위아래에서 이어 붙인다)
ARM_LEFT_OK = [(45, 288), (358, 432), (504, 658)]
ARM_RIGHT_OK = [(45, 318), (392, 436), (504, 658)]
ARM_SIDES, HAND_SIDES, FINGER_SIDES = 10, 8, 6
ARM_DEPTH_RATIO = 0.82       # 팔 단면: 앞뒤 반지름 / 좌우 반지름
WRIST_Y = 470                # 손목 분할(팔 통의 끝. 손 통은 HAND_YS[0] 에서 시작해 조금 겹친다)

# ------------------------------------------------------------------ 띠(윗변, 아랫변 꺾은선과 세로줄 위치)
STRAPS = [
    dict(name="mid",
         top=[(32, 297), (45, 294), (70, 295), (112, 299), (150, 313), (168, 323), (176, 328), (178, 337)],
         bot=[(32, 350), (75, 349), (95, 352), (113, 360), (128, 372), (140, 385), (150, 382), (160, 376),
              (165, 367), (170, 356), (178, 346)],
         cols=[32, 45, 75, 112, 140, 160, 172, 178], fill=C_STRAP, shadow=7.0),
    dict(name="wrist",
         top=[(18, 442), (22, 438), (40, 436), (80, 442), (118, 445), (123, 450), (126, 458)],
         bot=[(16, 488), (22, 498), (60, 499), (100, 500), (117, 498), (121, 476), (126, 462)],
         cols=[17, 24, 60, 100, 118, 126], fill=C_WRIST, shadow=8.0),
]
STRAP_DEPTH_RATIO = 0.86     # 띠 고리의 앞뒤 반지름 / 좌우 반지름 (팔보다 조금 크게)
STRAP_OVER = 1.03            # 띠 고리의 좌우 반지름을 띠 폭의 절반보다 이만큼 크게(양 끝에 두께가 남는다)
STRAP_BULGE = 3.0            # 띠 앞면 가운데가 볼록 나온 양(px). 네모 상자 단면을 둥글린다
STRAP_SHADOW_W = 8.0         # 띠 아랫변의 굵은 먹 그림자 가운데 가장 굵은 값(띠마다 shadow)
# 손목 띠 윗면과 앞면 사이의 굵은 먹선
WRIST_TOP_LINES = [([(20, 450), (40, 446), (64, 444.5)], 6.0), ([(77.5, 444.5), (100, 444), (119.6, 448.5)], 5.0)]
STRAP_TOP_SHADE = ([(100, 298), (125, 304.5), (150, 315), (172, 327)], 7.0)       # 가운데 띠 윗면 오른쪽의 굵은 먹 그늘
STRAP_END_FACE = [(33, 299), (49, 296), (49, 349), (33, 349)]                    # 가운데 띠 왼쪽 끝 면
# 버클 막대(밝은 선): (x0, y0, x1, y1, 굵기)
BUCKLE_BARS = [            # 오른쪽 3줄: (x0, y0, x1, y1, 굵기, 속 굵기). 속 굵기 > 0 이면 흰 테 안에 띠 색 속이 보이는 막대
    (119, 305.5, 112.5, 348, 4.6, 1.8), (132, 308, 123, 352, 4.6, 1.8), (142.5, 316, 135.5, 357, 1.8, 0.0),
]
BUCKLE_PIECE = dict(poly=[(76, 299.5), (89, 298.5), (86, 318), (80.5, 338), (74, 338)],
                    line=[(82.5, 310), (80.5, 327)], line_w=1.0)   # 왼쪽 흰 조각과 그 안의 가는 금
BUCKLE_FRAME = dict(rect=(48, 453, 64, 485), width=2.2)                           # 손목 버클 네모 고리
BUCKLE_BAR = [(67, 446), (77, 445), (74, 490), (64, 491)]                         # 손목 버클의 흰 세로 막대
WRIST_PLATES = [([(79, 450), (99, 452), (96, 488), (76, 487)], C_PLATE),          # 버클 오른쪽 회색 판 2개
                ([(100, 454), (111, 456), (108, 488), (97, 488)], C_PLATE_DARK)]
STRAP_TAB = [(25, 494), (44, 487), (62, 487), (60, 492), (48, 497), (28, 499)]    # 손목 띠 밑의 밝은 조각

# ------------------------------------------------------------------ 위쪽 검은 띠(커프)와 소매 경계
CUFF_LINE = [(89, 109), (96.6, 101.8), (106, 95), (119.7, 89), (150, 85), (168.8, 90.2), (186.5, 101), (206, 118.9),
             (226.2, 134.5), (237.6, 158), (242, 172)]         # 이 선 위·오른쪽이 검은 띠
CUFF_DARK = dict(poly=[(212, 96), (270, 92), (250, 176), (226, 142)], blur=6.0)   # 커프 오른쪽 어두운 면
CUFF_MARKS = [                                            # 흰 무늬 4개와 잔선: (종류, 수치)
    ("rect", (133, 61, 146, 67)),
    ("arc", (178, 57, 200, 79, 100, 235, 3.5)),           # 타원 상자, 시작각, 끝각, 굵기
    ("ink", ([(186, 74), (197, 79), (208, 80)], 1.8)),
    ("ink", ([(126, 63), (128, 69), (133, 70)], 1.5)),
    ("ink", ([(224, 82), (219, 98)], 3.2)),               # 오른쪽 작은 무늬 2개(먹 바탕 + 흰 점)
    ("dot", ([(223, 85), (221, 91)], 1.3)),
    ("ink", ([(221, 56), (222, 64)], 2.4)),
    ("dot", ([(221, 58), (221.5, 61)], 0.9)),
]
KNOB_OUTLINE = 3.0        # 마개 테두리 먹선 굵기. 선은 KNOB_RINGS 의 실루엣을 따라 안쪽에 그린다(메시 밖에 그리면 안 보인다)
C_KNOB = (68, 63, 69)                                     # 마개 앞면
KNOB_BASE = [(163, 32), (172, 35), (190, 43), (203, 50)]  # 마개 밑변(커프 윗변과 만나는 먹선)
KNOB_BASE_W = 2.6
KNOB_LINES = [                                            # 마개 둘레의 반사
    ([(149, 33.5), (158, 32.5), (166, 33)], 1.8, (150, 144, 150)),      # 마개 왼쪽 윗변의 회색 반사
]
CUFF_SHINE = dict(line=[(109, 39), (106, 60), (103, 82)], width=2.4, color=(214, 208, 212))   # 커프 왼쪽 모서리 반사광
SLEEVE_LINE = [(36, 374), (75, 377), (100, 379), (115, 375), (126, 366), (145, 372)]   # 이 선 아래는 검은 소매
UNDER_STRAP_GREY = [(52, 352), (73, 352), (73, 374), (51, 373)]
UNDER_STRAP_DARK = ([(42, 352), (53, 352), (52, 373), (40, 372)], (100, 96, 101))   # 그 왼쪽의 더 짙은 자리            # 띠 밑 붕대의 그늘 조각
SLEEVE_SLITS = [                                          # 소매의 터진 틈으로 보이는 붕대
    ([(41, 417.5), (42.5, 410), (58, 406.5), (64, 409), (52, 413.5)], C_LIGHT),
    ([(96, 407), (104, 405.5), (119, 414), (122, 428), (112, 420)], (222, 215, 216)),
]
SLEEVE_DOTS = [(66, 378, 2.2, 4.0), (71, 390, 3.0, 5.5), (80, 382, 3.0, 2.0), (81, 433, 2.5, 5.0)]  # cx, cy, rx, ry
SLEEVE_CREASES = [([(40, 404), (62, 400.5), (100, 400.5), (136, 394)], 4.5)]

# ------------------------------------------------------------------ 붕대 면: 위쪽 감김(회색) + 아래쪽 감김(밝음)
# 위쪽 감김의 범위(왼쪽·오른쪽은 팔 실루엣이 자른다)와 세로 그라데이션 (y, 색)
UPPER_WRAP = [(60, 108), (100, 108), (150, 110), (200, 121), (216, 128), (250, 165), (236, 190), (221, 212),
              (212, 199), (198, 191), (172, 187), (150, 189), (130, 193), (110, 197), (96, 201), (80, 194), (56, 184)]
UPPER_STOPS = [(108, (213, 204, 206)), (140, (216, 209, 210)), (158, (212, 204, 205)), (172, (196, 186, 188)),
               (190, (183, 173, 174)), (200, (183, 173, 174))]
# 흐린 면: (다각형, 색, 흐림 px)
SOFT_FACES = [
    ([(135, 112), (185, 118), (190, 130), (180, 142), (150, 140), (135, 128)], (232, 226, 226), 3.0),  # 위쪽 감김의 밝은 자리
    ([(146, 150), (205, 150), (222, 160), (215, 170), (146, 168)], (189, 178, 180), 3.5),        # 위쪽 감김 오른쪽의 짙은 주름 그늘
    ([(197, 276), (188, 300), (160, 304), (160, 288), (176, 282)], (190, 180, 181), 2.0),         # 아래쪽 감김 오른쪽 아래 그늘(띠 바로 위)
    ([(169, 224), (193, 221), (197, 252), (188, 264), (172, 250)], (205, 197, 197), 2.0),        # 아래쪽 오른쪽 그늘(옅은 안쪽)                                            # 아래쪽 오른쪽 그늘(옅은 안쪽)
    ([(196, 198), (226, 206), (214, 235), (203, 262), (195, 262), (195, 230)], (194, 182, 183), 2.5),  # 같은 그늘의 짙은 가장자리
    ([(56, 186), (80, 192), (78, 210), (62, 222), (54, 206)], (196, 186, 187), 2.5),             # 왼쪽 가장자리 그늘
]

# ------------------------------------------------------------------ 붕대 결(먹선): 곡선의 조절점과 가장 굵은 곳의 굵기
WRAP_LINES = [          # (조절점, 가장 굵은 곳의 굵기, 색). 손으로 잡은 선을 그림의 가장 어두운 자리로 옮겨 다시 잰 값
    ([(100.5, 111.2), (119.5, 108.2), (139.5, 109.0), (159.9, 112.3), (180.3, 116.8), (200.0, 121.2)], 2.6, C_INK),
    ([(84.9, 139.8), (100.2, 132.5), (115.8, 126.2), (132.0, 121.2), (146.2, 115.4), (159.1, 112.1), (176.0, 116.0)], 2.2, C_LINE_MID),
    ([(83.1, 150.1), (92.3, 141.6), (104.1, 135.5), (116.9, 130.5), (128.8, 125.7)], 2.2, C_LINE_SOFT),
    ([(121.9, 128.4), (124.9, 138.1), (138.0, 147.1), (150.5, 157.0), (162.0, 158.5)], 3.4, C_LINE_MID),
    ([(150.1, 140.1), (156.0, 148.1), (161.5, 156.4), (167.7, 164.3), (175.3, 171.0)], 2.8, C_INK),
    ([(90.3, 155.1), (94.5, 152.3), (99.1, 150.4), (103.7, 152.0)], 1.9, C_INK),
    ([(66.6, 177.4), (81.7, 177.2), (99.6, 170.1), (117.4, 165.0), (136.4, 161.8), (149.0, 156.8), (161.9, 158.5)], 2.6, C_LINE_MID),
    ([(161.5, 157.2), (174.9, 154.0), (192.5, 158.1), (212.5, 165.6), (230.0, 177.6)], 2.0, C_LINE_SOFT),
    ([(195.8, 134.4), (206.0, 137.8), (216.7, 141.5), (225.2, 138.7)], 1.6, C_LINE_FAINT),
    ([(91.8, 120.7), (98.4, 117.6), (103.5, 113.0), (109.4, 111.9)], 1.6, C_LINE_SOFT),
    ([(162.3, 158.7), (170.3, 166.4), (178.9, 174.3), (182.6, 182.7), (188.9, 188.2), (200.0, 192.1)], 3.4, C_LINE_MID),
    ([(65.9, 185.2), (74.3, 188.8), (85.2, 195.8), (89.3, 205.0), (100.8, 200.3)], 1.4, C_LINE_FAINT),
    ([(96.1, 201.6), (115.3, 195.7), (134.9, 190.9), (154.9, 187.9), (175.4, 187.1), (195.6, 190.5), (213.0, 199.9), (219.8, 212.3)], 5.5, C_INK),
    ([(101.0, 200.2), (91.5, 206.2), (82.4, 212.7), (74.4, 220.5), (68.5, 230.3)], 2.6, C_INK),
    ([(112.1, 197.1), (122.5, 207.5), (133.2, 218.1), (142.8, 229.3), (149.6, 241.1), (156.4, 248.7), (169.2, 255.6), (178.8, 266.6)], 3.8, C_INK),
    ([(74.4, 224.0), (88.7, 224.0), (104.5, 223.1), (120.4, 223.8), (134.6, 224.2)], 1.6, C_LINE_SOFT),
    ([(61.0, 247.5), (73.4, 242.2), (87.8, 241.6), (100.8, 243.6), (112.2, 246.8)], 2.6, C_INK),
    ([(58.0, 258.2), (68.6, 257.2), (84.5, 252.0), (101.0, 249.3), (114.1, 245.7), (130.7, 243.9), (147.3, 246.1)], 3.4, C_INK),
    ([(60.6, 260.5), (72.7, 255.8), (84.9, 252.0), (97.1, 249.9), (109.1, 250.4), (120.8, 254.3)], 2.0, C_INK),
    ([(72.2, 260.8), (82.8, 266.4), (95.7, 271.2), (109.6, 275.1), (123.1, 277.7)], 1.6, C_LINE_FAINT),
    ([(63.4, 280.3), (79.8, 278.9), (96.0, 280.9), (111.6, 285.8), (126.6, 292.8), (140.9, 298.2), (151.8, 302.6), (165.7, 306.6)], 2.6, C_INK),
    ([(114.8, 256.5), (123.6, 265.9), (133.1, 275.1), (141.0, 283.6), (142.4, 295.4)], 1.6, C_LINE_MID),
    ([(161.7, 188.0), (167.5, 204.0), (174.2, 219.7), (179.7, 236.0), (183.2, 253.0), (187.1, 268.9), (190.5, 281.2)], 3.4, C_INK),
    ([(179.3, 188.6), (182.4, 205.9), (188.8, 224.0), (193.3, 243.2), (194.1, 257.4), (192.4, 273.8), (185.3, 291.8)], 3.6, C_INK),
    ([(149.1, 245.9), (153.9, 259.3), (157.4, 274.1), (160.9, 289.1), (165.7, 302.4), (173.3, 312.3)], 3.8, C_INK),
    ([(190.3, 188.9), (181.7, 198.5), (189.4, 207.3), (199.5, 213.6), (204.6, 226.6), (205.6, 237.9)], 1.6, C_LINE_FAINT),
]
TAPER_MIN = 0.5            # 곡선 양 끝의 굵기 = 가장 굵은 곳의 이 비율

# ------------------------------------------------------------------ 장갑 손등: 반사광, 힘줄 선
HAND_SHINES = [             # 밝은 반사광 면(가는 줄 3개)
    [(60, 521), (74, 510), (88, 500), (91, 505), (76, 516), (64, 526)],
    [(83, 512), (76, 526), (72, 534), (68, 530), (76, 516)],
    [(78, 534), (73, 560), (68, 582), (63, 586), (58, 576), (62, 556), (69, 538)],
]
HAND_SHINE_DIM = ([(86, 502), (68, 513), (55, 524), (51, 540), (51, 560), (54, 574)], 5.5)
HAND_PAINT_END = 650        # 손등 바탕을 칠하는 아래 끝(손가락 뿌리의 먹 테두리 끝동을 덮는다)
HAND_GAP = [(10.5, 565), (23, 572), (11, 583)]
HAND_LINES = [              # 손목에서 부채꼴로 퍼지는 힘줄·손가락 사이 선(그림의 어두운 자리로 옮겨 다시 잰 값)
    ([(34.3, 500.8), (41.5, 525.7), (42.2, 550.9), (40.6, 577.8), (40.3, 605.3), (41.1, 632.6), (45.8, 658.6), (61.9, 678.0)], 2.0),
    ([(22.4, 568.9), (29.9, 585.2), (29.0, 604.9), (25.8, 625.4), (25.1, 644.8), (28.0, 664.4), (36.5, 680.3)], 2.0),
    ([(51.9, 580.4), (54.3, 595.1), (61.2, 612.2), (69.0, 628.4), (80.4, 641.7), (95.1, 653.2)], 2.0),
    ([(85.9, 599.3), (94.9, 601.1), (103.0, 605.4), (110.8, 607.9)], 1.6),
    ([(19.0, 532.5), (24.9, 544.4), (29.0, 562.6), (30.4, 576.1)], 1.6),
]
HATCH = dict(start=(114, 713.0), end=(152, 702.0), half=8.0, lean=4.0, step=4.4, width=0.8)   # 검지 살 위의 빗금: 축을 따라 step 마다 한 줄   # 검지 끝의 빗금

# ------------------------------------------------------------------ 손가락: 중심선 (x, y, 반지름) 4점 = 뿌리, 마디1, 마디2, 끝
#   depth = 각 점이 손등 중심보다 카메라 쪽으로 나온 거리(px). 손가락이 앞으로 말려 있다.
FINGERS = [
    dict(name="pinky", pts=[(12, 645, 14), (22, 679, 13), (32, 702, 13), (48, 742, 12.5)], depth=[0, 4, 12, 22], side_from=3),
    dict(name="ring", pts=[(35, 645, 10), (49, 680, 13), (58, 702, 12.5), (80, 741, 16)], depth=[0, 5, 14, 24], side_from=3),
    dict(name="middle", pts=[(62, 645, 17), (75, 680, 13), (93, 716, 17), (132, 738, 13)], depth=[0, 6, 15, 26]),
    # index = 빗금 친 살 끝이 아래에서 오른쪽으로 뻗는 손가락. 뿌리 쪽은 가운뎃손가락 뒤로 지나가고 흰 틈의 왼쪽 가장자리가 된다
    dict(name="index", pts=[(84, 650, 14), (80, 690, 8), (101, 715, 11), (153, 701.4, 11.2)], depth=[-6, -4, 28, 34], bare=True),
    # thumb = 손 오른쪽 가장자리에서 비스듬히 내려오다 살 끝이 오른쪽 위로 꺾이는 손가락(흰 틈의 오른쪽 가장자리)
    dict(name="thumb", pts=[(104, 652, 14), (120, 678, 8.5), (131, 689, 9.5), (152.8, 668, 11.8)], depth=[14, 18, 22, 26], bare=True),
]
# 텍스처에 손가락 토막을 칠하는 순서(뒤에 있는 것부터): (이름, 첫 토막, 끝 토막+1)
FINGER_PAINT_ORDER = [("pinky", 0, 3), ("ring", 0, 3), ("index", 0, 2), ("middle", 0, 3), ("index", 2, 3), ("thumb", 0, 3)]
#   bare = 끝 토막이 통째로 살인 손가락. 끝을 둥근 반구로 닫는다(끝 고리 뒤에 DOME 고리 하나 + 꼭짓점).
#   side_from = 옆면이 앞면 투영을 쓰기 시작하는 토막 번호(기본 0). 손 가장자리의 손가락은 끝 토막만 쓴다(뒤에서 먹선이 비치지 않게)
DOME = dict(at=0.55, scale=0.80)   # 끝 고리에서 반지름의 at 배만큼 나간 자리에 scale 배 반지름의 고리, 꼭짓점은 반지름만큼 나간 자리
# 드러난 손가락 살: 원을 이은 사슬 (x, y, 반지름) 과 세로 그라데이션 (y, 색). 기준 그림의 살 덩어리에 맞춰 잰 값
SKIN_PATCHES = [
    dict(name="thumb", chain=[(152.8, 668.0, 8.9), (141.7, 676.5, 9.4), (140.6, 683.3, 7.0)],
         stops=[(664, (208, 188, 189)), (686, (211, 193, 194))]),
    dict(name="index", chain=[(153.0, 701.4, 8.3), (135.0, 706.0, 8.0), (117.0, 711.5, 7.5)],
         stops=[(698, (215, 195, 196)), (716, (216, 200, 200))]),
    dict(name="pinky_ring", chain=[(37.0, 718.5, 6.3), (44.1, 722.6, 10.4), (51.0, 728.9, 7.4)],
         stops=[(714, (216, 198, 199)), (723, (213, 194, 195)), (732, (216, 200, 201))]),
    dict(name="pads", chain=[(74.5, 730.6, 8.2), (101.1, 733.2, 7.3), (132.1, 733.9, 7.6)],
         stops=[(723, (242, 234, 233)), (729, (237, 226, 224)), (736, (218, 200, 202))]),
]
THUMB_CREASE = (128, 680, 4.5, 7.0)   # 엄지 꺾이는 자리의 먹 덩어리 (cx, cy, rx, ry)
FINGER_ROOT_IN = 12.0       # 손가락 뿌리를 손등 통 안으로 묻는 길이(px)
KNUCKLE_HALF = 4.0          # 마디마다 받침 고리 2개를 마디 중심에서 이만큼 떨어뜨려 놓는다(px)

SKIN_OUTLINE = 2.4          # 손가락 살 테두리 먹선 굵기
OUTLINE_BANDAGE = 5.2       # 붕대·커프 쪽 바깥 먹선 굵기(y < OUTLINE_SPLIT_Y)
OUTLINE_SPLIT_Y = 300
LEFT_EDGE_SHADE = dict(y0=196, y1=292, width=8.5)   # 붕대 왼쪽 가장자리의 굵은 먹 그늘(바깥 테두리와 겹친다)
# 텍스처 오른쪽에 덧붙인 칸(기준 그림 폭 밖). 옆면·뒷면은 앞면 투영을 늘여 쓰지 않고 이 칸을 찍는다
PAD = 40                    # 덧붙인 폭(px)
COL_PLAIN = 10              # 팔·손·손가락의 뒷면 칸 가운데(그림 폭 + 이 값). 세로로만 변한다
BACK_SLANT = 9.0            # 팔 뒷면의 가로 결을 좌우로 기울이는 양(px). 붕대가 비스듬히 감긴 것처럼 보인다
COL_SWATCH = 30             # 띠 뒷면 조각·손가락 살 칸 가운데
BACK_CUFF_Y = 118           # 뒷면에서 커프와 붕대가 갈리는 높이
BACK_WRAP_LINES = [(150, 1.6, C_LINE_SOFT), (200, 3.0, C_INK), (232, 1.6, C_LINE_SOFT), (258, 2.4, C_INK),
                   (284, 1.6, C_LINE_SOFT)]         # 뒷면 붕대의 가로 결(y, 굵기, 색)
BACK_SLEEVE_Y = 374         # 뒷면에서 붕대와 소매가 갈리는 높이
BACK_GLOVE_Y = 470          # 그 아래는 장갑색
SKIN_FROM_Y = 600           # 살 칸의 시작 높이
SWATCH_INK = 3.0            # 띠 뒷면 조각의 위·아래 먹선 굵기
S = 2       # 텍스처 배율(기준 그림 1px = 2 텍셀)
SS = 2      # 그릴 때 한 번 더 키웠다가 줄인다(계단 방지)
OUTLINE_W = 3.2
EDGE_CROPPED = -1.0  # 실루엣 왼쪽 끝이 이 값(px)보다 그림 가장자리에 붙은 줄은 테두리를 안 그린다. -1 = 끔(2.0 으로 켜 봐도 점수 차이가 없었다)
EDGE_TRIM = 0.5     # 실루엣 양쪽 끝의 반쯤 비치는 1px 를 폭에서 뺀다(통이 기준보다 굵어지지 않게)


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
            left[y], right[y] = r[0] + EDGE_TRIM, r[1] - EDGE_TRIM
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


# ================================================================== 텍스처
def spline_pts(pts, step=0.4):
    """조절점을 지나는 부드러운 곡선을 step(px) 간격으로 찍는다."""
    p = np.asarray(pts, float)
    seg = np.hypot(*np.diff(p, axis=0).T)
    n = max(8, int(seg.sum() / step))
    t = np.linspace(0, 1, n)
    if len(p) < 3:
        return np.stack([np.interp(t, [0, 1], p[:, 0]), np.interp(t, [0, 1], p[:, 1])], 1)
    from scipy.interpolate import splev, splprep
    tck, _ = splprep([p[:, 0], p[:, 1]], k=min(3, len(p) - 1), s=0)
    x, y = splev(t, tck)
    return np.stack([x, y], 1)


class Canvas:
    def __init__(self, w, h, fill):
        from PIL import Image, ImageDraw
        self.k = S * SS
        self.size = (w, h)
        self.im = Image.new("RGB", (w * self.k, h * self.k), fill)
        self.d = ImageDraw.Draw(self.im)

    def _p(self, pts):
        return [(x * self.k, y * self.k) for x, y in pts]

    def _mask(self, pts):
        from PIL import Image, ImageDraw
        m = Image.new("L", self.im.size, 0)
        ImageDraw.Draw(m).polygon(self._p(pts), fill=255)
        return m

    def _paste(self, src, mask):
        from PIL import ImageDraw
        self.im.paste(src, (0, 0), mask)
        self.d = ImageDraw.Draw(self.im)

    def poly(self, pts, fill, outline=None, width=0.0):
        self.d.polygon(self._p(pts), fill=fill)
        if outline:
            self.line(list(pts) + [pts[0]], outline, width)

    def vgrad_poly(self, pts, stops):
        """다각형을 세로 그라데이션으로 채운다. stops = [(y, 색), ...]."""
        from PIL import Image
        W, H = self.im.size
        ys = np.arange(H) / self.k
        col = np.stack([np.interp(ys, [s[0] for s in stops], [s[1][c] for s in stops]) for c in range(3)], 1)
        src = Image.fromarray(np.repeat(col[:, None, :], W, 1).round().astype(np.uint8), "RGB")
        self._paste(src, self._mask(pts))

    def _chain_mask(self, chain, grow=0.0):
        from PIL import Image, ImageDraw
        m = Image.new("L", self.im.size, 0)
        d = ImageDraw.Draw(m)
        k = self.k
        for (ax, ay, ar), (bx, by, br) in zip(chain[:-1], chain[1:]):
            n = max(2, int(math.hypot(bx - ax, by - ay) * k / 2))
            for t in np.linspace(0, 1, n):
                x, y, r = (ax + (bx - ax) * t) * k, (ay + (by - ay) * t) * k, (ar + (br - ar) * t + grow) * k
                d.ellipse([x - r, y - r, x + r, y + r], fill=255)
        return m

    def chain(self, chain, fill, grow=0.0):
        """원을 이은 사슬(끝이 둥근 덩어리)을 한 색으로 채운다. grow 만큼 반지름을 키운다(테두리용)."""
        from PIL import Image
        self._paste(Image.new("RGB", self.im.size, fill), self._chain_mask(chain, grow))

    def vgrad_chain(self, chain, stops):
        from PIL import Image
        W, H = self.im.size
        ys = np.arange(H) / self.k
        col = np.stack([np.interp(ys, [s[0] for s in stops], [s[1][c] for s in stops]) for c in range(3)], 1)
        src = Image.fromarray(np.repeat(col[:, None, :], W, 1).round().astype(np.uint8), "RGB")
        self._paste(src, self._chain_mask(chain))

    def soft_poly(self, pts, fill, blur):
        """가장자리가 blur(px)만큼 풀리는 면(불투명한 색 변화. 투명도는 쓰지 않는다)."""
        from PIL import Image, ImageFilter
        m = self._mask(pts).filter(ImageFilter.GaussianBlur(blur * self.k))
        self._paste(Image.new("RGB", self.im.size, fill), m)

    def line(self, pts, fill, width):
        w = max(1, int(round(width * self.k)))
        p = self._p(pts)
        self.d.line(p, fill=fill, width=w, joint="curve")
        r = w / 2
        for x, y in (p[0], p[-1]):
            self.d.ellipse([x - r, y - r, x + r, y + r], fill=fill)

    def stroke(self, pts, fill, width, taper=TAPER_MIN):
        """조절점을 지나는 곡선. 가운데가 width 이고 양 끝으로 갈수록 width*taper 까지 가늘어진다."""
        c = spline_pts(pts) * self.k
        t = np.linspace(0, 1, len(c))
        r = width * self.k / 2 * (taper + (1 - taper) * np.sin(np.pi * t) ** 0.6)
        for (x, y), rr in zip(c, r):
            self.d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=fill)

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
    cv = Canvas(w + PAD, h, C_GLOVE)

    # --- 붕대: 밝은 바탕 + 위쪽 감김(세로 그라데이션) + 흐린 그늘
    cv.poly([(0, 80), (w, 80), (w, 378), (0, 378)], C_LIGHT)
    cv.vgrad_poly(UPPER_WRAP, UPPER_STOPS)
    for pts, col, blur in SOFT_FACES:
        cv.soft_poly(pts, col, blur)
    cv.soft_poly(UNDER_STRAP_GREY, C_GREY, 1.0)
    cv.soft_poly(UNDER_STRAP_DARK[0], UNDER_STRAP_DARK[1], 1.0)

    # --- 붕대 결(끝이 가늘어지는 곡선)
    for pts, wd, col in WRAP_LINES:
        cv.stroke(pts, col, wd)

    # --- 위쪽 검은 띠(커프), 마개, 흰 무늬
    cuff = CUFF_LINE + [(w, 172), (w, 0), (0, 0), (0, CUFF_LINE[0][1])]
    cv.poly(cuff, C_CUFF)
    cv.soft_poly(CUFF_DARK["poly"], C_CUFF_DARK, CUFF_DARK["blur"])
    cv.line(CUFF_LINE, C_INK, OUTLINE_BANDAGE)
    cv.stroke(CUFF_SHINE["line"], CUFF_SHINE["color"], CUFF_SHINE["width"])
    for kind, v in CUFF_MARKS:
        if kind == "rect":
            cv.poly([(v[0], v[1]), (v[2], v[1]), (v[2], v[3]), (v[0], v[3])], C_METAL, C_INK, 1.4)
        elif kind == "arc":
            cv.arc(v[:4], v[4], v[5], C_METAL, v[6])
        elif kind == "ink":
            cv.stroke(v[0], C_INK, v[1], 0.6)
        else:
            cv.stroke(v[0], C_METAL, v[1], 0.8)

    # --- 검은 소매와 터진 틈
    cv.poly(SLEEVE_LINE + [(w, 372), (w, 520), (0, 520), (0, 374)], C_SLEEVE)
    cv.line(SLEEVE_LINE, C_INK, 2.5)
    for pts, wd in SLEEVE_CREASES:
        cv.stroke(pts, C_INK, wd)
    for p, col in SLEEVE_SLITS:
        cv.poly(p, col)
    for cx, cy, rx, ry in SLEEVE_DOTS:
        cv.ellipse(cx, cy, rx, ry, C_DOT)

    # --- 손가락: 통의 테두리 먹선 + 장갑색
    by_name = {f["name"]: f for f in FINGERS}
    for name, a, b in FINGER_PAINT_ORDER:
        f = by_name[name]
        segs = list(zip(f["pts"][:-1], f["pts"][1:]))
        for k in range(a, b):
            (x0, y0, r0), (x1, y1, r1) = segs[k]
            cv.line([(x0, y0), (x1, y1)], C_INK, r0 + r1)
        for k in range(a, b):
            (x0, y0, r0), (x1, y1, r1) = segs[k]
            cv.line([(x0, y0), (x1, y1)], C_GLOVE, r0 + r1 - 2 * OUTLINE_W)

    # --- 손등(장갑) 바탕, 반사광 줄, 힘줄 선
    hand = [(L(y), y) for y in range(500, HAND_PAINT_END + 1, 4)] + [(R(y), y) for y in range(HAND_PAINT_END, 498, -4)]
    cv.poly(hand, C_GLOVE)
    cv.stroke(HAND_SHINE_DIM[0], C_SHINE_DIM, HAND_SHINE_DIM[1])
    for p in HAND_SHINES:
        cv.poly(p, C_SHINE)
    cv.poly(HAND_GAP, C_GAP)
    for pts, wd in HAND_LINES:
        cv.stroke(pts, C_INK, wd)

    # --- 드러난 손가락 살(SKIN_PATCHES 상수) + 테두리
    cv.ellipse(*THUMB_CREASE, C_INK)
    for sp in SKIN_PATCHES:
        cv.chain(sp["chain"], C_INK, SKIN_OUTLINE)             # 테두리는 살 바깥쪽으로 SKIN_OUTLINE 만큼
        cv.vgrad_chain(sp["chain"], sp["stops"])
    (hx0, hy0), (hx1, hy1) = HATCH["start"], HATCH["end"]
    for t in np.arange(0.0, 1.0001, HATCH["step"] / math.hypot(hx1 - hx0, hy1 - hy0)):
        cx, cy = hx0 + (hx1 - hx0) * t, hy0 + (hy1 - hy0) * t
        cv.line([(cx + HATCH["lean"], cy - HATCH["half"]), (cx - HATCH["lean"], cy + HATCH["half"])], C_INK, HATCH["width"])

    # --- 팔·손 바깥 테두리
    upper = [y for y in ARM_YS if y < OUTLINE_SPLIT_Y] + [OUTLINE_SPLIT_Y]
    lower = [OUTLINE_SPLIT_Y] + [y for y in ARM_YS[:-1] if y > OUTLINE_SPLIT_Y] + list(range(480, 660, 6))
    ins = OUTLINE_BANDAGE / 2 - 0.3
    (tlx, tly), (trx, try_) = ARM_TOP["left"], ARM_TOP["right"]
    cv.line([(tlx + ins, tly + ins)] + [(L(y) + ins, y) for y in upper], C_INK, OUTLINE_BANDAGE)
    cv.line([(trx - ins, try_ + ins)] + [(R(y) - ins, y) for y in upper], C_INK, OUTLINE_BANDAGE)
    cv.line([(tlx + ins, tly + ins), (trx - ins, try_ + ins)], C_INK, OUTLINE_BANDAGE)

    # --- 커프 윗면의 마개: 팔 테두리 위에 얹힌다(마개 안으로 지나가는 팔 테두리를 마개 색으로 덮고 마개 테두리를 두른다)
    kx, ky, kr = KNOB_RINGS[-1]
    kb = KNOB_RINGS[0][1]
    sil = ([(x - r, y) for x, y, r in KNOB_RINGS[1:]] + [(kx, ky - KNOB_TIP)]
           + [(x + r, y) for x, y, r in KNOB_RINGS[:0:-1]])
    base = [KNOB_BASE[-1], KNOB_BASE[0]]                    # 마개 밑변(커프 윗변과 만나는 선)의 오른쪽 끝, 왼쪽 끝
    cv.poly(sil + base, C_KNOB)
    ki = KNOB_OUTLINE / 2 - 0.3
    cv.line([KNOB_BASE[0]] + [(x - r + ki, y) for x, y, r in KNOB_RINGS[1:]] + [(kx, ky - KNOB_TIP + ki)]
            + [(x + r - ki, y) for x, y, r in KNOB_RINGS[:0:-1]] + [(KNOB_RINGS[0][0] + KNOB_RINGS[0][2] - ki, kb + 4)],
            C_INK, KNOB_OUTLINE)
    cv.stroke(KNOB_BASE, C_INK, KNOB_BASE_W, 0.7)
    for pts, wd, col in KNOB_LINES:
        cv.stroke(pts, col, wd, 0.7)
    ins = OUTLINE_W / 2 - 0.3
    left = [(L(y) + ins, y) for y in lower if L(y) > EDGE_CROPPED]     # 그림 왼쪽 끝에 잘린 줄에는 테두리가 없다
    cv.line(left, C_INK, OUTLINE_W)
    cv.line([(R(y) - ins, y) for y in lower], C_INK, OUTLINE_W)

    es = LEFT_EDGE_SHADE
    cv.stroke([(L(y) + es["width"] / 2 - 0.5, y) for y in np.linspace(es["y0"], es["y1"], 7)], C_INK, es["width"], 0.5)

    # --- 띠와 버클
    mid, wrist = STRAPS
    for st in STRAPS:
        cv.poly(st["top"] + st["bot"][::-1], st["fill"])
    cv.poly(STRAP_END_FACE, C_STRAP_END)
    cv.line([STRAP_END_FACE[1], STRAP_END_FACE[2]], C_INK, 1.6)
    for pts, col in WRIST_PLATES:
        cv.poly(pts, col, C_INK, 1.6)
    for st in STRAPS:
        cv.line([(x, y - st["shadow"] / 2 + 1) for x, y in st["bot"]], C_INK, st["shadow"])
        cv.line(st["top"] + st["bot"][::-1] + [st["top"][0]], C_INK, OUTLINE_W)
    cv.stroke(STRAP_TOP_SHADE[0], C_INK, STRAP_TOP_SHADE[1], 0.5)
    for pts, wd in WRIST_TOP_LINES:
        cv.stroke(pts, C_INK, wd, 0.6)
    fr = BUCKLE_FRAME
    x0, y0, x1, y1 = fr["rect"]
    cv.poly([(x0 - 2, y0 - 2), (x1 + 2, y0 - 2), (x1 + 2, y1 + 2), (x0 - 2, y1 + 2)], C_INK)
    cv.poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], C_FRAME_IN, C_FRAME, fr["width"])
    cv.poly(BUCKLE_BAR, C_METAL, C_INK, 1.6)
    for x0, y0, x1, y1, wd, core in BUCKLE_BARS:
        cv.line([(x0, y0), (x1, y1)], C_METAL, wd)
        if core:
            dx, dy = (x1 - x0) * 0.06, (y1 - y0) * 0.06
            cv.line([(x0 + dx, y0 + dy), (x1 - dx, y1 - dy)], C_STRAP_END, core)
    cv.poly(BUCKLE_PIECE["poly"], C_METAL)
    cv.line(BUCKLE_PIECE["line"], C_LINE_MID, BUCKLE_PIECE["line_w"])
    cv.poly(STRAP_TAB, C_METAL, C_INK, 1.6)
    paint_back_columns(cv, w, h)
    return cv.result()


def strap_swatch(st):
    """띠 뒷면 조각의 세로 범위(위, 아래)."""
    return min(y for _, y in st["top"]), max(y for _, y in st["bot"])


def paint_back_columns(cv, w, h):
    """옆면·뒷면이 찍는 칸. 왼쪽 칸 = 팔·손(세로로만 변하는 바탕색 + 가로 결), 오른쪽 칸 = 띠 뒷면 조각과 손가락 살."""
    half = PAD / 2
    a0, a1 = w, w + half
    cv.poly([(a0, 0), (w + PAD, 0), (w + PAD, h), (a0, h)], C_GLOVE)
    cv.poly([(a0, 0), (a1, 0), (a1, BACK_CUFF_Y), (a0, BACK_CUFF_Y)], C_CUFF)
    cv.poly([(a0, BACK_CUFF_Y), (a1, BACK_CUFF_Y), (a1, BACK_SLEEVE_Y), (a0, BACK_SLEEVE_Y)], C_LIGHT)
    cv.vgrad_poly([(a0, BACK_CUFF_Y), (a1, BACK_CUFF_Y), (a1, UPPER_STOPS[-1][0]), (a0, UPPER_STOPS[-1][0])], UPPER_STOPS)
    cv.poly([(a0, BACK_SLEEVE_Y), (a1, BACK_SLEEVE_Y), (a1, BACK_GLOVE_Y), (a0, BACK_GLOVE_Y)], C_SLEEVE)
    cv.line([(a0, BACK_CUFF_Y), (a1, BACK_CUFF_Y)], C_INK, OUTLINE_W)
    cv.line([(a0, BACK_SLEEVE_Y), (a1, BACK_SLEEVE_Y)], C_INK, 2.5)
    for y, wd, col in BACK_WRAP_LINES:
        cv.line([(a0, y), (a1, y)], col, wd)
    b0, b1 = w + half, w + PAD
    for st in STRAPS:
        y0, y1 = strap_swatch(st)
        cv.poly([(b0, y0), (b1, y0), (b1, y1), (b0, y1)], st["fill"])
        cv.poly([(b0, y0), (b1, y0), (b1, y0 + SWATCH_INK), (b0, y0 + SWATCH_INK)], C_INK)
        cv.poly([(b0, y1 - SWATCH_INK), (b1, y1 - SWATCH_INK), (b1, y1), (b0, y1)], C_INK)
    cv.poly([(b0, SKIN_FROM_Y), (b1, SKIN_FROM_Y), (b1, h), (b0, h)], C_SKIN)


# ================================================================== 메시
def _uv(spec, v):
    w, h = spec["ref_size"]
    px, py = partlib.world_to_px(spec, *v)
    return (px / (w + PAD), 1 - py / h)


def _uv_col(spec, v, col):
    """뒷면 칸의 UV: 가로는 칸 가운데(col), 세로는 정점의 높이 그대로."""
    w, h = spec["ref_size"]
    _, py = partlib.world_to_px(spec, *v)
    return ((w + col) / (w + PAD), 1 - py / h)


def make_object(name, verts, faces, face_uvs, mat):
    """면의 꼭짓점마다 UV 를 따로 줄 수 있는 메시(옆면·뒷면이 앞면과 다른 UV 를 쓴다)."""
    import bmesh
    ob = partlib.new_mesh_object(name, verts, faces, mat)
    me = ob.data
    layer = me.uv_layers.new(name="UVMap")
    for poly, uvs in zip(me.polygons, face_uvs):
        for li, uv in zip(poly.loop_indices, uvs):
            layer.data[li].uv = uv
    bm = bmesh.new()                       # 면 방향을 바깥으로 맞춘다(웹에서 뒤집힌 면이 사라지지 않게)
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    me.update()
    return ob


def tube(spec, rings, sides, cap_start=True, cap_end=True, tip_out=0.0, cols=None, side_front=False, slant=0.0):
    """rings: [(중심(월드 3), 화면 가로 반지름 벡터(월드 3), 앞뒤 반지름(m))]. 고리마다 sides 개 정점.
    정점은 반 칸 돌려 놓는다(정면 실루엣 자리에 정점이 아니라 옆면이 온다). 그만큼 가로 반지름을 키워 폭을 맞춘다.
    앞면은 정면 투영 UV, 옆면·뒷면은 텍스처의 뒷면 칸(cols: 고리마다 칸 가운데, 기본 COL_PLAIN)을 찍는다."""
    cols = cols or [COL_PLAIN] * len(rings)
    off = math.pi / sides
    grow = 1.0 / math.cos(off)
    verts, faces, fuvs, back_uv = [], [], [], []
    for (c, u, ry), col in zip(rings, cols):
        c, u = np.asarray(c, float), np.asarray(u, float)
        for i in range(sides):
            a = off + 2 * math.pi * i / sides
            p = c + math.cos(a) * u * grow + np.array([0.0, -math.sin(a) * ry, 0.0])
            verts.append(p)
            bu, bv = _uv_col(spec, p, col)
            back_uv.append((bu, bv + slant * math.cos(a) / spec["ref_size"][1]))   # 뒷면 가로 결을 slant(px) 만큼 기울인다
    front_uv = [_uv(spec, v) for v in verts]
    n = len(rings)
    for r in range(n - 1):
        for i in range(sides):
            j = (i + 1) % sides
            f = (r * sides + i, r * sides + j, (r + 1) * sides + j, (r + 1) * sides + i)
            faces.append(f)
            is_side = i in (sides // 2 - 1, sides - 1)     # 정면에서 모서리로 서는 옆면 2칸
            sf = side_front[r] if isinstance(side_front, (list, tuple)) else side_front
            src = front_uv if (i + 1 <= sides // 2 - 1 or (sf and is_side)) else back_uv
            fuvs.append([src[k] for k in f])
    if cap_start:
        verts.append(np.asarray(rings[0][0], float))
        k = len(verts) - 1
        front_uv.append(_uv(spec, verts[k]))
        for i in range(sides):
            f = (k, (i + 1) % sides, i)
            faces.append(f)
            fuvs.append([front_uv[q] for q in f])
    if cap_end:
        c0, c1 = np.asarray(rings[-2][0], float), np.asarray(rings[-1][0], float)
        d = c1 - c0
        d = d / (np.linalg.norm(d) or 1.0)
        verts.append(c1 + d * tip_out)
        k = len(verts) - 1
        front_uv.append(_uv(spec, verts[k]))
        b = (n - 1) * sides
        for i in range(sides):
            f = (k, b + i, b + (i + 1) % sides)
            faces.append(f)
            fuvs.append([front_uv[q] for q in f])
    return verts, faces, fuvs


def row_rings(spec, ys, L, R, ratios, scales=None):
    rings = []
    for n, y in enumerate(ys):
        xl, xr = L(y), R(y)
        c = np.array(partlib.px_to_world(spec, (xl + xr) / 2, y, 0.0))
        rx = partlib.px_len(spec, (xr - xl) / 2) * (scales[n] if scales else 1.0)
        rings.append((c, np.array([rx, 0, 0]), rx * ratios[n]))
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


def build_strap(spec, st):
    """팔 둘레를 감는 띠. 세로줄마다 정점 5개(앞위, 앞가운데(볼록), 앞아래, 뒤아래, 뒤위).
    앞면은 정면 투영 UV, 뒷면·윗면·아랫면·끝면은 띠의 무늬 없는 자리(plain)를 찍는다(버클이 뒤에 비치지 않게)."""
    m = spec["views"][0]["m_per_px"]
    cols = st["cols"]
    cx, rx = (cols[0] + cols[-1]) / 2, (cols[-1] - cols[0]) / 2 * STRAP_OVER
    ry = partlib.px_len(spec, rx) * STRAP_DEPTH_RATIO
    w, h = spec["ref_size"]
    verts, faces, fuvs, front, plain, flat = [], [], [], [], [], []
    W = w + PAD
    s0, s1 = strap_swatch(st)
    sw_ys = (s0 + SWATCH_INK + 3, (s0 + s1) / 2, s1 - SWATCH_INK - 3, s1 - 1.0, s0 + 1.0)   # 앞위, 앞가운데, 앞아래, 뒤아래, 뒤위
    for x in cols:
        s = math.sqrt(max(0.0, 1 - ((x - cx) / rx) ** 2))
        yt, yb = _poly_y(st["top"], x), _poly_y(st["bot"], x)
        ym = (yt + yb) / 2
        for y, dep in ((yt, -s * ry), (ym, -s * ry - STRAP_BULGE * m), (yb, -s * ry), (yb, s * ry), (yt, s * ry)):
            verts.append(partlib.px_to_world(spec, x, y, dep))
            front.append((x / W, 1 - y / h))
        xm = w + COL_SWATCH - 4 + 8 * (x - cols[0]) / (cols[-1] - cols[0])
        for y in sw_ys:
            plain.append((xm / W, 1 - y / h))
            flat.append((xm / W, 1 - (s0 + s1) / 2 / h))
    for i in range(len(cols) - 1):
        a, b = i * 5, (i + 1) * 5
        for k in range(5):
            k2 = (k + 1) % 5
            f = (a + k, a + k2, b + k2, b + k)
            faces.append(f)
            src = front if k < 2 else (plain if k == 3 else flat)     # 뒷면만 위·아래 먹선이 있는 조각, 윗면·아랫면은 민무늬
            fuvs.append([src[q] for q in f])
    for a in (0, (len(cols) - 1) * 5):                       # 양 끝면
        f = tuple(range(a, a + 5))
        faces.append(f)
        fuvs.append([flat[a]] * 5)
    return verts, faces, fuvs


def finger_rings(spec, fg):
    """손가락 중심선 4점 -> 고리 6개(뿌리, 마디1 위·아래, 마디2 위·아래, 끝)와 마디 2곳의 월드 좌표."""
    m = spec["views"][0]["m_per_px"]
    P = [np.array(partlib.px_to_world(spec, x, y, -d * m)) for (x, y, _), d in zip(fg["pts"], fg["depth"])]
    rad = [p[2] * m for p in fg["pts"]]
    unit = lambda v: v / (np.linalg.norm(v) or 1.0)
    d01, d12, d23 = unit(P[1] - P[0]), unit(P[2] - P[1]), unit(P[3] - P[2])
    kh = KNUCKLE_HALF * m
    cen = [P[0] - d01 * FINGER_ROOT_IN * m, P[1] - d01 * kh, P[1] + d12 * kh, P[2] - d12 * kh, P[2] + d23 * kh, P[3]]
    rr = [rad[0], rad[1], rad[1], rad[2], rad[2], rad[3]]
    tan = [d01, d01, d12, d12, d23, d23]
    rings = []
    for c, r, t in zip(cen, rr, tan):
        u = unit(np.cross(t, np.array([0.0, 1.0, 0.0])))
        rings.append((c, u * r, r * 0.9))
    if fg.get("bare"):                 # 둥근 끝: 반구 고리 하나를 더 놓는다
        c, u, ry = rings[-1]
        rings.append((c + d23 * rad[3] * DOME["at"], u * DOME["scale"], ry * DOME["scale"]))
    return rings, (P[1], P[2])


FINGER_JOINTS = {}     # 손가락 이름 -> (마디1, 마디2) 손목 기준 좌표. build() 가 채운다(조립·굽힘 확인용)


def build(spec):
    import bpy
    ref = partlib.load_ref(spec)
    L, R = measure_edges(ref)
    img = partlib.image_from_array(PART, "arm_bandage_tex", paint(spec, ref, L, R))
    mat = partlib.flat_material("arm_bandage_mat", image=img)

    # --- 아래팔 (손목 쪽 끝은 뚜껑 없이 열려 있고 손 통이 그 안으로 들어온다)
    rings = row_rings(spec, ARM_YS, L, R, [ARM_DEPTH_RATIO] * len(ARM_YS))
    tl = np.array(partlib.px_to_world(spec, *ARM_TOP["left"], 0.0))
    tr = np.array(partlib.px_to_world(spec, *ARM_TOP["right"], 0.0))
    rings.insert(0, ((tl + tr) / 2, (tr - tl) / 2, float(np.linalg.norm(tr - tl)) / 2 * ARM_DEPTH_RATIO))
    v, f, uv = tube(spec, rings, ARM_SIDES, cap_start=True, cap_end=False, slant=BACK_SLANT)
    m = spec["views"][0]["m_per_px"]
    krings = [(np.array(partlib.px_to_world(spec, x, y, 0.0)), np.array([r * m, 0, 0]), r * m * ARM_DEPTH_RATIO)
              for x, y, r in KNOB_RINGS]
    kv, kf, kuv = tube(spec, krings, KNOB_SIDES, cap_start=False, cap_end=True, tip_out=KNOB_TIP * m,
                       side_front=True)        # 마개 옆면도 앞면 투영: 텍스처의 마개 테두리 먹선이 실루엣에 걸린다
    f += [tuple(i + len(v) for i in face) for face in kf]
    v += kv
    uv += kuv
    arm = make_object("arm_bandage_arm", v, f, uv, mat)
    add_groups(arm, {"forearm": range(len(v))})
    elbow = partlib.px_to_world(spec, (L(50) + R(50)) / 2, 50, 0.0)
    wrist = partlib.px_to_world(spec, (L(WRIST_Y) + R(WRIST_Y)) / 2, WRIST_Y, 0.0)
    set_origin(arm, elbow)

    # --- 띠
    sv, sf, suv = [], [], []
    for st in STRAPS:
        v, f, uv = build_strap(spec, st)
        sf += [tuple(i + len(sv) for i in face) for face in f]
        sv += v
        suv += uv
    straps = make_object("arm_bandage_straps", sv, sf, suv, mat)
    set_origin(straps, elbow)
    _parent(straps, arm)

    # --- 장갑 손 (손가락 쪽으로 갈수록 납작해져 손가락 굵기와 이어진다)
    scales = [HAND_FIRST_SCALE] + [1.0] * (len(HAND_YS) - 1)
    rings = row_rings(spec, HAND_YS, L, R, HAND_RATIOS, scales)
    v, f, uv = tube(spec, rings, HAND_SIDES, cap_start=False, cap_end=True)
    hand = make_object("arm_bandage_hand", v, f, uv, mat)
    add_groups(hand, {"hand": range(len(v))})
    set_origin(hand, wrist)

    # --- 손가락 (마디 2곳마다 받침 고리 2개, 세 토막마다 버텍스 그룹. 뿌리는 손등 통 안에 묻힌다)
    fv, ff, fuv, groups = [], [], [], {}
    n = FINGER_SIDES
    for fg in FINGERS:
        rings, joints = finger_rings(spec, fg)
        FINGER_JOINTS[fg["name"]] = tuple(np.asarray(j) - np.asarray(wrist) for j in joints)
        dome = bool(fg.get("bare"))
        tip = fg["pts"][3][2] * m * (1 - DOME["at"]) if dome else rings[-1][2] * 0.5
        gaps = len(rings) - 1
        v, f, uv = tube(spec, rings, n, cap_start=False, cap_end=True, tip_out=tip,
                        cols=[COL_PLAIN] * 4 + [COL_SWATCH] * (len(rings) - 4),
                        side_front=[g >= fg.get("side_from", 0) for g in range(gaps)])     # 끝 토막의 뒷면은 살색 칸. 마디에서 꺾여 정면에 드러나는 옆면은 앞면 투영
        base = len(fv)
        ff += [tuple(i + base for i in face) for face in f]
        fv += v
        fuv += uv
        groups[fg["name"] + "_1"] = range(base, base + 2 * n)                   # 뿌리 토막
        groups[fg["name"] + "_2"] = range(base + 2 * n, base + 4 * n)           # 마디1 아래
        groups[fg["name"] + "_3"] = range(base + 4 * n, base + len(v))          # 마디2 아래(끝)
    fingers = make_object("arm_bandage_fingers", fv, ff, fuv, mat)
    add_groups(fingers, groups)
    set_origin(fingers, wrist)
    _parent(fingers, hand)
    _parent(hand, arm)
    bpy.context.view_layer.update()


def pose_bend(finger_deg=40.0, wrist_deg=25.0):
    """굽힘 확인용(감사 그림 bend_*.png 를 뽑을 때만 쓴다). 조립 전이라 뼈가 없으므로
    버텍스 그룹을 마디 좌표(FINGER_JOINTS) 둘레로 직접 돌리고, 손 물체를 손목 원점 둘레로 돌린다."""
    import bpy
    from mathutils import Matrix, Vector
    ob = bpy.data.objects["arm_bandage_fingers"]
    me = ob.data
    gname = {g.index: g.name for g in ob.vertex_groups}
    vg = {v.index: gname[v.groups[0].group] for v in me.vertices}
    for name, (j1, j2) in FINGER_JOINTS.items():
        j1, j2 = Vector(j1), Vector(j2)
        axis = (j2 - j1).cross(Vector((0, 1, 0))).normalized()
        if (Matrix.Rotation(0.1, 3, axis) @ (j2 - j1)).y < (j2 - j1).y:      # 손바닥 쪽(+Y)으로 말리게
            axis = -axis
        rot = Matrix.Rotation(math.radians(finger_deg), 3, axis)
        j2b = j1 + rot @ (j2 - j1)
        for v in me.vertices:
            g = vg[v.index]
            if g == name + "_2":
                v.co = j1 + rot @ (v.co - j1)
            elif g == name + "_3":
                p = j1 + rot @ (v.co - j1)
                v.co = j2b + rot @ (p - j2b)
    me.update()
    bpy.data.objects["arm_bandage_hand"].rotation_euler = (math.radians(-wrist_deg), 0, 0)
    bpy.context.view_layer.update()
