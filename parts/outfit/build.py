"""의상(outfit) 제작 코드.  build(spec) 하나를 내놓는다.

만드는 방법 (RULES 6번 범위 안에서)
1. 기준 그림에서 **재는 것**
   - 옷 전체 실루엣(바깥 윤곽 1개, 흰 배경이 아닌 곳). 요소(옷 판 7개: 소매 좌·우, 케이프, 후드 안, 로브 몸판,
     자락, 안감)의 경계는 손으로 잰 REGION_* 다각형이다.
   - 요소마다 밝은 천 면의 윤곽을 넓이 큰 순으로 4개까지(FACES_PER_ELEMENT). 면 안의 가는 먹선은 메워 한 면으로
     보고 구멍도 메운다(measure). 요소 이름을 조각마다 나누지 않는다.
   - 와인색 면(끈·술)은 straps 요소의 면으로 4개까지(WINE_*).
   - 면별 대표색(중앙값) 하나씩.
2. 텍스처는 그 수치로 **새로 그린다**: 실루엣을 어두운 색으로 칠하고(= 바깥 먹선과 검은 옷감),
   그 위에 천 면을 대표색 한 가지로 칠한다. 면 안의 솔기·접힘 선(SEAMS/FOLDS), 먹 얼룩(STAINS/BLOTS), 회색 번짐(SMUDGES),
   띠(STRIPS), 버클·주름·장식(DETAILS/WAIST/PLEAT)은 모두 위쪽 상수(선·타원·다각형)로 그린다. 기준 그림 픽셀은 붙이지 않는다.
3. 형태: 각도(정면·뒷면)마다 격자 판을 만들고, 부위 영역(REGION_* 다각형, 손으로 잰 것)별로
   가장자리에서 0 이 되는 볼록한 두께(dome)를 줘서 앞판·뒤판이 가장자리에서 만나는 통으로 세운다.
   소매·몸판·케이프·이너·스커트·하네스·끈은 서로 다른 물체다.

좌표: 아래 숫자는 모두 각 기준 그림의 픽셀 (ix, iy). 월드 좌표는 partlib.px_to_world 로만 바꾼다.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import partlib  # noqa: E402

# ------------------------------------------------------------------ 윤곽을 따는 범위 (RULES 6번)
# 요소 = 옷 판 7개(element_masks). 요소마다 바깥 윤곽은 옷 전체 실루엣을 REGION_* 다각형으로 가른 것이고,
# 안쪽 면은 요소당 FACES_PER_ELEMENT 개까지만 딴다(넓이 큰 순). 그 밖의 선·얼룩·그늘은 모두 아래 상수로 그린다.
FACES_PER_ELEMENT = 4
FACE_MIN_AREA = 400                # 이보다 작은 조각은 면으로 따지 않는다(px)
LINE_CLOSE_R = 3                   # 면 안의 먹선(굵기 6px 이하)은 메워서 한 면으로 본다
HOLE_WHITE, HOLE_MIN_AREA = 0.975, 300   # 실루엣 안에서 이만큼 흰 덩어리(px)는 뚫린 구멍으로 본다
FACE_SIMPLIFY_PX = 1.5             # 면 윤곽 단순화(붓 자국 톱니를 옮기지 않게)
# 와인색 면(안감·술·끈): 어느 요소의 면인지와 씨앗 픽셀. 요소당 4개 이하
WINE_FRONT = {
    "straps": [(456, 320), (472, 384), (488, 297), (304, 485)],   # 가슴 술 3 + 허리 아래 끈
}
WINE_BACK = {
    "straps": [(333, 284), (302, 266), (366, 325), (380, 317)],   # 등 가운데 매듭 끈
}
# 밝은 얼룩(빛 받은 면) 타원: (중심 x, 중심 y, 긴 반지름, 짧은 반지름, 각도°) — 밝기 0.87 넘는 덩어리를 재서 적은 값
HIGHLIGHTS_FRONT = [(385, 782, 35, 11, 90), (418, 309, 32, 8, 81), (236, 421, 18, 11, 124), (204, 296, 24, 8, 54)]
HIGHLIGHTS_BACK = [(245, 624, 26, 10, -147), (280, 574, 18, 11, 133), (295, 121, 28, 7, -159), (237, 510, 19, 10, 71), (373, 173, 17, 11, 156)]
# 천 위의 주름선·솔기선: (시작 x, y, 가운데 x, y, 끝 x, y, 굵기 px, 밝기) — 기준 그림에서 긴 것부터 재서 적은 값
FOLDS_FRONT = [
    (285, 174, 289, 291, 242, 435, 3.6, 0.41), (624, 267, 646, 432, 629, 529, 3.6, 0.36), (417, 421, 472, 540, 490, 662, 3.3, 0.53),
    (322, 291, 318, 361, 283, 510, 3.4, 0.4), (258, 650, 249, 757, 238, 867, 3.5, 0.35), (614, 616, 649, 704, 686, 816, 1.7, 0.29),
    (225, 626, 210, 706, 197, 810, 3.5, 0.61), (424, 502, 431, 577, 428, 673, 3.2, 0.39), (453, 507, 456, 607, 465, 662, 2.9, 0.45),
    (433, 729, 441, 799, 449, 862, 3.6, 0.41), (308, 683, 310, 740, 302, 796, 2.1, 0.52), (655, 746, 671, 810, 677, 845, 2.6, 0.5),
    (494, 815, 500, 862, 505, 907, 2.2, 0.51), (263, 324, 258, 370, 255, 414, 3.0, 0.49), (496, 279, 502, 326, 514, 369, 3.3, 0.32),
    (464, 270, 472, 303, 472, 346, 3.6, 0.27), (414, 269, 412, 300, 426, 343, 2.5, 0.37), (117, 351, 123, 386, 129, 419, 2.0, 0.53),
    (617, 413, 622, 449, 627, 478, 2.5, 0.6), (477, 192, 480, 229, 499, 251, 1.8, 0.28), (616, 647, 625, 678, 632, 706, 1.5, 0.62),
    (396, 755, 399, 782, 401, 812, 3.3, 0.36), (152, 249, 137, 274, 118, 297, 1.5, 0.37), (216, 143, 225, 176, 230, 195, 3.5, 0.57),
    (286, 737, 285, 763, 288, 793, 2.2, 0.49), (527, 313, 528, 346, 536, 366, 3.6, 0.56), (238, 224, 246, 254, 247, 277, 4, 0.66),
    (85, 350, 75, 376, 62, 401, 3.1, 0.28), (516, 163, 514, 188, 514, 214, 1.9, 0.49), (563, 601, 589, 610, 604, 637, 2.3, 0.38),
    (429, 298, 432, 327, 432, 350, 1.7, 0.34), (573, 187, 589, 204, 602, 227, 3.8, 0.49), (397, 678, 395, 691, 395, 726, 3.2, 0.61),
    (277, 802, 276, 826, 277, 850, 2.0, 0.42), (170, 838, 154, 843, 128, 841, 3.2, 0.49), (239, 554, 234, 579, 231, 598, 1.5, 0.56),
    (580, 373, 579, 399, 579, 413, 2.9, 0.66), (189, 211, 194, 236, 193, 249, 2.8, 0.48), (247, 182, 250, 201, 254, 223, 3.0, 0.48),
    (94, 781, 89, 798, 84, 818, 1.8, 0.67), (611, 647, 614, 663, 619, 684, 2.5, 0.58), (147, 901, 130, 890, 112, 884, 2.3, 0.56),
    (249, 500, 246, 519, 243, 534, 1.5, 0.6), (178, 574, 172, 590, 166, 606, 1.5, 0.63), (275, 752, 276, 770, 276, 785, 2.3, 0.58),
    (405, 861, 406, 878, 409, 894, 2.2, 0.5), (611, 296, 612, 306, 613, 323, 2.4, 0.62), (475, 708, 478, 722, 480, 736, 1.5, 0.59),
]
FOLDS_BACK = [
    (346, 249, 350, 344, 365, 565, 2.6, 0.32), (81, 317, 32, 430, 42, 491, 3.2, 0.4), (49, 462, 46, 553, 51, 642, 3.6, 0.4),
    (122, 257, 92, 323, 66, 428, 2.6, 0.53), (526, 308, 522, 389, 528, 463, 3.9, 0.58), (209, 345, 214, 411, 221, 464, 2.3, 0.55),
    (96, 643, 86, 690, 73, 737, 2.9, 0.23), (433, 678, 439, 731, 442, 764, 2.5, 0.51), (131, 358, 132, 391, 135, 432, 1.5, 0.61),
    (473, 171, 468, 211, 466, 242, 3.6, 0.54), (180, 177, 187, 211, 195, 247, 4, 0.53), (409, 637, 412, 669, 415, 700, 2.1, 0.51),
    (107, 563, 95, 593, 82, 614, 2.0, 0.57), (140, 539, 133, 565, 126, 592, 1.5, 0.57), (544, 895, 519, 905, 493, 913, 2.0, 0.48),
    (488, 181, 484, 208, 479, 231, 3.0, 0.56), (129, 299, 129, 319, 130, 345, 1.7, 0.57), (220, 364, 225, 386, 228, 409, 2.9, 0.53),
    (271, 861, 279, 883, 278, 900, 4, 0.5), (449, 561, 456, 582, 468, 594, 3.7, 0.37), (179, 637, 162, 634, 144, 632, 1.6, 0.54),
    (444, 93, 429, 104, 414, 111, 2.1, 0.56), (529, 842, 514, 840, 496, 838, 1.6, 0.59), (225, 476, 222, 493, 222, 507, 4, 0.53),
    (110, 546, 99, 536, 87, 527, 3.4, 0.3), (436, 612, 437, 628, 438, 643, 1.5, 0.61), (155, 244, 162, 260, 165, 270, 1.9, 0.58),
    (244, 358, 248, 367, 257, 384, 4, 0.35), (462, 107, 458, 115, 449, 128, 3.5, 0.63), (329, 214, 329, 224, 331, 238, 2.4, 0.52),
    (437, 85, 428, 92, 416, 99, 1.5, 0.57),
]
# 버클(띠 위의 네모 고리): (중심 x, y, 너비, 높이, 기울기°)
BUCKLES_FRONT = [(347, 262, 20, 24, -25), (390, 323, 18, 24, -35), (458, 414, 13, 14, -35)]
COL_BUCKLE = (0.62, 0.60, 0.60)
# 어두운 옷감의 대표색: 영역별 (위쪽 색, 아래쪽 색) 세로 그라데이션. 기준 그림의 어두운 픽셀 중앙값
COL_DARK = {"front": (0.196, 0.161, 0.176), "back": (0.255, 0.231, 0.255)}
DARK_ZONES = {
    "front": [("sleeve_r", (0.165, 0.129, 0.149), (0.204, 0.184, 0.208)),
              ("sleeve_l", (0.208, 0.180, 0.196), (0.259, 0.239, 0.259)),
              ("cape", (0.188, 0.102, 0.133), (0.133, 0.102, 0.114)),
              ("inner", (0.267, 0.255, 0.263), (0.204, 0.176, 0.184)),
              ("skirt", (0.231, 0.212, 0.227), (0.263, 0.243, 0.267)),
              ("harness", (0.188, 0.169, 0.176), (0.165, 0.141, 0.149)),
              ("straps", (0.169, 0.110, 0.129), (0.235, 0.212, 0.239))],
    "back": [("sleeve_l", (0.149, 0.129, 0.141), (0.129, 0.118, 0.122)),
             ("sleeve_r", (0.255, 0.227, 0.251), (0.271, 0.247, 0.275)),
             ("cape", (0.145, 0.075, 0.098), (0.208, 0.184, 0.200)),
             ("skirt", (0.278, 0.259, 0.282), (0.298, 0.278, 0.302)),
             ("harness", (0.235, 0.208, 0.227), (0.263, 0.235, 0.259)),
             ("straps", (0.310, 0.259, 0.290), (0.369, 0.278, 0.314))],
}
COL_STRAP_EDGE = (0.09, 0.07, 0.08)     # 띠 가장자리 선
# 가방·둥근 주머니가 가리는 자리(가방은 bag 부위). 이 안의 어두운 색은 천 색으로 비워 둔다
BAG_PATCH = [[(404, 400), (470, 385), (560, 420), (612, 480), (642, 560), (604, 604), (520, 588), (450, 540),
              (404, 470)],
             [(508, 645), (545, 600), (602, 640), (607, 720), (560, 768), (512, 722)]]
COL_WINE = (0.431, 0.222, 0.280)
COL_LIGHT = (0.898, 0.884, 0.884)
COL_CLOTH = (0.859, 0.839, 0.839)

# ---- 2회차에 보탠 상수 ----
# 먹 얼룩(작은 것): (중심 x, y, 긴 반지름, 짧은 반지름, 각도°). 천 조각 윤곽의 작은 구멍 대신 타원으로 다시 그린다
# 회색 번짐: 위와 같고 뒤에 색(r, g, b). 스커트의 흰 긁힌 자국(SCRATCH_BACK)도 같은 형식
STAINS_FRONT = [(462, 113, 16, 10, 134), (574, 434, 14, 8, 113), (511, 947, 22, 5, 89), (125, 304, 10, 8, 74), (187, 826, 11, 7, 141), (483, 131, 10, 7, 122)]
SMUDGES_FRONT = [(321, 868, 58, 20, -157, 0.73, 0.7, 0.71), (142, 882, 60, 18, -166, 0.7, 0.67, 0.69), (413, 725, 45, 19, 86, 0.71, 0.68, 0.69), (431, 908, 25, 13, 179, 0.68, 0.65, 0.66)]
STAINS_BACK = [(82, 659, 18, 9, 171), (458, 87, 16, 7, 104), (48, 491, 16, 7, 63), (252, 373, 22, 5, 63), (388, 123, 19, 4, 106), (410, 722, 13, 6, 79)]
SMUDGES_BACK = [(462, 903, 31, 18, -179, 0.7, 0.67, 0.67), (424, 924, 31, 13, 85, 0.69, 0.62, 0.63), (78, 638, 21, 12, 113, 0.66, 0.6, 0.62), (553, 879, 21, 12, 171, 0.7, 0.67, 0.68)]
SCRATCH_BACK = [(259, 794, 66, 10, 96, 0.85, 0.84, 0.83), (86, 690, 53, 4, 106, 0.98, 0.98, 0.98), (295, 685, 27, 6, 93, 0.82, 0.8, 0.8)]
COL_INK = (0.07, 0.06, 0.07)
# ---- 3회차에 보탠 상수 ----
COL_LEATHER = (0.29, 0.265, 0.27)       # 가죽 띠 안쪽(먹선 사이)의 회색
COL_WINE_TAIL = (0.40, 0.27, 0.31)     # 뒷면 가운데로 내려오는 넓은 띠(위는 와인색, 아래로 갈수록 탁함)
COL_BACK_EXT = (0.898, 0.884, 0.884)   # 뒤판을 정면 실루엣까지 넓힌 자리의 색 = 로브의 밝은 천 색
COL_DARK_BACK_GRAD = ((0.24, 0.215, 0.24), (0.295, 0.272, 0.298))   # 뒷면 어두운 옷감: 위(조끼) → 아래(하의) 색
# 한 줄로 이어진 띠·끈: (중심선 점들, 시작 폭, 끝 폭, 안쪽 색, 가장자리 먹선 굵기). 중심선과 폭은 20px 간격으로 잰 값
STRIPS_FRONT = [
    ([(243, 102), (470, 418)], 25, 25, COL_LEATHER, 3),                                  # 가슴 대각선 띠
    ([(335, 255), (500, 255)], 30, 30, COL_LEATHER, 3),                                  # 가슴 가로 띠
    ([(187, 470), (300, 430)], 36, 34, COL_LEATHER, 3),                                  # 왼쪽 허리띠
    ([(300, 411), (402, 412)], 20, 20, COL_WINE, 2),                                     # 허리의 와인색 띠
    ([(276, 515), (262, 600), (249, 660), (230, 735), (217, 800), (212, 870), (216, 945)], 7, 14, COL_WINE, 1.5),   # 긴 와인색 끈
]
STRIPS_BACK = [
    ([(330, 668), (322, 790), (305, 960)], 42, 34, COL_WINE_TAIL, 2.5),                  # 가운데 넓은 띠
    ([(377, 300), (376, 400), (371, 470), (369, 540), (381, 600), (390, 655)], 8, 12, COL_WINE, 1.5),   # 긴 와인색 끈
]
# ---- 4회차에 보탠 상수 ----
# 소매 끝단(검은 단): 손으로 잰 다각형(정면 픽셀). 이 안에서 흰 천 조각이 아닌 곳을 옷감 색으로 칠하고 둘레는 먹선으로 남긴다
CUFFS_FRONT = [
    [(8, 449), (42, 396), (98, 398), (112, 440), (132, 500), (152, 548), (120, 592), (60, 500)],          # 그림 왼쪽(오른팔)
    [(652, 346), (702, 392), (738, 386), (762, 447), (706, 502), (652, 552), (640, 560), (648, 500), (668, 440), (652, 400)],
]
COL_CUFF = ((0.26, 0.235, 0.26), (0.29, 0.265, 0.29))    # 단 옷감: 위 → 아래
CUFF_INK_PX = 3.0                                        # 단 둘레 먹선 굵기
CUFF_BUCKLES = [(57, 421, 8, 16, -30), (722, 394, 22, 11, -18)]   # 단 위의 버클(중심 x, y, 너비, 높이, 기울기°)
COL_METAL = (0.80, 0.78, 0.78)
COL_STUD = (0.70, 0.68, 0.68)
COL_WINE_DARK = (0.30, 0.16, 0.20)
COL_PLEAT_HI = (0.33, 0.31, 0.33)
COL_BUCKLE_IN = (0.33, 0.31, 0.32)
COL_BAG_FOLD = (0.62, 0.60, 0.61)
COL_SHORTS_BRUSH = (0.37, 0.35, 0.37)  # 뒷면 하의의 회색 붓자국
# 세부 무늬: ("ell", cx, cy, 긴 반지름, 짧은 반지름, 각도, 색) / ("rect", cx, cy, 너비, 높이, 각도, 색) / ("line", x0, y0, x1, y1, 굵기, 색)
DETAILS_FRONT = [
    ("line", 372, 104, 372, 240, 2.0, COL_INK), ("line", 391, 104, 391, 240, 2.0, COL_INK),      # 이너 앞 여밈 줄
    ("ell", 383, 110, 7, 5, 90, COL_METAL),                                                        # 깃 장식
    ("ell", 357, 118, 9, 5, 20, COL_METAL), ("ell", 408, 122, 9, 5, -20, COL_METAL),              # 깃 아래 은색 장식 2개
    ("ell", 383, 138, 3, 3, 0, COL_STUD), ("ell", 383, 146, 3, 3, 0, COL_INK), ("ell", 383, 156, 4, 4, 0, COL_INK),
    ("ell", 383, 168, 4, 4, 0, COL_INK), ("ell", 383, 186, 5, 4, 0, COL_INK),                     # 단추 줄
    ("line", 377, 196, 389, 204, 1.5, COL_INK), ("line", 389, 196, 377, 204, 1.5, COL_INK),       # 여밈 끈(X 자)
    ("line", 377, 212, 389, 220, 1.5, COL_INK), ("line", 389, 212, 377, 220, 1.5, COL_INK),
    ("rect", 412, 247, 5, 9, 0, COL_METAL), ("rect", 378, 253, 7, 7, 45, COL_STUD),                # 가슴띠 구멍·징
    ("rect", 341, 302, 18, 22, 0, COL_WINE),                                                       # 왼쪽 작은 술
    ("ell", 297, 730, 70, 10, 90, COL_WINE_DARK), ("line", 297, 664, 297, 790, 1.5, COL_INK),      # 매달린 긴 술
    # 스커트 주름: 기준 그림에서 하나씩 잰 선(길이·기울기가 서로 다르다. 아래로 갈수록 벌어진다) + 옆의 밝은 줄, 단 접힘선
    ("line", 374, 688, 378, 742, 3.0, COL_INK),                                                    # 밑단 아래로 늘어진 실
    # 가방 뒤 자리의 천 주름(가방이 덮는 곳)
    ("line", 440, 440, 470, 590, 2.5, COL_BAG_FOLD), ("line", 500, 430, 540, 585, 2.5, COL_BAG_FOLD),
    ("line", 560, 450, 600, 590, 2.5, COL_BAG_FOLD), ("line", 540, 640, 565, 750, 2.5, COL_BAG_FOLD),
]
# 징 줄: (x, 시작 y, 끝 y, 간격, 반지름, 색)
STUD_ROWS_FRONT = [(339, 326, 376, 10, 2.5, COL_STUD), (322, 436, 530, 12, 3.0, COL_STUD),
                   (298, 556, 650, 10, 2.5, COL_STUD), (473, 195, 235, 13, 2.5, COL_STUD)]
DETAILS_BACK = [
    ("line", 328, 700, 322, 800, 4.0, (0.16, 0.08, 0.11)),                                                       # 가운데 띠의 접힌 줄
    ("line", 408, 328, 432, 362, 3.0, COL_METAL), ("line", 432, 328, 406, 372, 3.0, COL_METAL),                  # 등 문양(X)
    ("rect", 417, 197, 12, 18, 0, COL_INK), ("rect", 417, 197, 6, 11, 0, COL_SHORTS_BRUSH),                      # 사슬 고리 3개
    ("rect", 417, 220, 12, 18, 0, COL_INK), ("rect", 417, 220, 6, 11, 0, COL_SHORTS_BRUSH),
    ("rect", 417, 243, 12, 18, 0, COL_INK), ("rect", 417, 243, 6, 11, 0, COL_SHORTS_BRUSH),
    ("line", 417, 254, 422, 300, 7.0, COL_WINE), ("line", 422, 300, 425, 378, 2.5, COL_WINE_DARK),               # 사슬 끝의 와인색 술
    ("ell", 447, 428, 9, 4, 30, COL_METAL),                                                                      # 초승달 장식
    ("ell", 330, 163, 13, 7, 90, COL_INK), ("line", 330, 110, 330, 150, 2.0, COL_INK),                           # 후드 가운데 매듭과 솔기
    ("line", 251, 225, 252, 266, 4.0, COL_WINE_DARK),                                                            # 왼쪽 조끼 위의 와인색 줄
    ("rect", 458, 598, 20, 20, 45, COL_INK), ("rect", 458, 598, 9, 9, 45, COL_WINE_DARK),                        # 마름모 장식
    ("ell", 207, 663, 7, 7, 0, COL_METAL), ("ell", 207, 663, 3, 3, 0, COL_INK),                                  # 스커트 단추
    # 하의: 주머니 덮개(네 변)와 그 아래 접힘선 2줄, 회색 붓자국
    ("line", 150, 642, 262, 646, 2.0, COL_INK), ("line", 262, 646, 260, 690, 2.0, COL_INK),
    ("line", 260, 690, 152, 686, 2.0, COL_INK), ("line", 152, 686, 150, 642, 2.0, COL_INK),
    ("line", 120, 700, 104, 870, 1.6, COL_INK), ("line", 270, 700, 276, 860, 1.6, COL_INK),
    ("ell", 190, 748, 55, 8, -8, COL_SHORTS_BRUSH), ("ell", 128, 790, 34, 7, -75, COL_SHORTS_BRUSH),
]
STUD_ROWS_BACK = [(444, 455, 505, 12, 2.0, COL_STUD)]

# ---- 5회차에 보탠 상수 ----
# 천 면 안의 솔기·접힘 먹선: (시작 x, y, 가운데 x, y, 끝 x, y, 굵기 px). 면을 한 덩어리로 딴 뒤 빠진 먹선을 긴 것부터 재서 적었다
# 먹 얼룩(BLOTS): (중심 x, y, 긴 반지름, 짧은 반지름, 각도°)
SEAMS_FRONT = [
    (374, 721, 371, 790, 367, 869, 2.4),
    (596, 244, 556, 281, 523, 303, 3.8),
    (318, 297, 311, 347, 306, 379, 3.7),
    (73, 863, 110, 864, 152, 866, 3.4),
    (84, 781, 72, 819, 62, 853, 1.9),
    (547, 122, 524, 138, 491, 168, 4.2),
    (168, 247, 192, 267, 221, 291, 2.7),
    (554, 130, 568, 155, 585, 187, 4.8),
    (266, 192, 261, 226, 258, 255, 5.0),
    (544, 131, 539, 153, 529, 191, 1.6),
    (532, 300, 536, 325, 542, 361, 1.9),
    (291, 194, 290, 237, 291, 253, 2.4),
    (213, 700, 209, 725, 207, 756, 2.4),
    (449, 862, 453, 892, 457, 917, 2.5),
    (392, 698, 391, 726, 396, 752, 5.0),
    (521, 250, 518, 277, 516, 304, 1.7),
    (582, 809, 587, 834, 593, 862, 1.5),
    (676, 867, 655, 870, 625, 874, 2.9),
    (121, 660, 116, 675, 106, 708, 2.4),
    (289, 496, 283, 521, 280, 545, 4.2),
    (498, 205, 504, 234, 506, 253, 2.8),
    (518, 337, 526, 353, 540, 380, 3.5),
    (206, 164, 197, 184, 178, 203, 1.5),
    (430, 295, 433, 311, 432, 343, 2.5),
    (112, 698, 102, 726, 96, 743, 4.5),
    (513, 320, 514, 343, 520, 366, 5.0),
    (428, 682, 430, 704, 433, 727, 2.3),
    (244, 703, 239, 727, 235, 744, 2.0),
    (283, 333, 281, 349, 278, 374, 1.7),
    (639, 646, 638, 662, 644, 686, 3.1),
    (460, 599, 461, 619, 463, 639, 1.5),
    (257, 826, 255, 844, 254, 865, 1.5),
    (318, 897, 336, 900, 356, 901, 1.5),
    (185, 472, 177, 489, 170, 506, 1.5),
    (219, 116, 210, 132, 204, 146, 2.7),
    (383, 713, 382, 729, 385, 746, 4.6),
    (641, 300, 650, 319, 656, 329, 4.2),
    (204, 516, 196, 530, 188, 544, 3.0),
    (446, 895, 433, 896, 415, 896, 1.5),
    (400, 813, 402, 832, 401, 844, 3.0),
    (228, 284, 237, 298, 248, 307, 4.8),
]
BLOTS_FRONT = [(470, 215, 30, 8, 83), (232, 374, 26, 9, 111), (423, 453, 17, 8, 71), (435, 443, 15, 8, 73), (302, 279, 20, 8, 117), (682, 833, 11, 6, 85), (429, 285, 13, 10, 50), (280, 413, 11, 5, 154), (639, 317, 10, 6, -135), (161, 863, 25, 4, -167), (608, 839, 15, 4, 78), (442, 225, 15, 3, 84), (356, 117, 9, 5, -161), (155, 242, 11, 5, -163), (555, 128, 10, 6, -159), (407, 121, 9, 5, 163)]
SEAMS_BACK = [
    (327, 407, 331, 558, 327, 663, 5.0),
    (309, 484, 298, 575, 307, 677, 5.0),
    (548, 250, 514, 280, 473, 313, 2.7),
    (312, 374, 312, 428, 308, 470, 3.1),
    (121, 253, 152, 278, 195, 310, 2.7),
    (172, 298, 170, 346, 175, 390, 2.3),
    (403, 105, 407, 149, 414, 179, 5.0),
    (259, 741, 252, 781, 249, 814, 3.5),
    (224, 521, 224, 563, 223, 594, 1.5),
    (130, 528, 121, 557, 110, 596, 4.5),
    (269, 779, 269, 804, 264, 848, 3.8),
    (538, 634, 541, 656, 549, 702, 2.0),
    (229, 411, 234, 426, 227, 469, 4.8),
    (110, 279, 97, 301, 88, 329, 2.9),
    (485, 308, 485, 336, 485, 362, 3.3),
    (150, 470, 141, 500, 134, 520, 3.4),
    (560, 280, 570, 312, 575, 331, 1.5),
    (357, 397, 357, 418, 360, 449, 2.8),
    (469, 231, 466, 258, 464, 282, 1.5),
    (155, 206, 149, 232, 142, 254, 1.6),
    (487, 861, 516, 861, 534, 864, 2.2),
    (409, 563, 411, 585, 413, 605, 1.6),
    (186, 311, 185, 330, 186, 351, 1.5),
    (152, 205, 147, 221, 142, 243, 2.0),
    (170, 156, 162, 181, 158, 194, 3.3),
    (521, 221, 527, 237, 532, 258, 2.3),
    (59, 496, 73, 515, 82, 527, 2.6),
    (254, 818, 250, 840, 253, 856, 5.0),
    (420, 564, 424, 584, 424, 601, 5.0),
    (346, 614, 349, 637, 350, 650, 1.9),
    (413, 735, 414, 750, 418, 770, 2.6),
    (313, 327, 312, 352, 312, 362, 1.8),
    (277, 715, 276, 728, 276, 749, 1.6),
    (109, 598, 100, 612, 90, 624, 3.9),
    (510, 573, 513, 587, 518, 604, 1.5),
    (274, 764, 276, 782, 275, 796, 3.8),
    (519, 609, 536, 625, 542, 630, 5.0),
    (434, 893, 435, 907, 438, 923, 3.5),
]
BLOTS_BACK = [(516, 551, 19, 17, 88), (248, 122, 22, 13, -138), (441, 798, 30, 8, 88), (208, 629, 21, 11, -174), (337, 363, 24, 8, 98), (523, 203, 25, 7, 54), (616, 392, 13, 10, 74), (292, 642, 14, 10, 52), (103, 521, 12, 8, 81), (396, 136, 16, 6, 78), (152, 191, 15, 6, 118), (331, 412, 15, 4, 82), (209, 605, 9, 6, 76), (315, 164, 7, 6, -166), (338, 244, 11, 7, 161), (40, 451, 9, 5, 81)]
BLOT_MAX_B, BLOT_MIN_RATIO = 7, 2.0   # 둥글고 큰 얼룩은 물방울무늬처럼 보여 그리지 않는다(길쭉한 찢김·먹 자국만)
# 뒷면 후드 안감(와인색) 다각형과 그 위 문양(세로 줄 + 마름모)
HOOD_WINE_BACK = [(230, 63), (277, 17), (377, 13), (403, 47), (440, 57), (417, 90), (363, 110), (330, 113), (283, 107), (250, 83)]
COL_WINE_PALE = (0.72, 0.52, 0.56)
HOOD_MARK_BACK = [("line", 330, 18, 330, 104, 1.6, COL_WINE_PALE), ("rect", 330, 45, 12, 12, 45, COL_WINE_PALE),
                  ("rect", 330, 45, 5, 5, 45, COL_WINE)]
# 스커트 주름: 주름 경계선의 (위 x, 아래 x). 위 y = PLEAT_Y0, 아래 y 는 주름마다 PLEAT_HEM 만큼 들쭉날쭉. 주름 면은 왼쪽이 어둡고 오른쪽이 밝다
PLEAT_Y0 = 548
PLEAT_EDGES = [(300, 288), (322, 314), (345, 342), (366, 369), (385, 390), (402, 409), (418, 425)]
PLEAT_HEM = [686, 694, 688, 696, 689, 693]
COL_PLEAT_LO = (0.215, 0.195, 0.215)
COL_PLEAT_HI2 = (0.315, 0.295, 0.32)
# 허리: 가죽띠(와인색 띠 밑), 골 진 버클 판, 왼 허리띠 끝의 버클 고리
WAIST_FRONT = [
    ("rect", 385, 428, 170, 9, 0, COL_LEATHER), ("line", 300, 433, 470, 433, 1.6, COL_INK),
    ("rect", 392, 411, 44, 20, 0, COL_SHORTS_BRUSH), ("line", 378, 402, 378, 420, 1.5, COL_INK), ("line", 386, 402, 386, 420, 1.5, COL_INK),
    ("line", 394, 402, 394, 420, 1.5, COL_INK), ("line", 402, 402, 402, 420, 1.5, COL_INK), ("line", 410, 402, 410, 420, 1.5, COL_INK),
    ("rect", 281, 430, 15, 40, 14, COL_INK), ("rect", 281, 430, 7, 30, 14, COL_METAL),
    ("ell", 238, 452, 5, 3, -20, COL_INK), ("ell", 215, 460, 5, 3, -20, COL_INK),
    ("ell", 320, 398, 9, 6, 20, COL_WINE), ("ell", 338, 416, 8, 5, -30, COL_WINE_DARK),
    ("rect", 427, 400, 9, 12, 0, COL_WINE), ("ell", 355, 452, 6, 4, 0, COL_BUCKLE_IN), ("ell", 428, 420, 5, 6, 0, COL_WINE_PALE),
]
# ------------------------------------------------------------------ 부위 영역 (손으로 잰 다각형, 픽셀)
REGION_FRONT = {
    "sleeve_r": [[(0, 250), (140, 240), (215, 290), (248, 330), (240, 440), (200, 475), (150, 560), (120, 590),
                  (0, 590)]],                                              # 소매 아래 끝(y 약 570)까지만
    "sleeve_l": [[(769, 230), (620, 225), (520, 300), (535, 370), (560, 450), (600, 520), (640, 560),
                  (650, 590), (769, 590)]],
    "hood_in": [[(300, 12), (455, 10), (500, 45), (470, 75), (432, 95), (340, 95), (300, 70), (283, 45)]],   # 후드 안쪽(와인색 안감)
    "cape": [[(230, 60), (290, 5), (480, 5), (560, 70), (600, 130), (620, 225), (520, 300), (490, 140), (430, 95),
              (340, 95), (290, 140), (285, 330), (215, 290), (140, 240), (200, 110)]],
    "inner": [[(340, 95), (430, 95), (445, 170), (440, 260), (410, 280), (410, 425), (310, 425), (318, 280),
               (300, 180)]],
    "skirt": [[(310, 425), (410, 425), (425, 690), (280, 690), (285, 540)]],
    "lining": [[(283, 690), (425, 690), (455, 1019), (270, 1019)]],           # 열린 앞자락 사이로 보이는 로브 뒤판 안쪽
    "harness": [[(232, 112), (262, 98), (478, 395), (452, 432)],            # 가슴을 가로지르는 띠
                [(335, 238), (500, 238), (500, 268), (335, 268)],            # 가슴 가로 띠
                [(185, 445), (300, 408), (300, 445), (190, 492)],            # 왼쪽 허리띠
                [(300, 395), (470, 395), (470, 432), (300, 432)]],           # 허리띠 가운데
    "straps": [[(190, 850), (280, 850), (280, 1019), (170, 1019)],          # 아래로 늘어진 검은 띠
               [(255, 500), (282, 500), (236, 945), (195, 945)],            # 긴 와인색 끈
               [(280, 540), (312, 540), (312, 810), (285, 810)],            # 매달린 술
               [(445, 268), (500, 268), (500, 385), (445, 385)]],           # 가슴 술
}
REGION_BACK = {
    "sleeve_l": [[(0, 250), (105, 240), (140, 300), (185, 300), (180, 390), (95, 662), (0, 680)]],
    "sleeve_r": [[(695, 230), (565, 235), (480, 310), (490, 400), (530, 500), (560, 560), (585, 680), (695, 680)]],
    "cape": [[(175, 60), (280, 5), (390, 5), (490, 70), (540, 140), (565, 235), (480, 310), (450, 150), (410, 180),
              (330, 245), (250, 180), (215, 140), (225, 310), (140, 300), (105, 240), (140, 130)]],
    "inner": [],
    "lining": [],
    "skirt": [[(40, 650), (300, 662), (310, 905), (40, 905)]],
    "harness": [[(398, 180), (432, 180), (432, 345), (398, 345)]],          # 등 쪽 세로 띠와 장식
    "straps": [[(285, 660), (355, 660), (365, 1008), (270, 1008)],          # 가운데로 내려오는 와인색·검은 띠
               [(405, 870), (455, 870), (455, 1008), (405, 1008)]],
}

# ------------------------------------------------------------------ 형태 수치
TILE_W, TILE_H = 1024, 2048        # 아틀라스 2048x2048 의 왼쪽 절반 = 정면, 오른쪽 절반 = 뒷면
STEP_CLOTH = 18                    # 천 격자 간격(px)
STEP_GEAR = 9                      # 하네스·끈 격자 간격(px)
T_BODY = 0.105                     # 몸판 통의 앞뒤 반지름(m)
T_SLEEVE = 0.055                   # 소매 통의 앞뒤 반지름(m)
RIM_PX, RIM_DEPTH = 20, 0.07       # 통 가장자리(외곽 먹선이 놓이는 띠)의 폭(px)과 그 안에서 오르는 깊이 비율
SLEEVE_TAPER_PX, SLEEVE_TAPER_MIN = 45, 0.55   # 소매가 몸판에 붙는 쪽에서 얇아지는 거리와 최소 비율
GAP_INNER = 0.013                  # 이너·스커트가 로브 앞자락보다 뒤로 물러난 거리(m)
PLEAT_AMP = 0.010                  # 스커트 주름 깊이(m). 격자 한 칸마다 앞뒤로 번갈아 접힌다
LINING_BACK = 0.7                  # 앞자락 사이로 보이는 안감 판의 위치(뒤판 깊이의 비율)
HOOD_IN_BACK = 0.5                 # 후드 안감 판의 위치(뒤판 깊이의 비율). 후드 가장자리보다 뒤로 들어가 오목한 주머니가 된다
HEM_Y = 650                        # 이 줄(px, 정면·뒷면 같은 높이) 아래의 로브는 outfit_hem(자락)으로 뗀다
HOOD_BUMP = (335, 150, 125, 100, 0.035)   # 뒷면 후드의 볼록함: 뒷면 픽셀 중심 x, y, 반지름 x, y, 높이(m)
OFF_CAPE, OFF_HARNESS, OFF_STRAPS = 0.002, 0.0035, 0.005   # 몸판 위로 띄우는 거리(m)
PANEL_HOLE_MIN = 150               # 천 조각 윤곽에 남기는 구멍의 최소 넓이(px). 더 작은 얼룩은 STAINS 타원으로 그린다
BACK_EXT_SKIP, BACK_EXT_INK = 7, 2.5   # 뒤판을 넓힐 때 건너뛰는 외곽 먹선 폭과 새로 긋는 먹선 굵기(px)
# 팔 들기 시험용 쉐이프키(sleeve_lift): 어깨 솔기 위 끝(정면 픽셀)을 축으로 소매를 든다. 솔기에서 BEND_PX 에 걸쳐 접힌다
SHOULDER_PIVOT = {"sleeve_r": (215, 290), "sleeve_l": (520, 300)}
LIFT_DEG, BEND_PX = 25.0, 90
TUBE_POW = 0.75                    # 통 단면: sin(pi/2*s)^TUBE_POW. 타원(옆면이 수직)보다 가장자리가 덜 가팔라 정면 그림이 옆면에서 덜 늘어진다
TIP_SLOPE = 0.5                    # 소매 끝점에서 통이 두꺼워지는 기울기(깊이/거리)
MIN_HALF_GAP = 0.0004              # 앞판·뒤판이 두께 0 인 곳에서도 이만큼씩은 떨어져 있게(겹침 깜빡임 방지, 합 0.8mm)
FIG_OPEN_R = 3                     # 실루엣에서 이 반지름보다 가는 잡티(핀 자국 등)는 뺀다


# ------------------------------------------------------------------ 재기
def _disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r + 0.5


def _comp_at(mask, seed):
    from scipy import ndimage as ndi
    lab, _ = ndi.label(mask)
    k = lab[seed[1], seed[0]]
    if k == 0:   # 씨앗이 살짝 어긋났으면 가장 가까운 덩어리
        d, idx = ndi.distance_transform_edt(lab == 0, return_indices=True)
        k = lab[idx[0][seed[1], seed[0]], idx[1][seed[1], seed[0]]]
    return lab == k


def _poly_mask(polys, w, h, sx=1.0, sy=1.0):
    from PIL import Image, ImageDraw
    im = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(im)
    for p in polys:
        d.polygon([(x * sx, y * sy) for x, y in p], fill=255)
    return np.asarray(im) > 127


def _fill_contours(contours, sx, sy):
    """윤곽들(바깥 + 구멍)을 짝홀 채움으로 타일 크기 마스크로."""
    from PIL import Image, ImageDraw
    acc = np.zeros((TILE_H, TILE_W), bool)
    for c in contours:
        im = Image.new("L", (TILE_W, TILE_H), 0)
        ImageDraw.Draw(im).polygon([((x + 0.5) * sx, (y + 0.5) * sy) for x, y in c], fill=255)
        acc ^= np.asarray(im) > 127
    return acc


def _clean_fig(fig):
    """실루엣에서 가는 잡티(핀 자국, 떨어진 점)를 뺀다: 열기 연산 뒤 가장 큰 덩어리만 남기고 원래 굵기로 되돌린다."""
    from scipy import ndimage as ndi
    core = ndi.binary_opening(fig, _disk(FIG_OPEN_R))
    lab, n = ndi.label(core)
    if n > 1:
        sizes = ndi.sum(core, lab, range(1, n + 1))
        core = lab == (1 + int(np.argmax(sizes)))
    return ndi.binary_dilation(core, _disk(FIG_OPEN_R + 1)) & fig


def element_masks(name, w, h):
    """요소(= 따로 만드는 옷 판)별 영역. 손으로 잰 REGION_* 다각형으로만 가른다."""
    front = name == "front"
    R = REGION_FRONT if front else REGION_BACK
    reg = {k: _poly_mask(p, w, h) if p else np.zeros((h, w), bool) for k, p in R.items()}
    none = np.zeros((h, w), bool)
    hood, lining = reg.get("hood_in", none), reg.get("lining", none)
    cape = reg["cape"] & ~hood
    used = reg["sleeve_l"] | reg["sleeve_r"] | cape | hood | lining
    low = (np.arange(h)[:, None] > HEM_Y) & ~none
    return {"sleeve_l": reg["sleeve_l"], "sleeve_r": reg["sleeve_r"], "cape": cape, "hood_in": hood,
            "lining": lining, "robe": ~used & ~low, "hem": ~used & low}


def measure(spec, name):
    """기준 그림에서 윤곽·대표색을 잰다.
    요소 = 옷 판(소매 좌·우, 케이프, 후드 안, 로브 몸판, 자락, 안감). 요소마다 '밝은 천 면'을 넓이 큰 순으로
    FACES_PER_ELEMENT(4)개까지만 딴다. 면 안의 가는 먹선(주름선·솔기)은 LINE_CLOSE_R 로 메워 한 면으로 보고,
    구멍은 모두 메운다. 선·얼룩·그늘은 윤곽이 아니라 아래 상수(FOLDS/STAINS/SMUDGES/DETAILS)로 다시 그린다."""
    from scipy import ndimage as ndi
    front = name == "front"
    v = partlib.get_view(spec, name)
    ref = partlib.load_ref(spec, name)
    h, w = ref.shape[:2]
    lum = partlib.luminance(ref)
    ink = lum < partlib.INK_MAX
    fig = _clean_fig(partlib.figure_mask(ref))
    # 실루엣 안의 뚫린 곳(끈 고리 사이로 흰 배경이 보이는 자리): 바깥 윤곽의 구멍으로 둔다
    lab, n = ndi.label(ndi.binary_opening(fig & (ref.min(-1) >= HOLE_WHITE), _disk(2)))
    holes = np.zeros_like(fig)
    if n:
        sizes = ndi.sum(lab > 0, lab, range(1, n + 1))
        holes = ndi.binary_dilation(np.isin(lab, 1 + np.nonzero(sizes >= HOLE_MIN_AREA)[0]), _disk(1))
    plain = fig & ~ndi.binary_dilation(ink, _disk(1))          # 색을 잴 때만 쓴다(먹선 번짐 제외)
    # 실루엣 맨 바깥의 흐린 테(먹선 밖 1~2px)는 천으로 치지 않는다(바깥 먹선이 메워지지 않게)
    light = ndi.binary_closing(ndi.binary_erosion(fig, _disk(2)) & ~ink & ~holes, _disk(LINE_CLOSE_R)) & fig & ~holes
    panels, n_faces = [], {}
    for el, em in element_masks(name, w, h).items():
        lab, n = ndi.label(light & em)
        if n == 0:
            continue
        sizes = ndi.sum(light & em, lab, range(1, n + 1))
        for k in np.argsort(sizes)[::-1][:FACES_PER_ELEMENT]:
            if sizes[k] < FACE_MIN_AREA:
                break
            m = ndi.binary_fill_holes(lab == k + 1)
            m = ndi.binary_dilation(m, _disk(1)) & light       # 이웃 요소의 면과 틈 없이 맞닿게
            col = np.median(ref[m & plain], axis=0) if (m & plain).any() else np.array(COL_CLOTH)
            n_faces[el] = n_faces.get(el, 0) + 1
            panels.append((el, partlib.contours_of(m, 1e9, FACE_SIMPLIFY_PX)[:1] or partlib.contours_of(m, 0, FACE_SIMPLIFY_PX)[:1], col))
    wine = ndi.binary_opening((ref[..., 0] > ref[..., 1] * 1.7) & (ref[..., 0] > 0.25) & (lum < 0.5), _disk(1))
    assert all(k <= FACES_PER_ELEMENT for k in n_faces.values()), n_faces
    wines = []
    for el, seeds in (WINE_FRONT if front else WINE_BACK).items():
        assert len(seeds) <= FACES_PER_ELEMENT, el
        for s_ in seeds:
            m = ndi.binary_dilation(_comp_at(wine, s_), _disk(1))
            wines.append((el, partlib.contours_of(m, 1e9, 1.0) or partlib.contours_of(m, 0, 1.0)[:1]))
    figc = partlib.contours_of(fig & ~holes, 30, 0.8)
    return dict(view=v, w=w, h=h, fig=fig, n_faces=n_faces, n_holes=int(holes.any()) and int(ndi.label(holes)[1]), fig_contours=figc, panels=panels, wines=wines)


# ------------------------------------------------------------------ 텍스처 그리기
def _rgb255(c):
    return tuple(int(round(255 * x)) for x in c)


def _ell_pts(cx, cy, a, b, ang, n=28):
    t = np.radians(ang)
    k = np.linspace(0, 2 * np.pi, n, endpoint=False)
    u, v = a * np.cos(k), b * np.sin(k)
    return [(cx + uu * np.cos(t) - vv * np.sin(t), cy + uu * np.sin(t) + vv * np.cos(t)) for uu, vv in zip(u, v)]


def _rect_pts(cx, cy, bw, bh, ang):
    t = np.radians(ang)
    return [(cx + u * np.cos(t) - vv * np.sin(t), cy + u * np.sin(t) + vv * np.cos(t))
            for u, vv in ((-bw / 2, -bh / 2), (bw / 2, -bh / 2), (bw / 2, bh / 2), (-bw / 2, bh / 2))]


def _line_pts(x0, y0, x1, y1, wd):
    dx, dy = x1 - x0, y1 - y0
    n = max(np.hypot(dx, dy), 1e-6)
    nx, ny = -dy / n * wd / 2, dx / n * wd / 2
    return [(x0 + nx, y0 + ny), (x1 + nx, y1 + ny), (x1 - nx, y1 - ny), (x0 - nx, y0 - ny)]


def _draw_details(d, items, studs, sx, sy):
    """세부 무늬 상수를 기준 그림 픽셀 좌표의 다각형으로 바꿔 타일에 칠한다."""
    def poly(pts, col):
        d.polygon([(x * sx, y * sy) for x, y in pts], fill=_rgb255(col))
    for it in items:
        if it[0] == "ell":
            poly(_ell_pts(*it[1:6]), it[6])
        elif it[0] == "rect":
            poly(_rect_pts(*it[1:6]), it[6])
        else:
            poly(_line_pts(*it[1:6]), it[6])
    for x, y0, y1, gap, r, col in studs:
        for y in np.arange(y0, y1 + 0.1, gap):
            poly(_ell_pts(x, y, r, r, 0, 12), col)


def _ell_mask(xx, yy, sx, sy, cx, cy, a, b, ang):
    t = np.radians(ang)
    dx, dy = xx / sx - cx, yy / sy - cy
    u, vv = dx * np.cos(t) + dy * np.sin(t), -dx * np.sin(t) + dy * np.cos(t)
    return (u / max(a, 0.8)) ** 2 + (vv / max(b, 0.8)) ** 2 <= 1


def paint(spec, name, ms):
    """타일(TILE_H x TILE_W x 4, uint8)을 새로 그린다."""
    from PIL import Image, ImageDraw
    from scipy import ndimage as ndi
    front = name == "front"
    w, h = ms["w"], ms["h"]
    sx, sy = TILE_W / w, TILE_H / h
    alpha = _fill_contours(ms["fig_contours"], sx, sy)
    img = np.zeros((TILE_H, TILE_W, 3))
    img[:] = COL_DARK[name]
    if not front:   # 뒷면 어두운 옷감: 위(조끼) → 아래(하의) 세로 그라데이션
        k = (np.arange(TILE_H)[:, None, None] / TILE_H)
        img[:] = np.array(COL_DARK_BACK_GRAD[0]) * (1 - k) + np.array(COL_DARK_BACK_GRAD[1]) * k
    regions = REGION_FRONT if front else REGION_BACK
    # 가방 자리(채점 제외 구역, 가방은 bag 부위): 천 색으로 두고, 띠는 그 위로 이어 그린다
    if front:
        img[_poly_mask(BAG_PATCH, TILE_W, TILE_H, sx, sy)] = COL_CLOTH
    ty = np.arange(TILE_H)[:, None] / sy
    for key, c0, c1 in DARK_ZONES[name]:
        m = _poly_mask(regions[key], TILE_W, TILE_H, sx, sy)
        ys = [y for p in regions[key] for _, y in p]
        k = np.clip((ty - min(ys)) / max(max(ys) - min(ys), 1), 0, 1)[..., None]
        grad = np.broadcast_to(np.array(c0) * (1 - k) + np.array(c1) * k, img.shape)
        img[m] = grad[m]
    if front:   # 후드 안감(와인색): 손으로 잰 다각형
        img[_poly_mask(regions["hood_in"], TILE_W, TILE_H, sx, sy)] = COL_WINE
    if not front:
        img[_poly_mask([HOOD_WINE_BACK], TILE_W, TILE_H, sx, sy)] = COL_WINE
    cloth = np.zeros((TILE_H, TILE_W), bool)
    for el, cs, col in ms["panels"]:
        m = _fill_contours(cs, sx, sy)
        if el == "lining":   # 안감은 흰 바탕과 구분되게 밝은 천 색을 넘지 않게 한다(비스듬히 보면 구멍처럼 보였다)
            col = np.minimum(col, COL_LIGHT)
        img[m] = col
        cloth |= m
    for _, cs in ms["wines"]:   # 와인색 면은 천 면 위에 칠한다(천 면의 구멍을 메웠으므로)
        m = _fill_contours(cs[:1], sx, sy)
        img[m] = COL_WINE
        cloth &= ~m
    if front:   # 소매 끝단: 다각형 안에서 흰 천이 아닌 곳을 옷감 색으로(둘레 CUFF_INK_PX 는 먹선으로 남는다)
        ink_r = int(round(CUFF_INK_PX * sx))
        for poly in CUFFS_FRONT:
            m = _poly_mask([poly], TILE_W, TILE_H, sx, sy) & alpha & ~cloth
            img[m] = COL_INK
            m = ndi.binary_opening(ndi.binary_erosion(m, _disk(ink_r)), _disk(ink_r))
            ys = [y for _, y in poly]
            k = np.clip((ty - min(ys)) / (max(ys) - min(ys)), 0, 1)[..., None]
            grad = np.broadcast_to(np.array(COL_CUFF[0]) * (1 - k) + np.array(COL_CUFF[1]) * k, img.shape)
            img[m] = grad[m]
    yy, xx = np.mgrid[0:TILE_H, 0:TILE_W]
    for cx, cy, a, b, ang, r, g, bb in (SMUDGES_FRONT if front else SMUDGES_BACK):
        img[_ell_mask(xx, yy, sx, sy, cx, cy, a, b, ang) & cloth] = (r, g, bb)
    for cx, cy, a, b, ang in (HIGHLIGHTS_FRONT if front else HIGHLIGHTS_BACK):
        img[_ell_mask(xx, yy, sx, sy, cx, cy, a, b, ang) & cloth] = COL_LIGHT
    for cx, cy, a, b, ang in (STAINS_FRONT if front else STAINS_BACK):
        img[_ell_mask(xx, yy, sx, sy, cx, cy, a, b, ang) & cloth] = COL_INK
    if not front:
        dark = ~cloth
        for cx, cy, a, b, ang, r, g, bb in SCRATCH_BACK:
            img[_ell_mask(xx, yy, sx, sy, cx, cy, a, b, ang) & dark] = (r, g, bb)
    pim = Image.fromarray(np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(pim)
    if front:   # 스커트 주름 면: 주름마다 왼쪽(접힌 안쪽)이 어둡고 오른쪽이 밝은 띠, 밑단은 주름마다 길이가 다르다
        for (xa0, xa1), (xb0, xb1), yb in zip(PLEAT_EDGES[:-1], PLEAT_EDGES[1:], PLEAT_HEM):
            n = 6
            for q in range(n):
                f0, f1 = q / n, (q + 1) / n
                col = tuple(lo + (hi - lo) * (q / (n - 1)) ** 1.5 for lo, hi in zip(COL_PLEAT_LO, COL_PLEAT_HI2))
                quad = [(xa0 + (xb0 - xa0) * f0, PLEAT_Y0), (xa0 + (xb0 - xa0) * f1, PLEAT_Y0),
                        (xa1 + (xb1 - xa1) * f1, yb), (xa1 + (xb1 - xa1) * f0, yb)]
                d.polygon([(x * sx, y * sy) for x, y in quad], fill=_rgb255(col))
            d.polygon([(x * sx, y * sy) for x, y in _line_pts(xa0, PLEAT_Y0, xa1, yb, 2.0)], fill=_rgb255(COL_INK))
            d.polygon([(x * sx, y * sy) for x, y in _line_pts(xa1, yb, xb1, yb, 2.2)], fill=_rgb255(COL_INK))
        pass
    else:
        _draw_details(d, HOOD_MARK_BACK, [], sx, sy)
    # 한 줄로 이어진 띠·끈(중심선 + 폭 상수): 먹선 색 굵은 띠 위에 안쪽 색 띠를 겹쳐 그린다
    for pts, w0, w1, col, edge in (STRIPS_FRONT if front else STRIPS_BACK):
        pts = np.array(pts, float)
        seg = np.hypot(*np.diff(pts, axis=0).T)
        tt = np.concatenate([[0], np.cumsum(seg)]) / seg.sum()
        ks = np.linspace(0, 1, int(seg.sum() / 2) + 2)
        cx, cy = np.interp(ks, tt, pts[:, 0]), np.interp(ks, tt, pts[:, 1])
        tx, ty_ = np.gradient(cx), np.gradient(cy)
        nn = np.maximum(np.hypot(tx, ty_), 1e-6)
        nx, ny = -ty_ / nn, tx / nn
        for grow, c in ((edge, COL_INK), (0, col)):   # 끝이 반듯한 띠(중심선 양옆으로 폭만큼 벌린 다각형)
            r = (w0 + (w1 - w0) * ks) / 2 - edge + grow
            left = list(zip((cx + nx * r) * sx, (cy + ny * r) * sy))
            right = list(zip((cx - nx * r) * sx, (cy - ny * r) * sy))
            d.polygon(left + right[::-1], fill=_rgb255(c))
    if front:
        for cx, cy, bw, bh, ang in BUCKLES_FRONT:
            q = [(x * sx, y * sy) for x, y in _rect_pts(cx, cy, bw, bh, ang)]
            d.polygon(q, fill=_rgb255(COL_BUCKLE_IN))
            d.line(q + q[:1], fill=_rgb255(COL_BUCKLE), width=4)
            t = np.radians(ang + 90)   # 핀: 고리 가운데에서 긴 변 쪽으로 한 줄
            d.line([(cx * sx, cy * sy), ((cx + np.cos(t) * bh / 2) * sx, (cy + np.sin(t) * bh / 2) * sy)],
                   fill=_rgb255(COL_BUCKLE), width=4)
        for cx, cy, bw, bh, ang in CUFF_BUCKLES:
            q = [(x * sx, y * sy) for x, y in _rect_pts(cx, cy, bw, bh, ang)]
            d.polygon(q, fill=_rgb255(COL_METAL))
            d.line(q + q[:1], fill=_rgb255(COL_INK), width=3)
    for x0, y0, x1, y1, x2, y2, wd, g in (FOLDS_FRONT if front else FOLDS_BACK):
        col = tuple(int(255 * g * c / COL_CLOTH[1]) for c in COL_CLOTH)
        d.line([(x0 * sx, y0 * sy), (x1 * sx, y1 * sy), (x2 * sx, y2 * sy)], fill=col, width=max(2, int(round(wd * 1.5))))
    for x0, y0, x1, y1, x2, y2, wd in (SEAMS_FRONT if front else SEAMS_BACK):   # 세 점을 지나는 곡선을 원판 찍기로
        n = int(np.hypot(x1 - x0, y1 - y0) + np.hypot(x2 - x1, y2 - y1)) + 2
        for t in np.linspace(0, 1, n):
            a, b, c = 2 * (t - 0.5) * (t - 1), -4 * t * (t - 1), 2 * t * (t - 0.5)
            r = wd / 2 * (0.55 + 0.45 * np.sin(np.pi * t))        # 양 끝이 가늘어진다
            px, py = a * x0 + b * x1 + c * x2, a * y0 + b * y1 + c * y2
            d.ellipse([(px - r) * sx, (py - r) * sy, (px + r) * sx, (py + r) * sy], fill=_rgb255(COL_INK))
    for cx, cy, a, b, ang in (BLOTS_FRONT if front else BLOTS_BACK):
        if b > BLOT_MAX_B or a < BLOT_MIN_RATIO * b:
            continue
        d.polygon([(x * sx, y * sy) for x, y in _ell_pts(cx, cy, a, b, ang)], fill=_rgb255(COL_INK))
    if front:
        _draw_details(d, WAIST_FRONT, [], sx, sy)
    _draw_details(d, DETAILS_FRONT if front else DETAILS_BACK, STUD_ROWS_FRONT if front else STUD_ROWS_BACK, sx, sy)
    img = np.asarray(pim).astype(float) / 255
    out = np.zeros((TILE_H, TILE_W, 4), np.uint8)
    out[..., :3] = np.clip(img * 255 + 0.5, 0, 255)
    out[..., 3] = alpha * 255
    # 투명한 곳의 색은 가장 가까운 불투명 색으로(경계에서 흰 테가 섞이지 않게)
    idx = ndi.distance_transform_edt(~alpha, return_distances=False, return_indices=True)
    out[..., :3] = out[..., :3][idx[0], idx[1]]
    return out


def cross_trim(spec, tiles):
    """정면과 뒷면 그림의 실루엣이 서로 다르다(같은 높이에서 뒷면 소매가 30~40px 좁고 밑단 끈 자리도 다르다).
    한 입체는 앞뒤 실루엣이 같을 수밖에 없으므로 정면 실루엣을 옷의 실루엣으로 삼는다.
    - 뒷면 그림이 정면 실루엣 밖으로 나가는 곳은 투명하게 자른다.
    - 뒷면 그림이 모자라는 곳(정면에는 옷이 있는데 뒷면 그림에는 없는 띠)은 뒤판을 거기까지 넓힌다:
      로브의 밝은 천 색(COL_BACK_EXT) 한 가지로 칠하고, 새 가장자리에 외곽 먹선(BACK_EXT_INK)을 다시 긋는다.
      (넓히지 않으면 뒤에서 볼 때 그 자리에 앞판의 안쪽 면이 좌우가 뒤집혀 보인다.)"""
    from scipy import ndimage as ndi
    vf, vb = partlib.get_view(spec, "front"), partlib.get_view(spec, "back")
    yy, xx = np.mgrid[0:TILE_H, 0:TILE_W]
    sxb, syb = TILE_W / vb["ref_size"][0], TILE_H / vb["ref_size"][1]
    xb, yb = xx / sxb, yy / syb
    xf = vf["origin_px"][0] - (xb - vb["origin_px"][0])
    yf = vf["origin_px"][1] + (yb - vb["origin_px"][1])
    tx = np.round(xf * TILE_W / vf["ref_size"][0]).astype(int)
    ty = np.round(yf * TILE_H / vf["ref_size"][1]).astype(int)
    ok = (tx >= 0) & (tx < TILE_W) & (ty >= 0) & (ty < TILE_H)
    keep = np.zeros((TILE_H, TILE_W), bool)
    keep[ok] = tiles["front"][..., 3][ty[ok], tx[ok]] > 127
    own = (tiles["back"][..., 3] > 127) & keep
    ext = keep & ~own
    samp = (1 / syb, 1 / sxb)                       # 거리를 기준 그림 픽셀 단위로 잰다
    rgb = tiles["back"][..., :3]
    rgb[ext] = _rgb255(COL_BACK_EXT)
    rim = ndi.distance_transform_edt(keep, sampling=samp) <= BACK_EXT_INK
    rgb[ext & rim] = _rgb255(COL_INK)
    tiles["back"][..., 3] = keep * 255
    return keep


# ------------------------------------------------------------------ 형태
def _tube(mask, t_max, m_per_px):
    """줄마다 mask 의 왼끝·오른끝을 재서(위아래로 고르게 다듬고) 그 사이를 통의 반쪽 단면으로 세운 깊이(m).
    단면: 가장자리 RIM_PX 폭은 얕게(외곽 먹선이 옆면에 늘어지지 않게), 그 안쪽은 타원. 위·아래 끝은 열린다."""
    from scipy import ndimage as ndi
    h, w = mask.shape
    rows = np.nonzero(mask.any(1))[0]
    out = np.zeros((h, w))
    if len(rows) < 3:
        return out
    y0, y1 = rows[0], rows[-1]
    xl = np.full(h, np.nan)
    xr = np.full(h, np.nan)
    for y in rows:
        xs = np.nonzero(mask[y])[0]
        xl[y], xr[y] = xs[0], xs[-1]
    ys = np.arange(y0, y1 + 1)
    ok = ~np.isnan(xl[ys])
    xl, xr = np.interp(ys, ys[ok], xl[ys][ok]), np.interp(ys, ys[ok], xr[ys][ok])
    k = min(31, max(3, (len(ys) // 4) * 2 + 1))
    xl = ndi.gaussian_filter1d(ndi.median_filter(xl, k, mode="nearest"), 5, mode="nearest")
    xr = ndi.gaussian_filter1d(ndi.median_filter(xr, k, mode="nearest"), 5, mode="nearest")
    hw = np.maximum((xr - xl) / 2, 1.0)[:, None]
    x = np.arange(w)[None, :]
    e = np.minimum(x - xl[:, None], xr[:, None] - x)
    rim = np.minimum(RIM_PX, 0.3 * hw)
    s = np.clip((e - rim) / np.maximum(hw - rim, 1.0), 0, 1)
    prof = np.where(e <= 0, 0.0, np.where(e < rim, RIM_DEPTH * e / rim,
                                           RIM_DEPTH + (1 - RIM_DEPTH) * np.sin(np.pi / 2 * s) ** TUBE_POW))
    t = np.minimum(t_max, 0.45 * 2 * hw * m_per_px)
    out[y0:y1 + 1] = prof * t
    return out


def depth_field(spec, ms):
    """정면 기준 그림 픽셀 격자 위의 '통 반쪽 깊이'(m). 앞판은 -깊이, 뒤판은 +깊이에 놓인다.
    몸판은 줄 단위 통(위·아래가 열림), 소매는 칸 단위 통(소매 끝이 열림)이고 몸판에 붙는 쪽으로 얇아진다."""
    from scipy import ndimage as ndi
    w, h, fig = ms["w"], ms["h"], ms["fig"]
    m = ms["view"]["m_per_px"]
    sl, sr = _poly_mask(REGION_FRONT["sleeve_l"], w, h), _poly_mask(REGION_FRONT["sleeve_r"], w, h)
    body = fig & ~sl & ~sr
    d_body = _tube(body, T_BODY, m)
    taper = np.clip(ndi.distance_transform_edt(~body) / SLEEVE_TAPER_PX, SLEEVE_TAPER_MIN, 1.0)
    d_sl = _tube((fig & sl).T, T_SLEEVE, m).T * taper
    d_sr = _tube((fig & sr).T, T_SLEEVE, m).T * taper
    # 소매 끝: 끝점에서 TIP_SLOPE 기울기로만 두꺼워지게 한다(끝의 판 한 칸이 비스듬히 보면 떨어진 조각처럼 보였다)
    x = np.arange(w)[None, :]
    vf, vb = partlib.get_view(spec, "front"), partlib.get_view(spec, "back")
    lo = vf["origin_px"][0] - (vb["ref_size"][0] - vb["origin_px"][0])
    hi = vf["origin_px"][0] + vb["origin_px"][0]
    for msk, d in ((fig & sl, d_sl), (fig & sr, d_sr)):
        xs = np.nonzero(msk.any(0))[0]
        tip = xs[-1] if xs.mean() > w / 2 else xs[0]
        # 뒷면 그림은 정면보다 좁아(695 < 769px) 뒤판이 정면 x = lo~hi 밖에는 없다. 거기서 두께가 0 이 되게 한다
        tip = min(max(tip, lo + 2), hi - 2)
        np.minimum(d, TIP_SLOPE * np.abs(x - tip) * m, out=d)
    return ndi.gaussian_filter(np.maximum(d_body, np.maximum(d_sl, d_sr)), 3.0)


def _sheet(spec, name, cells, step, depth_fn, u_off, obj_verts, obj_faces, obj_uvs):
    """cells: 격자 칸 (i, j) 불리언 배열. 그 칸들로 한 각도의 판을 만든다."""
    v = partlib.get_view(spec, name)
    w, h = v["ref_size"]
    index = {}
    for j, i in zip(*np.nonzero(cells)):
        quad = []
        for (a, b) in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
            if (a, b) not in index:
                px, py = a * step, b * step
                index[(a, b)] = len(obj_verts)
                obj_verts.append(partlib.px_to_world(spec, px, py, -depth_fn(px, py), name))
                obj_uvs.append((u_off + 0.5 * min(px, w - 1.0) / w, 1 - py / h))   # 그림 폭을 넘는 칸이 옆 타일을 찍지 않게
            quad.append(index[(a, b)])
        obj_faces.append(quad if name == "front" else quad[::-1])


def _cells(mask, step):
    """칸 안에 mask 픽셀이 하나라도 있으면 참. 그리고 칸 중심 좌표."""
    h, w = mask.shape
    nj, ni = -(-h // step), -(-w // step)
    pad = np.zeros((nj * step, ni * step), bool)
    pad[:h, :w] = mask
    return pad.reshape(nj, step, ni, step).any(axis=(1, 3))


def _center_in(mask, step, shape):
    h, w = mask.shape
    nj, ni = shape
    cy = np.minimum(np.arange(nj) * step + step // 2, h - 1)
    cx = np.minimum(np.arange(ni) * step + step // 2, w - 1)
    return mask[np.ix_(cy, cx)]


def build(spec):
    from scipy import ndimage as ndi
    tiles, geo = {}, {}
    for name in ("front", "back"):
        ms = measure(spec, name)
        tiles[name] = paint(spec, name, ms)
        geo[name] = ms
    cross_trim(spec, tiles)
    atlas = np.concatenate([tiles["front"], tiles["back"]], axis=1)
    img = partlib.image_from_array(spec["part"], "outfit_atlas", atlas)
    mat = partlib.flat_material("outfit_mat", image=img, use_alpha=True)

    field = depth_field(spec, geo["front"])          # 정면 픽셀 격자 위의 통 깊이
    fh, fw = field.shape
    vf, vb = partlib.get_view(spec, "front"), partlib.get_view(spec, "back")

    names = ["inner", "skirt", "robe", "hem", "sleeve_l", "sleeve_r", "cape", "harness", "straps"]
    data = {n: ([], [], []) for n in names}
    for name, u_off in (("front", 0.0), ("back", 0.5)):
        ms = geo[name]
        w, h, fig = ms["w"], ms["h"], ms["fig"]
        front = name == "front"
        reg = {k: _poly_mask(p, w, h) if p else np.zeros((h, w), bool)
               for k, p in (REGION_FRONT if front else REGION_BACK).items()}
        figd = ndi.binary_dilation(fig, _disk(2))
        if not front:   # 뒷면 판은 정면 실루엣 안쪽만 쓴다(cross_trim 과 같은 범위)
            from PIL import Image
            a = tiles["back"][..., 3] > 127
            figd = ndi.binary_dilation(np.asarray(Image.fromarray(a).resize((w, h))), _disk(3))
        sl, sr = reg["sleeve_l"], reg["sleeve_r"]

        def base(px, py, front=front):
            """그 각도의 픽셀 -> 같은 월드 자리의 통 깊이. 뒷면은 좌우를 뒤집어 정면 격자에서 읽는다."""
            if front:
                fx, fy, bump = px, py, 0.0
            else:
                fx = vf["origin_px"][0] - (px - vb["origin_px"][0])
                fy = vf["origin_px"][1] + (py - vb["origin_px"][1])
                cx, cy, rx, ry, bh = HOOD_BUMP
                bump = bh * max(0.0, 1 - ((px - cx) / rx) ** 2 - ((py - cy) / ry) ** 2) ** 0.5
            return float(field[int(min(max(fy, 0), fh - 1)), int(min(max(fx, 0), fw - 1))]) + bump + MIN_HALF_GAP

        s = STEP_CLOTH
        act = _cells(figd, s)
        nj = act.shape[0]
        c_sl, c_sr = _center_in(sl, s, act.shape), _center_in(sr, s, act.shape)
        c_inner = _center_in(reg["inner"], s, act.shape)
        c_skirt = _center_in(reg["skirt"], s, act.shape)
        c_lining = _center_in(reg["lining"], s, act.shape)
        c_hood = act & _center_in(reg["hood_in"], s, act.shape) if "hood_in" in reg else np.zeros_like(act)
        c_under = c_inner | c_skirt
        c_cape = act & _center_in(reg["cape"], s, act.shape)
        c_body = act & ~c_sl & ~c_sr
        low = (np.arange(nj)[:, None] * s + s // 2 > HEM_Y) & np.ones_like(act)
        # 케이프가 완전히 덮는 칸에는 로브를 두지 않는다(케이프 가장자리 한 칸은 겹쳐 둔다)
        hidden = ndi.binary_erosion(c_cape, np.ones((3, 3), bool))
        c_robe = c_body & ~c_under & ~c_lining & ~hidden & ~c_hood
        _sheet(spec, name, act & c_sl, s, base, u_off, *data["sleeve_l"])
        _sheet(spec, name, act & c_sr, s, base, u_off, *data["sleeve_r"])
        _sheet(spec, name, c_robe & ~low, s, base, u_off, *data["robe"])
        _sheet(spec, name, c_robe & low, s, base, u_off, *data["hem"])
        # 열린 앞자락 사이로 보이는 로브 뒤판 안쪽(정면 그림의 안감 자리): 몸 뒤쪽 깊이에 둔다
        _sheet(spec, name, act & c_lining, s, lambda px, py: -LINING_BACK * base(px, py), u_off, *data["hem"])
        # 이너·스커트: 로브 앞자락보다 GAP_INNER 물러난 속 통. 로브 밑으로 한 칸 들어가 있다
        grow = ndi.binary_dilation(c_under, np.ones((3, 3), bool)) & c_body
        gi = grow & (c_inner | (~c_under & (np.arange(nj)[:, None] * s < 425)))

        def under(px, py):
            return max(base(px, py) - GAP_INNER, 0.0)

        def pleat(px, py):
            return max(under(px, py) - PLEAT_AMP + PLEAT_AMP * np.cos(np.pi * px / s), 0.0)

        _sheet(spec, name, gi, s, under, u_off, *data["inner"])
        if front:   # 이너의 등 쪽 반(로브 뒤판 안에 숨는다)
            _sheet(spec, name, gi, s, lambda px, py: -under(px, py), u_off, *data["inner"])
        _sheet(spec, name, grow & ~gi, s, pleat if front else under, u_off, *data["skirt"])   # 뒷면 하의는 주름 없는 통
        _sheet(spec, name, c_cape & ~c_hood, s, lambda px, py: base(px, py) + OFF_CAPE, u_off, *data["cape"])
        # 후드 안감: 후드 가장자리보다 뒤로 들어간 판(오목한 주머니)
        _sheet(spec, name, c_hood, s, lambda px, py: -HOOD_IN_BACK * base(px, py), u_off, *data["cape"])
        g = STEP_GEAR
        actg = _cells(figd, g)
        for key, off in (("harness", OFF_HARNESS), ("straps", OFF_STRAPS)):
            _sheet(spec, name, actg & _center_in(reg[key], g, actg.shape), g,
                   lambda px, py, off=off: base(px, py) + off, u_off, *data[key])

    objs = {}
    for n in names:
        verts, faces, uvs = data[n]
        objs[n] = partlib.new_mesh_object("outfit_" + n, verts, faces, mat, uvs)
    # 팔 들기 시험용 쉐이프키: 몸판과 맞닿은 선(가중치 0)은 붙어 있고, 거기서 BEND_PX 에 걸쳐 접힌다
    gf = geo["front"]
    body = gf["fig"] & ~_poly_mask(REGION_FRONT["sleeve_l"] + REGION_FRONT["sleeve_r"], gf["w"], gf["h"])
    # 허리띠(outfit_harness)는 소매와 같이 들리지 않는다. 띠가 걸친 소매 자리도 가중치 0 에서 시작하게 한다
    belt = ndi.binary_dilation(_poly_mask(REGION_FRONT["harness"], gf["w"], gf["h"]), _disk(6))
    dist = ndi.distance_transform_edt(~(body | belt))
    for n, (ppx, ppy) in SHOULDER_PIVOT.items():
        ob = objs[n]
        x0, _, z0 = partlib.px_to_world(spec, ppx, ppy, 0.0, "front")
        sgn = 1.0 if x0 > 0 else -1.0
        ob.shape_key_add(name="Basis")
        key = ob.shape_key_add(name="sleeve_lift")
        key.value = 0.0
        for i, vert in enumerate(ob.data.vertices):
            px, py = partlib.world_to_px(spec, vert.co.x, vert.co.y, vert.co.z, "front")
            t = min(dist[int(min(max(py, 0), gf["h"] - 1)), int(min(max(px, 0), gf["w"] - 1))] / BEND_PX, 1.0)
            a = sgn * np.radians(LIFT_DEG) * t * t * (3 - 2 * t)
            dx, dz = vert.co.x - x0, vert.co.z - z0
            key.data[i].co = (x0 + dx * np.cos(a) - dz * np.sin(a), vert.co.y, z0 + dx * np.sin(a) + dz * np.cos(a))
    return objs


if __name__ == "__main__":
    # 블렌더 없이 텍스처만 그려 기준 그림 크기로 줄여 본다(형태 맞추는 동안의 빠른 확인용)
    from PIL import Image
    out = sys.argv[1]
    spec = partlib.load_spec("outfit")
    for name in ("front", "back"):
        ms = measure(spec, name)
        t = paint(spec, name, ms).astype(float)
        a = t[..., 3:4] / 255
        rgb = (t[..., :3] * a + 255 * (1 - a)).astype(np.uint8)
        Image.fromarray(t.astype(np.uint8)).save(os.path.join(out, name + "_tile.png"))
        Image.fromarray(rgb).resize((ms["w"], ms["h"]), Image.LANCZOS).save(os.path.join(out, name + ".png"))
