"""의상(outfit) 제작 코드.  build(spec) 하나를 내놓는다.

만드는 방법 (RULES 6번 범위 안에서)
1. 기준 그림에서 **재는 것**
   - 옷 전체 실루엣(바깥 윤곽 1개, 흰 배경이 아닌 곳).
   - 이름 붙인 요소(ELEMENTS_*)마다 바깥 윤곽 1개 + 안쪽 면 4개까지. 요소의 위치는 손으로 고른
     씨앗 픽셀(seed)로 정하고, 먹선(밝기 0.45) 한 단계로만 가른 천 조각의 윤곽(구멍 포함)을 딴다.
   - 와인색 요소(WINE_*)도 같은 식(바깥 1 + 면 4 이하).
   - 요소별 대표색(중앙값) 하나씩, 밝은 얼룩 타원(HIGHLIGHTS_*)의 중심·반지름·각도.
2. 텍스처는 그 수치로 **새로 그린다**: 실루엣을 어두운 색으로 칠하고(= 먹선과 검은 옷감),
   그 위에 천 조각을 대표색 한 가지로 칠하고, 밝은 얼룩 타원을 얹는다. 기준 그림 픽셀은 붙이지 않는다.
   밝기를 여러 단으로 나눠 안쪽까지 따는 벡터화는 하지 않는다(요소 안의 명암은 타원 상수뿐).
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

# ------------------------------------------------------------------ 요소 표 (씨앗 픽셀)
# 천 조각: (바깥 윤곽 씨앗, [안쪽 면 씨앗 4개까지])
ELEMENTS_FRONT = {
    "hood_edge_r":   ((289, 91), []),
    "hood_edge_l":   ((494, 101), [(440, 119)]),
    "cape_l":        ((543, 214), []),
    "sleeve_r":      ((191, 330), [(71, 380), (97, 701)]),          # 그림 왼쪽 = 캐릭터 오른팔(어깨 덮개 포함)
    "sleeve_l":      ((607, 376), [(532, 342)]),
    "robe_front_r":  ((175, 687), [(246, 778), (143, 882), (292, 380), (305, 237)]),
    "robe_front_l":  ((493, 743), [(626, 762), (646, 880), (502, 323), (490, 218)]),
    "robe_lining":   ((328, 794), [(420, 795), (385, 799), (316, 910), (431, 908)]),
    "robe_chest":    ((324, 340), [(294, 519), (419, 309), (471, 309), (454, 206)]),
}
ELEMENTS_BACK = {
    "hood":          ((310, 160), [(437, 114)]),
    "cape_back":     ((182, 221), [(489, 225), (540, 237)]),
    "sleeve_l":      ((100, 444), [(27, 453), (178, 341), (87, 685)]),  # 뒷면 그림 왼쪽 = 캐릭터 왼팔
    "sleeve_r":      ((549, 372), [(528, 525), (550, 616)]),
    "robe_back_l":   ((221, 510), [(297, 684), (280, 800), (261, 793)]),
    "robe_back_r":   ((482, 714), [(398, 543), (495, 887), (424, 927)]),
    "center_band":   ((336, 496), []),
}
# 와인색(안감·끈): (바깥 씨앗, [면 씨앗])
WINE_FRONT = {
    "hood_lining":   ((371, 40), [(457, 51), (305, 62)]),
    "chest_tassels": ((456, 320), [(472, 384), (488, 297)]),
    "long_strap":    ((218, 790), [(217, 920), (205, 861), (269, 581), (220, 858)]),
    "belt_bits":     ((304, 485), [(307, 424)]),
}
WINE_BACK = {
    "hood_lining":   ((331, 60), [(412, 83), (259, 89)]),
    "tail":          ((314, 743), [(341, 713)]),
    "side_strap":    ((383, 611), [(379, 381), (375, 446), (380, 558)]),
    "tie":           ((333, 284), [(302, 266), (366, 325), (380, 317), (367, 293)]),
}
# 밝은 얼룩(빛 받은 면) 타원: (중심 x, 중심 y, 긴 반지름, 짧은 반지름, 각도°) — 밝기 0.87 넘는 덩어리를 재서 적은 값
HIGHLIGHTS_FRONT = [
    (385, 782, 35, 11, 90), (95, 703, 35, 9, 109), (418, 309, 32, 8, 81), (204, 296, 24, 8, 54),
    (236, 421, 18, 11, 124), (429, 571, 18, 10, 77), (546, 172, 20, 9, 102), (440, 657, 14, 10, 108),
    (440, 541, 15, 10, 97), (526, 158, 17, 8, 103), (453, 205, 18, 7, 84), (597, 430, 18, 6, 143),
    (256, 160, 16, 6, 81), (502, 179, 14, 6, 93), (324, 337, 11, 6, 87), (180, 535, 14, 4, 111),
    (216, 400, 10, 6, 105), (229, 550, 11, 5, 106), (476, 118, 7, 7, 125), (499, 137, 10, 5, -146),
    (247, 822, 8, 6, 86),
]
HIGHLIGHTS_BACK = [
    (245, 624, 26, 10, -147), (373, 173, 17, 11, 156), (295, 121, 28, 7, -159), (237, 510, 19, 10, 71),
    (156, 408, 16, 11, 135), (280, 574, 18, 11, 133), (466, 563, 16, 9, 125), (495, 650, 18, 10, 135),
    (295, 445, 13, 8, 128), (314, 570, 13, 7, 74), (62, 584, 9, 8, -159), (541, 715, 10, 6, 80),
    (518, 623, 11, 5, 54), (119, 352, 9, 5, -136), (291, 172, 9, 5, 174),
]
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
BUCKLES_FRONT = [(345, 262, 24, 28, -25), (388, 322, 24, 30, -35), (455, 415, 14, 14, -35)]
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
STAINS_FRONT = [ (187, 826, 11.4, 6.6, 141), (442, 225, 16.4, 3.1, 84), (462, 113, 15.7, 10.0, 134), (424, 132, 10.2, 6.6, -177), (354, 138, 10.8, 6.0, -138), (483, 131, 10.2, 6.8, 122), (644, 648, 8.4, 6.7, 97), (609, 863, 8.1, 5.5, -155), (317, 373, 8.9, 6.3, 120), (729, 480, 16.9, 3.2, 123), (386, 130, 8.1, 5.1, 85), (522, 700, 7.2, 5.7, 169), (568, 176, 11.6, 3.3, 65), (474, 902, 10.1, 4.9, 65), (368, 255, 7.5, 5.1, -164), (125, 304, 10.4, 7.5, 74), (574, 434, 13.7, 8.0, 113), (265, 203, 14.9, 2.8, 96), (296, 449, 16.6, 3.4, 95), (599, 684, 8.1, 5.0, 77), (82, 387, 8.0, 5.6, 109), (463, 128, 13.8, 4.4, 78), (511, 947, 21.9, 4.7, 89), (534, 102, 15.1, 3.5, -166), (445, 491, 10.1, 3.2, 50), (449, 177, 11.0, 4.5, 124), (517, 56, 14.3, 4.3, -147), (338, 276, 5.6, 5.0, -144), (429, 602, 9.3, 5.3, 138), (470, 276, 6.6, 4.9, 75), (296, 211, 11.4, 3.0, 89), (337, 346, 9.6, 3.3, 89), (484, 927, 16.8, 3.4, 91), (603, 491, 6.8, 4.7, -138), (660, 310, 11.6, 2.2, 58), (568, 942, 6.2, 4.4, 62), (588, 217, 5.5, 4.3, 91), (550, 289, 7.3, 5.1, 129), (176, 235, 9.5, 2.5, 129), (665, 868, 15.1, 3.6, 166), (193, 238, 10.1, 2.0, 95), (755, 445, 6.9, 3.4, 75), (308, 898, 7.5, 2.8, 98), (523, 412, 8.9, 3.9, 71), (575, 767, 8.6, 3.5, 92) ]
SMUDGES_FRONT = [ (142, 882, 60.0, 17.9, -166, 0.7, 0.67, 0.69), (413, 725, 45.4, 19.3, 86, 0.71, 0.68, 0.69), (321, 868, 58.5, 20.4, -157, 0.73, 0.7, 0.71), (431, 908, 25.4, 13.0, 179, 0.68, 0.65, 0.66), (327, 724, 22.3, 8.9, 150, 0.73, 0.71, 0.71), (363, 698, 14.6, 9.7, 97, 0.73, 0.7, 0.71), (384, 818, 17.1, 6.7, 172, 0.69, 0.63, 0.64), (257, 683, 17.4, 5.4, 91, 0.74, 0.66, 0.67), (189, 351, 13.9, 4.5, 102, 0.71, 0.68, 0.69), (612, 642, 7.9, 3.2, 82, 0.64, 0.6, 0.62) ]
STAINS_BACK = [ (447, 434, 9.2, 5.6, 52), (82, 659, 17.6, 9.3, 171), (48, 491, 15.8, 7.4, 63), (458, 87, 16.3, 7.2, 104), (256, 136, 8.8, 7.1, -138), (233, 114, 9.2, 4.7, 72), (632, 922, 9.7, 4.3, 85), (330, 202, 9.4, 6.6, -167), (315, 164, 6.6, 5.8, 132), (158, 149, 19.9, 3.5, 108), (577, 645, 13.9, 3.6, 83), (53, 650, 15.0, 4.0, 60), (412, 756, 12.0, 4.9, 109), (254, 188, 7.9, 4.6, 55), (252, 373, 22.2, 4.6, 63), (418, 222, 6.8, 4.6, 85), (264, 723, 12.3, 2.6, 90), (519, 281, 13.1, 3.9, 98), (504, 544, 9.5, 4.8, 142), (410, 722, 12.6, 5.9, 79), (388, 123, 19.3, 4.5, 106), (251, 828, 11.3, 3.2, 106), (264, 173, 9.2, 2.8, 46), (276, 374, 10.3, 3.2, 129), (477, 846, 18.0, 3.2, 89), (424, 980, 6.7, 4.4, 102), (436, 360, 7.0, 3.7, 75), (138, 271, 11.8, 6.2, 108), (340, 248, 8.3, 3.4, 105), (296, 620, 12.9, 3.6, 77), (334, 375, 11.5, 2.8, 89), (308, 363, 8.8, 3.9, 139), (413, 367, 8.0, 3.2, 117), (297, 583, 13.1, 2.8, 91), (305, 530, 12.9, 2.7, 95), (525, 500, 8.9, 3.6, -163), (188, 375, 8.1, 4.0, 108), (413, 343, 6.5, 3.4, 114), (97, 638, 8.6, 3.2, 62), (112, 589, 10.0, 2.2, 106), (535, 212, 6.4, 5.9, 144), (418, 201, 5.8, 3.3, 101), (301, 564, 9.2, 2.8, 90), (333, 667, 9.6, 2.8, 83), (471, 617, 10.7, 3.3, 91) ]
SMUDGES_BACK = [ (462, 903, 30.7, 17.8, -179, 0.7, 0.67, 0.67), (424, 924, 30.8, 13.1, 85, 0.69, 0.62, 0.63), (553, 879, 21.3, 12.1, 171, 0.7, 0.67, 0.68), (78, 638, 21.0, 12.3, 113, 0.66, 0.6, 0.62), (546, 816, 16.3, 12.7, 99, 0.56, 0.5, 0.51), (420, 119, 22.3, 9.2, 143, 0.62, 0.58, 0.6), (274, 396, 16.1, 13.4, -138, 0.64, 0.6, 0.61), (53, 424, 28.5, 6.5, 76, 0.72, 0.69, 0.7), (180, 360, 20.2, 5.5, 100, 0.69, 0.64, 0.65), (593, 400, 11.4, 5.6, 83, 0.55, 0.51, 0.54), (567, 445, 8.9, 6.3, 94, 0.56, 0.51, 0.53), (493, 845, 14.0, 3.8, 58, 0.62, 0.57, 0.58), (578, 388, 6.7, 5.0, 163, 0.58, 0.54, 0.56), (206, 615, 7.3, 4.2, -173, 0.55, 0.49, 0.49), (561, 408, 8.0, 3.6, 80, 0.54, 0.5, 0.51) ]
SCRATCH_BACK = [ (259, 794, 66.4, 9.7, 96, 0.85, 0.84, 0.83), (86, 690, 52.6, 4.1, 106, 0.98, 0.98, 0.98), (295, 685, 27.0, 5.5, 93, 0.82, 0.8, 0.8), (276, 656, 13.9, 6.7, -176, 0.84, 0.81, 0.82), (277, 887, 13.1, 4.6, 95, 0.78, 0.74, 0.74), (223, 653, 11.6, 4.1, -177, 0.91, 0.9, 0.9), (101, 717, 10.5, 4.6, 110, 0.75, 0.73, 0.73), (294, 835, 18.1, 2.6, 97, 0.75, 0.7, 0.7), (67, 654, 10.5, 3.7, -166, 0.98, 0.98, 0.97), (214, 691, 5.8, 4.5, -162, 0.82, 0.78, 0.78), (203, 652, 10.0, 2.8, -175, 0.86, 0.84, 0.84), (103, 747, 7.2, 3.8, 108, 0.74, 0.71, 0.72), (102, 734, 7.0, 3.6, 113, 0.73, 0.71, 0.71), (232, 701, 8.6, 3.7, 164, 0.83, 0.8, 0.79), (198, 776, 7.9, 2.8, -154, 0.87, 0.87, 0.86), (183, 651, 9.0, 2.0, -175, 0.88, 0.87, 0.86), (182, 890, 11.4, 1.2, 90, 0.89, 0.87, 0.87), (78, 651, 6.2, 1.9, 180, 0.66, 0.6, 0.61), (210, 782, 3.4, 2.4, -169, 0.79, 0.78, 0.78), (295, 655, 4.5, 1.7, -176, 0.87, 0.84, 0.84), (108, 772, 4.2, 1.5, 97, 0.67, 0.65, 0.67), (108, 782, 3.2, 1.6, 71, 0.68, 0.65, 0.66) ]
COL_INK = (0.07, 0.06, 0.07)
COL_METAL = (0.80, 0.78, 0.78)
COL_STUD = (0.70, 0.68, 0.68)
COL_WINE_DARK = (0.30, 0.16, 0.20)
COL_PLEAT_HI = (0.33, 0.31, 0.33)
COL_BUCKLE_IN = (0.33, 0.31, 0.32)
COL_BAG_FOLD = (0.62, 0.60, 0.61)
# 세부 무늬: ("ell", cx, cy, 긴 반지름, 짧은 반지름, 각도, 색) / ("rect", cx, cy, 너비, 높이, 각도, 색) / ("line", x0, y0, x1, y1, 굵기, 색)
DETAILS_FRONT = [
    ("line", 372, 104, 372, 240, 2.0, COL_INK), ("line", 391, 104, 391, 240, 2.0, COL_INK),      # 이너 앞 여밈 줄
    ("ell", 383, 110, 7, 5, 90, COL_METAL),                                                        # 깃 장식
    ("ell", 383, 138, 3, 3, 0, COL_STUD), ("ell", 383, 146, 3, 3, 0, COL_INK), ("ell", 383, 156, 4, 4, 0, COL_INK),
    ("ell", 383, 168, 4, 4, 0, COL_INK), ("ell", 383, 186, 5, 4, 0, COL_INK),                     # 단추 줄
    ("line", 377, 196, 389, 204, 1.5, COL_INK), ("line", 389, 196, 377, 204, 1.5, COL_INK),       # 여밈 끈(X 자)
    ("line", 377, 212, 389, 220, 1.5, COL_INK), ("line", 389, 212, 377, 220, 1.5, COL_INK),
    ("rect", 412, 247, 5, 9, 0, COL_METAL), ("rect", 378, 253, 7, 7, 45, COL_STUD),                # 가슴띠 구멍·징
    ("rect", 383, 392, 40, 30, 0, COL_WINE), ("rect", 328, 406, 34, 24, 0, COL_WINE),              # 허리띠 와인색 장식
    ("line", 370, 378, 370, 406, 1.5, COL_INK), ("line", 378, 378, 378, 406, 1.5, COL_INK),
    ("line", 386, 378, 386, 406, 1.5, COL_INK), ("line", 394, 378, 394, 406, 1.5, COL_INK),
    ("line", 363, 377, 403, 377, 1.5, COL_INK), ("line", 363, 407, 403, 407, 1.5, COL_INK),
    ("rect", 341, 302, 18, 22, 0, COL_WINE),                                                       # 왼쪽 작은 술
    ("ell", 297, 730, 70, 10, 90, COL_WINE_DARK), ("line", 297, 664, 297, 790, 1.5, COL_INK),      # 매달린 긴 술
    # 스커트 세로 주름(먹선 + 옆의 밝은 줄)과 밑단 선
    ("line", 285, 552, 281, 676, 1.6, COL_INK), ("line", 289, 556, 285, 672, 3.0, COL_PLEAT_HI),
    ("line", 309, 552, 306, 678, 1.6, COL_INK), ("line", 313, 556, 310, 674, 3.0, COL_PLEAT_HI),
    ("line", 333, 552, 331, 680, 1.6, COL_INK), ("line", 337, 556, 335, 676, 3.0, COL_PLEAT_HI),
    ("line", 357, 552, 357, 682, 1.6, COL_INK), ("line", 361, 556, 361, 678, 3.0, COL_PLEAT_HI),
    ("line", 381, 552, 383, 682, 1.6, COL_INK), ("line", 385, 556, 387, 678, 3.0, COL_PLEAT_HI),
    ("line", 404, 552, 408, 680, 1.6, COL_INK), ("line", 408, 556, 412, 676, 3.0, COL_PLEAT_HI),
    ("line", 268, 646, 424, 650, 1.6, COL_INK),
    # 가방 뒤 자리의 천 주름(가방이 덮는 곳)
    ("line", 440, 440, 470, 590, 2.5, COL_BAG_FOLD), ("line", 500, 430, 540, 585, 2.5, COL_BAG_FOLD),
    ("line", 560, 450, 600, 590, 2.5, COL_BAG_FOLD), ("line", 540, 640, 565, 750, 2.5, COL_BAG_FOLD),
]
# 징 줄: (x, 시작 y, 끝 y, 간격, 반지름, 색)
STUD_ROWS_FRONT = [(339, 326, 376, 10, 2.5, COL_STUD), (322, 436, 530, 12, 3.0, COL_STUD),
                   (298, 556, 650, 10, 2.5, COL_STUD), (473, 195, 235, 13, 2.5, COL_STUD)]
DETAILS_BACK = [
    ("rect", 327, 743, 42, 124, 0, (0.46, 0.24, 0.30)), ("line", 330, 700, 331, 770, 5.0, (0.16, 0.08, 0.11)),   # 가운데 와인색 띠
    ("line", 306, 682, 303, 806, 2.0, COL_INK), ("line", 348, 682, 348, 806, 2.0, COL_INK),
    ("line", 392, 318, 420, 352, 2.5, COL_METAL), ("line", 420, 318, 392, 352, 2.5, COL_METAL),                  # 등 문양(X)
    ("rect", 458, 598, 20, 20, 45, COL_INK), ("rect", 458, 598, 9, 9, 45, COL_WINE_DARK),                        # 마름모 장식
    ("ell", 207, 663, 7, 7, 0, COL_METAL), ("ell", 207, 663, 3, 3, 0, COL_INK),                                  # 스커트 단추
    # 스커트 세로 주름
    ("line", 88, 668, 70, 880, 1.6, COL_INK), ("line", 92, 672, 75, 876, 3.0, COL_PLEAT_HI),
    ("line", 124, 668, 112, 884, 1.6, COL_INK), ("line", 128, 672, 117, 880, 3.0, COL_PLEAT_HI),
    ("line", 160, 668, 154, 888, 1.6, COL_INK), ("line", 164, 672, 159, 884, 3.0, COL_PLEAT_HI),
    ("line", 196, 668, 196, 890, 1.6, COL_INK), ("line", 200, 672, 201, 886, 3.0, COL_PLEAT_HI),
    ("line", 232, 668, 238, 892, 1.6, COL_INK), ("line", 236, 672, 243, 888, 3.0, COL_PLEAT_HI),
    ("line", 62, 846, 296, 858, 1.6, COL_INK),
]
STUD_ROWS_BACK = [(426, 420, 500, 13, 2.0, COL_STUD), (404, 190, 250, 14, 3.0, COL_STUD)]

# ------------------------------------------------------------------ 부위 영역 (손으로 잰 다각형, 픽셀)
REGION_FRONT = {
    "sleeve_r": [[(0, 250), (140, 240), (215, 290), (248, 330), (240, 440), (200, 475), (150, 560), (118, 645),
                  (85, 760), (0, 760)]],
    "sleeve_l": [[(769, 230), (620, 225), (520, 300), (535, 370), (560, 450), (600, 520), (640, 560),
                  (650, 640), (680, 760), (769, 760)]],
    "cape": [[(230, 60), (290, 5), (480, 5), (560, 70), (600, 130), (620, 225), (520, 300), (490, 140), (430, 95),
              (340, 95), (290, 140), (285, 330), (215, 290), (140, 240), (200, 110)]],
    "inner": [[(340, 95), (430, 95), (445, 170), (440, 260), (410, 280), (410, 425), (310, 425), (318, 280),
               (300, 180)]],
    "skirt": [[(310, 425), (410, 425), (425, 690), (280, 690), (285, 540)]],
    "lining": [[(283, 690), (425, 690), (452, 905), (275, 905)]],           # 열린 앞자락 사이로 보이는 로브 뒤판 안쪽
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
RIM_PX, RIM_DEPTH = 20, 0.12       # 통 가장자리(외곽 먹선이 놓이는 띠)의 폭(px)과 그 안에서 오르는 깊이 비율
SLEEVE_TAPER_PX, SLEEVE_TAPER_MIN = 45, 0.2   # 소매가 몸판에 붙는 쪽에서 얇아지는 거리와 최소 비율
GAP_INNER = 0.013                  # 이너·스커트가 로브 앞자락보다 뒤로 물러난 거리(m)
PLEAT_AMP = 0.005                  # 스커트 주름 깊이(m). 격자 한 칸마다 앞뒤로 번갈아 접힌다
LINING_BACK = 0.7                  # 앞자락 사이로 보이는 안감 판의 위치(뒤판 깊이의 비율)
HEM_Y = 650                        # 이 줄(px, 정면·뒷면 같은 높이) 아래의 로브는 outfit_hem(자락)으로 뗀다
HOOD_BUMP = (335, 150, 125, 100, 0.035)   # 뒷면 후드의 볼록함: 뒷면 픽셀 중심 x, y, 반지름 x, y, 높이(m)
OFF_CAPE, OFF_HARNESS, OFF_STRAPS = 0.002, 0.0035, 0.005   # 몸판 위로 띄우는 거리(m)
PANEL_HOLE_MIN = 150               # 천 조각 윤곽에 남기는 구멍의 최소 넓이(px). 더 작은 얼룩은 STAINS 타원으로 그린다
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


def measure(spec, name):
    """기준 그림에서 윤곽·대표색을 잰다."""
    from scipy import ndimage as ndi
    front = name == "front"
    v = partlib.get_view(spec, name)
    ref = partlib.load_ref(spec, name)
    h, w = ref.shape[:2]
    lum = partlib.luminance(ref)
    ink = lum < partlib.INK_MAX
    fig = _clean_fig(partlib.figure_mask(ref))
    cloth = fig & ~ndi.binary_dilation(ink, _disk(1))
    wine = ndi.binary_opening((ref[..., 0] > ref[..., 1] * 1.7) & (ref[..., 0] > 0.25) & (lum < 0.5), _disk(1))
    panels = []
    for el, (seed, faces) in (ELEMENTS_FRONT if front else ELEMENTS_BACK).items():
        assert len(faces) <= 4, el
        for s in [seed] + list(faces):
            m = _comp_at(cloth, s)
            col = np.median(ref[m], axis=0)
            m = ndi.binary_dilation(m, _disk(1))
            panels.append((el, partlib.contours_of(m, PANEL_HOLE_MIN, 1.0), col))
    wines = []
    for el, (seed, faces) in (WINE_FRONT if front else WINE_BACK).items():
        assert len(faces) <= 4, el
        for s in [seed] + list(faces):
            m = ndi.binary_dilation(_comp_at(wine, s), _disk(1))
            wines.append((el, partlib.contours_of(m, 1e9, 1.0) or partlib.contours_of(m, 0, 1.0)[:1]))
    figc = partlib.contours_of(fig, 30, 0.8)
    return dict(view=v, w=w, h=h, fig=fig, fig_contours=figc, panels=panels, wines=wines)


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
    if front:
        pim = Image.fromarray((img * 255).astype(np.uint8))
        d = ImageDraw.Draw(pim)
        edge = _rgb255(COL_STRAP_EDGE)
        for p in regions["harness"]:
            q = [(x * sx, y * sy) for x, y in p]
            d.line(q + q[:1], fill=edge, width=4)
        for cx, cy, bw, bh, ang in BUCKLES_FRONT:
            q = [(x * sx, y * sy) for x, y in _rect_pts(cx, cy, bw, bh, ang)]
            d.polygon(q, fill=_rgb255(COL_BUCKLE_IN))
            d.line(q + q[:1], fill=_rgb255(COL_BUCKLE), width=5)
        img = np.asarray(pim).astype(float) / 255
    for _, cs in ms["wines"]:
        img[_fill_contours(cs[:1], sx, sy)] = COL_WINE
    cloth = np.zeros((TILE_H, TILE_W), bool)
    for _, cs, col in ms["panels"]:
        m = _fill_contours(cs, sx, sy)
        img[m] = col
        cloth |= m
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
    for x0, y0, x1, y1, x2, y2, wd, g in (FOLDS_FRONT if front else FOLDS_BACK):
        col = tuple(int(255 * g * c / COL_CLOTH[1]) for c in COL_CLOTH)
        d.line([(x0 * sx, y0 * sy), (x1 * sx, y1 * sy), (x2 * sx, y2 * sy)], fill=col, width=max(2, int(round(wd * 1.5))))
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
    """정면과 뒷면 그림의 실루엣이 서로 다르다(뒷면이 좌우로 좁다). 한 입체는 앞뒤 실루엣이 같을 수밖에
    없으므로 정면을 기준으로 삼고, 뒷면 판에서 정면 실루엣 밖으로 나가는 곳은 투명하게 자른다."""
    vf, vb = partlib.get_view(spec, "front"), partlib.get_view(spec, "back")
    yy, xx = np.mgrid[0:TILE_H, 0:TILE_W]
    xb, yb = xx * vb["ref_size"][0] / TILE_W, yy * vb["ref_size"][1] / TILE_H
    xf = vf["origin_px"][0] - (xb - vb["origin_px"][0])
    yf = vf["origin_px"][1] + (yb - vb["origin_px"][1])
    tx = np.round(xf * TILE_W / vf["ref_size"][0]).astype(int)
    ty = np.round(yf * TILE_H / vf["ref_size"][1]).astype(int)
    ok = (tx >= 0) & (tx < TILE_W) & (ty >= 0) & (ty < TILE_H)
    keep = np.zeros((TILE_H, TILE_W), bool)
    keep[ok] = tiles["front"][..., 3][ty[ok], tx[ok]] > 127
    tiles["back"][..., 3] = np.where(keep, tiles["back"][..., 3], 0)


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
                                           RIM_DEPTH + (1 - RIM_DEPTH) * np.sqrt(1 - (1 - s) ** 2)))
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
                obj_uvs.append((u_off + 0.5 * px / w, 1 - py / h))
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
            a = tiles["back"][..., 3] > 127
            small = np.asarray(__import__("PIL.Image", fromlist=["Image"]).fromarray(a).resize((w, h)))
            figd &= ndi.binary_dilation(small, _disk(3))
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
            return float(field[int(min(max(fy, 0), fh - 1)), int(min(max(fx, 0), fw - 1))]) + bump

        s = STEP_CLOTH
        act = _cells(figd, s)
        nj = act.shape[0]
        c_sl, c_sr = _center_in(sl, s, act.shape), _center_in(sr, s, act.shape)
        c_inner = _center_in(reg["inner"], s, act.shape)
        c_skirt = _center_in(reg["skirt"], s, act.shape)
        c_lining = _center_in(reg["lining"], s, act.shape)
        c_under = c_inner | c_skirt
        c_cape = act & _center_in(reg["cape"], s, act.shape)
        c_body = act & ~c_sl & ~c_sr
        low = (np.arange(nj)[:, None] * s + s // 2 > HEM_Y) & np.ones_like(act)
        # 케이프가 완전히 덮는 칸에는 로브를 두지 않는다(케이프 가장자리 한 칸은 겹쳐 둔다)
        hidden = ndi.binary_erosion(c_cape, np.ones((3, 3), bool))
        c_robe = c_body & ~c_under & ~c_lining & ~hidden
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
        _sheet(spec, name, grow & ~gi, s, pleat, u_off, *data["skirt"])
        _sheet(spec, name, c_cape, s, lambda px, py: base(px, py) + OFF_CAPE, u_off, *data["cape"])
        g = STEP_GEAR
        actg = _cells(figd, g)
        for key, off in (("harness", OFF_HARNESS), ("straps", OFF_STRAPS)):
            _sheet(spec, name, actg & _center_in(reg[key], g, actg.shape), g,
                   lambda px, py, off=off: base(px, py) + off, u_off, *data[key])

    objs = {}
    for n in names:
        verts, faces, uvs = data[n]
        objs[n] = partlib.new_mesh_object("outfit_" + n, verts, faces, mat, uvs)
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
