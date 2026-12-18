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
BUCKLES_FRONT = [(345, 262, 24, 28, -25), (388, 322, 24, 30, -35)]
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
    "skirt": [[(40, 650), (300, 662), (310, 905), (40, 905)]],
    "harness": [[(398, 180), (432, 180), (432, 345), (398, 345)]],          # 등 쪽 세로 띠와 장식
    "straps": [[(285, 660), (355, 660), (365, 1008), (270, 1008)],          # 가운데로 내려오는 와인색·검은 띠
               [(405, 870), (455, 870), (455, 1008), (405, 1008)]],
}

# ------------------------------------------------------------------ 형태 수치
TILE_W, TILE_H = 1024, 2048        # 아틀라스 2048x2048 의 왼쪽 절반 = 정면, 오른쪽 절반 = 뒷면
STEP_CLOTH = 18                    # 천 격자 간격(px)
STEP_GEAR = 9                      # 하네스·끈 격자 간격(px)
T_BODY, R_BODY = 0.105, 115        # 몸판 두께(반쪽, m)와 가장자리 둥글기 폭(px)
T_SLEEVE, R_SLEEVE = 0.050, 55     # 소매
UNDER_SCALE, UNDER_BACK = 0.80, 0.004   # 이너·스커트는 몸판 안쪽으로 물러난다
OFF_CAPE, OFF_HARNESS, OFF_STRAPS = 0.002, 0.0035, 0.005   # 몸판 위로 띄우는 거리(m)
PANEL_HOLE_MIN = 12                # 천 조각 안의 구멍(얼룩)으로 치는 최소 넓이(px)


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


def measure(spec, name):
    """기준 그림에서 윤곽·대표색을 잰다."""
    from scipy import ndimage as ndi
    front = name == "front"
    v = partlib.get_view(spec, name)
    ref = partlib.load_ref(spec, name)
    h, w = ref.shape[:2]
    lum = partlib.luminance(ref)
    ink = lum < partlib.INK_MAX
    fig = partlib.figure_mask(ref)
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
def paint(spec, name, ms):
    """타일(TILE_H x TILE_W x 4, uint8)을 새로 그린다."""
    w, h = ms["w"], ms["h"]
    sx, sy = TILE_W / w, TILE_H / h
    alpha = _fill_contours(ms["fig_contours"], sx, sy)
    img = np.zeros((TILE_H, TILE_W, 3))
    img[:] = COL_DARK[name]
    regions = REGION_FRONT if name == "front" else REGION_BACK
    ty = np.arange(TILE_H)[:, None] / sy
    for key, c0, c1 in DARK_ZONES[name]:
        m = _poly_mask(regions[key], TILE_W, TILE_H, sx, sy)
        ys = [y for p in regions[key] for _, y in p]
        k = np.clip((ty - min(ys)) / max(max(ys) - min(ys), 1), 0, 1)[..., None]
        grad = np.broadcast_to(np.array(c0) * (1 - k) + np.array(c1) * k, img.shape)
        img[m] = grad[m]
    if name == "front":
        from PIL import Image, ImageDraw
        pim = Image.fromarray((img * 255).astype(np.uint8))
        d = ImageDraw.Draw(pim)
        edge = tuple(int(c * 255) for c in COL_STRAP_EDGE)
        for p in regions["harness"]:
            q = [(x * sx, y * sy) for x, y in p]
            d.line(q + q[:1], fill=edge, width=4)
        for cx, cy, bw, bh, ang in BUCKLES_FRONT:
            t = np.radians(ang)
            q = [((cx + u * np.cos(t) - vv * np.sin(t)) * sx, (cy + u * np.sin(t) + vv * np.cos(t)) * sy)
                 for u, vv in ((-bw / 2, -bh / 2), (bw / 2, -bh / 2), (bw / 2, bh / 2), (-bw / 2, bh / 2))]
            d.line(q + q[:1], fill=tuple(int(c * 255) for c in COL_BUCKLE), width=5)
        img = np.asarray(pim).astype(float) / 255
    for _, cs in ms["wines"]:
        img[_fill_contours(cs[:1], sx, sy)] = COL_WINE
    # 가방 자리(채점 제외 구역, 가방은 bag 부위): 천 색으로 비워 둔다
    if name == "front":
        img[_poly_mask(BAG_PATCH, TILE_W, TILE_H, sx, sy)] = COL_CLOTH
    cloth = np.zeros((TILE_H, TILE_W), bool)
    for _, cs, col in ms["panels"]:
        m = _fill_contours(cs, sx, sy)
        img[m] = col
        cloth |= m
    yy, xx = np.mgrid[0:TILE_H, 0:TILE_W]
    for cx, cy, a, b, ang in (HIGHLIGHTS_FRONT if name == "front" else HIGHLIGHTS_BACK):
        t = np.radians(ang)
        dx, dy = xx / sx - cx, yy / sy - cy
        u, vv = dx * np.cos(t) + dy * np.sin(t), -dx * np.sin(t) + dy * np.cos(t)
        img[((u / a) ** 2 + (vv / b) ** 2 <= 1) & cloth] = COL_LIGHT
    from PIL import Image, ImageDraw
    pim = Image.fromarray(np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(pim)
    for x0, y0, x1, y1, x2, y2, wd, g in (FOLDS_FRONT if name == "front" else FOLDS_BACK):
        col = tuple(int(255 * g * c / COL_CLOTH[1]) for c in COL_CLOTH)
        d.line([(x0 * sx, y0 * sy), (x1 * sx, y1 * sy), (x2 * sx, y2 * sy)], fill=col, width=max(2, int(round(wd * 1.5))))
    img = np.asarray(pim).astype(float) / 255
    out = np.zeros((TILE_H, TILE_W, 4), np.uint8)
    out[..., :3] = np.clip(img * 255 + 0.5, 0, 255)
    out[..., 3] = alpha * 255
    # 투명한 곳의 색은 가장 가까운 불투명 색으로(경계에서 흰 테가 섞이지 않게)
    from scipy import ndimage as ndi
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
def _dome(mask, t, r):
    from scipy import ndimage as ndi
    d = np.minimum(ndi.distance_transform_edt(mask) / r, 1.0)
    return ndi.gaussian_filter(t * np.sqrt(1 - (1 - d) ** 2), 5.0)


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

    names = ["inner", "skirt", "robe", "sleeve_l", "sleeve_r", "cape", "harness", "straps"]
    data = {n: ([], [], []) for n in names}
    for name, u_off in (("front", 0.0), ("back", 0.5)):
        ms = geo[name]
        w, h, fig = ms["w"], ms["h"], ms["fig"]
        reg = {k: _poly_mask(p, w, h) if p else np.zeros((h, w), bool)
               for k, p in (REGION_FRONT if name == "front" else REGION_BACK).items()}
        figd = ndi.binary_dilation(fig, _disk(2))
        sl, sr = reg["sleeve_l"], reg["sleeve_r"]
        body = fig & ~sl & ~sr
        d_body = _dome(body, T_BODY, R_BODY)
        d_sl = _dome(fig & sl, T_SLEEVE, R_SLEEVE)
        d_sr = _dome(fig & sr, T_SLEEVE, R_SLEEVE)
        base = np.maximum(d_body, np.maximum(d_sl, d_sr))

        def at(arr):
            return lambda px, py: float(arr[min(int(py), h - 1), min(int(px), w - 1)])

        s = STEP_CLOTH
        act = _cells(figd, s)
        c_sl, c_sr = _center_in(sl, s, act.shape), _center_in(sr, s, act.shape)
        c_under = _center_in(reg["inner"] | reg["skirt"], s, act.shape)
        c_inner = _center_in(reg["inner"], s, act.shape)
        c_body = act & ~c_sl & ~c_sr
        args = (u_off,)
        _sheet(spec, name, act & c_sl, s, at(d_sl), u_off, *data["sleeve_l"])
        _sheet(spec, name, act & c_sr, s, at(d_sr), u_off, *data["sleeve_r"])
        _sheet(spec, name, c_body & ~c_under, s, at(d_body), u_off, *data["robe"])
        under = np.maximum(d_body * UNDER_SCALE - UNDER_BACK, 0.0)
        grow = ndi.binary_dilation(c_under, np.ones((3, 3), bool)) & c_body
        gi = grow & (c_inner | (~c_under & (np.arange(act.shape[0])[:, None] * s < 425)))
        _sheet(spec, name, gi, s, at(under), u_off, *data["inner"])
        _sheet(spec, name, grow & ~gi, s, at(under), u_off, *data["skirt"])
        _sheet(spec, name, act & _center_in(reg["cape"], s, act.shape), s, at(base + OFF_CAPE), u_off, *data["cape"])
        g = STEP_GEAR
        actg = _cells(figd, g)
        for key, off in (("harness", OFF_HARNESS), ("straps", OFF_STRAPS)):
            _sheet(spec, name, actg & _center_in(reg[key], g, actg.shape), g, at(base + off), u_off, *data[key])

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
