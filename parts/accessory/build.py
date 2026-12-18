"""장신구 모음(accessory) 제작 코드.

만드는 방법 (RULES 6번 범위 안)
- 항목마다 기준 그림에서 **바깥 윤곽 1개(구멍 포함)** 만 딴다. 이 윤곽이 텍스처의 투명 경계(0.5 자르기)가 되고,
  같은 윤곽을 조금 넓혀 단순화한 다각형이 두께 있는 판(앞·뒤·옆면)이 된다.
- 항목 안에서 뚜렷이 구분되는 면(굵은 먹 덩어리, 밝은 날)은 **항목당 4개까지만** 윤곽을 딴다(INNER_FACE_MAX).
- 안쪽 그림은 전부 수치로 새로 그린다:
  · 먹선 = 윤곽에서 안쪽으로 ow px 까지(빛 쪽 가장자리는 가늘고 그늘 쪽은 굵다),
  · 금속 면 명암 = 가장자리 방향과 빛 방향(LIGHT_DIR)의 내적으로 hi ↔ shade 사이를 칠한다,
  · 등줄(ridge) = 윤곽의 가운데 축,  · 테두리선(inset) = 윤곽에서 d px 들여 그은 선,
  · 손으로 적은 다각형·선·타원(POLYS, LINES, ELLIPSES, RECTS).
- 기준 그림의 픽셀은 텍스처에 들어가지 않는다. 색은 항목별 대표색(중앙값) 여섯 가지만 잰다.

물체: accessory_<이름> 10개. 원점 = 매달리는 위쪽 끝(윤곽의 맨 위 점, 나비 리본은 매듭 꼭대기). 쉐이프키·웨이트 없음(rigid).
입체: 두께 있는 판 + 앞 면에 얹은 볼록한 덩어리(BUMPS: 받침·매듭·메달 앞면·태그·날 등줄).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tools"))
import numpy as np  # noqa: E402
import partlib  # noqa: E402

PART = "accessory"

# ------------------------------------------------------------------ 형태 상수
FINE_EPS_PX = 0.6         # 텍스처 투명 경계로 쓰는 윤곽의 단순화 오차
FINE_EDGE_MAX = 0.93      # 텍스처 윤곽은 이보다 어두운 곳까지만(흐린 가장자리 번짐 1~2px 을 빼려고 figure_mask 보다 조인다)
FINE_SMOOTH_PX = 1.5      # 윤곽을 따기 전에 가장자리 잡티를 다듬는 정도(가우스 시그마)
FINE_HOLE_MIN_PX = 30     # 이 넓이 이상의 구멍은 모두 투명으로 뚫는다
GEO_MARGIN_PX = 2         # 판 다각형은 윤곽보다 이만큼 넓게(투명 경계가 다각형 안에 들어오게)
OUTER_EPS_PX = 4.2        # 판 다각형 단순화 오차
HOLE_EPS_PX = 3.5
GEO_HOLE_MIN_PX = 600     # 이 넓이 이상의 구멍은 판에도 실제로 뚫어 안쪽 벽을 만든다
INNER_FACE_MAX = 4        # 항목당 안쪽 면 윤곽 개수 상한 (RULES 6번)
INNER_OPEN_PX = {"ink": 2, "mid": 2, "light": 2}   # 이보다 가는 것은 면이 아니라 선으로 보고 뽑지 않는다
INNER_MIN_AREA_PX = 120
INNER_EPS_PX = 1.2
RIDGE_GRAD_MAX = 0.55     # 가운데 축 판정(가장자리까지 거리의 기울기가 이보다 작으면 축)
EDGE_SHRINK_PX = 0.5      # 0.93 에서 딴 윤곽은 흐린 가장자리만큼 넓다. 텍스처 윤곽을 이만큼 안으로 들인다
OW_SCALE = 1.05          # 먹선 굵기 표(ow)에 곱하는 값. 렌더가 가장자리 먹선을 0.5px 쯤 회색으로 풀어서 그만큼 굵게 한다
ALPHA_RAMP_PX = 1.5       # 알파가 0 → 1 로 바뀌는 폭의 절반(px). 경계(0.5)는 윤곽 그대로다
TEX_SS = 2                # 텍스처를 2배로 그렸다가 줄여 가장자리를 매끈하게

# 빛 방향: 기준 그림에서 "가장자리가 왼쪽·위에 있는 면"이 밝고(밝기 0.72) "오른쪽·아래에 있는 면"이 어둡다(0.55).
# 가장자리에서 안쪽을 향하는 방향과 이 벡터의 내적이 +1 이면 밝은 면, -1 이면 그늘 면 (픽셀 좌표, y 아래)
LIGHT_DIR = (0.7071, 0.7071)
EMBOSS_STEP = 0.25        # 밝은 면/그늘 면 경계가 풀리는 폭(lit 0~1 기준). 1 이면 2회차의 부드러운 그라데이션
EMBOSS_FADE_PX = 3.0      # 면 명암이 바탕색으로 풀리는 폭

# 항목별 설정
#  thick   : 판 두께(m)
#  base    : mid = 금속 회색 바탕 / dark = 어두운 바탕(천, 검은 태그)
#  ow      : 바깥 먹선 굵기(px) (밝은 쪽 가장자리, 그늘 쪽 가장자리). 기준 그림의 가장자리 밝기 단면에서 잰 값
#  emboss  : 금속 면 명암을 넣는 깊이(px, 가장자리에서). None 이면 넣지 않는다
#  inset   : [(윤곽에서 들인 거리 px, 굵기 px, 색)]  금속 테의 안쪽 모서리선
#  ridge   : (최소 반폭 px, 최대 반폭 px, 굵기 px, 색)  날·살의 가운데 등줄
#  inner   : 안쪽 면 종류별 몫(없으면 넓이순 4개)
#  hole_min: 이 밝기 이상인 안쪽 흰 곳을 구멍으로 본다(금속 틀 안의 흰 곳은 0.94~0.97 이라 0.93, 흰 하이라이트가 있는 항목은 0.975)
#  shrink  : 텍스처 윤곽을 안으로 들이는 양(px). 없으면 EDGE_SHRINK_PX. 가늘고 긴 항목은 렌더에서 둘레가 0.5px 씩 부풀어 넓이가 4% 늘기에 1.0
#  cut     : 기준 그림 테두리에서 잘린 변(r 오른쪽, b 아래). 그 변에는 먹선을 긋지 않는다
ITEMS = {
    "cross":       {"thick": 0.0020, "base": "mid", "ow": (3.8, 5.6), "emboss": 40, "inset": [],
                    "ridge": (9, 40, 3.0, "ink"), "hole_min": 0.93},
    "earring":     {"thick": 0.0016, "base": "mid", "ow": (2.8, 4.0), "emboss": 30, "inset": [],
                    "ridge": None, "hole_min": 0.88, "cut": "r"},
    "bow":         {"thick": 0.0022, "base": "dark", "ow": (3.4, 4.4), "emboss": None, "inset": [], "ridge": None,
                    "hole_min": 0.975, "inner": {}},
    "ribbon":      {"thick": 0.0018, "base": "dark", "ow": (3.0, 3.8), "emboss": None, "inset": [], "ridge": None,
                    "hole_min": 0.975},
    "medal":       {"thick": 0.0020, "base": "mid", "ow": (4.0, 3.2), "emboss": None, "inset": [], "ridge": None,
                    "hole_min": 0.975, "cut": "r", "inner": {}},
    "cross_small": {"thick": 0.0016, "base": "mid", "ow": (3.0, 3.8), "emboss": 30, "inset": [],
                    "ridge": (6, 30, 1.6, "ink"), "hole_min": 0.93},
    "charm_a":     {"thick": 0.0014, "base": "mid", "ow": (3.4, 4.2), "emboss": 7, "inset": [(6.5, 1.6, "ink")],
                    "ridge": None, "hole_min": 0.975, "cut": "r"},
    "charm_b":     {"thick": 0.0014, "base": "mid", "ow": (2.8, 3.4), "emboss": 7, "inset": [(6.5, 1.6, "ink")],
                    "ridge": None, "hole_min": 0.93},
    "chain_tag":   {"thick": 0.0016, "base": "dark", "ow": (2.8, 3.4), "emboss": None, "inset": [],
                    "ridge": None, "hole_min": 0.93, "inner": {"light": 4}, "shrink": 1.0},
    "dagger":      {"thick": 0.0030, "base": "mid", "ow": (2.6, 3.4), "emboss": 12, "inset": [],
                    "ridge": (3.5, 30, 1.6, "shade"), "hole_min": 0.975, "inner": {"light": 1, "ink": 3}, "shrink": 1.0},
}
# 물체 원점(매달리는 위쪽 끝)을 윤곽 맨 위 점이 아닌 곳에 두는 항목 (기준 그림 픽셀)
ORIGIN_PX = {"bow": (764, 31)}        # 나비 리본은 왼쪽 고리 꼭대기가 아니라 매듭 꼭대기에서 매달린다

# ------------------------------------------------------------------ 손으로 적은 안쪽 무늬 (기준 그림 픽셀 좌표)
# 기준 그림에서 눈으로 읽어 적은 뒤, 먹선·먹 다각형은 ±5px 안에서 가장 어두운 자리로(밝은 선은 가장 밝은 자리로) 한 번 옮긴 값이다.
# 고칠 때는 숫자를 직접 바꾸면 된다(빌드 때 기준 그림을 다시 읽어 옮기지 않는다).
# 색 이름: "ink" 먹선 / "shade" 그늘 / "dim" 바탕과 그늘의 중간 / "mid" 중간 회색 / "hi" 밝은 금속 / "light" 가장 밝은 면 / "base" 바탕 / "hole" 뚫린 곳
# 다각형: (색, [(x, y), ...])
# 선: (x0, y0, x1, y1, 굵기px, 색)
# 타원: (cx, cy, rx, ry, 테두리 굵기px(0 이면 채움), 색)
CROSS_C = (217, 244)      # 큰 십자의 중심(보석)
MEDAL_C = (1118, 111)     # 메달 원의 중심
MEDAL_STAR = (1112, 112)  # 별 문양의 중심
TAG_SYM = (1687, 634)     # 체인 태그 문양의 중심
POLYS = {
    "cross": [
        ("ink", [(98, 123), (109, 109), (127, 137), (114, 146)]),                       # 왼쪽 위 검은 마개
        ("hi", [(130, 137), (170, 128), (176, 140), (142, 153)]),                        # 왼쪽 위 살을 감은 띠: 위 가닥(밝다)
        ("shade", [(112, 152), (128, 146), (141, 160), (126, 186), (108, 190), (105, 170)]),   # 띠: 아래 가닥(그늘)
        ("shade", [(251, 224), (256, 244), (251, 264), (236, 278), (217, 283), (197, 278),
                   (198, 268), (214, 272), (229, 268), (241, 256), (245, 241), (241, 225)]),   # 가운데 받침의 오른쪽 아래 그늘 초승달
        ("ink", [(100, 120), (108, 116), (118, 144), (110, 146)]),                       # 띠의 접힌 그늘
        ("ink", [(181, 128), (197, 125), (197, 144), (184, 144)]),                       # 고리가 위 날 뒤로 들어가는 곳의 그늘
        ("ink", [(203, 236), (214, 231), (226, 236), (229, 248), (224, 260), (212, 263), (202, 257), (200, 246)]),   # 가운데 보석 틀(둥근 모서리 네모)
        ("hi", [(206, 240), (214, 236), (223, 240), (225, 249), (220, 257), (212, 259), (206, 253)]),                # 보석 속(겹테의 밝은 쪽)
        ("light", [(209, 243), (214, 240), (220, 243), (221, 249), (217, 254), (212, 255), (209, 251)]),             # 보석의 가장 밝은 속
    ],
    "earring": [
        ("shade", [(570, 26), (583, 26), (584, 96), (569, 96)]),                         # 위 걸이 대
        ("ink", [(569, 96), (587, 96), (586, 124), (570, 124)]),                         # 걸이와 고리를 잇는 검은 마디
        ("ink", [(598, 323), (638, 289), (638, 305), (606, 335)]),                       # 틀 오른쪽 아래 변의 그늘
        ("ink", [(466, 264), (471, 260), (556, 334), (552, 339)]),                       # 틀 왼쪽 아래 변의 겹테(안쪽 어두운 띠)
        ("light", [(570, 253), (577, 238), (584, 253), (577, 270)]),                     # 가운데 네 꼭지 별의 밝은 속
    ],
    "bow": [
        ("hole", [(766, 101), (770, 101), (773, 150), (772, 200), (769, 200), (767, 150)]),   # 두 끈 사이 틈
        ("hole", [(724, 478), (724, 464), (776, 380), (794, 380), (794, 478)]),               # 왼 끈의 비스듬한 끝 아래(막대가 비치는 곳)는 리본이 아니다
        ("hi", [(819, 242), (829, 262), (839, 300), (849, 340), (852, 368), (826, 332), (812, 300), (815, 266)]),         # 오른 끈의 분홍빛 하이라이트
        ("light", [(821, 256), (829, 270), (838, 304), (843, 330), (828, 312), (819, 290)]),                              # 하이라이트의 흰 속
        ("hi", [(826, 332), (852, 368), (856, 400), (836, 352)]),                        # 하이라이트 아래 분홍 번짐
        ("shade", [(700, 150), (722, 105), (730, 100), (727, 150), (705, 190), (682, 182)]),   # 왼 고리 아래로 늘어진 조각(그늘 면)
        ("shade", [(751, 66), (775, 66), (772, 100), (753, 100)]),                       # 매듭 바로 아래 겹침 그늘
        ("dim", [(776, 64), (790, 61), (812, 150), (800, 152)]),                         # 오른 끈 안쪽 가닥(한 단 어두운 면)
        ("dim", [(735, 58), (748, 62), (700, 118), (690, 110)]),                         # 왼 고리 안쪽(매듭으로 모이는 그늘)
        ("light", [(713, 112), (718, 116), (712, 134), (708, 128)]),                     # 왼 고리 밑의 작은 빛
        ("light", [(803, 104), (808, 104), (820, 122), (811, 122)]),                     # 오른 고리 밑의 작은 빛
    ],
    "ribbon": [
        ("dim", [(937, 150), (947, 150), (949, 235), (936, 235)]),                       # 가운데 끈의 그늘 면
        ("dim", [(948, 45), (958, 60), (950, 100), (944, 98), (950, 62)]),               # 고리의 뒤 가닥(앞 가닥 뒤로 들어가는 면)
        ("ink", [(938, 130), (950, 130), (948, 146), (940, 146)]),                       # 매듭 아래 그늘
    ],
    "medal": [
        ("hi", [(1108, 50), (1124, 100), (1170, 115), (1124, 124), (1114, 158), (1101, 124), (1052, 117), (1099, 104)]),  # 네 꼭지 별
        ("dim", [(MEDAL_STAR[0], MEDAL_STAR[1]), (1108, 50), (1124, 100)]),            # 별의 그늘 반쪽: 위 날의 오른쪽
        ("dim", [(MEDAL_STAR[0], MEDAL_STAR[1]), (1170, 115), (1124, 124)]),           # 오른 날의 아래쪽
        ("dim", [(MEDAL_STAR[0], MEDAL_STAR[1]), (1124, 124), (1114, 158)]),           # 아래 날의 오른쪽
        ("dim", [(MEDAL_STAR[0], MEDAL_STAR[1]), (1052, 117), (1101, 124)]),           # 왼 날의 아래쪽
    ],
    "cross_small": [
        ("ink", [(1293, 101), (1308, 118), (1295, 139), (1279, 119)]),                   # 가운데 보석 틀
        ("light", [(1293, 108), (1302, 118), (1294, 131), (1285, 119)]),                 # 보석 속
    ],
    "charm_a": [
        ("ink", [(1431, 194), (1447, 191), (1448, 213), (1439, 213)]),                   # 고리 옆 검은 잎
        ("ink", [(1459, 292), (1465, 300), (1471, 292), (1466, 320)]),                   # 태그의 Y 무늬
    ],
    "charm_b": [],
    "chain_tag": [
        ("hole", [(1678, 262), (1683, 268), (1684, 344), (1677, 344), (1675, 300)]),     # 가는 막대와 줄 사이 틈
        ("ink", [(1671, 81), (1685, 81), (1687, 104), (1669, 104)]),                     # 위 두 고리를 잇는 검은 마디
        ("ink", [(1671, 171), (1680, 171), (1682, 199), (1676, 235), (1671, 199)]),      # 긴 고리 안의 검은 속
        # 태그 문양: 가운데 점(TAG_SYM 둘레)에서 퍼지는 끝이 뾰족한 꽃잎 5장과 줄기 머리
        ("hi", [(1687, 598), (1691, 612), (1690, 622), (1681, 622), (1684, 610)]),       # 위 꽃잎
        ("hi", [(1668, 612), (1672, 620), (1678, 630), (1680, 637), (1670, 634), (1669, 624)]),   # 왼쪽 위
        ("hi", [(1704, 606), (1707, 613), (1704, 620), (1702, 613)]),                    # 오른쪽 위(작은 잎)
        ("hi", [(1697, 626), (1705, 625), (1707, 633), (1700, 637), (1694, 640), (1690, 638)]),   # 오른쪽 위(큰 잎)
        ("hi", [(1676, 640), (1680, 646), (1671, 662), (1667, 658), (1668, 646)]),       # 왼쪽 아래
        ("hi", [(1696, 643), (1702, 645), (1708, 662), (1706, 672), (1702, 668), (1699, 655)]),   # 오른쪽 아래
        ("hi", [(1686, 643), (1690, 650), (1689, 664), (1685, 664), (1683, 650)]),       # 줄기 머리
    ],
    "dagger": [
        ("ink", [(1784, 230), (1804, 263), (1825, 230), (1817, 227), (1804, 249), (1792, 227)]),   # 날밑의 V
        ("ink", [(1796, 27), (1816, 27), (1819, 55), (1794, 55)]),                       # 자루 끝 마개
        ("light", [(1806, 55), (1814, 64), (1806, 73), (1798, 64)]),                     # 자루 위 보석
        ("light", [(1775, 103), (1781, 106), (1785, 128), (1780, 128)]),                 # 왼쪽 가지의 흰 빛
        ("ink", [(1790, 140), (1822, 140), (1818, 150), (1810, 156), (1800, 156), (1793, 150)]),   # 손잡이 가운데 검은 띠(눈 모양 구멍 아래)
        ("ink", [(1776, 182), (1788, 178), (1790, 210), (1778, 210)]),                   # 손잡이 왼쪽 혹
    ],
}
LINES = {
    "cross": [    # 대각 살 4개의 홈, 날의 그늘 쪽 줄, 아래 날 뿌리의 홈
        (70, 273, 112, 281, 6.0, "ink"), (313, 273, 330, 279, 8.0, "ink"),
        (212, 345, 215, 398, 6.0, "ink"), (203, 405, 216, 486, 4.0, "ink"),
        (200, 351, 199, 373, 6.0, "ink"), (183, 405, 200, 396, 5.0, "ink"),
        (234, 361, 235, 368, 6.0, "ink"), (251, 406, 259, 406, 4.0, "ink"),
        (264, 214, 281, 197, 6.0, "ink"),
        (147, 165, 191, 223, 3.0, "ink"), (238, 217, 287, 168, 3.0, "ink"),
        (128, 148, 150, 152, 4.0, "ink"), (118, 158, 138, 166, 2.6, "ink"),             # 띠 두 가닥 사이의 먹선과 매듭
        (192, 270, 148, 330, 3.0, "shade"), (243, 272, 292, 335, 3.0, "shade"),
    ],
    "earring": [(568, 151, 569, 193, 6.0, "ink")],                                    # 틀 꼭대기 장식의 그늘 쪽
    "bow": [      # 매듭에서 퍼지는 굵은 주름(매듭 쪽이 굵다)
        (751, 45, 719, 62, 7.0, "ink"), (719, 61, 701, 79, 4.0, "ink"),                  # 왼 고리 위 주름
        (752, 61, 727, 95, 5.0, "ink"), (731, 97, 697, 187, 4.0, "ink"),               # 왼 고리와 아래 조각의 경계
        (747, 61, 733, 145, 5.0, "ink"), (733, 145, 730, 210, 4.0, "ink"),               # 왼 끈의 왼쪽 변
        (754, 65, 755, 154, 4.0, "ink"), (751, 148, 753, 173, 6.0, "ink"),               # 가는 주름과 그 끝의 방울
        (772, 63, 772, 97, 6.0, "ink"),
        (775, 61, 788, 155, 4.0, "ink"), (784, 67, 805, 150, 3.0, "ink"), (785, 58, 801, 75, 5.0, "ink"),
        (792, 103, 810, 131, 5.0, "ink"), (817, 131, 835, 126, 5.0, "ink"), (835, 123, 847, 113, 4.0, "ink"),   # 오른 고리 아래 변
        (755, 212, 756, 232, 3.0, "shade"),
        (801, 207, 816, 184, 3.0, "ink"), (790, 246, 815, 216, 1.6, "shade"), (795, 263, 812, 239, 1.6, "shade"),
    ],
    "ribbon": [   # 고리와 세 갈래 끈의 주름
        (951, 53, 941, 97, 4.0, "ink"), (930, 43, 946, 44, 2.6, "ink"), (932, 136, 920, 184, 2.6, "ink"),
        (938, 127, 938, 200, 3.0, "ink"), (946, 129, 965, 183, 3.0, "ink"), (967, 147, 990, 172, 2.6, "ink"),
    ],
    "medal": [    # 네 꼭지 별의 변(그늘 쪽인 왼쪽·아래 변이 굵다), 사이의 가시, 양옆 가시
        (1108, 50, 1101, 100, 3.6, "ink"), (1108, 50, 1123, 100, 2.4, "ink"), (1113, 62, 1110, 95, 2.0, "ink"),
        (1124, 100, 1170, 114, 2.0, "ink"), (1124, 124, 1170, 117, 2.4, "ink"),
        (1101, 124, 1106, 158, 4.6, "ink"), (1124, 124, 1119, 158, 3.6, "ink"),
        (1052, 117, 1098, 110, 2.4, "ink"), (1052, 118, 1101, 124, 2.4, "ink"),
        (1098, 104, 1080, 92, 2.4, "ink"), (1092, 110, 1080, 92, 2.0, "ink"),
        (1127, 100, 1143, 85, 2.4, "ink"), (1137, 108, 1143, 85, 2.0, "ink"),
        (1094, 126, 1069, 152, 2.4, "ink"), (1080, 136, 1072, 157, 2.4, "ink"), (1069, 152, 1072, 157, 2.4, "ink"),
        (1134, 124, 1158, 157, 2.4, "ink"), (1128, 132, 1150, 152, 2.0, "ink"),
        (1056, 92, 1070, 106, 2.0, "ink"), (1070, 106, 1068, 114, 2.0, "ink"),
        (1155, 92, 1170, 86, 2.0, "ink"), (1155, 92, 1160, 112, 2.0, "ink"),
        (1104, 171, 1120, 171, 3.0, "ink"),
    ],
    "cross_small": [   # 가운데 마름모 받침
        (1293, 94, 1316, 118, 2.4, "ink"), (1316, 118, 1295, 148, 2.4, "ink"),
        (1295, 148, 1271, 120, 2.4, "ink"), (1271, 120, 1293, 94, 2.4, "ink"),
    ],
    "charm_a": [  # 태그의 줄기와 아래 V 무늬, 밑단 선
        (1468, 302, 1467, 331, 2.0, "ink"), (1457, 340, 1466, 358, 2.6, "ink"),
        (1474, 339, 1465, 358, 2.6, "ink"), (1450, 374, 1479, 372, 2.0, "ink"),
    ],
    "charm_b": [  # 태그의 해골 모양 문양: 눈 밑 선, 날개, 세로 줄기, 밑단 선
        (1558, 262, 1557, 277, 2.0, "ink"), (1573, 262, 1573, 277, 2.0, "ink"),
        (1549, 295, 1561, 314, 2.4, "ink"), (1581, 295, 1569, 314, 2.4, "ink"),
        (1553, 301, 1561, 314, 2.0, "ink"), (1576, 302, 1569, 314, 2.0, "ink"),
        (1568, 319, 1566, 360, 2.6, "ink"), (1548, 374, 1575, 370, 2.0, "ink"),
    ],
    "chain_tag": [  # 태그 문양: 세로 줄기와 꽃잎 넷, 밑단의 옅은 띠
        (1688, 662, 1687, 692, 4.0, "hi"),                                               # 문양의 긴 줄기(꽃잎은 POLYS)
        (1654, 560, 1654, 716, 3.0, "mid"),
        (1722, 562, 1722, 740, 1.4, "mid"), (1660, 745, 1720, 745, 1.4, "mid"),   # 태그 안쪽 테(겹선)
        (1668, 489, 1675, 470, 4.0, "mid"),
    ],
    "dagger": [   # 자루 끝 마개의 띠
        (1797, 32, 1815, 32, 2.0, "mid"), (1797, 42, 1815, 42, 2.0, "mid"),
        (1797, 186, 1810, 190, 3.0, "ink"), (1793, 203, 1808, 198, 3.0, "ink"),         # 손잡이 아래 절반의 주름선
        (1798, 216, 1806, 208, 3.0, "ink"), (1803, 220, 1805, 250, 2.4, "ink"),
        (1791, 162, 1790, 230, 3.0, "ink"), (1821, 162, 1822, 230, 3.0, "ink"),         # 손잡이 양옆 변
    ],
}
ELLIPSES = {
    "cross": [(CROSS_C[0], CROSS_C[1], 41, 44, 3.0, "ink")],                          # 가운데 받침 둘레
    "earring": [(577, 137, 6, 5, 0, "ink")],                                            # 고리 안의 검은 구슬
    "bow": [(765, 48, 12, 20, 3.0, "ink"), (767, 57, 7, 9, 0, "shade"),                 # 매듭
            (752, 268, 3.5, 6, 0, "shade")],
    "ribbon": [(943, 121, 11, 9, 0, "base"), (943, 121, 11, 9, 2.6, "ink"),            # 매듭(타원 테)
               (945, 243, 5, 9, 0, "hi")],                                              # 끈 끝의 밝은 면
    "medal": [(MEDAL_C[0], MEDAL_C[1], 81, 81, 0, "ink"),                               # 겹테: 바깥 먹선(r 81~78)
              (MEDAL_C[0], MEDAL_C[1], 78, 78, 0, "dim"),                               #       한 단 어두운 바깥 테(r 78~71)
              (MEDAL_C[0], MEDAL_C[1], 71, 71, 0, "ink"),                               #       검은 원판 위에 오른쪽 아래로 치우친 바탕 원판 → 왼쪽 위가 굵은(최대 10px) 초승달
              (MEDAL_C[0] + 4, MEDAL_C[1] + 3, 66, 66, 0, "base"),
              (MEDAL_C[0], MEDAL_C[1], 62, 62, 1.6, "ink"),                             # 안쪽 판의 둘레
              (MEDAL_STAR[0], MEDAL_STAR[1], 27, 27, 1.6, "shade"),
              (1113, 33, 7.5, 7.5, 0, "ink"), (1113, 33, 5, 5, 0, "hi"),               # 위 못
              (1112, 160, 7, 7, 0, "ink"), (1112, 160, 4.5, 4.5, 0, "hi"),
              (1112, 188, 8, 8, 0, "ink"), (1112, 188, 5.5, 5.5, 0, "mid")],
    "cross_small": [],
    "charm_a": [(1465, 249, 12, 13, 2.4, "ink"), (1465, 249, 6, 8, 1.8, "ink"),       # 태그의 겹고리
                (1465, 277, 3, 5, 0, "ink")],
    "charm_b": [(1557, 251, 5, 4, 0, "ink"), (1575, 251, 5, 4, 0, "ink"),              # 문양의 두 눈
                (1565, 277, 3, 6, 0, "ink"), (1565, 330, 3.5, 4, 0, "ink"), (1565, 345, 3.5, 5, 0, "ink"),
                (1565, 207, 5, 6, 0, "ink"), (1565, 222, 5, 5, 0, "ink"),              # 태그 위 이음 고리의 검은 속
                (1532, 278, 6, 7, 0, "ink"), (1600, 278, 6, 7, 0, "ink")],             # 태그 양옆 못
    "chain_tag": [(1671, 378, 11, 24, 3.0, "ink"), (1691, 388, 11, 26, 3.0, "ink"), (1681, 362, 8, 10, 3.0, "ink"),  # 검은 고리 뭉치
                  (TAG_SYM[0], 561, 10, 20, 0, "ink"), (TAG_SYM[0], 564, 5, 13, 0, "hi"),     # 태그 물림쇠
                  (1668, 683, 2.5, 4, 0, "hi"), (TAG_SYM[0], 722, 3, 5, 0, "hi"), (1687, 692, 3, 4, 0, "hi"),
                  (1685, 632, 5, 5, 0, "base")],                                        # 문양 가운데 점(어둡다)
    "dagger": [(1791, 130, 4, 6, 0, "light"), (1820, 130, 4, 6, 0, "light"),           # 자루 양옆 구슬
               (1805, 130, 8, 16, 3.0, "ink"),                                          # 눈 모양 보석 구멍 둘레의 먹 테
               (1832, 177, 5, 7, 0, "ink")],                                            # 손잡이 오른쪽 혹
}
# 판(입체)에서도 실제로 잘라 낼 'hole' 다각형: 항목 → POLYS 안의 순번
GEO_CUT = {"bow": [1]}
# 넓은 면 채움(윤곽 안에서만 칠해진다): (x0, y0, x1, y1, 색)
RECTS = {
    "chain_tag": [(1637, 20, 1735, 240, "mid"), (1637, 240, 1735, 348, "hi")],        # 위쪽 회색 고리 둘, 그 아래 밝은 가는 막대 (그 아래는 검은 바탕)
    "dagger": [(1765, 20, 1845, 236, "shade"), (1765, 236, 1845, 574, "light")],      # 어두운 손잡이, 그 아래 밝은 칼날
}
# 옆면(두께) 색을 담아 두는 텍스처 구석 자리(그림의 빈 곳). 항목 순서대로 한 칸씩
SWATCH_Y_PX = 740
SWATCH_X0_PX = 60
SWATCH_STEP_PX = 40
SWATCH_HALF_PX = 14
# 입체: 뒤 모서리 깎기와 앞 면의 볼록한 덩어리
BACK_OW_PX = 3.5          # 뒤 면 타일의 바깥 먹선 굵기(px)
BACK_CHAMFER_PX = 0.0     # 뒤 면을 안으로 들여 옆면을 비스듬히 깎는 양(px). 0 = 끔: 깎으면 앞 면의 투명 여백 너머로 비스듬한 옆면이 비쳐 정면 윤곽에 회색 테가 생긴다
BUMP_LIFT_M = 0.0003      # 덩어리 테두리를 앞 면에서 띄우는 거리(겹침 깜빡임 방지)
BUMP_PROFILE = [(1.0, 0.0), (0.6, 0.7)]   # 돔 단면: (반지름 비율, 높이 비율), 꼭대기는 (0, 1)
# 항목별 볼록한 덩어리: (중심 x, y px, 반지름 x, y px, 높이 m, 둘레 분할)
BUMPS = {
    "cross":       [(CROSS_C[0], CROSS_C[1], 34, 36, 0.0025, 8),                 # 가운데 받침과 보석
                    (217, 115, 20, 95, 0.0012, 6), (217, 400, 22, 135, 0.0012, 6),  # 위·아래 날의 등줄
                    (110, 246, 95, 20, 0.0012, 6), (325, 246, 90, 20, 0.0012, 6)],  # 왼·오른 날의 등줄
    "earring":     [(577, 428, 12, 28, 0.0015, 6)],                              # 아래 물방울 장식
    "bow":         [(762, 46, 14, 18, 0.0025, 8),                                # 매듭
                    (712, 105, 44, 70, 0.0018, 6), (815, 95, 44, 60, 0.0018, 6)],   # 두 고리
    "ribbon":      [(943, 120, 11, 9, 0.0015, 6)],                               # 매듭
    "medal":       [(MEDAL_C[0], MEDAL_C[1], 86, 86, 0.0025, 12)],               # 메달 앞면 전체가 볼록
    "cross_small": [(1293, 119, 20, 24, 0.0018, 6)],                             # 가운데 받침
    "charm_a":     [(1466, 305, 24, 70, 0.0010, 6)],                             # 태그
    "charm_b":     [(1565, 305, 28, 70, 0.0010, 6)],                             # 태그
    "chain_tag":   [(1686, 650, 34, 100, 0.0012, 6)],                            # 태그
    "dagger":      [(1806, 130, 22, 55, 0.0015, 6), (1806, 400, 10, 165, 0.0010, 6)],   # 손잡이, 칼날 등줄
}
MEASURE_PAD_PX = 8        # 항목 자리 둘레로 이만큼 넉넉히 잘라서 잰다


# ------------------------------------------------------------------ 재기
def _measure(spec, only=None):
    """기준 그림에서 항목별 윤곽·구멍·안쪽 면·대표색을 잰다(형태와 대표색만, 픽셀은 가져오지 않는다)."""
    from scipy import ndimage as ndi
    ref_all = partlib.load_ref(spec)
    fig_all = partlib.figure_mask(ref_all)
    H, W = fig_all.shape
    st = ndi.generate_binary_structure(2, 1)
    out = {}
    for it in spec["items"]:
        name = it["name"]
        if only and name not in only:
            continue
        cfg = ITEMS[name]
        x0, y0, x1, y1 = it["rect_px"]
        cx0, cy0 = max(0, x0 - MEASURE_PAD_PX), max(0, y0 - MEASURE_PAD_PX)
        cx1, cy1 = min(W, x1 + MEASURE_PAD_PX), min(H, y1 + MEASURE_PAD_PX)
        off = np.array([cx0, cy0], float)
        ref = ref_all[cy0:cy1, cx0:cx1]
        mn = ref.min(-1)
        raw = mn < 0.975
        ink, mid, light = partlib.class_masks(ref)
        lum = partlib.luminance(ref)
        m = np.zeros(raw.shape, bool)
        m[y0 - cy0:y1 - cy0, x0 - cx0:x1 - cx0] = fig_all[y0:y1, x0:x1]
        lab, n = ndi.label(m)
        if n > 1:
            sizes = ndi.sum(m, lab, range(1, n + 1))
            m = lab == (1 + int(np.argmax(sizes)))
        smooth = lambda k: ndi.gaussian_filter(k.astype(float), FINE_SMOOTH_PX) > 0.5
        tight = ndi.binary_fill_holes((mn < FINE_EDGE_MAX) & m)
        fine_outer = partlib.contours_of(smooth(tight), 40, FINE_EPS_PX)[0] + off
        # 판 다각형: 손으로 적은 'hole' 다각형 가운데 GEO_CUT 에 든 것은 판에서도 실제로 잘라 낸다(투명으로만 깎으면 비스듬히 볼 때 판 옆면이 비친다)
        mg = m.copy()
        if name in GEO_CUT:
            from PIL import Image, ImageDraw
            cutm = Image.new("L", (m.shape[1], m.shape[0]), 0)
            for pi in GEO_CUT[name]:
                ImageDraw.Draw(cutm).polygon([(x - cx0, y - cy0) for x, y in POLYS[name][pi][1]], fill=255)
            mg &= ~ndi.binary_dilation(np.asarray(cutm) > 0, iterations=GEO_MARGIN_PX + 1)
            gl, gn_ = ndi.label(mg)
            if gn_ > 1:
                mg = gl == (1 + int(np.argmax(ndi.sum(mg, gl, range(1, gn_ + 1)))))
        geo_outer = partlib.contours_of(ndi.binary_dilation(mg, iterations=GEO_MARGIN_PX), 40, OUTER_EPS_PX)[0] + off
        # 구멍: 전부 투명으로 뚫고, 큰 것만 판에도 뚫는다
        hl, hn = ndi.label(m & (mn >= cfg["hole_min"]) & ndi.binary_erosion(tight, iterations=2))
        hareas = ndi.sum(np.ones_like(hl), hl, range(1, hn + 1)) if hn else []
        fine_holes, geo_holes = [], []
        for i in range(1, hn + 1):
            a = int(hareas[i - 1])
            if a < FINE_HOLE_MIN_PX:
                continue
            hm = hl == i
            cs = partlib.contours_of(smooth(hm), 4, FINE_EPS_PX)
            if cs:
                fine_holes.append(cs[0] + off)
            if a >= GEO_HOLE_MIN_PX:
                he = ndi.binary_erosion(hm, iterations=GEO_MARGIN_PX)
                cs = partlib.contours_of(he, 60, HOLE_EPS_PX)
                if cs:
                    geo_holes.append(cs[0] + off)
        solid = m & raw

        def med(mask, fallback):
            p = ref[mask]
            return tuple(np.median(p, 0)) if len(p) > 30 else fallback

        def band(mask, lo, hi_):
            """mask 안에서 밝기 순위 lo~hi_ 퍼센트 구간"""
            if mask.sum() < 60:
                return mask
            a, b = np.percentile(lum[mask], [lo, hi_])
            return mask & (lum >= a) & (lum <= b)
        mids = solid & mid
        if cfg["base"] == "mid":
            base = med(mids, (0.72, 0.67, 0.65))
            line = med(solid & ink, (0.15, 0.12, 0.12))
            shade = med(band(mids, 0, 30), base)
            hi = med(band(mids, 70, 100), base)
        else:
            dark = solid & ink
            base = med(band(dark, 35, 92), (0.4, 0.22, 0.28))      # 가장 어두운 먹선 구간을 뺀 대표색
            line = med(band(dark, 0, 12), (0.1, 0.05, 0.06))
            shade = med(band(dark, 15, 35), base)
            hi = med(band(mids, 50, 100), base)
        lite = med(solid & light, (0.95, 0.94, 0.94))
        # 안쪽 면(항목당 4개까지): 바탕과 다른 밝기의 굵은 덩어리만
        inner_zone = ndi.binary_erosion(m, iterations=int(round(cfg["ow"][1])) + 1)
        cands = []
        for cname, cm in {"ink": ink, "mid": mid, "light": light & raw}.items():
            if (cfg["base"] == "mid" and cname == "mid") or (cfg["base"] == "dark" and cname == "ink"):
                continue
            quota = cfg["inner"].get(cname, 0) if "inner" in cfg else INNER_FACE_MAX
            if quota == 0:
                continue
            c = ndi.binary_opening(cm & inner_zone, st, iterations=INNER_OPEN_PX[cname])
            cl, cn = ndi.label(c)
            if cn == 0:
                continue
            areas = ndi.sum(c, cl, range(1, cn + 1))
            for i in np.argsort(-areas)[:quota]:
                if areas[i] >= INNER_MIN_AREA_PX:
                    cands.append((int(areas[i]), cname, cl, int(i) + 1))
        if "inner" not in cfg:
            cands.sort(key=lambda t: -t[0])
        inner = []
        for a, cname, cl, i in cands[:INNER_FACE_MAX]:
            cmk = cl == i
            inner.append({"pts": partlib.contours_of(cmk, 10, INNER_EPS_PX)[0] + off, "color": tuple(np.median(ref[cmk], 0)),
                          "class": cname, "area": a})
        if name in ORIGIN_PX:
            origin = ORIGIN_PX[name]
        else:
            top_y = fine_outer[:, 1].min()
            origin = (float(fine_outer[fine_outer[:, 1] <= top_y + 2.0][:, 0].mean()), float(top_y))
        out[name] = {"outer": geo_outer, "geo_holes": geo_holes, "fine_outer": fine_outer, "fine_holes": fine_holes,
                     "inner": inner,
                     "colors": {"base": base, "ink": line, "shade": shade, "light": lite, "hi": hi,
                                "mid": med(mids, base)},
                     "origin_px": (float(origin[0]), float(origin[1]))}
    return out


# ------------------------------------------------------------------ 텍스처 그리기
def _c255(c, a=255):
    return tuple(int(round(float(v) * 255)) for v in c[:3]) + (a,)


def _paint(spec, meas):
    from PIL import Image, ImageDraw
    from scipy import ndimage as ndi
    w, h = spec["ref_size"]
    S = TEX_SS
    rgb = np.full((h * S, w * S, 3), 255, np.uint8)
    alpha = np.zeros((h * S, w * S), np.uint8)
    back_rgb = np.full((h * S, w * S, 3), 255, np.uint8)     # 뒤 면 타일: 무늬 없이 바탕색 + 바깥 먹선만
    PAD = 10
    for i, it in enumerate(spec["items"]):
        name = it["name"]
        if name not in meas:
            continue
        cfg, ms = ITEMS[name], meas[name]
        col = {k: _c255(v)[:3] for k, v in ms["colors"].items()}
        col["dim"] = tuple((np.asarray(col["base"]) + np.asarray(col["shade"])) // 2)      # 바탕과 그늘의 중간(한 단 어두운 면)
        x0, y0, x1, y1 = it["rect_px"]
        X0, Y0 = max(0, x0 - PAD) * S, max(0, y0 - PAD) * S
        X1, Y1 = min(w, x1 + PAD) * S, min(h, y1 + PAD) * S
        cw, ch = X1 - X0, Y1 - Y0
        P = lambda pts: [(float(x) * S + S / 2 - X0, float(y) * S + S / 2 - Y0) for x, y in pts]
        # 1) 윤곽(구멍 포함)을 칠 범위로
        mk = Image.new("L", (cw, ch), 0)
        md = ImageDraw.Draw(mk)
        md.polygon(P(ms["fine_outer"]), fill=255)
        for hp in ms["fine_holes"]:
            md.polygon(P(hp), fill=0)
        for cn, pts in POLYS[name]:
            if cn == "hole":
                md.polygon(P(pts), fill=0)
        solid = np.asarray(mk) > 0
        shrink = cfg.get("shrink", EDGE_SHRINK_PX)          # 0.93 에서 딴 윤곽은 흐린 가장자리만큼 넓다. 그만큼 안으로 들인다
        if shrink > 0:
            solid = ndi.distance_transform_edt(solid) > shrink * S
        # 그림 테두리에서 잘린 변은 가장자리로 치지 않는다(먹선·명암이 생기지 않게)
        ext = solid.copy()
        cut = cfg.get("cut", "")
        if "r" in cut:
            ext[:, int((x1 - 2) * S - X0):] = True
        if "b" in cut:
            ext[int((y1 - 2) * S - Y0):, :] = True
        edt = ndi.distance_transform_edt(ext) / S            # 가장자리까지 거리(기준 그림 픽셀 단위)
        gy, gx = np.gradient(ndi.gaussian_filter(edt, 1.0 * S))
        gn = np.hypot(gx, gy)
        facing = (gx * LIGHT_DIR[0] + gy * LIGHT_DIR[1]) / np.maximum(gn, 1e-6)   # +1 밝은 쪽 가장자리, -1 그늘 쪽
        lit = np.clip((facing + 1) / 2, 0, 1) * np.clip(gn * S / 0.5, 0, 1) + 0.5 * (1 - np.clip(gn * S / 0.5, 0, 1))
        im = Image.new("RGB", (cw, ch), col["base"])
        d = ImageDraw.Draw(im)
        a = np.asarray(im).copy().astype(float)
        # 2) 금속 면 명암: 가장자리가 빛 쪽이면 hi, 반대면 shade, 깊이 emboss px 에서 바탕색으로 풀린다
        if cfg["emboss"]:
            # 등줄을 경계로 빛 쪽 반은 hi, 그늘 쪽 반은 shade 의 "면"으로 나눈다(경계는 EMBOSS_STEP 폭으로만 풀린다)
            lit2 = np.clip((lit - 0.5) / EMBOSS_STEP + 0.5, 0, 1)
            tone = np.asarray(col["shade"], float) + lit2[..., None] * (np.asarray(col["hi"], float) - np.asarray(col["shade"], float))
            wgt = np.clip((cfg["emboss"] - edt) / EMBOSS_FADE_PX, 0, 1)[..., None]
            a = a * (1 - wgt) + tone * wgt
        im = Image.fromarray(a.round().astype(np.uint8))
        d = ImageDraw.Draw(im)
        for rx0, ry0, rx1, ry1, cn in RECTS.get(name, []):
            d.rectangle([rx0 * S - X0, ry0 * S - Y0, rx1 * S - X0, ry1 * S - Y0], fill=col[cn])
        # 3) 안쪽 면(4개까지)
        for f in ms["inner"]:
            d.polygon(P(f["pts"]), fill=_c255(f["color"])[:3])
        a = np.asarray(im).copy()
        # 4) 등줄: 윤곽의 가운데 축
        if cfg["ridge"]:
            rmin, rmax, rt, rc = cfg["ridge"]
            # 다듬은 거리의 기울기(gn)로 판정해야 축이 토막 나지 않고 이어진다
            ridge = (gn * S < RIDGE_GRAD_MAX) & (edt >= rmin) & (edt <= rmax)
            ridge = ndi.binary_dilation(ridge, iterations=max(1, int(round(rt * S / 2)) - 1))
            a[ridge] = col[rc]
        # 5) 테두리선
        for dist, lw, cn in cfg["inset"]:
            a[np.abs(edt - dist) < lw / 2] = col[cn]
        # 6) 손으로 적은 다각형·타원·선
        im = Image.fromarray(a)
        d = ImageDraw.Draw(im)
        for cn, pts in POLYS[name]:
            if cn != "hole":
                d.polygon(P(pts), fill=col[cn])
        for cx, cy, rx, ry, lw, cn in ELLIPSES[name]:
            box = [(cx - rx) * S + S / 2 - X0, (cy - ry) * S + S / 2 - Y0, (cx + rx) * S + S / 2 - X0, (cy + ry) * S + S / 2 - Y0]
            if lw > 0:
                d.ellipse(box, outline=col[cn], width=max(1, int(round(lw * S))))
            else:
                d.ellipse(box, fill=col[cn])
        for xa, ya, xb, yb, lw, cn in LINES[name]:
            d.line(P([(xa, ya), (xb, yb)]), fill=col[cn], width=max(1, int(round(lw * S))))
        a = np.asarray(im).copy()
        # 7) 바깥 먹선(구멍 둘레 포함): 밝은 쪽 가장자리는 가늘고 그늘 쪽은 굵다. 윤곽 밖은 먹선 색으로 번지게 두고 투명 처리
        ow = (cfg["ow"][1] + (cfg["ow"][0] - cfg["ow"][1]) * lit) * OW_SCALE
        a[edt < ow] = col["ink"]
        near = ndi.binary_dilation(solid, iterations=4 * S)
        reg_rgb = rgb[Y0:Y1, X0:X1]
        reg_rgb[near] = a[near]
        # 투명 경계를 계단 없이: 알파를 0/255 로 끊지 않고 "경계까지의 부호 있는 거리"로 적는다(경계 = 0.5).
        # 재질은 여전히 0.5 에서 자르기만 한다(반투명 없음). 텍스처 보간이 경계를 픽셀보다 곱게 되살린다
        sd = (ndi.distance_transform_edt(solid) - ndi.distance_transform_edt(~solid)) / S
        av = (np.clip(0.5 + sd / (2 * ALPHA_RAMP_PX), 0, 1) * 255).astype(np.uint8)
        alpha[Y0:Y1, X0:X1] = np.maximum(alpha[Y0:Y1, X0:X1], av)
        bk = np.empty((ch, cw, 3), np.uint8)
        bk[:] = col["shade"] if cfg["base"] == "mid" else col["base"]
        bk[edt < BACK_OW_PX] = col["ink"]
        back_rgb[Y0:Y1, X0:X1][near] = bk[near]
        # 8) 옆면 색 칸
        sx = SWATCH_X0_PX + i * SWATCH_STEP_PX
        side = col["shade"] if cfg["base"] == "mid" else col["ink"]
        rgb[(SWATCH_Y_PX - SWATCH_HALF_PX) * S:(SWATCH_Y_PX + SWATCH_HALF_PX) * S,
            (sx - SWATCH_HALF_PX) * S:(sx + SWATCH_HALF_PX) * S] = side
        alpha[(SWATCH_Y_PX - SWATCH_HALF_PX) * S:(SWATCH_Y_PX + SWATCH_HALF_PX) * S,
              (sx - SWATCH_HALF_PX) * S:(sx + SWATCH_HALF_PX) * S] = 255
    out_rgb = np.asarray(Image.fromarray(rgb).resize((w, h), Image.LANCZOS))
    out_back = np.asarray(Image.fromarray(back_rgb).resize((w, h), Image.LANCZOS))
    out_a = np.asarray(Image.fromarray(alpha).resize((w, h), Image.BOX))
    # 위 절반 = 앞 면 그림, 아래 절반 = 뒤 면 그림(같은 윤곽, 민면). 텍스처 크기 w x 2h
    return np.vstack([np.dstack([out_rgb, out_a]), np.dstack([out_back, out_a])])


# ------------------------------------------------------------------ 형태 만들기
def _signed_area(pts):
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def _loop(pts):
    pts = np.asarray(pts, float)
    if np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    return pts


def _inset_loops(loops, dist_px):
    """고리들의 정점을 판 안쪽으로 dist_px 만큼 들인다(뒤 모서리 깎기용).
    들인 점이 판 밖으로 나가거나 가는 살을 넘어가면 그 정점은 절반, 그래도 안 되면 그대로 둔다."""
    from PIL import Image, ImageDraw
    from scipy import ndimage as ndi
    allp = np.concatenate(loops)
    ox, oy = np.floor(allp.min(0)) - 4
    wh = np.ceil(allp.max(0)) - (ox, oy) + 5
    mk = Image.new("L", (int(wh[0]), int(wh[1])), 0)
    d = ImageDraw.Draw(mk)
    d.polygon([(x - ox, y - oy) for x, y in loops[0]], fill=255)
    for lp in loops[1:]:
        d.polygon([(x - ox, y - oy) for x, y in lp], fill=0)
    edt = ndi.distance_transform_edt(np.asarray(mk) > 0)

    def depth_at(p):
        xi, yi = int(round(p[0] - ox)), int(round(p[1] - oy))
        if 0 <= yi < edt.shape[0] and 0 <= xi < edt.shape[1]:
            return edt[yi, xi]
        return 0.0
    out = []
    for lp in loops:
        prev, nxt = np.roll(lp, 1, 0), np.roll(lp, -1, 0)
        t = nxt - prev
        nrm = np.stack([-t[:, 1], t[:, 0]], 1)
        nrm /= np.maximum(np.hypot(nrm[:, 0], nrm[:, 1]), 1e-9)[:, None]
        res = lp.copy()
        for j, p in enumerate(lp):
            for sgn in (1.0, -1.0):
                done = False
                for dd in (dist_px, dist_px / 2):
                    q = p + sgn * dd * nrm[j]
                    if depth_at(q) >= dd * 0.8:
                        res[j] = q
                        done = True
                        break
                if done:
                    break
        out.append(res)
    return out


def _plate(name, spec, outer_px, holes_px, thick, origin_px, swatch_px, material, bumps=()):
    """윤곽(+구멍)을 두께 thick 의 닫힌 판으로. 앞·뒤 면은 기준 그림 UV, 옆면은 색 칸 UV.
    뒤 면은 BACK_CHAMFER_PX 만큼 안으로 들여 옆면이 비스듬히 깎이고, 앞 면에는 bumps 의 볼록한 덩어리를 얹는다."""
    from mathutils import Vector
    from mathutils.geometry import tessellate_polygon
    w, h = spec["ref_size"]
    loops = [_loop(outer_px)] + [_loop(p) for p in holes_px]
    # 픽셀 좌표(y 아래)에서 넓이 부호가 음수면 화면에서 반시계. 바깥은 반시계, 구멍은 시계로 맞춘다.
    for i, lp in enumerate(loops):
        ccw_screen = _signed_area(lp) < 0
        if (i == 0) != ccw_screen:
            loops[i] = lp[::-1]
    back_loops = _inset_loops(loops, BACK_CHAMFER_PX) if BACK_CHAMFER_PX > 0 else loops
    ox, oy, oz = partlib.px_to_world(spec, origin_px[0], origin_px[1], 0.0)
    flat = np.concatenate(loops)
    flat_back = np.concatenate(back_loops)
    n = len(flat)
    verts, uvs = [], []

    def add(px, py, depth, uv=None):
        x, y, z = partlib.px_to_world(spec, px, py, depth)
        verts.append((x - ox, y - oy, z - oz))
        uvs.append(uv if uv else (px / w, 1 - py / (2 * h)))          # 앞 면 타일(텍스처 위 절반)
        return len(verts) - 1
    for px, py in flat:                               # 앞 면
        add(px, py, -thick / 2)
    for px, py in flat_back:                          # 뒤 면(안으로 들인 고리)
        add(px, py, thick / 2, (px / w, 1 - (py + h) / (2 * h)))      # 뒤 면 타일(텍스처 아래 절반)
    tris = tessellate_polygon([[Vector((p[0], -p[1], 0)) for p in lp] for lp in loops])
    faces = []
    for a, b, c in tris:
        pa, pb, pc = flat[a], flat[b], flat[c]
        cr = (pb[0] - pa[0]) * (-(pc[1] - pa[1])) - (-(pb[1] - pa[1])) * (pc[0] - pa[0])
        if cr < 0:                                   # 화면에서 반시계가 되게(앞 면 법선 = -Y)
            b, c = c, b
        faces.append((a, b, c))
        faces.append((n + a, n + c, n + b))
    # 옆면: 정점을 따로 두어 색 칸 UV 를 준다
    su = (swatch_px[0] / w, 1 - swatch_px[1] / (2 * h))
    start = 0
    for lp in loops:
        k = len(lp)
        base = len(verts)
        for j in range(k):
            verts.append(verts[start + j])
            uvs.append(su)
        for j in range(k):
            verts.append(verts[n + start + j])
            uvs.append(su)
        for j in range(k):
            j2 = (j + 1) % k
            faces.append((base + j2, base + j, base + k + j, base + k + j2))
        start += k
    # 앞 면에 얹는 볼록한 덩어리(타원 돔): 테두리 고리 → 안쪽 고리 → 꼭대기. UV 는 앞 면과 같은 기준 그림 투영
    for cx, cy, rx, ry, height, seg in bumps:
        rim = -thick / 2 - BUMP_LIFT_M
        rings = []
        for frac, hf in BUMP_PROFILE:
            ring = []
            for j in range(seg):
                ang = 2 * np.pi * (j + 0.5) / seg
                ring.append(add(cx + rx * frac * np.cos(ang), cy - ry * frac * np.sin(ang), rim - height * hf))
            rings.append(ring)
        top = add(cx, cy, rim - height)
        for r0, r1 in zip(rings[:-1], rings[1:]):
            for j in range(seg):
                j2 = (j + 1) % seg
                faces.append((r0[j], r0[j2], r1[j2], r1[j]))     # 화면에서 반시계(각도가 반시계로 돈다) → 법선 -Y
        for j in range(seg):
            faces.append((rings[-1][j], rings[-1][(j + 1) % seg], top))
    ob = partlib.new_mesh_object(name, verts, faces, material, uvs)
    ob.location = (ox, oy, oz)
    return ob


def build(spec):
    meas = _measure(spec)
    tex = _paint(spec, meas)
    img = partlib.image_from_array(PART, "accessory_tex", tex)
    mat = partlib.flat_material("accessory_mat", image=img, use_alpha=True)
    for i, it in enumerate(spec["items"]):
        name = it["name"]
        ms = meas[name]
        _plate("accessory_" + name, spec, ms["outer"], ms["geo_holes"], ITEMS[name]["thick"], ms["origin_px"],
               (SWATCH_X0_PX + i * SWATCH_STEP_PX, SWATCH_Y_PX), mat, BUMPS.get(name, ()))
    return meas
