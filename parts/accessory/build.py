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
FINE_EPS_PX = 0.35        # 텍스처 투명 경계로 쓰는 윤곽의 단순화 오차
FINE_EDGE_MAX = 0.93      # 텍스처 윤곽은 이보다 어두운 곳까지만(흐린 가장자리 번짐 1~2px 을 빼려고 figure_mask 보다 조인다)
FINE_SMOOTH_PX = 1.5      # 윤곽을 따기 전에 가장자리 잡티를 다듬는 정도(가우스 시그마)
FINE_HOLE_MIN_PX = 30     # 이 넓이 이상의 구멍은 모두 투명으로 뚫는다
GEO_MARGIN_PX = 4         # 판 다각형은 윤곽보다 이만큼 넓게(단순화 오차 OUTER_EPS_PX 이상이어야 다각형이 투명 경계를 깎아 먹지 않는다)
OUTER_EPS_PX = 4.0        # 판 다각형 단순화 오차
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
#  cut     : 기준 그림 테두리에서 잘린 변(r 오른쪽, b 아래). 그 변에는 먹선을 긋지 않는다 (3회차부터 잘린 항목이 없어 쓰지 않는다)
#  hole_min 이 None 이면 구멍을 재지 않고 손으로 적은 'hole' 다각형과 STROKES(금속 살)로만 뚫린 틀을 그린다
#  ow_thin : 가는 살에서는 먹선을 "그 자리 반폭 x 이 값"까지만(없으면 굵기 그대로). 5px 살이 통째로 먹선이 되지 않게
#  geo_eps : 판 다각형 단순화 오차(px). 없으면 OUTER_EPS_PX
ITEMS = {
    "cross":       {"thick": 0.0020, "base": "mid", "ow": (3.8, 5.6), "emboss": 40, "inset": [],
                    "ridge": (9, 40, 2.0, "shade"), "hole_min": 0.93},
    "earring":     {"thick": 0.0016, "base": "mid", "ow": (3.6, 5.0), "emboss": 12, "inset": [],
                    "ridge": None, "hole_min": None, "ow_thin": 0.7},
    "bow":         {"thick": 0.0022, "base": "dark", "ow": (3.4, 4.4), "emboss": None, "inset": [], "ridge": None,
                    "hole_min": 0.975, "inner": {}},
    "ribbon":      {"thick": 0.0018, "base": "dark", "ow": (3.0, 3.8), "emboss": None, "inset": [], "ridge": None,
                    "hole_min": 0.975},
    "medal":       {"thick": 0.0020, "base": "mid", "ow": (4.0, 3.2), "emboss": None, "inset": [], "ridge": None,
                    "hole_min": 0.975, "inner": {}},
    "cross_small": {"thick": 0.0016, "base": "mid", "ow": (3.0, 3.8), "emboss": 30, "inset": [],
                    "ridge": (6, 30, 1.6, "ink"), "hole_min": 0.93},
    "charm_a":     {"thick": 0.0014, "base": "mid", "ow": (3.4, 4.2), "emboss": 7, "inset": [(6.5, 1.6, "ink")],
                    "ridge": None, "hole_min": 0.975},
    "charm_b":     {"thick": 0.0014, "base": "mid", "ow": (2.8, 3.4), "emboss": 7, "inset": [(6.5, 1.6, "ink")],
                    "ridge": None, "hole_min": 0.93},
    "chain_tag":   {"thick": 0.0016, "base": "dark", "ow": (2.8, 3.4), "emboss": None, "inset": [],
                    "ridge": None, "hole_min": 0.93, "inner": {"light": 4}, "shrink": 0.5},
    "dagger":      {"thick": 0.0030, "base": "mid", "ow": (2.6, 3.4), "emboss": 12, "inset": [],
                    "ridge": (3.5, 30, 1.6, "shade"), "hole_min": 0.975, "inner": {"light": 1, "ink": 3}, "shrink": 1.0},
}
# 물체 원점(매달리는 위쪽 끝)을 윤곽 맨 위 점이 아닌 곳에 두는 항목 (기준 그림 픽셀)
ORIGIN_PX = {"bow": (101, 17)}        # 나비 리본은 왼쪽 고리 꼭대기가 아니라 매듭 꼭대기에서 매달린다

# ------------------------------------------------------------------ 손으로 적은 안쪽 무늬 (기준 그림 픽셀 좌표)
# **좌표는 모두 항목 자리(spec.json items[].rect_px)의 왼쪽 위 모서리를 (0, 0) 으로 한 항목 안 좌표다.**
# 기준 그림의 배치(rect_px, 그림 크기)가 바뀌어도 이 숫자는 그대로 쓴다. 그림 전체 좌표는 _tables(spec) 가 rect_px 를 더해 만든다.
# 기준 그림에서 눈으로 읽어 적은 뒤, 먹선·먹 다각형은 ±5px 안에서 가장 어두운 자리로(밝은 선은 가장 밝은 자리로) 한 번 옮긴 값이다.
# 고칠 때는 숫자를 직접 바꾸면 된다(빌드 때 기준 그림을 다시 읽어 옮기지 않는다).
# 색 이름: "ink" 먹선 / "shade" 그늘 / "dim" 바탕과 그늘의 중간 / "mid" 중간 회색 / "hi" 밝은 금속 / "light" 가장 밝은 면 / "base" 바탕 / "hole" 뚫린 곳
# 다각형: (색, [(x, y), ...])
# 선: (x0, y0, x1, y1, 굵기px, 색)
# 타원: (cx, cy, rx, ry, 테두리 굵기px(0 이면 채움), 색)
CROSS_C = (197, 224)      # 큰 십자의 중심(보석)
MEDAL_C = (92, 102)      # 메달 타원의 중심
MEDAL_R = (82, 88)       # 메달 타원의 반지름(가로, 세로)
MEDAL_STAR = (92, 105)  # 별 문양의 중심
TAG_SYM = (50, 575)     # 체인 태그 문양의 중심
POLYS = {
    "cross": [
        ("ink", [(78, 103), (89, 89), (107, 117), (94, 126)]),                       # 왼쪽 위 검은 마개
        ("hi", [(110, 117), (150, 108), (156, 120), (122, 133)]),                        # 왼쪽 위 살을 감은 띠: 위 가닥(밝다)
        ("shade", [(92, 132), (108, 126), (121, 140), (106, 166), (88, 170), (85, 150)]),   # 띠: 아래 가닥(그늘)
        ("ink", [(80, 100), (88, 96), (98, 124), (90, 126)]),                       # 띠의 접힌 그늘
        ("ink", [(161, 108), (177, 105), (177, 124), (164, 124)]),                       # 고리가 위 날 뒤로 들어가는 곳의 그늘
    ],
    "earring": [
        ("shade", [(132, 16), (145, 16), (146, 86), (131, 86)]),                         # 위 걸이 대
        ("ink", [(131, 86), (149, 86), (148, 114), (132, 114)]),                         # 걸이와 고리를 잇는 검은 마디
        ("hole", [(140, 172), (227, 243), (140, 314), (53, 243)]),                       # 마름모 틀 안(뚫린 곳). 살은 STROKES 로 놓는다
        ("hole", [(115, 392), (126, 385), (154, 385), (165, 392), (167, 426), (140, 468), (113, 426)]),   # 아래 장식의 물방울 틀 안
        ("hole", [(120, 351), (132, 360), (131, 378), (121, 373)]),                      # 줄기 왼쪽 틈
        ("hole", [(160, 351), (148, 360), (149, 378), (159, 373)]),                      # 줄기 오른쪽 틈
        ("hole", [(106, 378), (110, 384), (107, 398), (103, 392)]),                      # 왼쪽 옆 고리 눈
        ("hole", [(170, 378), (174, 384), (176, 392), (171, 398)]),                      # 오른쪽 옆 고리 눈
        ("ink", [(160, 313), (200, 279), (200, 295), (168, 325)]),                       # 틀 오른쪽 아래 변의 그늘
        ("ink", [(28, 254), (33, 250), (118, 324), (114, 329)]),                         # 틀 왼쪽 아래 변의 겹테(안쪽 어두운 띠)
        ("light", [(132, 243), (140, 229), (148, 243), (140, 259)]),                     # 가운데 네 꼭지 별의 밝은 속
    ],
    "bow": [
        ("hole", [(103, 87), (107, 87), (110, 136), (109, 186), (106, 186), (104, 136)]),   # 두 끈 사이 틈
        ("hole", [(61, 464), (61, 450), (113, 366), (131, 366), (131, 464)]),               # 왼 끈의 비스듬한 끝 아래(막대가 비치는 곳)는 리본이 아니다
        ("hi", [(156, 228), (166, 248), (176, 286), (186, 326), (189, 354), (163, 318), (149, 286), (152, 252)]),         # 오른 끈의 분홍빛 하이라이트
        ("light", [(158, 242), (166, 256), (175, 290), (180, 316), (165, 298), (156, 276)]),                              # 하이라이트의 흰 속
        ("hi", [(163, 318), (189, 354), (193, 386), (173, 338)]),                        # 하이라이트 아래 분홍 번짐
        ("shade", [(37, 136), (59, 91), (67, 86), (64, 136), (42, 176), (19, 168)]),   # 왼 고리 아래로 늘어진 조각(그늘 면)
        ("shade", [(88, 52), (112, 52), (109, 86), (90, 86)]),                       # 매듭 바로 아래 겹침 그늘
        ("dim", [(113, 50), (127, 47), (149, 136), (137, 138)]),                         # 오른 끈 안쪽 가닥(한 단 어두운 면)
        ("dim", [(72, 44), (85, 48), (37, 104), (27, 96)]),                         # 왼 고리 안쪽(매듭으로 모이는 그늘)
        ("light", [(50, 98), (55, 102), (49, 120), (45, 114)]),                     # 왼 고리 밑의 작은 빛
        ("light", [(140, 90), (145, 90), (157, 108), (148, 108)]),                     # 오른 고리 밑의 작은 빛
    ],
    "ribbon": [
        ("dim", [(53, 140), (63, 140), (65, 225), (52, 225)]),                       # 가운데 끈의 그늘 면
        ("dim", [(64, 35), (74, 50), (66, 90), (60, 88), (66, 52)]),               # 고리의 뒤 가닥(앞 가닥 뒤로 들어가는 면)
        ("ink", [(54, 120), (66, 120), (64, 136), (56, 136)]),                       # 매듭 아래 그늘
    ],
    "medal": [
        ("hi", [(88, 43), (104, 93), (150, 108), (104, 117), (94, 151), (81, 117), (32, 110), (79, 97)]),  # 네 꼭지 별
        ("dim", [(MEDAL_STAR[0], MEDAL_STAR[1]), (88, 43), (104, 93)]),            # 별의 그늘 반쪽: 위 날의 오른쪽
        ("dim", [(MEDAL_STAR[0], MEDAL_STAR[1]), (150, 108), (104, 117)]),           # 오른 날의 아래쪽
        ("dim", [(MEDAL_STAR[0], MEDAL_STAR[1]), (104, 117), (94, 151)]),           # 아래 날의 오른쪽
        ("dim", [(MEDAL_STAR[0], MEDAL_STAR[1]), (32, 110), (81, 117)]),           # 왼 날의 아래쪽
    ],
    "cross_small": [
        ("ink", [(103, 116), (118, 133), (105, 154), (89, 134)]),                   # 가운데 보석 틀
        ("light", [(103, 123), (112, 133), (104, 146), (95, 134)]),                 # 보석 속
    ],
    "charm_a": [
        ("ink", [(11, 177), (27, 174), (28, 196), (19, 196)]),                   # 고리 옆 검은 잎
        ("ink", [(39, 275), (45, 283), (51, 275), (46, 303)]),                   # 태그의 Y 무늬
    ],
    "charm_b": [],
    "chain_tag": [
        ("hole", [(41, 203), (46, 209), (47, 285), (40, 285), (38, 241)]),     # 가는 막대와 줄 사이 틈
        ("ink", [(34, 22), (48, 22), (50, 45), (32, 45)]),                     # 위 두 고리를 잇는 검은 마디
        ("ink", [(34, 112), (43, 112), (45, 140), (39, 176), (34, 140)]),      # 긴 고리 안의 검은 속
    ],
    "dagger": [
        ("ink", [(29, 228), (49, 261), (70, 228), (62, 225), (49, 247), (37, 225)]),   # 날밑의 V
        ("ink", [(41, 25), (61, 25), (64, 53), (39, 53)]),                       # 자루 끝 마개
        ("light", [(51, 53), (59, 62), (51, 71), (43, 62)]),                     # 자루 위 보석
        ("light", [(20, 101), (26, 104), (30, 126), (25, 126)]),                 # 왼쪽 가지의 흰 빛
        ("ink", [(35, 138), (67, 138), (63, 148), (55, 154), (45, 154), (38, 148)]),   # 손잡이 가운데 검은 띠(눈 모양 구멍 아래)
        ("ink", [(21, 180), (33, 176), (35, 208), (23, 208)]),                   # 손잡이 왼쪽 혹
    ],
}
LINES = {
    "cross": [    # 대각 살 4개의 홈, 날의 그늘 쪽 줄, 아래 날 뿌리의 홈
        (50, 253, 92, 261, 6.0, "ink"), (293, 253, 310, 259, 8.0, "ink"),
        (192, 325, 195, 378, 6.0, "ink"), (183, 385, 196, 466, 4.0, "ink"),
        (180, 331, 179, 353, 6.0, "ink"), (163, 385, 180, 376, 5.0, "ink"),
        (214, 341, 215, 348, 6.0, "ink"), (231, 386, 239, 386, 4.0, "ink"),
        (244, 194, 261, 177, 6.0, "ink"),
        (127, 145, 171, 203, 3.0, "ink"), (218, 197, 267, 148, 3.0, "ink"),
        (108, 128, 130, 132, 4.0, "ink"), (98, 138, 118, 146, 2.6, "ink"),             # 띠 두 가닥 사이의 먹선과 매듭
        (172, 250, 128, 310, 3.0, "shade"), (223, 252, 272, 315, 3.0, "shade"),
    ],
    "earring": [],                                    # 틀 꼭대기 장식의 그늘 쪽
    "bow": [      # 매듭에서 퍼지는 굵은 주름(매듭 쪽이 굵다)
        (88, 31, 56, 48, 7.0, "ink"), (56, 47, 38, 65, 4.0, "ink"),                  # 왼 고리 위 주름
        (89, 47, 64, 81, 5.0, "ink"), (68, 83, 34, 173, 4.0, "ink"),               # 왼 고리와 아래 조각의 경계
        (84, 47, 70, 131, 5.0, "ink"), (70, 131, 67, 196, 4.0, "ink"),               # 왼 끈의 왼쪽 변
        (91, 51, 92, 140, 4.0, "ink"), (88, 134, 90, 159, 6.0, "ink"),               # 가는 주름과 그 끝의 방울
        (109, 49, 109, 83, 6.0, "ink"),
        (112, 47, 125, 141, 4.0, "ink"), (121, 53, 142, 136, 3.0, "ink"), (122, 44, 138, 61, 5.0, "ink"),
        (129, 89, 147, 117, 5.0, "ink"), (154, 117, 172, 112, 5.0, "ink"), (172, 109, 184, 99, 4.0, "ink"),   # 오른 고리 아래 변
        (92, 198, 93, 218, 3.0, "shade"),
        (138, 193, 153, 170, 3.0, "ink"), (127, 232, 152, 202, 1.6, "shade"), (132, 249, 149, 225, 1.6, "shade"),
    ],
    "ribbon": [   # 고리와 세 갈래 끈의 주름
        (67, 43, 57, 87, 4.0, "ink"), (46, 33, 62, 34, 2.6, "ink"), (48, 126, 36, 174, 2.6, "ink"),
        (54, 117, 54, 190, 3.0, "ink"), (62, 119, 81, 173, 3.0, "ink"), (83, 137, 106, 162, 2.6, "ink"),
    ],
    "medal": [    # 네 꼭지 별의 변(그늘 쪽인 왼쪽·아래 변이 굵다), 사이의 가시, 양옆 가시
        (88, 43, 81, 93, 5.4, "ink"), (88, 43, 103, 93, 3.6, "ink"), (93, 55, 90, 88, 3.0, "ink"),
        (104, 93, 150, 107, 3.0, "ink"), (104, 117, 150, 110, 3.6, "ink"),
        (81, 117, 86, 151, 6.9, "ink"), (104, 117, 99, 151, 5.4, "ink"),
        (32, 110, 78, 103, 3.6, "ink"), (32, 111, 81, 117, 3.6, "ink"),
        (78, 97, 60, 85, 3.6, "ink"), (72, 103, 60, 85, 3.0, "ink"),
        (107, 93, 123, 78, 3.6, "ink"), (117, 101, 123, 78, 3.0, "ink"),
        (74, 119, 49, 145, 3.6, "ink"), (60, 129, 52, 150, 3.6, "ink"), (49, 145, 52, 150, 3.6, "ink"),
        (114, 117, 138, 150, 3.6, "ink"), (108, 125, 130, 145, 3.0, "ink"),
        (36, 85, 50, 99, 3.0, "ink"), (50, 99, 48, 107, 3.0, "ink"),
        (135, 85, 150, 79, 3.0, "ink"), (135, 85, 140, 105, 3.0, "ink"),
        (84, 164, 100, 164, 4.5, "ink"),
    ],
    "cross_small": [   # 가운데 마름모 받침
        (103, 109, 126, 133, 2.4, "ink"), (126, 133, 105, 163, 2.4, "ink"),
        (105, 163, 81, 135, 2.4, "ink"), (81, 135, 103, 109, 2.4, "ink"),
    ],
    "charm_a": [  # 태그의 줄기와 아래 V 무늬, 밑단 선
        (48, 285, 47, 314, 2.0, "ink"), (37, 323, 46, 341, 2.6, "ink"),
        (54, 322, 45, 341, 2.6, "ink"), (30, 357, 59, 355, 2.0, "ink"),
    ],
    "charm_b": [  # 태그의 해골 모양 문양: 눈 밑 선, 날개, 세로 줄기, 밑단 선
        (45, 246, 44, 261, 2.0, "ink"), (60, 246, 60, 261, 2.0, "ink"),
        (36, 279, 48, 298, 2.4, "ink"), (68, 279, 56, 298, 2.4, "ink"),
        (40, 285, 48, 298, 2.0, "ink"), (63, 286, 56, 298, 2.0, "ink"),
        (55, 303, 53, 344, 2.6, "ink"), (35, 358, 62, 354, 2.0, "ink"),
    ],
    "chain_tag": [  # 태그 문양: 세로 줄기와 꽃잎 넷, 밑단의 옅은 띠
        (17, 501, 17, 657, 3.0, "mid"),
        (85, 503, 85, 681, 1.4, "mid"), (23, 686, 83, 686, 1.4, "mid"),   # 태그 안쪽 테(겹선)
        (31, 430, 38, 411, 4.0, "mid"),
    ],
    "dagger": [   # 자루 끝 마개의 띠
        (42, 30, 60, 30, 2.0, "mid"), (42, 40, 60, 40, 2.0, "mid"),
        (42, 184, 55, 188, 3.0, "ink"), (38, 201, 53, 196, 3.0, "ink"),         # 손잡이 아래 절반의 주름선
        (43, 214, 51, 206, 3.0, "ink"), (48, 218, 50, 248, 2.4, "ink"),
        (36, 160, 35, 228, 3.0, "ink"), (66, 160, 67, 228, 3.0, "ink"),         # 손잡이 양옆 변
    ],
}
ELLIPSES = {
    "cross": [(CROSS_C[0] + 2, CROSS_C[1] + 3, 31, 33, 0, "shade"),                    # 가운데 받침: 그늘 타원 위에 왼쪽 위로 치우친 바탕 타원 → 오른쪽 아래 그늘 초승달
              (CROSS_C[0] - 2, CROSS_C[1] - 3, 28, 29, 0, "base"),
              (CROSS_C[0], CROSS_C[1], 32, 34, 2.4, "ink")],                            # 받침 둘레
    "earring": [(139, 127, 6, 5, 0, "ink")],                                            # 고리 안의 검은 구슬
    "bow": [(102, 34, 12, 20, 3.0, "ink"), (104, 43, 7, 9, 0, "shade"),                 # 매듭
            (89, 254, 3.5, 6, 0, "shade")],
    "ribbon": [(59, 111, 11, 9, 0, "base"), (59, 111, 11, 9, 2.6, "ink"),            # 매듭(타원 테)
               (61, 233, 5, 9, 0, "hi")],                                              # 끈 끝의 밝은 면
    "medal": [(MEDAL_C[0], MEDAL_C[1], MEDAL_R[0], MEDAL_R[1], 0, "ink"),                # 겹테: 바깥 먹선
              (MEDAL_C[0], MEDAL_C[1], MEDAL_R[0] - 3, MEDAL_R[1] - 3, 0, "dim"),      #       한 단 어두운 바깥 테(폭 7px)
              (MEDAL_C[0], MEDAL_C[1], MEDAL_R[0] - 10, MEDAL_R[1] - 10, 0, "ink"),    #       검은 타원판 위에 오른쪽 아래로 치우친 바탕 타원판 → 왼쪽 위가 굵은(최대 10px) 초승달
              (MEDAL_C[0] + 4, MEDAL_C[1] + 3, MEDAL_R[0] - 15, MEDAL_R[1] - 15, 0, "base"),
              (MEDAL_C[0], MEDAL_C[1], MEDAL_R[0] - 20, MEDAL_R[1] - 22, 2.6, "ink"),  # 안쪽 판의 둘레
              (MEDAL_C[0], MEDAL_C[1], MEDAL_R[0] - 9, MEDAL_R[1] - 9, 2.4, "ink"),     # 테 가운데를 도는 가는 먹선
              (MEDAL_STAR[0], MEDAL_STAR[1], 27, 27, 1.6, "shade"),
              (91, 25, 7.5, 7.5, 0, "ink"), (91, 25, 5, 5, 0, "hi"),               # 위 못
              (92, 153, 7, 7, 0, "ink"), (92, 153, 4.5, 4.5, 0, "hi"),
              (92, 177, 8, 8, 0, "ink"), (92, 177, 5.5, 5.5, 0, "mid")],
    "cross_small": [],
    "charm_a": [(45, 232, 12, 13, 2.4, "ink"), (45, 232, 6, 8, 1.8, "ink"),       # 태그의 겹고리
                (45, 260, 3, 5, 0, "ink")],
    "charm_b": [(44, 235, 5, 4, 0, "ink"), (62, 235, 5, 4, 0, "ink"),              # 문양의 두 눈
                (52, 261, 3, 6, 0, "ink"), (52, 314, 3.5, 4, 0, "ink"), (52, 329, 3.5, 5, 0, "ink"),
                (52, 191, 5, 6, 0, "ink"), (52, 206, 5, 5, 0, "ink"),              # 태그 위 이음 고리의 검은 속
                (19, 262, 6, 7, 0, "ink"), (87, 262, 6, 7, 0, "ink")],             # 태그 양옆 못
    "chain_tag": [(34, 319, 11, 24, 3.0, "ink"), (54, 329, 11, 26, 3.0, "ink"), (44, 303, 8, 10, 3.0, "ink"),  # 검은 고리 뭉치
                  (TAG_SYM[0], 504, 10, 20, 0, "ink")],                                 # 태그 물림쇠의 검은 속
    "dagger": [(36, 128, 4, 6, 0, "light"), (65, 128, 4, 6, 0, "light"),           # 자루 양옆 구슬
               (50, 128, 8, 16, 3.0, "ink"),                                          # 눈 모양 보석 구멍 둘레의 먹 테
               (77, 175, 5, 7, 0, "ink")],                                            # 손잡이 오른쪽 혹
}
# 금속 살(줄세공): (굵기 px, 속 색(None 이면 바탕 그대로), [(x, y), ...]) 꺾은선을 윤곽에 보탠다(뚫린 틀 안에 살을 새로 놓는다). 끝은 둥글다
def _arc(cx, cy, rx, ry, a0, a1, n=24):
    """타원 호를 꺾은선으로(각도는 도, 0 = 오른쪽, 90 = 아래: 픽셀 좌표)."""
    t = np.radians(np.linspace(a0, a1, n))
    return [(round(float(cx + rx * np.cos(a)), 1), round(float(cy + ry * np.sin(a)), 1)) for a in t]


EAR_C = (140, 243)        # 귀걸이 마름모의 중심(가로 살과 세로 살이 만나는 곳)
STROKES = {
    "earring": [
        (16, "hi", [(140, 150), (140, 322)]),                                   # 세로 살
        (22, "hi", [(140, 150), (140, 176)]),                                   # 세로 살 머리(굵다)
        (9, "light", [(115, 189), (140, 183), (165, 189)]),                        # 머리 아래 가로 잎
        (16, "hi", [(58, 243), (222, 243)]),                                    # 가로 살
        (10, "light", _arc(EAR_C[0], EAR_C[1], 38, 38, 0, 360, 36)),               # 가운데 둥근 고리
        (10, "light", [(135, 196), (120, 216), (104, 238)]), (10, "light", [(145, 196), (160, 216), (176, 238)]),    # 고리 안의 뾰족 지붕 두 변
        (8, "light", [(128, 174), (100, 205), (70, 234)]), (8, "light", [(152, 174), (184, 212), (212, 234)]),       # 틀 꼭대기에서 양 모서리로 내려가는 가는 살
        (11, "light", [(112, 252), (126, 280), (140, 302)]), (11, "light", [(168, 252), (154, 280), (140, 302)]),    # 아래 V
        (11, "light", [(122, 305), (158, 305)]),                                   # V 밑의 가로 잎
        (8, "light", [(104, 266), (107, 290)]),                                    # 왼쪽 아래 작은 고사리
        (10, "light", [(137, 352), (137, 386)]),                                   # 아래 장식의 줄기
        (18, "hi", [(140, 394), (140, 420)]), (11, "light", [(140, 420), (140, 440)]),   # 아래 장식 가운데 수정
    ],
}
# 붓 자국(끝이 둥글고 굵기가 변하는 선): (x0, y0, x1, y1, 시작 굵기 px, 끝 굵기 px, 색). 꽃잎·물방울·주름처럼 곧은 선으로는 딱딱한 것에 쓴다
CAPS = {
    "cross": [   # 가운데 보석: 둥근 겹테(먹 틀 → 밝은 속 → 가장 밝은 점)
        (CROSS_C[0] - 1, CROSS_C[1] + 1, CROSS_C[0] + 1, CROSS_C[1] + 3, 34, 34, "ink"),
        (CROSS_C[0] - 1, CROSS_C[1] + 1, CROSS_C[0] + 1, CROSS_C[1] + 3, 22, 22, "hi"),
        (CROSS_C[0] - 2, CROSS_C[1] + 0, CROSS_C[0] - 1, CROSS_C[1] + 1, 11, 11, "light"),
    ],
    "chain_tag": [
        (50, 494, 50, 506, 10, 10, "hi"), (50, 516, 50, 517, 8, 8, "hi"),             # 물림쇠의 밝은 속(위 긴 것, 아래 둥근 것)
        # 태그 문양: 가운데 점(TAG_SYM)에서 퍼지는 꽃잎 다섯 장과 긴 줄기
        (50, 541, 50, 562, 2, 9, "light"),                                            # 위 꽃잎(끝이 뾰족)
        (31, 556, 37, 571, 4, 9, "light"),                                            # 왼쪽 위
        (67, 551, 68, 563, 3, 5, "light"),                                            # 오른쪽 위(작은 잎)
        (59, 573, 67, 571, 8, 10, "light"),                                           # 오른쪽
        (39, 584, 32, 596, 9, 4, "light"),                                            # 왼쪽 아래
        (60, 587, 69, 606, 9, 3, "light"),                                            # 오른쪽 아래
        (50, 587, 50, 600, 10, 6, "light"), (50, 600, 51, 630, 6, 4, "light"),        # 줄기
        (51, 632, 51, 635, 7, 7, "light"),                                            # 줄기 끝 방울
        (54, 575, 55, 576, 4, 4, "hi"),                                               # 가운데 작은 빛
        (50, 662, 51, 672, 5, 8, "hi"), (30, 617, 31, 627, 4, 4, "light"),            # 아래 물방울, 왼쪽 작은 잎
        (19, 620, 19, 638, 5, 5, "mid"),                                              # 왼쪽 변의 비친 빛
    ],
}
# 넓은 면 채움(윤곽 안에서만 칠해진다): (x0, y0, x1, y1, 색)
RECTS = {
    "chain_tag": [(0, -39, 98, 181, "mid"), (0, 181, 98, 289, "hi")],        # 위쪽 회색 고리 둘, 그 아래 밝은 가는 막대 (그 아래는 검은 바탕)
    "dagger": [(10, 0, 90, 234, "shade"), (10, 234, 90, 572, "light")],      # 어두운 손잡이, 그 아래 밝은 칼날
}
# 옆면(두께) 색을 담아 두는 텍스처 구석 자리(그림의 빈 곳). 항목 순서대로 한 칸씩
SWATCH_BOTTOM_PX = 40     # 그림 아래 변에서 이만큼 위(큰 십자 아래의 빈 곳)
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
                    (197, 95, 20, 95, 0.0012, 6), (197, 380, 22, 135, 0.0012, 6),  # 위·아래 날의 등줄
                    (90, 226, 95, 20, 0.0012, 6), (305, 226, 90, 20, 0.0012, 6)],  # 왼·오른 날의 등줄
    "earring":     [(139, 418, 12, 28, 0.0015, 6)],                              # 아래 물방울 장식
    "bow":         [(99, 32, 14, 18, 0.0025, 8),                                # 매듭
                    (49, 91, 44, 70, 0.0018, 6), (152, 81, 44, 60, 0.0018, 6)],   # 두 고리
    "ribbon":      [(59, 110, 11, 9, 0.0015, 6)],                               # 매듭
    "medal":       [(MEDAL_C[0], MEDAL_C[1], MEDAL_R[0] + 2, MEDAL_R[1] + 2, 0.0025, 12)],               # 메달 앞면 전체가 볼록
    "cross_small": [(103, 134, 20, 24, 0.0018, 6)],                             # 가운데 받침
    "charm_a":     [(46, 288, 24, 70, 0.0010, 6)],                             # 태그
    "charm_b":     [(52, 289, 28, 70, 0.0010, 6)],                             # 태그
    "chain_tag":   [(49, 591, 34, 100, 0.0012, 6)],                            # 태그
    "dagger":      [(51, 128, 22, 55, 0.0015, 6), (51, 398, 10, 165, 0.0010, 6)],   # 손잡이, 칼날 등줄
}
MEASURE_PAD_PX = 8        # 항목 자리 둘레로 이만큼 넉넉히 잘라서 잰다
RECT_GROW_PX = 6          # 항목 자리(rect_px)가 윤곽에 바짝 붙어 있어도 윤곽이 잘리지 않게, 자리를 이만큼 넓혀서 그 항목의 덩어리를 고른다(자리 사이 간격 20px 의 절반 미만)


def _tables(spec):
    """항목 안 좌표로 적은 상수(POLYS, LINES, ELLIPSES, RECTS, BUMPS, ORIGIN_PX)를 spec 의 rect_px 로 그림 전체 좌표로 옮긴다."""
    out = {}
    for it in spec["items"]:
        n = it["name"]
        ox, oy = it["rect_px"][0], it["rect_px"][1]
        out[n] = {
            "polys": [(c, [(x + ox, y + oy) for x, y in pts]) for c, pts in POLYS.get(n, [])],
            "lines": [(xa + ox, ya + oy, xb + ox, yb + oy, lw, c) for xa, ya, xb, yb, lw, c in LINES.get(n, [])],
            "ellipses": [(cx + ox, cy + oy, rx, ry, lw, c) for cx, cy, rx, ry, lw, c in ELLIPSES.get(n, [])],
            "rects": [(xa + ox, ya + oy, xb + ox, yb + oy, c) for xa, ya, xb, yb, c in RECTS.get(n, [])],
            "caps": [(xa + ox, ya + oy, xb + ox, yb + oy, w0, w1, c) for xa, ya, xb, yb, w0, w1, c in CAPS.get(n, [])],
            "strokes": [(wd, c, [(x + ox, y + oy) for x, y in pts]) for wd, c, pts in STROKES.get(n, [])],
            "bumps": [(cx + ox, cy + oy, rx, ry, hh, seg) for cx, cy, rx, ry, hh, seg in BUMPS.get(n, [])],
            "origin": (ORIGIN_PX[n][0] + ox, ORIGIN_PX[n][1] + oy) if n in ORIGIN_PX else None,
        }
    return out


# ------------------------------------------------------------------ 재기
def _measure(spec, only=None):
    """기준 그림에서 항목별 윤곽·구멍·안쪽 면·대표색을 잰다(형태와 대표색만, 픽셀은 가져오지 않는다)."""
    from scipy import ndimage as ndi
    ref_all = partlib.load_ref(spec)
    fig_all = partlib.figure_mask(ref_all)
    H, W = fig_all.shape
    st = ndi.generate_binary_structure(2, 1)
    tabs = _tables(spec)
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
        gx0, gy0 = max(0, x0 - RECT_GROW_PX), max(0, y0 - RECT_GROW_PX)
        gx1, gy1 = min(W, x1 + RECT_GROW_PX), min(H, y1 + RECT_GROW_PX)
        m[gy0 - cy0:gy1 - cy0, gx0 - cx0:gx1 - cx0] = fig_all[gy0:gy1, gx0:gx1]
        lab, n = ndi.label(m)
        if n > 1:
            sizes = ndi.sum(m, lab, range(1, n + 1))
            m = lab == (1 + int(np.argmax(sizes)))
        # 다듬은 값(0~1)을 그대로 넘겨 0.5 높이의 등고선을 딴다. 먼저 0/1 로 끊으면 윤곽이 반 픽셀 계단이 되어 가장자리가 구불거린다
        smooth = lambda k: ndi.gaussian_filter(k.astype(float), FINE_SMOOTH_PX)
        tight = ndi.binary_fill_holes((mn < FINE_EDGE_MAX) & m)
        fine_outer = partlib.contours_of(smooth(tight), 40, FINE_EPS_PX)[0] + off
        # 구멍: 텍스처에서 투명으로 뚫는다(판은 나중에 칠한 윤곽에서 다시 만든다: _geo_from_mask)
        hmin = cfg["hole_min"] if cfg["hole_min"] is not None else 2.0
        hl, hn = ndi.label(m & (mn >= hmin) & ndi.binary_erosion(tight, iterations=2))
        hareas = ndi.sum(np.ones_like(hl), hl, range(1, hn + 1)) if hn else []
        fine_holes = []
        for i in range(1, hn + 1):
            a = int(hareas[i - 1])
            if a < FINE_HOLE_MIN_PX:
                continue
            hm = hl == i
            cs = partlib.contours_of(smooth(hm), 4, FINE_EPS_PX)
            if cs:
                fine_holes.append(cs[0] + off)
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
        if tabs[name]["origin"]:
            origin = tabs[name]["origin"]
        else:
            top_y = fine_outer[:, 1].min()
            origin = (float(fine_outer[fine_outer[:, 1] <= top_y + 2.0][:, 0].mean()), float(top_y))
        out[name] = {"fine_outer": fine_outer, "fine_holes": fine_holes,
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
    tabs = _tables(spec)
    masks = {}                                              # 항목별 칠한 윤곽(1배, 불리언)과 그 왼쪽 위 픽셀 → 판 다각형을 여기서 만든다
    swatch_y = h - SWATCH_BOTTOM_PX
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
        tb = tabs[name]
        for cn, pts in tb["polys"]:
            if cn == "hole":
                md.polygon(P(pts), fill=0)
        pre = np.asarray(mk) > 0                            # 살을 놓기 전의 윤곽(틀). 살의 속 색은 틀 위에는 칠하지 않는다
        for wd, _c, pts in tb["strokes"]:                  # 손으로 적은 금속 살(줄세공): 윤곽에 보탠다. 먹선·명암은 아래에서 윤곽과 똑같이 생긴다
            pp = P(pts)
            md.line(pp, fill=255, width=max(1, int(round(wd * S))), joint="curve")
            for qx, qy in (pp[0], pp[-1]):
                md.ellipse([qx - wd * S / 2, qy - wd * S / 2, qx + wd * S / 2, qy + wd * S / 2], fill=255)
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
        for rx0, ry0, rx1, ry1, cn in tb["rects"]:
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
        base_im = im.copy()
        for wd, cn, pts in tb["strokes"]:                  # 금속 살의 속 색(가장자리는 아래 7)에서 먹선이 덮는다)
            if cn:
                d.line(P(pts), fill=col[cn], width=max(1, int(round(wd * S))), joint="curve")
        if tb["strokes"]:
            im.paste(base_im, mask=Image.fromarray((pre * 255).astype(np.uint8)))
            d = ImageDraw.Draw(im)
        # 그리는 순서: 채운 타원(넓은 바탕) → 다각형 → 타원 테 → 선 → 붓 자국
        ebox = lambda cx, cy, rx, ry: [(cx - rx) * S + S / 2 - X0, (cy - ry) * S + S / 2 - Y0, (cx + rx) * S + S / 2 - X0, (cy + ry) * S + S / 2 - Y0]
        for cx, cy, rx, ry, lw, cn in tb["ellipses"]:
            if lw <= 0:
                d.ellipse(ebox(cx, cy, rx, ry), fill=col[cn])
        for cn, pts in tb["polys"]:
            if cn != "hole":
                d.polygon(P(pts), fill=col[cn])
        for cx, cy, rx, ry, lw, cn in tb["ellipses"]:
            if lw > 0:
                d.ellipse(ebox(cx, cy, rx, ry), outline=col[cn], width=max(1, int(round(lw * S))))
        for xa, ya, xb, yb, lw, cn in tb["lines"]:
            d.line(P([(xa, ya), (xb, yb)]), fill=col[cn], width=max(1, int(round(lw * S))))
        for xa, ya, xb, yb, w0, w1, cn in tb["caps"]:      # 붓 자국: 굵기가 변하는 원판을 촘촘히 찍는다
            n_st = max(2, int(np.hypot(xb - xa, yb - ya) * S) + 1)
            for t in np.linspace(0, 1, n_st):
                qx, qy = P([(xa + (xb - xa) * t, ya + (yb - ya) * t)])[0]
                r = (w0 + (w1 - w0) * t) * S / 2
                d.ellipse([qx - r, qy - r, qx + r, qy + r], fill=col[cn])
        a = np.asarray(im).copy()
        # 7) 바깥 먹선(구멍 둘레 포함): 밝은 쪽 가장자리는 가늘고 그늘 쪽은 굵다. 윤곽 밖은 먹선 색으로 번지게 두고 투명 처리
        ow = (cfg["ow"][1] + (cfg["ow"][0] - cfg["ow"][1]) * lit) * OW_SCALE
        if cfg.get("ow_thin"):
            halfw = ndi.maximum_filter(edt, size=int(2 * cfg["ow"][1] * S) + 1)      # 그 자리 살의 반폭(가까운 곳의 가장 깊은 값)
            ow = np.minimum(ow, np.maximum(1.0, halfw * cfg["ow_thin"]))
        a[edt < ow] = col["ink"]
        near = ndi.binary_dilation(solid, iterations=4 * S)
        reg_rgb = rgb[Y0:Y1, X0:X1]
        reg_rgb[near] = a[near]
        # 투명 경계를 계단 없이: 알파를 0/255 로 끊지 않고 "경계까지의 부호 있는 거리"로 적는다(경계 = 0.5).
        # 재질은 여전히 0.5 에서 자르기만 한다(반투명 없음). 텍스처 보간이 경계를 픽셀보다 곱게 되살린다
        masks[name] = (solid.reshape(ch // S, S, cw // S, S).mean((1, 3)) > 0.5, (X0 // S, Y0 // S))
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
        rgb[(swatch_y - SWATCH_HALF_PX) * S:(swatch_y + SWATCH_HALF_PX) * S,
            (sx - SWATCH_HALF_PX) * S:(sx + SWATCH_HALF_PX) * S] = side
        alpha[(swatch_y - SWATCH_HALF_PX) * S:(swatch_y + SWATCH_HALF_PX) * S,
              (sx - SWATCH_HALF_PX) * S:(sx + SWATCH_HALF_PX) * S] = 255
    out_rgb = np.asarray(Image.fromarray(rgb).resize((w, h), Image.LANCZOS))
    out_back = np.asarray(Image.fromarray(back_rgb).resize((w, h), Image.LANCZOS))
    out_a = np.asarray(Image.fromarray(alpha).resize((w, h), Image.BOX))
    # 위 절반 = 앞 면 그림, 아래 절반 = 뒤 면 그림(같은 윤곽, 민면). 텍스처 크기 w x 2h
    return np.vstack([np.dstack([out_rgb, out_a]), np.dstack([out_back, out_a])]), masks


def _geo_from_mask(mask, off, eps):
    """칠한 윤곽(텍스처의 투명 경계와 같은 마스크)에서 판 다각형을 만든다: 바깥은 GEO_MARGIN_PX 넓혀 단순화, 구멍은 그만큼 좁혀서.
    텍스처에서 투명인 곳(손으로 적은 'hole' 다각형 포함)은 판에서도 실제로 비어 있게 된다."""
    from scipy import ndimage as ndi
    off = np.asarray(off, float)
    lab, n = ndi.label(mask)
    if n > 1:
        mask = lab == (1 + int(np.argmax(ndi.sum(mask, lab, range(1, n + 1)))))
    outer = partlib.contours_of(ndi.binary_dilation(mask, iterations=GEO_MARGIN_PX), 40, eps)[0] + off
    hl, hn = ndi.label(ndi.binary_fill_holes(mask) & ~mask)
    holes = []
    for i in range(1, hn + 1):
        hm = hl == i
        if hm.sum() < GEO_HOLE_MIN_PX:
            continue
        cs = partlib.contours_of(ndi.binary_erosion(hm, iterations=GEO_MARGIN_PX), 40, HOLE_EPS_PX)
        if cs and len(cs[0]) >= 4:
            holes.append(cs[0] + off)
    return outer, holes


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
    tex, masks = _paint(spec, meas)
    img = partlib.image_from_array(PART, "accessory_tex", tex)
    mat = partlib.flat_material("accessory_mat", image=img, use_alpha=True)
    tabs = _tables(spec)
    swatch_y = spec["ref_size"][1] - SWATCH_BOTTOM_PX
    for i, it in enumerate(spec["items"]):
        name = it["name"]
        ms = meas[name]
        outer, holes = _geo_from_mask(masks[name][0], masks[name][1], ITEMS[name].get("geo_eps", OUTER_EPS_PX))
        _plate("accessory_" + name, spec, outer, holes, ITEMS[name]["thick"], ms["origin_px"],
               (SWATCH_X0_PX + i * SWATCH_STEP_PX, swatch_y), mat, tabs[name]["bumps"])
    return meas
