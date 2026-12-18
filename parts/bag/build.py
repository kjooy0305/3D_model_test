"""크로스백 제작 코드.  build(spec) 하나를 내놓는다.  (위치만 움직이는 부위 = rigid)

만드는 방법 (RULES 6번을 지키는 방식)
1. 기준 그림 두 장(앞·옆)에서 **재는 것**: 몸통의 좌우 끝(앞 그림)과 앞뒤 끝(옆 그림)을 높이별로 읽은 표,
   손잡이·옆 고리의 바깥/안쪽 선 위의 점, 참의 높이별 폭(바깥 윤곽 1개), 요소별 대표색,
   그리고 요소(물체)마다 뚜렷이 구분되는 밝은 면의 윤곽 **4개 이하**(아래 *_F1 ~ *_F4 상수. 숫자로 옮겨 적었다).
2. 형태: 몸통은 높이마다 "앞 그림의 폭 x 옆 그림의 두께"인 둥근 네모 고리를 쌓는다(두 각도 모두 맞는 입체).
   앞 그림은 위에서 내려다본 그림이라 아랫변이 옆 그림보다 50px 낮다. 그래서 아랫변을 앞쪽 모서리만 낮추고
   (BOT_FRONT) 뒤쪽은 옆 그림 높이(BOT_BACK)에 둔다.
3. 텍스처: 아래 상수(다각형, 선, 타원, 그라데이션 색)로 코드가 새로 그린다. 기준 그림의 픽셀은 쓰지 않는다.
   앞 그림 좌표로 그린 판(FRONT), 옆 그림 좌표로 그린 판(SIDE), 뒷면 판(BACK)을 한 장에 넣고,
   면이 향하는 쪽에 따라 고른다.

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
TOP_L, TOP_R = 131.0, 150.0
BOT_L, BOT_R = 553.0, 602.0
# 아랫변: 뒤쪽 모서리는 옆 그림의 높이(sy 534 = fy 553), 앞쪽 모서리는 앞 그림에서 잰 곡선(fx, fy).
BOT_BACK = 553.0
BOT_FRONT = [(62, 553), (80, 560), (140, 576), (200, 584), (260, 593), (320, 600), (400, 602), (455, 600), (485, 596)]
# 바닥면: 앞 모서리는 앞 그림의 아랫변 높이, 뒤 모서리는 옆 그림의 아랫변 높이. 그 사이를 잇는 곡선
# (깊이 비율 0=앞 1=뒤, 앞 그림 높이를 따르는 몫). 3회차: 얇은 판 자락(두께 6px)을 없애고 바닥면 전체를 앞으로 처지게 했다
# (자락은 옆에서 가시, 뒤에서 따로 달린 판으로 보였다. 도구 점수는 0.7점 낮지만 어느 각도에서나 한 덩어리로 보인다).
BOT_SAG = [(0.0, 1.0), (0.5, 0.15), (1.0, 0.0)]
SIDE_DZ = (0.0,)         # 고리 옆 변의 중간 점(깊이 비율 0.5 = BOT_SAG 의 꺾이는 자리)
# t(0=윗변, 1=아랫변) 별 앞 그림 좌우 끝 fx
BODY_X = [(0.00, 115, 478), (0.03, 86, 500), (0.08, 70, 508), (0.20, 62, 513), (0.40, 57, 512),
          (0.60, 49, 508), (0.80, 43, 507), (0.93, 43, 507), (0.98, 50, 500), (1.00, 62, 485)]
# t 별 옆 그림 앞뒤 끝 sx (왼쪽 = 앞). 아래가 두껍고 위가 얇다. 여기의 t 는 옆 그림의 높이(SIDE_TOP~SIDE_BOT) 기준.
# 몸통의 모든 점은 자기 높이에서 이 표를 읽는다(앞 그림의 기울기 때문에 옆 실루엣이 부풀지 않게).
SIDE_TOP, SIDE_BOT = 100.0, 534.0
BODY_FRONT_INSET = 2.5    # 옆 그림의 앞 끝은 띠·버클까지 포함한 것이라 몸통 앞면은 그만큼 뒤에 둔다(px)
BODY_Y = [(0.00, 40, 128), (0.03, 32, 130), (0.06, 23, 135), (0.10, 18, 143), (0.15, 14, 147), (0.20, 11, 150),
          (0.27, 7, 156), (0.33, 4, 161), (0.40, 1, 164), (0.45, 0, 171), (0.52, 2, 176), (0.60, 0, 181),
          (0.66, 1, 185), (0.72, 2, 189), (0.80, 1, 184), (0.84, 0, 179), (0.87, 2, 168), (0.90, 10, 166),
          (0.93, 13, 152), (0.96, 18, 148), (0.98, 23, 140), (1.00, 32, 134)]
BODY_T = [0.0, 0.03, 0.08, 0.20, 0.33, 0.45, 0.60, 0.72, 0.80, 0.86, 0.93, 0.98, 1.0]
RING_N = 20            # 고리 한 바퀴의 점 수(앞·뒤 변 5점씩, 옆 변 1점씩, 모서리마다 깎은 점 2개)
RING_R = 6.0           # 모서리를 깎는 크기(px, 좌우 방향). 깎은 면은 먹선색으로 칠해 앞·옆 어느 쪽에서 봐도 바깥 먹선이 된다
RING_RZ = 3.5          # 깎는 크기(앞뒤 방향). 옆 그림의 바깥 먹선은 3~4px 라 좌우보다 작게 깎는다

# 덮개: 몸통 위쪽 3분의 1 을 덮는 껍질. 아랫변의 왼쪽/오른쪽 끝 높이(fy), 몸통보다 부푼 두께(px)
FLAP_BOT_L, FLAP_BOT_R = 252.0, 290.0
FLAP_PUFF = 1.5
FLAP_S = [0.0, 0.05, 0.14, 0.35, 0.65, 1.0]

# ------------------------------------------------------------------ 띠·버클·장식 (앞 그림)
STRAP_L_LEFT = [(143, 128), (125, 255), (103, 420), (98, 580)]      # 왼쪽 세로 띠의 왼변
STRAP_L_RIGHT = [(187, 128), (160, 260), (146, 420), (158, 584)]    # 오른변
STRAP_L_FY = [126, 160, 200, 255, 300, 360, 420, 480, 530, 557]
STRAP_R = dict(x0=334, x1=374, fy0=395, fy1=566)                    # 오른쪽 짧은 띠
PLATE = [(110, 258), (166, 258), (163, 345), (147, 429), (98, 429), (100, 350)]   # 은색 버클 판의 바깥(먹선 포함)
PLATE_GAP = (126, 280, 150, 300)                                    # 버클 틀 안의 빈 칸
PLATE_BARS = [((125, 265, 153, 279), (186, 176, 176)), ((152, 262, 163, 288), (242, 237, 235))]   # 틀의 윗대·오른대
PLATE_MARKS = [(118, 326, 146, 340), (113, 345, 141, 358), (113, 364, 141, 370)]
# 가운데 마름모 장식(네 변이 안으로 오목한 별꼴): 꼭짓점과 변 가운데 점
DIAMOND = [(240, 403), (256, 440), (284, 462), (256, 488), (235, 518), (221, 494), (192, 455), (224, 428)]
DIAMOND_INNER = [(226, 462), (237, 466), (233, 497), (213, 466)]    # 안쪽에 비치는 가죽색 면
LOCK = (342, 392, 378, 440)                                         # 붉은 자물쇠
LOCK_HOLE = dict(cx=360, cy=404, rx=6, ry=5)
# 자물쇠 위 걸쇠 자리(어두운 면)와 은색 다리 2개, 덮개 징에서 내려오는 암적색 끈·분홍 끈·은색 대롱
LOCK_SHACKLE = dict(rect=(348, 362, 376, 394), color=(62, 48, 47), legs=[[(351, 384), (352, 410)], [(373, 384), (374, 410)]],
                    leg_w=2.5)
RIBBON = dict(lines=[([(372, 266), (385, 262), (397, 257)], 4.0, (97, 66, 74)), ([(378, 270), (402, 268)], 5.0, (140, 100, 108)),
                     ([(371, 268), (368, 284)], 3.0, (184, 162, 165)), ([(367, 306), (370, 334)], 1.5, (201, 186, 186)),
                     ([(372, 306), (376, 334)], 1.5, (201, 186, 186))])
# 왼쪽 옆 고리의 은색 버클(고리 + 소용돌이 혀)과 오른쪽 옆 고리의 네모 버클 틀
LOOP_BUCKLE_L = dict(back=[(50, 222), (66, 216), (70, 236), (64, 274), (47, 272), (46, 245)], ring=(60, 228, 6.5, 6.5),
                     ring_hole=(60, 228, 3.0, 3.0), tongue=(55, 256, 6.0, 13.0), curl=(55, 253, 2.5, 3.0),
                     color=(202, 187, 187))
LOOP_BUCKLE_R = dict(back=(500, 247, 524, 287), inner=(505, 252, 512, 282), inner_color=(120, 105, 108))
# 왼쪽 참 머리(네 잎 장식): 위 쐐기 다각형, 좌우 둥근 잎(타원)과 가운데 먹색 축, 잎 사이 먹선
CHL_HEAD = dict(color=(212, 204, 203),
                top=[(27, 565), (23, 578), (24, 583), (30, 584), (31, 574), (40, 574), (41, 584), (47, 584), (45, 574),
                     (41, 565), (36, 571), (30, 571)],
                lobes=[(17, 596, 9.0, 9.0), (47, 596, 9.0, 9.0)], hubs=[(18, 596, 5.5, 4.0), (47, 596, 4.5, 4.0)],
                bars=[[(27, 583), (27, 610)], [(37, 583), (37, 610)]], bar_w=2.5)
CROSS_BACK = [(340, 350), (364, 336), (376, 306), (382, 306), (392, 354), (394, 370), (384, 376), (366, 366),
              (348, 376), (340, 368)]                               # 오른쪽 날개 버클의 바깥(먹선 포함)
CROSS_SPIKE = [(366, 280), (372, 280), (374, 312), (364, 312)]
CLASP_BACK = dict(cx=247, cy=360, rx=13, ry=29)                     # 가운데 잠금 고리의 바깥(먹선 포함)
RIVETS = [(145, 241, 5), (262, 248, 5), (432, 262, 5)]
STRAP_LIFT, PLATE_LIFT = 1.5, 3.5     # 띠·쇠붙이를 몸통 앞면에서 띄우는 거리(px). 1px = 0.45mm
# 작은 쇠붙이(앞 그림에서 잰 네모/타원과 그 색): (x0, y0, x1, y1, 색, 꼴)
FRONT_MARKS = [
    (488, 247, 495, 265, (203, 193, 190), "e"),    # 오른쪽 고리의 조임쇠
    (513, 252, 518, 280, (189, 176, 176), "r"),
    (495, 287, 501, 294, (208, 199, 197), "e"),
    (488, 305, 500, 309, (176, 163, 164), "r"),
    (361, 290, 372, 306, (201, 186, 186), "e"),    # 날개 버클 위 갈고리
    (215, 374, 223, 396, (176, 164, 164), "r"),
]
DIAMOND_MARKS = [(227, 448, 244, 479, (149, 138, 136), "e"), (207, 462, 216, 478, (138, 129, 130), "e")]
# 밝은 면 안의 세로 그라데이션: (fy, 색)
PLATE_GRAD = [(262, (203, 195, 195)), (300, (220, 214, 214)), (318, (233, 230, 228)), (360, (234, 230, 229)),
              (372, (224, 219, 216)), (410, (222, 216, 214)), (428, (186, 181, 180))]
FLAP_F2_GRAD = [(133, (235, 222, 223)), (158, (225, 212, 212)), (170, (194, 175, 176)), (257, (186, 168, 168))]
RIM = ((196, 184, 184), 2.0)    # 흰 면 둘레의 중간색 테(색, 굵기)

# ------------------------------------------------------------------ 손잡이 (앞 그림의 바깥 선·안쪽 선 위의 점)
HANDLE = [((150, 137), (210, 137)), ((150, 125), (210, 125)), ((156, 101), (205, 101)), ((166, 77), (205, 77)),
          ((177, 53), (207, 53)), ((195, 22), (218, 36)), ((225, 13), (245, 34)), ((270, 6), (270, 38)),
          ((300, 3), (300, 42)), ((360, 3), (360, 45)), ((390, 5), (390, 47)), ((420, 10), (420, 43)),
          ((437, 17), (434, 44)), ((452, 25), (445, 47)), ((466, 38), (449, 52)), ((470, 53), (450, 58)),
          ((472, 77), (443, 77)), ((472, 101), (429, 101)), ((468, 125), (421, 125)), ((466, 150), (418, 150))]
HANDLE_SQUASH = 0.975       # 옆 그림의 손잡이가 조금 낮아서 살짝만 누른다(1회차의 0.935 는 납작했다)
HANDLE_LEG = (5, 14)        # 이 번호 앞/뒤는 다리(어두운 바탕 + 빛 받는 면)
OUTLINE_W = 11.0            # 바깥 먹선 굵기(절반은 형태 밖으로 나가 안 보인다)
HANDLE_BASE = [(158, 203), (428, 466)]   # 손잡이 밑 받침(옆 그림 sy 80~100 의 회색 덩어리) fx 범위
HANDLE_BASE_FY, HANDLE_BASE_SX = (100, 126), (66, 96)
# 몸통 어깨(옆 그림에서 몸통 윗변은 sy 100 인데 앞 그림 기준 윗변은 그보다 12px 낮다. 손잡이 다리 뒤에 숨는 받침으로 메운다)
SHOULDER_FY, SHOULDER_SX = (119, 134), (42, 126)
# 손잡이 밑 고리(은색 테): (네모, 색)
FOOT_MARKS = [((433, 130, 453, 141), (237, 234, 232)), ((429, 113, 458, 126), (140, 121, 122)),
              ((424, 136, 431, 148), (160, 145, 146)), ((436, 142, 451, 146), (164, 152, 157)),
              ((162, 102, 187, 110), (161, 145, 146)), ((155, 111, 187, 129), (166, 153, 152)),
              ((183, 109, 191, 126), (250, 249, 249))]
# 옆 그림에서 잰 손잡이 두 개의 앞뒤 위치: (fy 99 에서의 sx 중심, 위로 갈수록 기우는 정도 sx/px, 반 두께)
HANDLE_FRONT = dict(c=43.0, lean=3.0 / 40.0, half=17.5)
HANDLE_BACK = dict(c=130.5, lean=5.0 / 60.0, half=11.0)     # (2회차 값. 3회차부터 뒤 손잡이는 아래 HANDLE_BACK_V 를 쓴다)
# 뒤 손잡이: 옆 그림에서 뒤집힌 V 고리. 다리마다 높이 sy 별 앞뒤 중심 sx (옆 그림에서 잰 값), 반 두께(px)
HANDLE_BACK_V = dict(left=[(14, 123), (33, 118), (45, 112), (60, 106), (81, 101), (96, 100), (118, 99)], left_half=5.0,
                     right=[(14, 123), (33, 132), (45, 135), (60, 133), (81, 130), (96, 127), (118, 126)], right_half=9.5,
                     apex_sx=123.0, leg_k=(4, 15))      # leg_k: HANDLE 의 이 번호 앞은 왼 다리, 뒤는 오른 다리
HANDLE_BACK_TOP_FY = 31.0   # 뒤 손잡이 꼭대기(옆 그림 sy 12). 앞에서는 앞 손잡이 띠 뒤에 숨는다
HANDLE_BACK_MIN_W = 6.0
# 옆 고리(끈): 앞 그림에서 줄마다 잰 (바깥 선 점, 안쪽 선 점). 옆 그림에서의 중심 sx 와 반 폭.
LOOP_L = [((62, 212), (62, 280)), ((48, 225), (48, 283)), ((36, 248), (38, 281)), ((24, 256), (30, 293)),
          ((12, 276), (22, 312)), ((3, 300), (18, 330)), ((0, 330), (15, 345)), ((0, 370), (15, 372)),
          ((0, 400), (18, 388)), ((8, 418), (26, 397)), ((24, 422), (36, 386)), ((44, 426), (46, 380)),
          ((58, 428), (58, 378))]
LOOP_R = [((505, 238), (505, 334)), ((518, 248), (518, 332)), ((536, 288), (526, 330)), ((548, 308), (531, 355)),
          ((556, 330), (537, 368)), ((563, 358), (542, 390)), ((568, 395), (546, 405)), ((566, 429), (542, 420)),
          ((560, 445), (536, 440)), ((548, 468), (530, 450)), ((536, 481), (522, 459)), ((520, 488), (514, 461)),
          ((505, 497), (505, 452))]
# 오른쪽 고리에 달린 둥근 꼬리표와 그 끈
TAG = dict(cx=543, cy=503, rx=9.5, ry=15.0, string=((547, 470), (543, 490)), color=(79, 68, 71))
LOOP_SX, LOOP_HALF = 80.0, 13.0
# 어깨끈 꼬투리(의상 하네스와 이어질 자리). 앞 그림에서는 오른쪽 위로, 옆 그림에서는 앞쪽으로 나간다.
STUB = dict(a=(455, 39, 33), b=(602, 46, -14), h=20.0, thick=6.0)   # (fx, fy, sx)

# ------------------------------------------------------------------ 참 (아래로 달린 것)
CHARM_SX = 160.0                                                    # 옆 그림에서 참이 달린 앞뒤 위치
# 왼쪽 사슬(고리가 이어진 모양): 높이별 (fy, 왼쪽 fx, 오른쪽 fx)
CHAIN_L = [(425, 35, 45), (447, 35, 45), (462, 30, 38), (478, 27, 39), (492, 21, 43), (505, 21, 43),
           (515, 28, 38), (530, 27, 38), (540, 21, 43), (552, 24, 41), (560, 25, 40)]
# 사슬 고리와 머리 가운데의 밝은 토막: (네모, 색)
CHAIN_L_MARKS = [((28, 460, 32, 484), (196, 186, 184)), ((28, 494, 34, 513), (225, 219, 220)),
                 ((31, 522, 34, 542), (179, 166, 166)), ((28, 583, 36, 611), (209, 196, 193))]
CHAIN_R_MARKS = [((485, 493, 494, 528), (195, 183, 181)), ((489, 536, 492, 575), (215, 202, 199))]
CHARM_L = dict(pivot=(40, 425), rows=(562, 697), win=(0, 64),
               ys=[562, 570, 578, 582, 587, 593, 600, 605, 609, 612, 618, 630, 645, 660, 675, 688, 697])   # 폭을 재는 높이(머리의 네 잎이 살도록 촘촘히)
CHARM_R = dict(pivot=(496, 468), chain_to=(490, 577), chain_w=9.0, rows=(590, 692), win=(468, 508),
               side_rows=(541, 658), side_win=(138, 184), model=(575, 684),
               side_ys=[541, 546, 553, 560, 565, 571, 577, 584, 592, 604, 620, 636, 650, 658])   # 옆 그림에서 폭을 재는 높이(날개가 살도록)
CHARM_LEVELS = 14
CHARM_L_HALF = 2.5      # 왼쪽 참의 앞뒤 반 두께(px). 납작한 쇠 장식이라 얇게(2회차는 폭의 18% 라 옆에서 육각 덩어리로 보였다)

# ------------------------------------------------------------------ 색 (기준 그림 영역별로 잰 값)
C_FLAP = (97, 88, 93)            # 덮개 앞면(선 없는 곳의 중앙값)
C_BODY = (90, 82, 87)            # 주머니 면
C_BODY_LOW = (78, 71, 76)        # 아래 끝
C_LEATHER_MID = (84, 76, 81)     # 무늬 없는 면(윗면·아랫면)
C_FLAP_SIDE = (46, 42, 45)       # 덮개 오른쪽 옆면(그늘)
C_GUSSET_R = (78, 72, 74)
C_GUSSET_L = (80, 72, 76)
C_BOTTOM = (72, 66, 70)
C_FLAP_SHADOW = (60, 53, 57)     # 덮개 끝 아래 그림자
C_STRAP_UP = (78, 71, 78)
C_STRAP_LOW = (65, 52, 58)
C_STRAP_R = (68, 59, 63)
C_LOOP = (84, 74, 79)
C_INK = (24, 20, 22)
C_HANDLE_EDGE = (62, 51, 53)
C_HANDLE_TOP = (99, 87, 94)
C_SILVER = (219, 212, 212)
C_CAP = (134, 121, 125)
C_SILVER_MID = (182, 172, 170)
C_LOCK = (104, 64, 73)
C_NEARWHITE = (250, 249, 249)
C_CHARM_MID = (187, 171, 166)
C_CHARM_INK = (38, 32, 29)
C_STUB = (135, 120, 122)
C_RIVET = (201, 163, 163)
C_SIDE_UP = (84, 75, 79)
C_SIDE_LOW = (98, 88, 92)
C_SIDE_BOTTOM = (80, 70, 74)
C_SIDE_STRAP = (86, 76, 79)
C_SIDE_HANDLE = (73, 66, 70)
C_BACK = (84, 76, 81)

# ------------------------------------------------------------------ 밝은 면의 윤곽 (물체마다 4개 이하)
# 앞 그림에서 밝기 0.45 이상인 덩어리의 바깥 윤곽을 1.3px 로 단순화해 숫자로 옮긴 것. color = 그 면의 중앙값.
# bag_flap: 윗변의 빛, 왼쪽 모서리의 빛, 오른쪽 위의 빛, 오른쪽 모서리의 흐린 빛
FLAP_F1 = dict(color=(240, 230, 229), pts=[(218, 138), (248, 138), (342, 144), (391, 150), (392, 152), (337, 152), (290, 160), (188, 158), (190, 153), (199, 146)])
FLAP_F2 = dict(color=(198, 181, 182), pts=[(120, 133), (145, 134), (142, 146), (137, 154), (126, 156), (99, 158), (92, 154), (88, 165), (78, 221), (78, 234), (82, 240), (92, 248), (107, 252), (106, 254), (100, 254), (112, 256), (108, 258), (90, 254), (82, 250), (76, 244), (72, 233), (74, 210), (82, 161), (86, 154), (97, 142)])
FLAP_F3 = dict(color=(177, 158, 160), pts=[(398, 153), (437, 154), (488, 162), (470, 170), (458, 186), (450, 184), (448, 195), (446, 198), (444, 196), (445, 184), (440, 192), (440, 182), (400, 179), (400, 176), (406, 174), (442, 168), (436, 165), (437, 160), (417, 154)])
FLAP_F4 = dict(color=(144, 127, 130), pts=[(474, 171), (480, 172), (472, 180), (466, 190), (455, 256), (454, 247), (450, 248), (449, 244), (447, 250), (446, 244), (456, 191), (458, 186)])
# bag_straps: 은색 버클 판, 오른쪽 날개 버클, 띠 윗면의 빛, 가운데 잠금 고리
STRAP_F1 = dict(color=(226, 221, 219), pts=[(120, 262), (126, 262), (120, 277), (120, 285), (124, 288), (122, 298), (126, 302), (142, 304), (146, 297), (148, 298), (150, 297), (151, 290), (156, 291), (154, 323), (155, 324), (157, 320), (160, 321), (160, 340), (156, 349), (152, 352), (150, 356), (144, 384), (142, 420), (139, 426), (126, 424), (123, 422), (112, 424), (102, 421), (103, 416), (109, 420), (110, 419), (102, 411), (106, 383), (104, 383), (102, 396), (102, 354), (108, 309), (113, 304), (116, 307), (116, 293), (118, 287), (114, 284), (112, 279), (116, 266)])
STRAP_F2 = dict(color=(222, 217, 214), pts=[(378, 311), (378, 326), (374, 340), (372, 341), (372, 346), (376, 354), (381, 358), (386, 336), (388, 336), (386, 356), (389, 356), (392, 360), (390, 368), (387, 372), (384, 372), (382, 364), (376, 360), (367, 362), (360, 360), (354, 362), (352, 367), (349, 368), (348, 372), (345, 372), (342, 367), (344, 354), (348, 352), (350, 358), (356, 358), (364, 349), (368, 342), (372, 339)])
STRAP_F3 = dict(color=(145, 132, 136), pts=[(154, 132), (172, 132), (188, 134), (178, 148), (174, 152), (147, 148), (141, 154), (140, 152)])
STRAP_F4 = dict(color=(206, 197, 195), pts=[(248, 334), (252, 335), (252, 342), (258, 351), (258, 363), (253, 368), (246, 369), (244, 380), (248, 376), (246, 374), (246, 371), (251, 372), (252, 370), (254, 371), (248, 385), (244, 388), (242, 385), (242, 367), (236, 362), (236, 354), (240, 344), (245, 342), (238, 352), (238, 359), (243, 366), (250, 366), (254, 362), (256, 355), (246, 344), (250, 339), (246, 337)])
# bag_ornament: 마름모의 은색 테, 위쪽 능선
ORN_F1 = dict(color=(211, 204, 201), pts=[(224, 425), (226, 425), (226, 427), (206, 452), (210, 452), (221, 440), (222, 442), (220, 449), (222, 452), (222, 458), (221, 460), (206, 458), (202, 459), (222, 495), (225, 496), (230, 502), (237, 470), (238, 499), (240, 504), (256, 483), (276, 466), (274, 464), (261, 466), (250, 462), (246, 468), (240, 484), (242, 467), (245, 460), (252, 458), (261, 460), (270, 456), (278, 458), (282, 462), (280, 468), (254, 489), (235, 516), (230, 512), (206, 469), (194, 457), (194, 454), (199, 452)])
ORN_F2 = dict(color=(199, 188, 185), pts=[(240, 404), (246, 410), (246, 416), (258, 434), (266, 453), (264, 454), (258, 454), (252, 432), (241, 416), (240, 417), (246, 431), (244, 436), (242, 437), (242, 430), (238, 426), (232, 428), (234, 432), (234, 436), (232, 435), (231, 432), (230, 434), (232, 424), (228, 420)])
# bag_handle: 왼쪽 다리의 빛 받는 면, 오른쪽 다리의 면, 꼭대기 왼쪽의 흰 빛, 어깨끈 꼬투리의 흰 빛
HANDLE_F1 = dict(color=(170, 152, 153), pts=[(204, 21), (208, 22), (204, 28), (208, 28), (208, 30), (206, 35), (200, 68), (190, 96), (189, 98), (165, 98), (188, 36), (195, 26)])
HANDLE_F2 = dict(color=(142, 124, 126), pts=[(454, 49), (461, 48), (462, 50), (456, 54), (452, 72), (454, 74), (456, 72), (458, 74), (465, 64), (468, 67), (470, 74), (470, 112), (468, 116), (466, 116), (462, 120), (456, 116), (434, 112), (436, 100), (442, 92), (448, 73)])
HANDLE_F3 = dict(color=(250, 249, 249), pts=[(276, 9), (278, 9), (276, 16), (266, 21), (267, 24), (275, 24), (276, 25), (266, 34), (245, 32), (222, 26), (212, 24), (210, 20), (216, 18)])
HANDLE_F4 = dict(color=(250, 249, 249), pts=[(452, 26), (516, 30), (520, 33), (517, 38), (510, 42), (471, 42), (465, 40)])
# bag_charms(왼쪽 참): 송곳 날, (십자 머리 = 3회차부터 CHL_HEAD 의 타원·다각형 상수로 그린다), 사슬 맨 위 고리
CHL_F1 = dict(color=(185, 168, 162), pts=[(24, 613), (26, 613), (26, 638), (31, 648), (36, 641), (38, 620), (36, 616), (34, 628), (31, 634), (26, 620), (28, 614), (35, 614), (38, 612), (38, 618), (42, 616), (44, 619), (36, 674), (32, 690), (28, 680), (20, 625), (20, 619)])
CHL_F3 = dict(color=(250, 249, 249), pts=[(42, 424), (44, 449), (40, 464), (36, 459), (36, 446), (42, 433), (40, 426)])
# bag_charms_2(오른쪽 참): 송곳 날, 날의 밝은 옆면, 사슬 맨 위 고리
CHR_F1 = dict(color=(198, 183, 180), pts=[(496, 581), (498, 581), (500, 590), (502, 623), (498, 628), (498, 631), (494, 656), (488, 682), (482, 661), (480, 628), (486, 620), (488, 613), (496, 609)])
CHR_F2 = dict(color=(220, 211, 209), pts=[(482, 595), (484, 595), (482, 609), (486, 613), (486, 616), (478, 627), (477, 632), (474, 621), (474, 603)])
CHR_F3 = dict(color=(197, 186, 179), pts=[(488, 466), (504, 474), (506, 482), (502, 488), (488, 484), (486, 469)])

# ------------------------------------------------------------------ 앞 그림의 그늘 면과 선 (눈으로 읽은 점)
ZONE_FLAP_SIDE = [(476, 172), (497, 162), (512, 180), (515, 250), (508, 275), (462, 285), (462, 255), (466, 200)]
ZONE_GUSSET_R = [(450, 292), (512, 285), (510, 500), (498, 598), (442, 590), (440, 460)]
ZONE_GUSSET_L = [(52, 262), (100, 262), (96, 550), (46, 540), (48, 400)]
ZONE_BOTTOM_DARK = [(240, 577), (330, 584), (440, 586), (492, 578), (486, 606), (400, 608), (300, 602), (240, 594)]
C_BOTTOM_DARK = (50, 45, 49)
STRAP_L_FOOT_FY, C_STRAP_FOOT = 545.0, (35, 30, 33)     # 왼쪽 띠가 바닥으로 감기는 곳부터는 거의 먹색
POCKET_SHADOW = dict(lines=(1, 2), dy=5.0, w=7.0)       # FRONT_LINES 의 주머니 덮개 끝 선 아래 그림자
ZONE_BOTTOM = [(96, 548), (160, 562), (240, 573), (330, 581), (440, 583), (500, 574), (490, 604), (400, 606),
               (300, 600), (200, 588), (104, 568)]
FLAP_EDGE = [(60, 246), (110, 262), (170, 276), (260, 283), (360, 290), (440, 290), (457, 279), (462, 255)]
FLAP_EDGE_W, FLAP_SHADOW_W, FLAP_SHADOW_DY = 5.0, 9.0, 7.0
# (점들, 굵기)
FRONT_LINES = [
    ([(462, 255), (466, 200), (476, 172)], 4),                                  # 덮개 앞면과 옆면의 경계
    ([(162, 372), (200, 388), (240, 398), (300, 402), (345, 402)], 4),          # 앞주머니 덮개 끝(왼쪽)
    ([(380, 400), (430, 392), (468, 370)], 4),                                  # 앞주머니 덮개 끝(오른쪽)
    ([(283, 292), (281, 335)], 3),                                              # 가운데 솔기
    ([(450, 292), (446, 380), (441, 460), (438, 560), (446, 586)], 4),          # 오른쪽 옆판 경계
    ([(90, 522), (140, 534), (200, 548), (260, 556), (330, 562), (440, 564)], 4),   # 주머니 아랫선
    ([(160, 560), (240, 572), (330, 580), (440, 582), (478, 570)], 3),          # 바닥 모서리선
    ([(210, 262), (330, 270), (420, 272)], 2),                                  # 덮개 봉제선
    ([(165, 300), (280, 297), (345, 300)], 2),                                  # 주머니 윗선
    ([(392, 425), (390, 545)], 2),                                              # 오른쪽 주머니 세로 주름
    ([(62, 353), (100, 368)], 5),                                               # 왼쪽 옆판 주름
    ([(170, 420), (172, 520)], 2),                                              # 왼쪽 주머니 세로 주름
]

# ------------------------------------------------------------------ 옆 그림의 옆면 장식 (잰 네모·타원·선)
SIDE_LADDER = dict(back=(64, 190, 98, 276), x0=68, x1=90, ys=[221, 228, 235, 242, 249, 256], h=2.8,
                   color=(190, 180, 180))
# (x0, y0, x1, y1, 색, 꼴)  꼴: r = 네모, e = 타원
SIDE_MARKS = [
    (64, 82, 92, 98, (134, 121, 125), "r"),      # 손잡이 밑 받침
    (72, 193, 85, 203, (197, 186, 186), "e"),    # 사다리 버클 위 단추
    (74, 206, 81, 213, (197, 186, 186), "e"),
    (63, 218, 65, 273, (174, 162, 163), "r"),    # 사다리 버클 옆대(왼쪽·오른쪽)
    (92, 218, 94, 268, (174, 162, 163), "r"),
    (73, 277, 84, 281, (159, 152, 151), "r"),
    (70, 288, 88, 302, (128, 119, 118), "r"),    # 혀 윗단의 밝은 가죽 조각
    (93, 302, 97, 334, (227, 218, 216), "r"),    # 띠 끝의 은색 줄
    (57, 302, 59, 334, (178, 169, 166), "r"),
    (54, 288, 61, 300, (172, 163, 158), "e"),
    (96, 349, 100, 361, (162, 152, 151), "e"),
    (73, 351, 82, 359, (200, 190, 185), "e"),    # 혀 끝 징
    (74, 368, 81, 392, (247, 245, 244), "r"),    # 혀 끝의 흰 빛
    (74, 131, 82, 139, (166, 151, 142), "e"),    # 띠 위 징
    (45, 63, 52, 75, (226, 217, 212), "e"),      # 손잡이 징
    (39, 66, 44, 80, (226, 217, 212), "e"),
    (0, 16, 26, 30, (128, 115, 119), "r"),       # 어깨끈 꼬투리
    (150, 247, 154, 265, (176, 165, 163), "e"),  # 뒤 모서리 고리
    (150, 334, 164, 358, (219, 211, 207), "r"),  # 참을 거는 쇠(뒤 모서리)
    (156, 326, 163, 334, (250, 249, 246), "e"),
    (154, 363, 165, 372, (227, 218, 213), "e"),
    (156, 408, 160, 426, (206, 194, 193), "r"),  # 사슬 고리 두 가닥
    (164, 408, 167, 424, (206, 194, 193), "r"),
    (153, 431, 163, 440, (215, 205, 200), "e"),
]
SIDE_CHAIN = (155, 445, 167, 560)
SIDE_CHAIN_LIGHT = (159, 445, 163, 497)
SIDE_CHAIN_LINKS = [(161, 506, 5.0, 6.5), (161, 521, 5.0, 6.5), (161, 536, 5.0, 6.5)]   # 사슬 고리(모형 높이): 은색 타원 + 먹색 구멍
# 오른쪽 사슬의 높이별 앞뒤 반 두께(px): 위는 가는 막대, 아래는 고리
CHAIN_R_DEPTH = [(468, 3.0), (515, 3.0), (520, 7.0), (562, 7.0), (567, 3.0), (577, 3.0)]
# 옆에서 본 참(옆 그림 좌표. 그릴 때 모형 높이로 옮긴다): 날개 2개, 가운데 심, 날의 좌우 면, 위 고리
SIDE_CHARM_ART = dict(
    shrink=3.5,                                           # 은색 면 = 바깥 윤곽에서 이만큼 줄인 것(먹선 굵기)
    ink_lines=[([(163.5, 598), (163.5, 650)], 2.5),       # 날 가운데 능선
               ([(146, 567), (157, 571)], 5.0), ([(180, 567), (168, 571)], 5.0),     # 날개 아랫변의 굵은 먹
               ([(157, 547), (158, 574)], 3.0), ([(167, 547), (166, 574)], 3.0),     # 날개와 가운데 심 사이
               ([(155, 584), (163, 598), (171, 584)], 3.0)],                         # 날 어깨
    ring_hole=(163, 538, 2.5, 2.5))
# 옆면 바탕의 세로 그라데이션, 덮개 앞 끝의 굵은 먹 띠 (sx, sy, 굵기)
SIDE_BASE_GRAD = [(100, (104, 94, 98)), (300, (93, 83, 87)), (345, (99, 89, 92)), (480, (99, 88, 92)), (530, (85, 76, 80))]
SIDE_BAND_L = [(60, 108, 12), (40, 125, 14), (33, 150, 14), (26, 200, 12), (17, 250, 9), (10, 300, 13), (8, 322, 4)]
SIDE_OUTLINE_W = 7.0
# 가운데 띠: 윗단(먹색), 띠 면, 징
SIDE_STRAP_TOP = (62, 100, 98, 126)
SIDE_STRAP_FACE = ((64, 126, 96, 190), (92, 80, 83))
# 옆 주머니 두 개(조금 밝은 면 + 먹선)
SIDE_POCKETS = [([(38, 206), (58, 208), (58, 246), (40, 242)], (109, 99, 103)),
                ([(100, 205), (127, 203), (128, 240), (100, 240)], (119, 108, 111))]
# 띠 끝 혀: 먹색 바탕, 가죽 면, 은색 조각
SIDE_TONGUE = dict(back=[(60, 280), (100, 280), (100, 345), (90, 372), (84, 396), (72, 396), (66, 372), (58, 340)],
                   face=[(70, 306), (88, 306), (88, 345), (84, 365), (74, 365), (70, 345)], color=(99, 89, 92))
C_SIDE_HANDLE_F, C_SIDE_HANDLE_B = (99, 86, 93), (70, 61, 66)
SIDE_CHARM_L_MID_TO = 652.0     # 왼쪽 참 옆모습의 은색은 이 높이(sy)까지만
SIDE_CHARM_BLADE_FROM = 0.30    # 은색 속은 날(이 비율 아래)에만 칠한다. 그 위 머리는 먹색
C_SIDE_WING = (190, 176, 170)
SIDE_HANDLE_EDGE_W = 8.0    # 옆에서 본 손잡이 띠의 가장자리 먹선(절반만 보인다)
# (점들, 굵기)
SIDE_LINES = [
    ([(34, 113), (60, 108), (100, 108), (128, 115)], 12),                             # 덮개 윗변의 굵은 먹선
    ([(106, 104), (118, 125), (128, 160), (134, 200), (140, 250), (147, 292)], 11),   # 덮개 뒤 겹침의 굵은 그늘
    ([(22, 200), (60, 206)], 3), ([(22, 236), (60, 246)], 3),                         # 옆 주름
    ([(100, 204), (128, 204)], 3), ([(100, 236), (130, 232)], 3),
    ([(40, 506), (78, 482), (120, 506)], 3), ([(78, 466), (78, 500)], 3),             # 바닥 접힌 선
    ([(24, 508), (142, 506)], 3),
    ([(26, 345), (22, 500)], 2), ([(150, 300), (150, 480)], 4),
    ([(36, 304), (45, 316), (60, 342)], 3), ([(122, 300), (108, 328), (100, 346)], 3),   # 혀 양옆으로 모이는 주름
    ([(59, 100), (59, 215)], 2.5), ([(97, 100), (97, 215)], 2.5),                      # 가운데 띠의 양 변
    ([(78, 396), (78, 470)], 2),
]

# ------------------------------------------------------------------ 뒷면 (기준 그림에 없다: 앞 윤곽 + 봉제선만)
BACK_STITCH_IN = 14.0      # 바깥 윤곽에서 봉제선까지(px)
BACK_BELT = [(60, 300), (505, 322)]      # 허리에 닿는 가로 띠 자리
BACK_BELT_W = 26.0

# ------------------------------------------------------------------ 텍스처 배치
S = 2                   # 기준 그림 1px = 2 텍셀
SS = 2                  # 그릴 때 한 번 더 키웠다가 줄인다
ATLAS_W, ATLAS_H = 2048, 1536
SIDE_OFF = (1240, 0)    # 옆 판이 놓이는 자리(텍셀)
BACK_OFF = (1660, 0)    # 뒷면 판이 놓이는 자리(텍셀)
BACK_S = 0.6            # 뒷면 판은 작게 그린다(기준 그림 1px = 0.6 텍셀)
SWATCH = (1800, 1000)   # 무늬 없는 가죽색 자리(텍셀)
SWATCH_INK = (1800, 1200)   # 먹선색 자리(텍셀, 100x100)


# ================================================================== 도우미
def lerp_table(table, t):
    ts = [r[0] for r in table]
    return [float(np.interp(t, ts, [r[k] for r in table])) for k in range(1, len(table[0]))]


def poly_interp(pts, fy):
    """(fx, fy) 꺾은선에서 높이 fy 의 fx."""
    return float(np.interp(fy, [p[1] for p in pts], [p[0] for p in pts]))


def bot_front(fx):
    return float(np.interp(fx, [p[0] for p in BOT_FRONT], [p[1] for p in BOT_FRONT]))


def top_at(fx):
    return TOP_L + float(np.clip((fx - 57.0) / (510.0 - 57.0), 0, 1)) * (TOP_R - TOP_L)


def side_bounds(sy, puff=0.0):
    """옆 그림 높이 sy 에서 몸통의 앞 끝·뒤 끝 sx."""
    a, b = lerp_table(BODY_Y, float(np.clip((sy - SIDE_TOP) / (SIDE_BOT - SIDE_TOP), 0, 1)))
    return a + BODY_FRONT_INSET - puff, b + puff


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

    def body_t(self, fy, fx=None):
        if fx is None:
            top, bot = (TOP_L + TOP_R) / 2, (BOT_L + BOT_R) / 2
        else:
            top, bot = top_at(fx), bot_front(fx)
        return float(np.clip((fy - top) / (bot - top), 0, 1))

    def front_sx(self, fy, fx=None):
        """몸통(덮개 포함) 앞면의 sx."""
        sx = side_bounds(fy - self.dy)[0]
        if fy < (FLAP_BOT_L + FLAP_BOT_R) / 2:
            sx -= FLAP_PUFF
        return sx


class Canvas:
    def __init__(self, w, h, base, s=S):
        from PIL import Image, ImageDraw
        self.s = s
        self.k = s * SS
        self.size = (w, h)
        self.im = Image.new("RGB", (int(round(w * self.k)), int(round(h * self.k))), base)
        self.d = ImageDraw.Draw(self.im)

    def _p(self, pts):
        return [(x * self.k, y * self.k) for x, y in pts]

    def vgrad(self, stops):
        """세로 그라데이션: [(y, 색), ...]"""
        from PIL import Image, ImageDraw
        W, H = self.im.size
        ys = np.arange(H) / self.k
        arr = np.stack([np.interp(ys, [s[0] for s in stops], [s[1][c] for s in stops]) for c in range(3)], -1)
        self.im = Image.fromarray(np.repeat(arr[:, None, :], W, 1).astype(np.uint8), "RGB")
        self.d = ImageDraw.Draw(self.im)

    def poly(self, pts, color):
        self.d.polygon(self._p(pts), fill=color)

    def line(self, pts, color, width):
        self.d.line(self._p(pts), fill=color, width=max(1, int(round(width * self.k))), joint="curve")

    def taper(self, pts, color):
        """굵기가 변하는 선: [(x, y, 굵기), ...]"""
        for (x0, y0, w0), (x1, y1, w1) in zip(pts[:-1], pts[1:]):
            d = np.array([x1 - x0, y1 - y0], float)
            n = np.array([-d[1], d[0]]) / max(np.hypot(*d), 1e-6)
            self.poly([(x0 + n[0] * w0 / 2, y0 + n[1] * w0 / 2), (x1 + n[0] * w1 / 2, y1 + n[1] * w1 / 2),
                       (x1 - n[0] * w1 / 2, y1 - n[1] * w1 / 2), (x0 - n[0] * w0 / 2, y0 - n[1] * w0 / 2)], color)
        for x, y, w in pts:
            self.ellipse(x, y, w / 2, w / 2, color)

    def rect(self, r, color):
        x0, y0, x1, y1 = r
        self.d.rectangle([x0 * self.k, y0 * self.k, x1 * self.k, y1 * self.k], fill=color)

    def ellipse(self, cx, cy, rx, ry, color):
        self.d.ellipse([(cx - rx) * self.k, (cy - ry) * self.k, (cx + rx) * self.k, (cy + ry) * self.k], fill=color)

    def face(self, f, dy=None, rim=None, grad=None):
        """밝은 면 하나: 윤곽 다각형을 그 면의 색으로 칠한다. rim = (색, 굵기) 면 둘레에 테를 두른다.
        grad = [(y, 색)] 이면 세로 그라데이션으로 칠한다.
        dy = (기준 그림 높이 범위, 모형 높이 범위) 를 주면 세로로 옮겨 그린다."""
        from PIL import Image, ImageDraw
        pts = list(f["pts"])
        if dy is not None:
            (a0, a1), (b0, b1) = dy
            pts = [(x, b0 + (y - a0) * (b1 - b0) / (a1 - a0)) for x, y in pts]
        if grad is None:
            self.poly(pts, f["color"])
        else:
            W, H = self.im.size
            ys = np.arange(H) / self.k
            arr = np.stack([np.interp(ys, [s[0] for s in grad], [s[1][c] for s in grad]) for c in range(3)], -1)
            g = Image.fromarray(np.repeat(arr[:, None, :], W, 1).astype(np.uint8), "RGB")
            mask = Image.new("L", (W, H), 0)
            ImageDraw.Draw(mask).polygon(self._p(pts), fill=255)
            self.im = Image.composite(g, self.im, mask)
            self.d = ImageDraw.Draw(self.im)
        if rim is not None:
            self.line(pts + [pts[0]], rim[0], rim[1])

    def marks(self, marks):
        for x0, y0, x1, y1, c, kind in marks:
            if kind == "e":
                self.ellipse((x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2 + 0.5, (y1 - y0) / 2 + 0.5, c)
            else:
                self.rect((x0, y0, x1 + 1, y1 + 1), c)

    def array(self):
        from PIL import Image
        w, h = self.size
        return np.asarray(self.im.resize((int(w * self.s), int(h * self.s)), Image.LANCZOS))


# ================================================================== 기준 그림에서 참의 폭 재기(바깥 윤곽)
def row_extent(spec, view, rows, win, n, ys=None):
    """참의 바깥 윤곽: 높이 n 단계마다 왼쪽 끝·오른쪽 끝 픽셀."""
    ref = partlib.load_ref(spec, view)
    fig = ref.min(-1) < 0.975
    out = []
    for y in (np.linspace(rows[0], rows[1], n) if ys is None else ys):
        band = fig[max(0, int(y) - 1):int(y) + 2, win[0]:win[1]].any(0)
        xs = np.nonzero(band)[0]
        if len(xs) == 0:
            c = (win[0] + win[1]) / 2
            out.append((y, c - 1.0, c + 1.0))
        else:
            out.append((y, win[0] + xs.min(), win[0] + xs.max() + 1.0))
    return out


def charm_profiles(spec):
    """참 두 개의 높이별 폭. 왼쪽은 앞 그림, 오른쪽은 앞·옆 그림(높이는 두 그림의 중간)."""
    n = CHARM_LEVELS
    dy = partlib.get_view(spec, "front")["origin_px"][1] - partlib.get_view(spec, "side")["origin_px"][1]
    cl = row_extent(spec, "front", CHARM_L["rows"], CHARM_L["win"], n, CHARM_L["ys"])
    cl_y = [(y, CHARM_SX - CHARM_L_HALF, CHARM_SX + CHARM_L_HALF) for y, l, r in cl]
    sys_ = np.asarray(CHARM_R["side_ys"], float)
    fr = (sys_ - CHARM_R["side_rows"][0]) / (CHARM_R["side_rows"][1] - CHARM_R["side_rows"][0])   # 높이 비율(앞·옆·모형 공통)
    n = len(sys_)
    cr_f = row_extent(spec, "front", CHARM_R["rows"], CHARM_R["win"], n,
                      CHARM_R["rows"][0] + fr * (CHARM_R["rows"][1] - CHARM_R["rows"][0]))
    cr_s = row_extent(spec, "side", CHARM_R["side_rows"], CHARM_R["side_win"], n, sys_)
    my = CHARM_R["model"][0] + fr * (CHARM_R["model"][1] - CHARM_R["model"][0])
    cr = [(my[k], cr_f[k][1], cr_f[k][2]) for k in range(n)]
    cr_y = [(my[k], cr_s[k][1], cr_s[k][2]) for k in range(n)]
    cr_side = [(my[k] - dy, cr_s[k][1], cr_s[k][2]) for k in range(n)]
    return dict(cl=cl, cl_y=cl_y, cr=cr, cr_y=cr_y, cr_side=cr_side)


# ================================================================== 텍스처 그리기
def handle_stations():
    out = []
    for o, i in HANDLE:
        sq = lambda p: (p[0], 140 - (140 - p[1]) * HANDLE_SQUASH if p[1] < 140 else p[1])
        out.append((sq(o), sq(i)))
    return out


def handle_sx(h, fy):
    """손잡이 띠(앞/뒤)의 높이 fy 에서의 앞뒤 중심 sx."""
    return h["c"] - (99 - min(fy, 99)) * h["lean"] + max(fy - 99, 0) * 0.15 * np.sign(80 - h["c"])


def back_handle_sx(k, fy, dy):
    """뒤 손잡이의 k 번째 점(높이 fy)의 앞뒤 중심 sx 와 반 두께."""
    v = HANDLE_BACK_V
    sy = fy - dy
    cl = float(np.interp(sy, [p[0] for p in v["left"]], [p[1] for p in v["left"]]))
    cr = float(np.interp(sy, [p[0] for p in v["right"]], [p[1] for p in v["right"]]))
    k0, k1 = v["leg_k"]
    km = (k0 + k1) / 2
    c = float(np.interp(k, [k0, km, k1], [cl, v["apex_sx"], cr]))
    half = float(np.interp(k, [k0, k1], [v["left_half"], v["right_half"]]))
    return c, half


def back_handle_stations():
    out = []
    for o, i in handle_stations():
        oy = max(o[1], HANDLE_BACK_TOP_FY)
        if o[1] < HANDLE_BACK_TOP_FY:
            oy = min(oy, i[1] - HANDLE_BACK_MIN_W)
        out.append(((o[0], oy), i))
    return out


def body_outline():
    ts = np.linspace(0, 1, 30)
    left = [(lerp_table(BODY_X, t)[0], TOP_L + t * (BOT_L - TOP_L)) for t in ts]
    right = [(lerp_table(BODY_X, t)[1], TOP_R + t * (BOT_R - TOP_R)) for t in ts]
    bottom = [(float(x), float(y)) for x, y in BOT_FRONT][::-1]
    return left[:-1] + bottom[::-1] + right[::-1][1:] + [left[0]]


def profile_poly(prof, shrink=0.0):
    left = [(l + shrink, y) for y, l, r in prof if r - l > 2 * shrink + 1]
    right = [(r - shrink, y) for y, l, r in prof if r - l > 2 * shrink + 1]
    return left + right[::-1]


def paint_front(spec, prof):
    w, h = partlib.get_view(spec, "front")["ref_size"]
    cv = Canvas(w, h, C_BODY)
    cv.vgrad([(130, C_FLAP), (285, C_FLAP), (297, C_BODY), (540, C_BODY), (565, C_BODY_LOW), (606, C_BOTTOM)])
    # 그늘 면
    cv.poly(ZONE_GUSSET_R, C_GUSSET_R)
    cv.poly(ZONE_GUSSET_L, C_GUSSET_L)
    cv.poly(ZONE_BOTTOM, C_BOTTOM)
    cv.poly(ZONE_BOTTOM_DARK, C_BOTTOM_DARK)
    cv.poly(ZONE_FLAP_SIDE, C_FLAP_SIDE)
    # 옆 고리(끈): 바탕색 + 먹선
    for loop in (LOOP_L, LOOP_R):
        outer, inner = [o for o, _ in loop], [i for _, i in loop]
        cv.poly(outer + inner[::-1], C_LOOP)
        cv.line(outer, C_INK, OUTLINE_W)
        cv.line(inner, C_INK, OUTLINE_W)
    # 덮개 끝: 아래 그림자 + 굵은 먹선
    cv.line([(x, y + FLAP_SHADOW_DY) for x, y in FLAP_EDGE[:-1]], C_FLAP_SHADOW, FLAP_SHADOW_W)
    cv.line(FLAP_EDGE, C_INK, FLAP_EDGE_W)
    for k in POCKET_SHADOW["lines"]:
        cv.line([(x, y + POCKET_SHADOW["dy"]) for x, y in FRONT_LINES[k][0]], C_FLAP_SHADOW, POCKET_SHADOW["w"])
    for pts, lw in FRONT_LINES:
        cv.line(pts, C_INK, lw)
    # 몸통 바깥 먹선
    cv.line(body_outline(), C_INK, OUTLINE_W)
    # 덮개의 빛
    cv.face(FLAP_F1, rim=RIM)
    cv.face(FLAP_F2, grad=FLAP_F2_GRAD)
    cv.face(FLAP_F3)
    cv.face(FLAP_F4)
    # 왼쪽 세로 띠
    up = [p for p in STRAP_L_LEFT if p[1] <= 255] + [p for p in STRAP_L_RIGHT if p[1] <= 260][::-1]
    lo = [p for p in STRAP_L_LEFT if p[1] >= 420] + [p for p in STRAP_L_RIGHT if p[1] >= 420][::-1]
    cv.poly(up, C_STRAP_UP)
    cv.poly(lo, C_STRAP_LOW)
    foot = [(poly_interp(STRAP_L_LEFT, STRAP_L_FOOT_FY), STRAP_L_FOOT_FY), STRAP_L_LEFT[-1], STRAP_L_RIGHT[-1],
            (poly_interp(STRAP_L_RIGHT, STRAP_L_FOOT_FY), STRAP_L_FOOT_FY)]
    cv.poly(foot, C_STRAP_FOOT)
    cv.line(STRAP_L_LEFT, C_INK, 4)
    cv.line(STRAP_L_RIGHT, C_INK, 4)
    cv.face(STRAP_F3)
    # 은색 버클 판
    cv.poly(PLATE, C_INK)
    cv.face(STRAP_F1, grad=PLATE_GRAD)
    for r, c in PLATE_BARS:
        cv.rect(r, c)
    cv.rect(PLATE_GAP, C_INK)
    for i, r in enumerate(PLATE_MARKS):
        cv.rect(r, C_BODY if i == 1 else C_INK)
    # 오른쪽 띠, 자물쇠, 날개 버클
    s = STRAP_R
    cv.rect((s["x0"], s["fy0"], s["x1"], s["fy1"]), C_STRAP_R)
    cv.line([(s["x0"], s["fy0"]), (s["x0"], s["fy1"]), (s["x1"], s["fy1"]), (s["x1"], s["fy0"])], C_INK, 4)
    cv.rect(LOCK, C_LOCK)
    cv.line([(LOCK[0], LOCK[1]), (LOCK[2], LOCK[1]), (LOCK[2], LOCK[3]), (LOCK[0], LOCK[3]), (LOCK[0], LOCK[1])],
            C_INK, 3)
    cv.ellipse(LOCK_HOLE["cx"], LOCK_HOLE["cy"], LOCK_HOLE["rx"], LOCK_HOLE["ry"], C_INK)
    sh = LOCK_SHACKLE
    cv.rect(sh["rect"], sh["color"])
    for pts in sh["legs"]:
        cv.line(pts, C_SILVER, sh["leg_w"])
    for pts, lw, col in RIBBON["lines"]:
        cv.line(pts, col, lw)
    bl, br = LOOP_BUCKLE_L, LOOP_BUCKLE_R
    cv.poly(bl["back"], C_INK)
    cv.ellipse(*bl["ring"], bl["color"])
    cv.ellipse(*bl["ring_hole"], C_INK)
    cv.ellipse(*bl["tongue"], bl["color"])
    cv.ellipse(*bl["curl"], C_INK)
    cv.rect(br["back"], C_INK)
    cv.rect(br["inner"], br["inner_color"])
    cv.marks(FRONT_MARKS)
    cv.poly(CROSS_BACK, C_INK)
    cv.poly(CROSS_SPIKE, C_SILVER_MID)
    cv.face(STRAP_F2)
    # 가운데 잠금 고리, 징
    cv.ellipse(CLASP_BACK["cx"], CLASP_BACK["cy"], CLASP_BACK["rx"], CLASP_BACK["ry"], C_INK)
    cv.face(STRAP_F4)
    for x, y, r in RIVETS:
        cv.ellipse(x, y, r, r, C_RIVET)
    # 마름모 장식: 먹선 바탕 + 은색 테 + 능선
    cv.poly(DIAMOND, C_INK)
    cv.poly(DIAMOND_INNER, C_BODY)
    cv.marks(DIAMOND_MARKS)
    cv.face(ORN_F1)
    cv.face(ORN_F2)
    # 손잡이: 다리는 어두운 바탕 + 빛 받는 면, 위는 가죽색
    st = handle_stations()
    for k in range(len(st) - 1):
        col = C_HANDLE_TOP if HANDLE_LEG[0] <= k < HANDLE_LEG[1] else C_HANDLE_EDGE
        cv.poly([st[k][0], st[k + 1][0], st[k + 1][1], st[k][1]], col)
    cv.face(HANDLE_F1)
    cv.face(HANDLE_F2)
    cv.face(HANDLE_F3, rim=RIM)
    cv.line([o for o, _ in st], C_INK, OUTLINE_W)
    cv.line([i for _, i in st], C_INK, OUTLINE_W)
    for r, c in FOOT_MARKS:
        cv.rect(r, c)
    # 어깨끈 꼬투리
    a, b = STUB["a"], STUB["b"]
    hh = STUB["h"] / 2
    cv.poly([(a[0], a[1] - hh), (b[0], b[1] - hh), (b[0], b[1] + hh), (a[0], a[1] + hh)], C_STUB)
    cv.face(HANDLE_F4, rim=RIM)
    cv.line([(a[0] + 8, a[1] - hh), (b[0], b[1] - hh)], C_INK, 5)
    cv.line([(a[0] + 8, a[1] + hh), (b[0], b[1] + hh)], C_INK, 5)
    # 꼬리표
    tg = TAG
    cv.line(list(tg["string"]), C_INK, 4)
    cv.ellipse(tg["cx"], tg["cy"], tg["rx"] + 1, tg["ry"] + 1, C_INK)
    cv.ellipse(tg["cx"], tg["cy"], tg["rx"] - 3, tg["ry"] - 3, tg["color"])
    # 왼쪽 참: 사슬 + 머리 + 송곳
    cv.poly(profile_poly(CHAIN_L + prof["cl"]), C_CHARM_INK)
    for r, c in CHAIN_L_MARKS:
        cv.rect(r, c)
    cv.face(CHL_F1)
    hd = CHL_HEAD
    cv.poly(hd["top"], hd["color"])
    for e in hd["lobes"]:
        cv.ellipse(*e, hd["color"])
    for e in hd["hubs"]:
        cv.ellipse(*e, C_CHARM_INK)
    for pts in hd["bars"]:
        cv.line(pts, C_CHARM_INK, hd["bar_w"])
    cv.face(CHL_F3, rim=RIM)
    # 오른쪽 참(모형의 높이는 두 그림의 중간이라 면도 그만큼 옮겨 그린다)
    ch = CHARM_R
    cv.line([ch["pivot"], ch["chain_to"]], C_CHARM_INK, ch["chain_w"])
    for r, c in CHAIN_R_MARKS:
        cv.rect(r, c)
    cv.poly(profile_poly(prof["cr"]), C_CHARM_INK)
    cv.face(CHR_F1, dy=(ch["rows"], ch["model"]))
    cv.face(CHR_F2, dy=(ch["rows"], ch["model"]))
    cv.face(CHR_F3)
    return cv.array()


def paint_side(spec, prof):
    w, h = partlib.get_view(spec, "side")["ref_size"]
    cv = Canvas(w, h, C_SIDE_LOW)
    cv.vgrad(SIDE_BASE_GRAD)
    dy = partlib.get_view(spec, "front")["origin_px"][1] - partlib.get_view(spec, "side")["origin_px"][1]
    # 손잡이 높이: 앞 손잡이(밝은 가죽) / 뒤 손잡이(그늘) + 가장자리 먹선
    cv.rect((0, 0, w, 96), C_SIDE_HANDLE_B)
    cv.rect((0, 0, 66, 96), C_SIDE_HANDLE_F)
    for sgn in (-1, 1):
        cv.line([(handle_sx(HANDLE_FRONT, fy) + sgn * HANDLE_FRONT["half"], fy - dy) for fy in (0, 50, 99, 130)], C_INK,
                SIDE_HANDLE_EDGE_W)
    v = HANDLE_BACK_V
    for leg, half in ((v["left"], v["left_half"]), (v["right"], v["right_half"])):
        for sgn in (-1, 1):
            cv.line([(c + sgn * half, sy) for sy, c in leg], C_INK, SIDE_HANDLE_EDGE_W / 2)
    # 주머니, 주름선, 덮개 끝의 굵은 먹 띠
    for pts, col in SIDE_POCKETS:
        cv.poly(pts, col)
        cv.line(pts + [pts[0]], C_INK, 2.5)
    for pts, lw in SIDE_LINES:
        cv.line(pts, C_INK, lw)
    cv.taper(SIDE_BAND_L, C_INK)
    ts = np.linspace(0, 1, 40)
    top, bot = max(SIDE_TOP, (TOP_L + TOP_R) / 2 - dy - 8), SIDE_BOT
    fr = [(side_bounds(sy)[0], sy) for sy in top + ts * (bot - top)]
    bk = [(side_bounds(sy)[1], sy) for sy in top + ts * (bot - top)]
    cv.line(fr + bk[::-1] + [fr[0]], C_INK, SIDE_OUTLINE_W)
    # 가운데 띠, 사다리 버클, 띠 끝 혀
    cv.rect(SIDE_STRAP_TOP, C_INK)
    cv.rect(*SIDE_STRAP_FACE)
    lad = SIDE_LADDER
    cv.rect(lad["back"], C_INK)
    for y in lad["ys"]:
        cv.rect((lad["x0"], y, lad["x1"], y + lad["h"]), lad["color"])
    tg = SIDE_TONGUE
    cv.poly(tg["back"], C_INK)
    cv.poly(tg["face"], tg["color"])
    cv.marks(SIDE_MARKS)
    # 사슬: 먹색 바탕 + 은색 막대 + 고리
    cv.rect(SIDE_CHAIN, C_CHARM_INK)
    cv.rect(SIDE_CHAIN_LIGHT, C_CHARM_MID)
    for cx, cy, rx, ry in SIDE_CHAIN_LINKS:
        cv.ellipse(cx, cy, rx, ry, C_CHARM_MID)
        cv.ellipse(cx, cy, rx - 2.5, ry - 2.5, C_CHARM_INK)
    left = [(y - dy, a, b) for y, a, b in prof["cl_y"]]            # 왼쪽 참의 옆모습(오른쪽 참 뒤로 조금 더 길게 보인다)
    cv.poly(profile_poly(left, -2.0), C_CHARM_INK)
    cv.poly(profile_poly([r for r in left[int(len(left) * SIDE_CHARM_BLADE_FROM):] if r[0] < SIDE_CHARM_L_MID_TO], 0.5),
            C_CHARM_MID)
    # 오른쪽 참의 옆모습: 먹색 윤곽 + 은색 면(옆 그림에서 잰 다각형·타원을 모형 높이로 옮겨 그린다)
    cv.poly(profile_poly(prof["cr_side"]), C_CHARM_INK)
    (a0, a1), (b0, b1) = CHARM_R["side_rows"], (CHARM_R["model"][0] - dy, CHARM_R["model"][1] - dy)
    mv = lambda y: b0 + (y - a0) * (b1 - b0) / (a1 - a0)            # 옆 그림 높이 -> 모형 높이
    art = SIDE_CHARM_ART
    inner = profile_poly(prof["cr_side"], art["shrink"])
    if len(inner) >= 3:
        cv.poly(inner, C_SIDE_WING)
    for pts, lw in art["ink_lines"]:
        cv.line([(x, mv(y)) for x, y in pts], C_CHARM_INK, lw)
    cx, cy, rx, ry = art["ring_hole"]
    cv.ellipse(cx, mv(cy), rx, ry, C_CHARM_INK)
    return cv.array()


def paint_back(spec):
    """뒷면: 기준 그림에 없으므로 앞 윤곽을 따라 먹선과 봉제선, 허리에 닿는 띠 자리만 그린다."""
    w, h = partlib.get_view(spec, "front")["ref_size"]
    cv = Canvas(w, h, C_BACK, s=BACK_S)
    cv.vgrad([(130, C_BACK), (540, C_BACK), (606, C_BOTTOM)])
    out = np.asarray(body_outline(), float)
    c = out.mean(0)
    d = out - c
    inner = c + d * (1 - BACK_STITCH_IN / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1.0))[:, None]
    (ax, ay), (bx, by) = BACK_BELT
    hw = BACK_BELT_W / 2
    cv.poly([(ax, ay - hw), (bx, by - hw), (bx, by + hw), (ax, ay + hw)], C_STRAP_UP)
    cv.line([(ax, ay - hw), (bx, by - hw)], C_INK, 4)
    cv.line([(ax, ay + hw), (bx, by + hw)], C_INK, 4)
    cv.line([tuple(p) for p in inner], C_INK, 3)
    cv.line([tuple(p) for p in out], C_INK, OUTLINE_W + 4)
    return cv.array()


def make_atlas(spec):
    """텍스처 한 장(HxWx4)과 참의 폭 표. 블렌더 없이도 돌릴 수 있다."""
    prof = charm_profiles(spec)
    atlas = np.zeros((ATLAS_H, ATLAS_W, 4), np.uint8)
    atlas[..., :3] = C_LEATHER_MID
    atlas[..., 3] = 255
    atlas[SWATCH_INK[1]:SWATCH_INK[1] + 100, SWATCH_INK[0]:SWATCH_INK[0] + 100, :3] = C_INK
    fa, sa, ba = paint_front(spec, prof), paint_side(spec, prof), paint_back(spec)
    atlas[:fa.shape[0], :fa.shape[1], :3] = fa
    atlas[SIDE_OFF[1]:SIDE_OFF[1] + sa.shape[0], SIDE_OFF[0]:SIDE_OFF[0] + sa.shape[1], :3] = sa
    atlas[BACK_OFF[1]:BACK_OFF[1] + ba.shape[0], BACK_OFF[0]:BACK_OFF[0] + ba.shape[1], :3] = ba
    return atlas, prof, (fa, sa, ba)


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

    def back(self, co):
        px, py = partlib.world_to_px(self.geo.spec, co[0], co[1], co[2], "front")
        px, py = np.clip(px, 1.0, self.fw - 1.0), np.clip(py, 1.0, self.fh - 1.0)
        return ((BACK_OFF[0] + px * BACK_S) / ATLAS_W, 1 - (BACK_OFF[1] + py * BACK_S) / ATLAS_H)

    def plain(self, co):
        return ((SWATCH[0] + 20) / ATLAS_W, 1 - (SWATCH[1] + 20) / ATLAS_H)

    def ink(self, co):
        return ((SWATCH_INK[0] + 50) / ATLAS_W, 1 - (SWATCH_INK[1] + 50) / ATLAS_H)


def make_object(name, verts, faces, mat, uv, mode="auto", back="plain", pivot=None, parent=None, corner_ink=False):
    """mode: auto = 면이 향하는 쪽으로 앞 판/옆 판을 고른다. front = 앞을 보는 면만 앞 판, 옆벽은 무늬 없는 가죽.
    back: 뒤를 보는 면에 쓸 것(plain = 무늬 없는 가죽, front = 앞 판과 같은 그림, back = 뒷면 판)."""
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
            fn = uv.front if n.y < -0.5 else uv.ink       # 띠·쇠붙이의 옆벽 = 먹선
        elif abs(n.z) > 0.85:
            fn = uv.plain
        elif corner_ink and min(abs(n.x), abs(n.y)) > 0.2:
            fn = uv.ink                   # 깎은 모서리 = 바깥 먹선
        elif n.y < 0 and abs(n.y) >= abs(n.x):
            fn = uv.front
        elif abs(n.x) > 0.3 and abs(n.x) >= abs(n.y) * 0.6:
            fn = uv.side
        elif back == "front":
            fn = uv.front
        elif back == "back":
            fn = uv.back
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


def ring(geo, fy_l, fy_r, xl, xr, y0, y1, t=None, puff=0.0):
    """모서리를 깎은 네모 고리 하나. t 를 주면(몸통) 아랫변을 앞쪽만 낮춘 높이로 계산한다.
    앞뒤 위치는 점마다 자기 높이에서 옆 그림 표(side_bounds)를 읽어 다시 맞춘다."""
    cx, hw = (xl + xr) / 2, (xr - xl) / 2
    cy, hd = (y0 + y1) / 2, (y1 - y0) / 2
    r, rz = min(RING_R, 0.45 * hw), min(RING_RZ, 0.45 * hd)
    q = [(hw, hd - rz), (hw - 0.29 * r, hd - 0.29 * rz), (hw - r, hd), (hw / 2, hd)]   # 뒤 오른쪽 사분면
    loop = (q + [(0.0, hd)] + [(-x, y) for x, y in q[::-1]] + [(-hw, d * hd) for d in SIDE_DZ[::-1]]
            + [(-x, -y) for x, y in q] + [(0.0, -hd)] + [(x, -y) for x, y in q[::-1]] + [(hw, d * hd) for d in SIDE_DZ])
    out = []
    for dx, dz in loop:
        fx, sx = cx + dx, cy + dz
        frac = (fx - xl) / (xr - xl)
        if t is None:
            fy = fy_l + frac * (fy_r - fy_l)
        else:
            top = TOP_L + frac * (TOP_R - TOP_L)
            depth = float(np.clip((sx - y0) / (y1 - y0), 0, 1))
            bot = BOT_BACK + (bot_front(fx) - BOT_BACK) * float(np.interp(depth, [p[0] for p in BOT_SAG], [p[1] for p in BOT_SAG]))
            fy = top + t * (bot - top)
        a, b = side_bounds(fy - geo.dy, puff)
        sx = a + (sx - y0) / (y1 - y0) * (b - a)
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
    rings = [ring(geo, *body_ring(geo, t), t=t) for t in BODY_T]
    m = ring_stack(rings, cap_bottom=False)
    o = (len(rings) - 1) * RING_N          # 바닥: 꺾이는 선(양 옆 변의 중간 점) 한가운데에 점을 두고 부채꼴로 막는다
    side_idx = [i for i in range(RING_N) if i % (RING_N // 2) == RING_N // 2 - 1]
    m.v.append(tuple(np.mean(np.asarray([rings[-1][i] for i in side_idx]), 0)))
    c = len(m.v) - 1
    m.f += [(o + (i + 1) % RING_N, o + i, c) for i in range(RING_N)]
    return m


def build_flap(geo):
    rings = []
    for s in FLAP_S:
        fy_l = TOP_L - FLAP_PUFF + s * (FLAP_BOT_L - TOP_L + FLAP_PUFF)
        fy_r = TOP_R - FLAP_PUFF + s * (FLAP_BOT_R - TOP_R + FLAP_PUFF)
        t = geo.body_t((fy_l + fy_r) / 2 + FLAP_PUFF)
        _, _, xl, xr, y0, y1 = body_ring(geo, t, FLAP_PUFF)
        rings.append(ring(geo, fy_l, fy_r, xl, xr, y0, y1, puff=FLAP_PUFF))
    # 아래 끝은 몸통 쪽으로 접어 넣어 틈을 막는다
    t = geo.body_t((FLAP_BOT_L + FLAP_BOT_R) / 2)
    _, _, xl, xr, y0, y1 = body_ring(geo, t, -2.0)
    rings.append(ring(geo, FLAP_BOT_L, FLAP_BOT_R, xl, xr, y0, y1, puff=-2.0))
    return ring_stack(rings, cap_top=True, cap_bottom=False)


def plate_box(geo, m, pts, lift, sink=6.0):
    """앞면 위에 얇게 띄운 판(다각형 px). lift = 앞면에서 띄우는 px."""
    n = len(pts)
    front = [geo.w(x, y, geo.front_sx(y, x) - lift) for x, y in pts]
    back = [geo.w(x, y, geo.front_sx(y, x) + sink) for x, y in pts]
    faces = [tuple(range(n))] + [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    m.add(front + back, faces)


def build_straps(geo):
    m = Mesh()
    st = []
    for fy in STRAP_L_FY:
        xa, xb = poly_interp(STRAP_L_LEFT, fy), poly_interp(STRAP_L_RIGHT, fy)
        d = geo.front_sx(fy, (xa + xb) / 2)
        st.append((geo.w(xa, fy, d - STRAP_LIFT), geo.w(xb, fy, d - STRAP_LIFT), geo.w(xa, fy, d + 6), geo.w(xb, fy, d + 6)))
    m.box_strip(st)
    s = STRAP_R
    st = []
    for fy in np.linspace(s["fy0"], s["fy1"], 5):
        d = geo.front_sx(fy, (s["x0"] + s["x1"]) / 2)
        st.append((geo.w(s["x0"], fy, d - STRAP_LIFT), geo.w(s["x1"], fy, d - STRAP_LIFT),
                   geo.w(s["x0"], fy, d + 6), geo.w(s["x1"], fy, d + 6)))
    m.box_strip(st)
    plate_box(geo, m, PLATE, PLATE_LIFT)
    plate_box(geo, m, CROSS_BACK, PLATE_LIFT - 0.8)
    plate_box(geo, m, CROSS_SPIKE, PLATE_LIFT - 1.6)
    plate_box(geo, m, [(LOCK[0], LOCK[1]), (LOCK[2], LOCK[1]), (LOCK[2], LOCK[3]), (LOCK[0], LOCK[3])], PLATE_LIFT)
    c = CLASP_BACK
    plate_box(geo, m, [(c["cx"], c["cy"] - c["ry"]), (c["cx"] + c["rx"], c["cy"] - c["ry"] * 0.3),
                       (c["cx"] + c["rx"], c["cy"] + c["ry"] * 0.3), (c["cx"], c["cy"] + c["ry"]),
                       (c["cx"] - c["rx"], c["cy"] + c["ry"] * 0.3), (c["cx"] - c["rx"], c["cy"] - c["ry"] * 0.3)],
              PLATE_LIFT - 1.0)
    return m


def build_ornament(geo):
    """가운데 마름모 장식: 부채꼴 삼각형(가운데 점 + 둘레)으로 오목한 별꼴을 만든다."""
    m = Mesh()
    n = len(DIAMOND)
    cx, cy = np.mean([p[0] for p in DIAMOND]), np.mean([p[1] for p in DIAMOND])
    front = [geo.w(x, y, geo.front_sx(y, x) - PLATE_LIFT + 1.0) for x, y in DIAMOND]
    back = [geo.w(x, y, geo.front_sx(y, x) + 6.0) for x, y in DIAMOND]
    centre = [geo.w(cx, cy, geo.front_sx(cy, cx) - PLATE_LIFT - 2.0)]          # 가운데가 살짝 솟은 능선
    faces = [(i, (i + 1) % n, 2 * n) for i in range(n)]
    faces += [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    m.add(front + back + centre, faces)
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
    band(geo, m, [o for o, _ in st], [i for _, i in st], lambda fy: handle_sx(HANDLE_FRONT, fy), HANDLE_FRONT["half"])
    bs = []                                                    # 뒤 손잡이: 옆에서 뒤집힌 V
    for k, (o, i) in enumerate(back_handle_stations()):
        if k % 2 and k not in (len(st) - 1,):
            continue                                           # 앞에서 가려져 점을 반만 쓴다
        (co, ho), (ci, hi) = back_handle_sx(k, o[1], geo.dy), back_handle_sx(k, i[1], geo.dy)
        bs.append((geo.w(o[0], o[1], co - ho), geo.w(i[0], i[1], ci - hi),
                   geo.w(o[0], o[1], co + ho), geo.w(i[0], i[1], ci + hi)))
    m.box_strip(bs)
    for loop in (LOOP_L, LOOP_R):
        band(geo, m, [o for o, _ in loop], [i for _, i in loop], lambda fy: LOOP_SX, LOOP_HALF)
    for x0, x1 in HANDLE_BASE:                                   # 손잡이 밑 받침(앞에서는 다리 뒤에 가린다)
        st = []
        for fy in HANDLE_BASE_FY:
            st.append((geo.w(x0, fy, HANDLE_BASE_SX[0]), geo.w(x1, fy, HANDLE_BASE_SX[0]),
                       geo.w(x0, fy, HANDLE_BASE_SX[1]), geo.w(x1, fy, HANDLE_BASE_SX[1])))
        m.box_strip(st)
        st = []
        for fy in SHOULDER_FY:
            st.append((geo.w(x0, fy, SHOULDER_SX[0]), geo.w(x1, fy, SHOULDER_SX[0]),
                       geo.w(x0, fy, SHOULDER_SX[1]), geo.w(x1, fy, SHOULDER_SX[1])))
        m.box_strip(st)
    # 꼬리표(납작한 육각 판)와 끈
    tg = TAG
    (ax, ay), (bx, by) = tg["string"]
    m.box_strip([(geo.w(ax - 1.5, ay, LOOP_SX - 2), geo.w(ax + 1.5, ay, LOOP_SX - 2),
                  geo.w(ax - 1.5, ay, LOOP_SX + 2), geo.w(ax + 1.5, ay, LOOP_SX + 2)),
                 (geo.w(bx - 1.5, by, LOOP_SX - 2), geo.w(bx + 1.5, by, LOOP_SX - 2),
                  geo.w(bx - 1.5, by, LOOP_SX + 2), geo.w(bx + 1.5, by, LOOP_SX + 2))])
    hexa = [(tg["cx"] + tg["rx"] * np.cos(k * np.pi / 3 + np.pi / 2), tg["cy"] - tg["ry"] * np.sin(k * np.pi / 3 + np.pi / 2))
            for k in range(6)]
    fr = [geo.w(x, y, LOOP_SX - 2) for x, y in hexa]
    bk = [geo.w(x, y, LOOP_SX + 2) for x, y in hexa]
    m.add(fr + bk, [tuple(range(6)), tuple(range(11, 5, -1))] + [(i, (i + 1) % 6, 6 + (i + 1) % 6, 6 + i) for i in range(6)])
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


def build_charm(geo, chain, prof_x, prof_y):
    """chain: 사슬의 [(fy, 왼쪽 fx, 오른쪽 fx)]. prof_x: [(fy, 왼쪽 fx, 오른쪽 fx)], prof_y: [(fy, 앞 sx, 뒤 sx)].
    높이마다 네모 단면을 쌓는다(면이 앞/옆을 똑바로 봐서 앞 판·옆 판이 섞이지 않는다)."""
    m = Mesh()
    st = []
    for row in chain:
        fy, xl, xr = row[:3]
        hd = row[3] if len(row) > 3 else 3.0                    # 앞뒤 반 두께(px)
        st.append((geo.w(xl, fy, CHARM_SX - hd), geo.w(xr, fy, CHARM_SX - hd),
                   geo.w(xl, fy, CHARM_SX + hd), geo.w(xr, fy, CHARM_SX + hd)))
    m.box_strip(st)
    st = []
    for (fy, xl, xr), (_, y0, y1) in zip(prof_x, prof_y):
        st.append((geo.w(xl, fy, y0), geo.w(xr, fy, y0), geo.w(xl, fy, y1), geo.w(xr, fy, y1)))
    m.box_strip(st)
    return m


# ================================================================== build
def build(spec):
    geo = Geo(spec)
    atlas, prof, _ = make_atlas(spec)
    img = partlib.image_from_array(PART, "bag_atlas", atlas)
    mat = partlib.flat_material("bag_mat", image=img)
    uv = UV(geo)

    m = build_body(geo)
    body = make_object("bag_body", m.v, m.f, mat, uv, back="back", corner_ink=True)     # 원점 = 월드 원점(가방 그림 중심)
    m = build_flap(geo)
    make_object("bag_flap", m.v, m.f, mat, uv, back="back", parent=body, corner_ink=True)
    m = build_straps(geo)
    make_object("bag_straps", m.v, m.f, mat, uv, mode="front", parent=body)
    m = build_ornament(geo)
    make_object("bag_ornament", m.v, m.f, mat, uv, mode="front", parent=body)
    m = build_handle(geo)
    make_object("bag_handle", m.v, m.f, mat, uv, back="front", parent=body)
    # 참: 매달린 위쪽 끝이 물체 원점. bag_charms = 왼쪽(큰 것), bag_charms_2 = 오른쪽
    m = build_charm(geo, CHAIN_L, prof["cl"], prof["cl_y"])
    make_object("bag_charms", m.v, m.f, mat, uv, back="front", parent=body,
                pivot=geo.w(CHARM_L["pivot"][0], CHARM_L["pivot"][1], CHARM_SX))
    ch = CHARM_R
    p, q, cw = ch["pivot"], ch["chain_to"], ch["chain_w"]
    chain_r = []
    for fy, hd in CHAIN_R_DEPTH:
        cx = p[0] + (q[0] - p[0]) * (fy - p[1]) / (q[1] - p[1])
        chain_r.append((fy, cx - cw / 2, cx + cw / 2, hd))
    m = build_charm(geo, chain_r, prof["cr"], prof["cr_y"])
    make_object("bag_charms_2", m.v, m.f, mat, uv, back="front", parent=body,
                pivot=geo.w(p[0], p[1], CHARM_SX))
