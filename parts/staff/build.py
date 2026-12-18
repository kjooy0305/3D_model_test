"""지팡이(rigid). 모든 치수는 기준 그림(reference/staff_front.png)에서 잰 픽셀 값이다.

설계 좌표 "px3" = (그림 x, 그림 y(아래로 +), 깊이 px(앞이 -)).  px3 -> 월드는 partlib.px_to_world 만 쓴다.
지팡이 축은 그림에서 약 3.5도 기울어 있다. 회전체는 이 축을 중심으로 돌리고,
물체 원점은 쥐는 자리(HOLD_T), 물체의 로컬 Z 가 지팡이 축이 되게 물체를 회전시켜 둔다.
텍스처는 아래 상수(색, 띠, 타원)로 코드가 새로 그린다. 기준 그림 픽셀은 쓰지 않는다.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import partlib  # noqa: E402

# ------------------------------------------------------------------ 잰 수치 (픽셀)
# 축: 구슬·마디·자루·끝 마개의 행별 중심 9곳에 맞춘 직선(최대 오차 2.7px)
AXIS_X0, AXIS_T0, AXIS_SLOPE = 135.5, 120.0, 0.0623
HOLD_T = 900.0          # 쥐는 자리(끈 꼬리 아래의 민자루). 물체 원점
GRIP_T = 1310.0         # 아래 손잡이 감개 중심(다른 쥐는 자리 후보)

# 머리
HEAD_T = 121.0                      # 구슬·고리 중심의 축 위 위치
ORB_R = 61.5
ORB_DX = 3.2                        # 구슬 중심이 축 직선에서 오른쪽으로 벗어난 거리(밝은 면 덩어리의 중심 138.8 에서)
ORB_RIM = (63.0, 1.8)               # 구슬 테두리 고리 (반지름, 굵기 반)
RING_A = (105.5, 105.5, 9.6, 2.0, 3.0)    # 바깥 고리 (가로 반지름, 세로 반지름, 굵기 반, 중심 가로 밀림, 중심 위로 밀림)
RING_B = (85.0, 10.2, 6.0, 21.5)     # 안쪽 고리: 반지름, 굵기 반, 중심 위로 밀림, 세로축으로 돌린 각도(정면 폭 80 = 85*cos20)
# 가시·살: (각도 도(오른쪽 0, 위 90), 시작 반지름, 원통 끝 반지름, 끝 반지름, 굵기 반, 끝 굵기 반(0 = 뾰족))
SPIKES = [(3, 58, 114, 125, 8.5, 0.0), (180, 58, 117, 126, 9.5, 5.0),      # 좌우 가로 가시(왼쪽은 굵고 뭉툭)
          (47, 98, 122, 139, 8.0, 0.0), (137, 98, 118, 131, 8.0, 0.0),     # 위쪽 비스듬한 가시
          (207, 73, 108, 108, 6.0, 6.0), (302, 70, 107, 107, 7.0, 7.0),    # 안쪽 고리와 바깥 고리를 잇는 살
          (257, 70, 104, 104, 9.0, 9.0), (286, 60, 108, 108, 9.0, 9.0),
          (195, 100, 112, 120, 6.0, 3.0), (222, 100, 111, 120, 6.0, 3.0), (231, 73, 111, 121, 7.0, 3.0),   # 왼쪽 아래 짧은 가지
          (320, 100, 113, 122, 7.5, 3.0)]                                  # 오른쪽 아래 짧은 가지
# 구슬 앞뒤 발톱(구슬 겉을 따라 휘어 올라온다): (축 위 위치 t, 깊이, 반지름)
CLAW = [(188.0, 12.0, 8.0), (170.0, 38.5, 6.0), (152.0, 55.5, 4.0), (134.0, 62.0, 0.0)]
CLAW_DX = 4.5                       # 발톱이 축 직선에서 오른쪽으로 벗어난 거리
# 머리 회전체 윤곽 (축 위 위치 t, 반지름). 꼭대기는 넓은 갓(그림 y 0~6 에서 폭 80) 아래 둥근 매듭(y 13~27)
FINIAL = [(-6, 0), (-5, 30), (0, 41), (6, 37), (9, 20), (11, 10), (15, 12.5), (19, 14.5), (23, 12.5), (27, 8.5),
          (48, 11.5), (66, 11.5)]
SOCKET = [(178, 0), (179, 12), (186, 15), (205, 15), (212, 18), (218, 32), (224, 33), (229, 23), (234, 20)]
# 장식 마디 회전체
ORNAMENT = [(232, 20), (239, 21.5), (262, 20), (277, 16.5), (297, 19),
            (302, 30), (309, 27.5), (316, 22), (324, 19.5), (330, 26.5), (337, 23.5), (344, 19), (351, 14.5),
            (358, 17.5), (379, 16), (440, 16.5), (484, 16), (492, 11.5)]
# 장식 고리(마디를 감싼 긴 타원 고리) 중심선: (축에서 가로 거리, 그림 y), 오른쪽 절반. 왼쪽은 대칭
LOOP_HALF = [(0, 252), (28, 259), (38, 275), (44, 295), (49, 316), (48.5, 337), (47, 358), (40, 374), (27, 386),
             (0, 394)]
LOOP_R = 8.3
LOOP_DX = -2.5          # 고리 중심이 맞춘 축 직선에서 벗어난 가로 거리(잰 값)
# 자루와 손잡이·끝 마개 회전체
SHAFT = [(470, 11.5), (830, 11.5), (900, 10.8), (1196, 10.8), (1202, 13), (1208, 15.5), (1216, 16), (1221, 20), (1227, 22.5), (1238, 21.5),
         (1248, 18.5), (1257, 16), (1280, 17.5), (1312, 17), (1314, 19), (1318, 19), (1320, 18),
         (1338, 18), (1340, 16.5), (1362, 15), (1368, 14.5), (1384, 15), (1386, 16.5), (1394, 17),
         (1398, 15.5), (1416, 12.5), (1425, 9), (1428, 6), (1430, 0)]
# 끈: 마디 아래를 감은 부분(나선) + 왼쪽으로 내려와 자루 앞을 가로질러 오른쪽으로 늘어진 꼬리
COIL = (392.0, 446.0, 4.0, 23.0, 5.5, 4.0)   # 가는 덩굴: 시작 t, 끝 t, 바퀴 수, 반지름, 폭 반, 두께 반 (오른쪽에서 끝난다)
COIL_DOWN = (505.0, 200.0, 18.0, 8.0, 5)      # 덩굴이 오른쪽에서 뒤로 돌아 왼쪽 앞으로 내려오는 구간: 끝 t, 돈 각도(도), 끝 반지름, 폭 반, 마디 수
# (그림 x, 그림 y, 깊이, 폭 반)
RIBBON_PATH = [(146, 510, -5, 5.5), (144.5, 533, -2, 5.5), (141, 554, 0, 5.5), (138.5, 575, 0, 5.5),
               (140.5, 596, -2, 6), (143, 607, -6, 6.5), (149, 618, -12, 7), (157, 631, -16, 7), (166, 645, -17, 7),
               (176, 659, -17, 7), (188, 673, -14, 7.5), (197, 684, -10, 7.5), (206.5, 701, -6, 7.5),
               (211.5, 715, -4, 8), (215.5, 729, -3, 8.5), (218.5, 743, -3, 8.5), (219.5, 757, -4, 9),
               (218, 771, -6, 9), (214, 785, -9, 8.5), (211.5, 795, -11, 5.5), (212.5, 803, -12, 1.5)]
RIBBON_T = 3.5
RIBBON_GROW = 0.8       # 꼬리 폭 반에 더하는 값(기준 그림의 흐린 테두리까지 물체 윤곽으로 재기 때문)

# ------------------------------------------------------------------ 잰 색
C_EDGE = "#19161a"        # 먹선
C_METAL = "#2e292c"       # 어두운 금속 면(마디·손잡이의 어두운 픽셀 평균)
C_FACET = "#887f84"       # 금속 면의 밝은 조각
C_RING, C_RING_HI = "#292528", "#958c8f"   # 머리 전체의 어두운 픽셀 평균, 밝은 줄
# 고리 대롱 가운데 면의 색: 중심에서 본 각도(도) 30도마다 잰 값
RING_A_GRAD = [(0, "#352f34"), (30, "#4c4447"), (60, "#544b4e"), (90, "#312b2f"), (120, "#50494d"), (150, "#534c50"),
               (180, "#2b2629"), (210, "#262124"), (240, "#221e21"), (270, "#221f23"), (300, "#282528"), (330, "#2b272b"), (360, "#352f34")]
RING_B_GRAD = [(0, "#181518"), (30, "#3d373b"), (60, "#292428"), (90, "#161317"), (120, "#322d32"), (150, "#332d33"),
               (180, "#302a2f"), (210, "#1a161a"), (240, "#1e1a1d"), (270, "#3a3338"), (300, "#252124"), (330, "#242024"), (360, "#181518")]
RING_A_HI = [(34, 75), (108, 162)]     # 밝은 줄이 있는 각도 구간(도). 나머지는 줄 없음
RING_B_HI = [(25, 40)]
C_LOOP = "#3d373b"                     # 장식 고리 가운데 면
C_CLAW_TIP = "#b6b4bb"                 # 구슬 앞 발톱의 밝은 끝(밑은 C_RING)
C_ORB_TOP, C_ORB_BOT, C_CLOUD, C_CLOUD2, C_CLOUD_SOFT = "#f5f6f6", "#eeedf1", "#b6b4bb", "#c3c1c6", "#d6d5da"
C_RIB, C_RIB_EDGE, C_RIB_HI = "#3a2f33", "#1d191c", "#9a9696"
C_RIB_COIL = "#232022"    # 감긴 부분(그림에서 더 어둡다)
# 자루 면 색 그라데이션 (t, 색) 과 가운데 빛줄 색 (t, 색)
SHAFT_GRAD = [(500, "#2c262a"), (640, "#3a3338"), (760, "#4b4147"), (870, "#665b61"), (910, "#7c7176"), (950, "#998d90"),
              (1100, "#aa9da0"), (1196, "#ab9ea1"), (1204, "#2e292c")]
SHAFT_LINE = [(640, "#83787d"), (760, "#94898f"), (830, "#b1a5a9"), (910, "#d3c9ca"), (1196, "#d6cdce")]
SHAFT_LINE_T = (640, 1198)
RING_HI_HALF = 0.02      # 고리 대롱 둘레(0~1) 중 밝은 줄의 반폭
RING_CORE = ((0.455, 0.765), (0.035, 0.345))   # 대롱 둘레 중 가운데 면(앞에서 보이는 쪽, 뒤에서 보이는 쪽). 나머지는 먹선
RING_HI_F = (0.68, 0.12)                      # 밝은 줄의 둘레 위치(앞, 뒤)
EDGE_SIN = 0.88          # |sin(각)| 이 이보다 크면 먹선 띠(정면에서 양옆 2px 테두리)
LINE_HALF_RAD = 0.12     # 가운데 빛줄 반폭(라디안)
# 회전체의 단(띠)별 가운데 면 색: (t 시작, t 끝, 색, |sin(각)| 한계 = 띠가 차지하는 가로 폭 비율)
LATHE_BANDS = [(190, 196, "#554b50", 0.6), (201, 231, "#3a3438", 0.5),
               (261, 267, "#3e393d", 0.6), (268, 297, "#484347", 0.6),
               (299, 315, "#413a3e", 0.6), (322, 350, "#453f41", 0.6), (352, 357, "#514b4c", 0.6),
               (370, 400, "#433e40", 0.6),
               (1218, 1223, "#8c8488", 0.4), (1226, 1270, "#3c3237", 0.6), (1272, 1288, "#554c50", 0.3),
               (1308, 1313, "#51464c", 0.6), (1320, 1342, "#42383f", 0.6), (1386, 1396, "#40363c", 0.6)]
LATHE_INK_T = [234, 246, 258, 298, 318, 351, 360, 384, 402, 450, 486, 1206, 1216, 1316, 1340, 1364, 1382, 1398]   # 단 경계 먹선(t)
LATHE_INK_HALF = 1.2
# 면 안의 밝은 조각: (t, 축에서 가로 거리, t 반지름, 가로 반지름, 그 자리 회전체 반지름, 색). 넓이는 그 단의 중간톤 픽셀 수에 맞췄다
FACETS = [(214, 0, 9, 5, 16, "#9a8e93"), (240, -6, 3, 7, 21.5, "#9a8e93"), (264, 0, 3.5, 10, 19.5, "#afa9ad"), (283, 3, 10, 5, 17, "#8e868b"),
          (307, 0, 7, 12, 25, "#867c81"), (307, 0, 3, 3.5, 25, C_EDGE),           # 깎인 윗칸의 밝은 면과 가운데 어두운 홈
          (336, 0, 11, 12.5, 23, "#887f83"), (336, 1, 4, 4, 23, C_EDGE),          # 깎인 아랫칸
          (392, 0, 6, 8.5, 16, "#9a9295"), (408, 0, 3.5, 4, 16.5, "#9a8f95"), (466, 0, 7, 5.5, 16, "#7f7579"),
          (1374, 2, 6, 6, 15, "#50454a"), (1373, 1, 2.5, 2.5, 15, "#b9b0b3")]     # 리벳과 그 밝은 점
# 구슬 무늬: (경도 도, 위도 도, 경도 반, 위도 반, 색). 경도 0 = 정면
CLOUDS = [(5, -46, 68, 18, C_CLOUD), (46, -8, 27, 13, C_CLOUD_SOFT), (56, 2, 13, 11, C_CLOUD_SOFT), (57, -4, 9, 12, C_CLOUD), (-48, -3, 9, 3, C_CLOUD2),
          (-60, -62, 8, 6, C_ORB_BOT)]

# ------------------------------------------------------------------ 텍스처 배치 (512 x 2048 한 장)
TW, TH = 512, 2048
LATHE_T0, LATHE_T1 = -12.0, 1432.0      # x 0..255 : 회전체 띠(가로 = 각도, 세로 = 축 위 위치)
ORB_BOX = (256, 0, 512, 256)            # 구슬(가로 = 경도, 세로 = 위도)
RING_BOX = (256, 300, 512, 364)         # 바깥 고리(가로 = 고리 각도, 세로 = 대롱 둘레 각)
RINGB_BOX = (256, 560, 512, 624)        # 안쪽 고리
LOOP_BOX = (256, 660, 512, 724)         # 장식 고리·구슬 테
SWATCH_UV = (384, 790)                  # 가시·살의 단색(C_RING)
CLAW_BOX = (256, 840, 512, 860)         # 발톱 그라데이션(가로: 밑 -> 끝)
RIB_BOX = (256, 400, 512, 464)          # 끈(세로 = 단면 둘레 각). 가로 왼쪽 = 감긴 부분, 오른쪽 = 꼬리
RIB_HI_FROM, RIB_U_COIL, RIB_U_TAIL = 128, 300, 470


def _rgb(h):
    return np.array(partlib.hex_rgb(h)) * 255


def _grad(stops, t):
    ts = [s[0] for s in stops]
    cols = np.array([_rgb(s[1]) for s in stops])
    return np.stack([np.interp(t, ts, cols[:, c]) for c in range(3)], -1)


def make_texture():
    img = np.zeros((TH, TW, 4), float)
    img[..., 3] = 255
    img[..., :3] = _rgb(C_RING)
    # --- 회전체 띠
    rows = np.arange(TH)
    t = LATHE_T0 + (rows + 0.5) / TH * (LATHE_T1 - LATHE_T0)
    th = -math.pi + (np.arange(256) + 0.5) / 256 * 2 * math.pi
    T, A = np.meshgrid(t, th, indexing="ij")
    base = np.where((t[:, None] > SHAFT_GRAD[0][0]), _grad(SHAFT_GRAD, t), _rgb(C_METAL))      # (TH,3)
    strip = np.repeat(base[:, None, :], 256, 1)
    for bt0, bt1, bcol, bsin in LATHE_BANDS:
        strip[(T >= bt0) & (T < bt1) & (np.abs(np.sin(A)) < bsin)] = _rgb(bcol)
    for it in LATHE_INK_T:
        strip[np.abs(T - it) <= LATHE_INK_HALF] = _rgb(C_EDGE)
    for ft, fdx, fht, fhx, frad, fcol in FACETS:
        for back in (0.0, math.pi):
            a0 = math.asin(max(-1, min(1, fdx / frad))) + back
            da = np.angle(np.exp(1j * (A - a0)))
            q = ((T - ft) / fht) ** 2 + (da / (fhx / frad)) ** 2
            strip[q <= 1] = _rgb(fcol)
    line = (np.minimum(np.abs(A), math.pi - np.abs(A)) < LINE_HALF_RAD) & (T > SHAFT_LINE_T[0]) & (T < SHAFT_LINE_T[1])
    strip[line] = np.repeat(_grad(SHAFT_LINE, t)[:, None, :], 256, 1)[line]
    strip[np.abs(np.sin(A)) > EDGE_SIN] = _rgb(C_EDGE)
    img[:, :256, :3] = strip
    # --- 구슬
    x0, y0, x1, y1 = ORB_BOX
    lon = -180 + (np.arange(x1 - x0) + 0.5) / (x1 - x0) * 360
    lat = 90 - (np.arange(y1 - y0) + 0.5) / (y1 - y0) * 180
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    orb = _grad([(-90, C_ORB_BOT), (90, C_ORB_TOP)], lat)[:, None, :].repeat(x1 - x0, 1)
    for clo, cla, hlo, hla, col in CLOUDS:
        for back in (0, 180):
            d = (LO - clo - back + 180) % 360 - 180
            orb[(d / hlo) ** 2 + ((LA - cla) / hla) ** 2 <= 1] = _rgb(col)
    img[y0:y1, x0:x1, :3] = orb
    # --- 고리: 가로 = 고리를 도는 각도, 세로 = 대롱 둘레. 가운데 면은 각도별 색, 양옆은 먹선, 밝은 줄은 정한 구간에만
    def ring_box(box, grad, his):
        x0, y0, x1, y1 = box
        f = ((np.arange(y1 - y0) + 0.5) / (y1 - y0))[:, None]
        deg = ((np.arange(x1 - x0) + 0.5) / (x1 - x0) * 360)[None, :]
        core = ((f > RING_CORE[0][0]) & (f < RING_CORE[0][1])) | ((f > RING_CORE[1][0]) & (f < RING_CORE[1][1]))
        hi_f = (np.abs(f - RING_HI_F[0]) < RING_HI_HALF) | (np.abs(f - RING_HI_F[1]) < RING_HI_HALF)
        hi_a = np.zeros_like(deg, bool)
        for d0, d1 in his:
            hi_a |= (deg >= d0) & (deg <= d1)
        col = np.repeat(_grad(grad, deg[0])[None, :, :], y1 - y0, 0)
        col = np.where((core & np.ones_like(hi_a))[..., None], col, _rgb(C_EDGE))
        col = np.where((hi_f & hi_a)[..., None], _rgb(C_RING_HI), col)
        img[y0:y1, x0:x1, :3] = col
        img[y0 - 20:y0, x0:x1, :3] = _rgb(C_EDGE)
        img[y1:y1 + 20, x0:x1, :3] = _rgb(C_EDGE)
    ring_box(RING_BOX, RING_A_GRAD, RING_A_HI)
    ring_box(RINGB_BOX, RING_B_GRAD, RING_B_HI)
    ring_box(LOOP_BOX, [(0, C_LOOP), (360, C_LOOP)], [])
    img[SWATCH_UV[1] - 20:SWATCH_UV[1] + 20, 256:512, :3] = _rgb(C_RING)
    x0, y0, x1, y1 = CLAW_BOX
    img[y0 - 10:y1 + 10, x0:x1, :3] = _grad([(0, C_RING), (0.45, C_RING), (0.7, C_CLAW_TIP), (1, C_CLAW_TIP)],
                                             (np.arange(x1 - x0) + 0.5) / (x1 - x0))[None, :, :]
    # --- 끈: 양 모서리 먹선, 가운데 면, 앞면에 가는 빛줄
    x0, y0, x1, y1 = RIB_BOX
    f = (np.arange(y1 - y0) + 0.5) / (y1 - y0)          # 0, 0.5, 1 = 모서리 / 0.25, 0.75 = 넓은 면 가운데
    edge = np.minimum(np.abs(f - 0.5), np.minimum(f, 1 - f)) < 0.07
    hi = np.abs(f - 0.75) < 0.02
    hi = hi[:, None] & (np.arange(x1 - x0) >= RIB_HI_FROM)[None, :]      # 빛줄은 늘어진 꼬리 쪽에만
    img[y0:y1, x0:x1, :3] = np.where(edge[:, None, None], _rgb(C_RIB_EDGE), np.where(hi[..., None], _rgb(C_RIB_HI),
                                              np.where((np.arange(x1 - x0) >= RIB_HI_FROM)[None, :, None], _rgb(C_RIB), _rgb(C_RIB_COIL))))
    img[y0 - 20:y0, x0:x1, :3] = _rgb(C_RIB_EDGE)
    img[y1:y1 + 20, x0:x1, :3] = _rgb(C_RIB_EDGE)
    return np.clip(img, 0, 255).astype(np.uint8)


def uvpix(x, y):
    return (x / TW, 1 - y / TH)


# ------------------------------------------------------------------ 형태 도우미 (px3 공간)
_N = math.hypot(AXIS_SLOPE, 1.0)
E_AX = np.array([AXIS_SLOPE / _N, 1 / _N, 0.0])     # 축(아래쪽)
E_R = np.array([1 / _N, -AXIS_SLOPE / _N, 0.0])     # 축에 수직, 화면 오른쪽
E_D = np.array([0.0, 0.0, 1.0])                     # 깊이(뒤쪽)


def axis_pt(t):
    return np.array([AXIS_X0 + (t - AXIS_T0) * AXIS_SLOPE, t, 0.0])


class Mesh:
    def __init__(self):
        self.v, self.f, self.uv = [], [], []

    def add(self, p, uv):
        self.v.append(np.asarray(p, float))
        self.uv.append(uv)
        return len(self.v) - 1

    def grid(self, rows, closed_rows=False):
        """rows: 같은 길이의 정점 번호 줄들. 이웃한 줄 사이를 사각형으로 잇는다(퇴화한 면은 삼각형/생략)."""
        n = len(rows)
        for i in range(n if closed_rows else n - 1):
            a, b = rows[i], rows[(i + 1) % n]
            for k in range(len(a) - 1):
                q = [a[k], a[k + 1], b[k + 1], b[k]]
                pts, keep = [], []
                for idx in q:
                    if not any(np.allclose(self.v[idx], p, atol=1e-6) for p in pts):
                        pts.append(self.v[idx])
                        keep.append(idx)
                if len(keep) >= 3:
                    self.f.append(tuple(keep))


def lathe(mesh, profile, n):
    """축을 중심으로 돌린 회전체. 각 0 = 정면(-깊이). 각이 ±90도인 정점이 있어 정면 폭이 정확하다."""
    rows = []
    for t, r in profile:
        row = []
        for j in range(n + 1):
            a = -math.pi + 2 * math.pi * j / n
            p = axis_pt(t) + r * (math.sin(a) * E_R - math.cos(a) * E_D)
            row.append(mesh.add(p, uvpix(256 * j / n, (t - LATHE_T0) / (LATHE_T1 - LATHE_T0) * TH)))
        rows.append(row)
    mesh.grid(rows)


def tube(mesh, pts, wdirs, tdirs, hws, hts, ns, box, closed=False, phase=0.0, us=None):
    """경로를 따라 단면(타원/마름모)을 두른다. 단면 둘레 각이 텍스처 box 의 세로에 놓인다."""
    x0, y0, x1, y1 = box
    rows = []
    for i, p in enumerate(pts):
        row = []
        for k in range(ns + 1):
            a = phase + 2 * math.pi * k / ns
            q = np.asarray(p, float) + math.cos(a) * hws[i] * wdirs[i] + math.sin(a) * hts[i] * tdirs[i]
            row.append(mesh.add(q, uvpix(us[i] if us else (x0 + x1) / 2, y0 + (y1 - y0) * k / ns)))
        rows.append(row)
    mesh.grid(rows, closed_rows=closed)


def ring(mesh, center, e1, e2, normal, R, r, nseg, ns, box):
    """고리(대롱). 이음매 정점을 겹쳐 두어 텍스처 가로(고리 각도 0~360)가 한 바퀴 이어진다."""
    pts, wd, us = [], [], []
    for i in range(nseg + 1):
        a = 2 * math.pi * i / nseg
        d = math.cos(a) * e1 + math.sin(a) * e2
        if isinstance(R, tuple):                       # 타원 고리: (e1 쪽 반지름, e2 쪽 반지름)
            pts.append(center + R[0] * math.cos(a) * e1 + R[1] * math.sin(a) * e2)
            d = R[1] * math.cos(a) * e1 + R[0] * math.sin(a) * e2
            d = d / np.linalg.norm(d)
        else:
            pts.append(center + R * d)
        wd.append(d)
        us.append(box[0] + (box[2] - box[0]) * i / nseg)
    n = nseg + 1
    tube(mesh, pts, wd, [normal] * n, [r] * n, [r] * n, ns, box, phase=math.pi / ns, us=us)


def spine(mesh, stations, ns, uvs):
    """stations: [(점, 반지름)] 을 차례로 잇는 둥근 막대. 반지름 0 이면 뾰족한 끝. uvs: 마디마다의 텍스처 자리."""
    P = [np.asarray(p, float) for p, _ in stations]
    ax = (P[-1] - P[0]) / np.linalg.norm(P[-1] - P[0])
    u = np.cross(ax, E_D if abs(ax[2]) < 0.9 else E_R)
    u /= np.linalg.norm(u)
    w = np.cross(ax, u)
    rows = []
    for (p, r), uv in zip(stations, uvs):
        rows.append([mesh.add(np.asarray(p, float) + r * (math.cos(2 * math.pi * k / ns) * u + math.sin(2 * math.pi * k / ns) * w), uv)
                     for k in range(ns + 1)])
    mesh.grid(rows)


def sphere(mesh, center, R, nlon, nlat):
    x0, y0, x1, y1 = ORB_BOX
    rows = []
    for i in range(nlat + 1):
        lat = math.pi / 2 - math.pi * i / nlat
        row = []
        for j in range(nlon + 1):
            lon = -math.pi + 2 * math.pi * j / nlon
            d = math.cos(lat) * (math.sin(lon) * E_R - math.cos(lon) * E_D) - math.sin(lat) * E_AX
            row.append(mesh.add(center + R * d, uvpix(x0 + (x1 - x0) * j / nlon, y0 + (y1 - y0) * i / nlat)))
        rows.append(row)
    mesh.grid(rows)


# ------------------------------------------------------------------ 부품
def make_shaft():
    m = Mesh()
    lathe(m, SHAFT, 8)
    return m


def make_orb():
    m = Mesh()
    sphere(m, axis_pt(HEAD_T) + np.array([ORB_DX, 0, 0]), ORB_R, 14, 8)
    return m


def make_head():
    m = Mesh()
    c = axis_pt(HEAD_T)
    ex, ey = np.array([1.0, 0, 0]), np.array([0, -1.0, 0])
    rx, rz, rr, dx, up = RING_A
    ring(m, c + dx * ex + up * ey, ex, ey, E_D, (rx, rz), rr, 20, 5, RING_BOX)
    rb, rr, up, tilt = RING_B
    ct, st = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
    ring(m, c + up * ey, ct * ex + st * E_D, ey, ct * E_D - st * ex, rb, rr, 16, 5, RINGB_BOX)
    ring(m, c + ORB_DX * ex, ex, ey, E_D, ORB_RIM[0], ORB_RIM[1], 18, 3, (SWATCH_UV[0], LOOP_BOX[1] - 16, SWATCH_UV[0], LOOP_BOX[1] - 8))
    sw = uvpix(*SWATCH_UV)
    for deg, r0, rm, r1, rad, tip in SPIKES:
        d = math.cos(math.radians(deg)) * ex + math.sin(math.radians(deg)) * ey
        st_ = [(c + r0 * d, rad)]
        if rm > r0:
            st_.append((c + rm * d, rad))
        if tip > 0:
            st_.append((c + r1 * d, tip))
            st_.append((c + (r1 + 0.5 * tip) * d, 0.0))
        else:
            st_.append((c + r1 * d, 0.0))
        spine(m, st_, 5, [sw] * len(st_))
    for s in (-1, 1):
        st_ = [(axis_pt(t) + CLAW_DX * ex + s * dep * E_D, r) for t, dep, r in CLAW]
        uvs = [uvpix(CLAW_BOX[0] + (CLAW_BOX[2] - CLAW_BOX[0]) * (0.02 + 0.96 * i / (len(st_) - 1)), (CLAW_BOX[1] + CLAW_BOX[3]) / 2)
               for i in range(len(st_))]
        spine(m, st_, 5, uvs)
    lathe(m, FINIAL, 8)
    lathe(m, SOCKET, 8)
    return m


def make_ornament():
    m = Mesh()
    lathe(m, ORNAMENT, 8)
    half = LOOP_HALF
    pts2 = half + [(-dx, y) for dx, y in half[-2:0:-1]]
    pts = [axis_pt(y) + (dx + LOOP_DX) * E_R for dx, y in pts2]
    n = len(pts)
    wd = []
    for i in range(n):
        tg = pts[(i + 1) % n] - pts[i - 1]
        w = np.cross(tg, E_D)
        wd.append(w / np.linalg.norm(w))
    tube(m, pts, wd, [E_D] * n, [LOOP_R] * n, [LOOP_R] * n, 5, LOOP_BOX, closed=True, phase=math.pi / 5)
    return m


def make_ribbon():
    m = Mesh()
    t0, t1, turns, R, hw, ht = COIL
    pts, wd, td, hws, hts = [], [], [], [], []
    steps = int(round(turns * 5))
    for i in range(steps + 1):
        f = i / steps
        a = math.pi / 2 - 2 * math.pi * turns * (1 - f)        # 오른쪽(+90도)에서 끝난다
        rad = math.sin(a) * E_R - math.cos(a) * E_D
        pts.append(axis_pt(t0 + (t1 - t0) * f) + R * rad)
        wd.append(E_AX)
        td.append(rad)
        hws.append(hw if 0 < i else 1.5)
        hts.append(ht)
    dt1, ddeg, dR, dhw, dn = COIL_DOWN                           # 오른쪽 -> 뒤 -> 왼쪽 앞으로 돌아 내려와 꼬리로 이어진다
    for i in range(1, dn + 1):
        f = i / (dn + 1)
        a = math.pi / 2 + math.radians(ddeg) * f ** 2.5      # 한동안 오른쪽에 머물다 뒤로 돈다
        rad = math.sin(a) * E_R - math.cos(a) * E_D
        pts.append(axis_pt(t1 + (dt1 - t1) * f) + (R + (dR - R) * f) * rad)
        wd.append(E_AX)
        td.append(rad)
        hws.append(dhw)
        hts.append(ht)
    steps += dn
    path = [np.array([x, y, d]) for x, y, d, _ in RIBBON_PATH]
    for i, p in enumerate(path):
        tg = path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]
        w = np.cross(tg, E_D)
        w[2] = 0
        pts.append(p)
        wd.append(w / np.linalg.norm(w))
        td.append(-E_D)                       # 단면 각 270도(텍스처의 빛줄 자리)가 앞을 본다
        hws.append(RIBBON_PATH[i][3] + RIBBON_GROW)
        hts.append(RIBBON_T)
    # 나선 구간은 단면 각 270도가 바깥을 보도록 두께 방향을 뒤집는다
    for i in range(steps + 1):
        td[i] = -td[i]
    us = [RIB_U_COIL] * (steps + 1) + [RIB_U_TAIL] * len(path)
    tube(m, pts, wd, td, hws, hts, 4, RIB_BOX, us=us)
    return m


# ------------------------------------------------------------------ 조립
def build(spec):
    import bmesh
    import bpy
    from mathutils import Matrix, Vector

    mpp = partlib.get_view(spec)["m_per_px"]
    to_world = lambda p: Vector(partlib.px_to_world(spec, p[0], p[1], depth=p[2] * mpp))
    hold = to_world(axis_pt(HOLD_T))
    tilt = math.atan2(-AXIS_SLOPE, 1.0)                       # 로컬 Z 를 지팡이 축(위쪽)에 맞춘다
    frame = Matrix.Translation(hold) @ Matrix.Rotation(tilt, 4, "Y")
    inv = frame.inverted()

    img = partlib.image_from_array(spec["part"], "staff_atlas", make_texture())
    mat = partlib.flat_material("staff_mat", image=img)

    objs = {}
    for name, maker in (("staff_shaft", make_shaft), ("staff_head", make_head), ("staff_orb", make_orb),
                        ("staff_ornament", make_ornament), ("staff_ribbon", make_ribbon)):
        m = maker()
        ob = partlib.new_mesh_object(name, [tuple(inv @ to_world(p)) for p in m.v], m.f, mat, m.uv)
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(ob.data)
        bm.free()
        objs[name] = ob
    root = objs["staff_shaft"]
    root.matrix_world = frame
    for name, ob in objs.items():
        if ob is not root:
            ob.parent = root
    bpy.context.view_layer.update()
    return objs
