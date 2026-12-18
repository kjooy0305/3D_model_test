"""팔: 손가락 없는 장갑 쪽 (검은 소매 + 흰 접힌 단 + 손목 버클 띠 + 장갑 손 + 손가락 5개).

만드는 방식
- 형태: 기준 그림에서 전체 윤곽 1개와 요소별 윤곽(흰 단, 살 끝마디 등)만 딴다.
  팔 축을 따라 윤곽의 폭을 재서 단면이 둥근 통(tube)으로 세운다. 손가락은 손가락마다 자기 축으로 잰다.
- 텍스처: 기준 그림의 픽셀을 쓰지 않는다. 아래 상수(색, 선의 좌표·굵기, 도형)로 새로 그린다.
  정면 투영 UV 한 장(재질 1개)을 모든 물체가 같이 쓴다.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import partlib  # noqa: E402

PART = "arm_glove"

# ------------------------------------------------------------------ 색 (기준 그림에서 잰 대표색, sRGB 0~255)
COL_BODY = (76, 69, 76)        # 검은 소매·장갑 천
COL_BODY_LO = (66, 60, 67)     # 소매·장갑 그늘 쪽(아래·왼쪽) 그라데이션 끝 색
COL_LINE = (8, 7, 9)           # 먹선
COL_WRINKLE = (34, 29, 35)     # 소매 주름 그늘 선
COL_CUFF = (233, 228, 228)     # 흰 접힌 단 밝은 면
COL_CUFF_SHADE = (212, 205, 206)   # 흰 단 그늘 면
COL_CUFF_FOLD = (150, 141, 146)    # 흰 단 주름 선
COL_STRAP = (91, 79, 86)       # 손목 띠
COL_BUCKLE = (238, 231, 229)   # 버클 금속
COL_BUCKLE_RED = (112, 62, 72)     # 버클 옆 붉은 장식
COL_HILITE = (206, 196, 197)   # 손목 아래 밝은 면
COL_SKIN = (237, 228, 226)     # 엄지 끝마디 살
COL_SKIN_SHADE = (193, 173, 174)   # 약지 끝마디 살(그늘)
COL_SKIN_DARK = (108, 88, 94)      # 검지 끝마디 살(짙은 그늘)
COL_HOLE = (252, 251, 251)     # 맨 위 검은 띠의 고리 구멍

LINE_W = 4.2                   # 바깥 먹선 굵기(픽셀, 윤곽 안쪽으로)
INNER_W = 2.2                  # 요소 사이 먹선 굵기
TEX_SCALE = 2.9                # 텍스처 1픽셀 = 기준 그림 1/2.9 픽셀 (세로 2016)

# ------------------------------------------------------------------ 팔 축 (기준 그림 픽셀)
AXIS_O = (68.0, 41.0)          # 맨 위 검은 띠의 중심
AXIS_D = (0.355, 0.935)        # 팔이 뻗는 방향(손목 띠의 방향에 수직)
S_STRAP_TOP = 322.0            # 축을 따라 잰 띠 위쪽 끝
S_STRAP_BOT = 368.0            # 띠 아래쪽 끝 = 손목 분할
S_HAND_FLAT = 425.0            # 여기부터 손 두께가 폭의 절반

# 손목 띠 네 귀퉁이, 버클
STRAP_QUAD = [(127, 363), (236, 320), (248, 372), (131, 407)]
BUCKLE_QUAD = [(159, 354), (203, 339), (210, 371), (167, 384)]     # 버클 네모 테
BUCKLE_W = 6.5
BUCKLE_TAB = [(203, 338), (214, 335), (221, 369), (210, 372)]      # 테의 굵은 오른쪽 기둥
BUCKLE_BAR = [(166, 390), (238, 371), (240, 376), (168, 396)]      # 아래쪽 긴 금속 띠
BUCKLE_RED = [(215, 345), (229, 342), (237, 366), (221, 370)]
BUCKLE_PIN = [(191, 375), (199, 366), (200, 375)]                  # 버클 안 세모
BUCKLE_TOP = [(198, 330), (222, 322), (226, 332), (205, 337)]      # 버클 위로 비친 밝은 면
HILITE_STREAK = [(243, 400), (250, 402), (273, 434), (262, 425)]   # 손목 밝은 면에서 손날 쪽으로 뻗는 줄
STRAP_SLITS = [((141, 372), (145, 392)), ((150, 365), (156, 388))]

HOLE_ELLIPSE = (69.5, 41.5, 6.5, 13.0, -18.0)   # 중심 x, y, 반지름 가로, 세로, 기울기(도)

# 손가락: 밑동 선(두 점), 손가락 안의 한 점, 관절 위치(밑동~끝 비율), 프레임 밖으로 더 뻗는 길이
FINGERS = [
    # 이름,      밑동 선,                    안의 점,     관절 비율,      밖으로 연장
    ("thumb",  ((99, 499), (146, 525)),   (95, 555),  (0.38, 0.70), 0),
    ("index",  ((166, 578), (209, 573)),  (200, 630), (0.36, 0.68), 26),
    ("middle", ((209, 573), (256, 559)),  (240, 620), (0.36, 0.68), 50),
    ("ring",   ((256, 559), (293, 534)),  (285, 600), (0.40, 0.72), 0),
    ("pinky",  ((293, 534), (326, 512)),  (330, 570), (0.40, 0.72), 0),
]
INDEX_SKIN_FROM = 667.0        # 검지 살이 드러나기 시작하는 높이(py)
SKIN_UV_PX = (212.0, 688.0)    # 프레임 밖 끝마디가 가져다 쓸 살색 위치

# 주름·힘줄 선 (기준 그림을 보고 잰 꺾은선)
SLEEVE_WRINKLES = [
    [(106, 168), (118, 203), (137, 238), (146, 262)],
    [(118, 203), (108, 240), (100, 300)],
    [(137, 238), (165, 262), (200, 285)],
    [(150, 290), (175, 293), (205, 283)],
    [(85, 255), (88, 285), (100, 305)],
    [(190, 170), (196, 215), (205, 250)],
    [(135, 325), (150, 305), (178, 308), (160, 322)],
    [(105, 160), (135, 142), (172, 133)],
]
HAND_LINES = [
    [(203, 410), (207, 473), (193, 523)],
    [(210, 427), (237, 507)],
    [(137, 457), (140, 503)],
    [(240, 433), (273, 487)],
    [(188, 622), (207, 625)],
    [(250, 623), (263, 625)],
    [(287, 593), (307, 590)],
]
CUFF_FOLDS = [
    [(110, 58), (88, 68), (70, 85)],
    [(75, 97), (110, 85), (150, 88), (163, 97)],
    [(66, 100), (56, 130), (54, 160)],
    [(30, 115), (23, 150), (28, 200), (40, 250)],
    [(150, 105), (125, 115), (118, 122)],
    [(107, 148), (80, 175), (55, 215)],
    [(85, 180), (60, 210), (42, 245)],
]

# 통의 분할 수와 두께
K_ARM, K_CUFF, K_HAND, K_FINGER = 8, 8, 8, 6
N_SLEEVE, N_CUFF, N_HAND, N_FINGER = 14, 7, 9, 6     # 통마다 고리 수 상한
RATIO_ARM = 0.85               # 팔 단면의 깊이/폭
RATIO_HAND = 0.48              # 손은 폭의 절반 두께
RATIO_FINGER = 0.9
CUFF_PUFF = 1.12               # 흰 단이 소매보다 부푼 정도
CUFF_LIFT_PX = 3.0
STRAP_LIFT_PX = 1.2
HAND_END_FRAC = 0.5            # 손 통은 폭이 이 비율 아래로 줄어드는 곳(손가락 밑동)에서 끝낸다
FINGER_ROOT_PX = 12.0          # 손가락 통이 손 안으로 묻히는 길이
CURL_DEG = 55.0                # curl 쉐이프키에서 마디마다 굽는 각도

SHADE_CLOSE, SHADE_OPEN = 2, 4   # 흰 단 그늘 면을 딸 때 잔 얼룩을 뭉개는 정도(픽셀)
SHADE_SIMPLIFY = 2.0
STRAP_LINE_W = 4.0              # 띠 위아래 먹선 굵기
BUCKLE_EDGE_W = 1.5             # 버클 금속 둘레 먹선 굵기
SHADE_SHRINK = 3                # 그늘 면을 안쪽으로 줄이는 픽셀 수(넓이를 기준 그림에 맞춤)
CUFF_LINE_W = 2.6               # 흰 단 테두리 먹선 굵기
EDGE_INSET_PX = 0.7             # 윤곽 마스크는 흐린 가장자리 1픽셀을 포함하므로 그만큼 안으로 들인다
BACK_UV_INSET_PX = 7.0          # 뒤쪽 면의 옆 끝 정점 UV 를 안으로 들이는 양(먹선 굵기보다 조금 크게)

_cache = {}


# ================================================================== 재기
def _n():
    return (AXIS_D[1], -AXIS_D[0])          # 축에 수직(화면 오른쪽-위 쪽)


def _side(p, a, b):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def measure(spec):
    if "m" in _cache:
        return _cache["m"]
    from scipy import ndimage as ndi
    ref = partlib.load_ref(spec)
    h, w = ref.shape[:2]
    ink, mid, _ = partlib.class_masks(ref)
    fig = partlib.figure_mask(ref)
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = xx + 0.5, yy + 0.5
    s_map = (cx - AXIS_O[0]) * AXIS_D[0] + (cy - AXIS_O[1]) * AXIS_D[1]
    M = {"fig": fig, "w": w, "h": h, "s_map": s_map}

    # 요소별 윤곽(바깥 1개씩): 전체, 흰 단, 살 끝마디, 손목 밝은 면
    M["fig_c"] = partlib.contours_of(fig, 200, 0.6)[0] + 0.5
    non = ndi.binary_opening(fig & ~ink, iterations=2)
    lab, n = ndi.label(non)

    def comp_at(px, py):
        i = lab[int(py), int(px)]
        return lab == i if i else np.zeros_like(fig)

    cuff = ndi.binary_closing(comp_at(100, 120) | comp_at(25, 200), iterations=4)
    cuff = ndi.binary_fill_holes(cuff)
    M["cuff"] = cuff
    M["cuff_c"] = partlib.contours_of(cuff, 200, 0.6)[0] + 0.5
    # 흰 단 안의 그늘 면: 넓은 것 4개까지만
    shade = ndi.binary_opening(ndi.binary_closing(mid & cuff, iterations=SHADE_CLOSE), iterations=SHADE_OPEN)
    shade = ndi.binary_erosion(shade, iterations=SHADE_SHRINK)
    M["cuff_shade_c"] = [c + 0.5 for c in partlib.contours_of(shade, 120, SHADE_SIMPLIFY)[:4]]
    for key, (px, py) in (("thumb_skin", (95, 560)), ("ring_skin", (311, 668)), ("hilite", (232, 404))):
        m = ndi.binary_fill_holes(ndi.binary_dilation(comp_at(px, py), iterations=1))
        M[key] = partlib.contours_of(m, 30, 0.6)[0] + 0.5

    # 손가락 영역: 밑동 선 너머에서 이어진 덩어리
    fmasks = {}
    taken = np.zeros_like(fig)
    for name, (a, b), seed, _, _ in FINGERS:
        sgn = np.sign(_side(seed, a, b))
        beyond = fig & (np.sign(_side((cx, cy), a, b)) == sgn)
        l2, _ = ndi.label(beyond)
        fm = l2 == l2[int(seed[1]), int(seed[0])]
        fmasks[name] = fm & ~taken
        taken |= fmasks[name]
    M["fingers"] = fmasks
    hand = ndi.binary_opening(fig & (s_map >= S_STRAP_BOT - 1) & ~taken, iterations=2)
    l3, n3 = ndi.label(hand)
    M["hand"] = l3 == (1 + int(np.argmax(ndi.sum(hand, l3, range(1, n3 + 1)))))
    _cache["m"] = M
    return M


def _runs(mask, p, n, span=260, step=0.5, pick="near"):
    """점 p 를 지나 방향 n 으로 자른 선 위에서 마스크가 참인 구간 (a, b) (p 기준 부호 있는 거리)."""
    h, w = mask.shape
    t = np.arange(-span, span + step, step)
    xs, ys = p[0] + t * n[0], p[1] + t * n[1]
    ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    v = np.zeros(len(t), bool)
    v[ok] = mask[ys[ok].astype(int), xs[ok].astype(int)]
    if not v.any():
        return None
    if pick == "all":
        i = np.nonzero(v)[0]
        return t[i[0]] - step / 2, t[i[-1]] + step / 2
    d = np.diff(np.concatenate([[0], v.astype(int), [0]]))
    st, en = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1
    if pick == "long":
        j = int(np.argmax(en - st))
    else:
        dist = np.where((t[st] <= 0) & (t[en] >= 0), 0, np.minimum(abs(t[st]), abs(t[en])))
        j = int(np.argmin(dist))
    return t[st[j]] - step / 2, t[en[j]] + step / 2


def _profile(mask, o, d, n, s0, s1, pick="near", ds=1.0):
    """축을 따라 ds 간격으로 폭을 잰다. [(s, a, b)]"""
    out = []
    for s in np.arange(s0, s1 + 1e-6, ds):
        r = _runs(mask, (o[0] + d[0] * s, o[1] + d[1] * s), n, pick=pick)
        if r is not None and r[1] - r[0] >= 1.0:
            out.append((s, r[0], r[1]))
    return np.array(out)


def _choose(prof, n_max, forced=(), eps=0.8):
    """폭 곡선을 가장 잘 따라가는 고리 위치를 n_max 개까지 고른다(오차 큰 곳부터 끼워 넣기)."""
    keep = {0, len(prof) - 1}
    for f in forced:
        keep.add(int(np.argmin(abs(prof[:, 0] - f))))
    while len(keep) < n_max:
        ks = sorted(keep)
        best, bi = eps, None
        for i, j in zip(ks[:-1], ks[1:]):
            if j <= i + 1:
                continue
            seg = prof[i:j + 1]
            u = (seg[:, 0] - seg[0, 0]) / (seg[-1, 0] - seg[0, 0])
            err = np.maximum(abs(seg[:, 1] - (seg[0, 1] + u * (seg[-1, 1] - seg[0, 1]))),
                             abs(seg[:, 2] - (seg[0, 2] + u * (seg[-1, 2] - seg[0, 2]))))
            k = int(np.argmax(err))
            if err[k] > best:
                best, bi = err[k], i + k
        if bi is None:
            break
        keep.add(bi)
    return prof[sorted(keep)]


def _ratio_at(s):
    if s <= S_STRAP_BOT:
        return RATIO_ARM
    u = min(1.0, (s - S_STRAP_BOT) / (S_HAND_FLAT - S_STRAP_BOT))
    return RATIO_ARM + (RATIO_HAND - RATIO_ARM) * u


def tubes(spec):
    """통 목록. 고리 하나 = (중심 px, 중심 py, 반폭 px, 깊이 반지름 px). 블렌더 없이도 돈다."""
    if "t" in _cache:
        return _cache["t"]
    M = measure(spec)
    n = _n()
    fig = M["fig"]
    s_top = M["s_map"][fig].min()
    out = []

    def rings_from(st, o, d, nn, ratio_fn, grow=0.0):
        return [dict(c=(o[0] + d[0] * s + nn[0] * (a + b) / 2, o[1] + d[1] * s + nn[1] * (a + b) / 2),
                     hw=max((b - a) / 2 + grow - EDGE_INSET_PX, 0.3), dep=max(ratio_fn(s) * (b - a) / 2 + grow, 0.3), s=s)
                for s, a, b in st]

    arm_prof = _profile(fig, AXIS_O, AXIS_D, n, s_top, S_STRAP_BOT + 2, pick="long")
    arm_at = lambda s: arm_prof[int(np.argmin(abs(arm_prof[:, 0] - s)))]

    # 소매(맨 위 검은 띠 ~ 손목 띠 위)
    st = _choose(arm_prof[arm_prof[:, 0] <= S_STRAP_TOP + 0.5], N_SLEEVE, eps=1.0)
    out.append(dict(obj="sleeve", name="arm", k=K_ARM, n=n, d=AXIS_D, cap0=True, cap1=False,
                    rings=rings_from(st, AXIS_O, AXIS_D, n, _ratio_at)))

    # 흰 접힌 단: 소매 단면을 조금 부풀린 껍질의 일부(폭은 흰 단의 윤곽에서)
    cp = _profile(M["cuff"], AXIS_O, AXIS_D, n, s_top, S_STRAP_TOP, pick="all")
    st = _choose(cp, N_CUFF, eps=1.2)
    rings = []
    for s, a, b in st:
        _, aa, ab = arm_at(s)
        rings.append(dict(c=(AXIS_O[0] + AXIS_D[0] * s, AXIS_O[1] + AXIS_D[1] * s), a=a, b=b,
                          am=(aa + ab) / 2, ahw=(ab - aa) / 2 * CUFF_PUFF + CUFF_LIFT_PX,
                          adep=RATIO_ARM * (ab - aa) / 2 * CUFF_PUFF + CUFF_LIFT_PX, s=s))
    out.append(dict(obj="sleeve", name="cuff", k=K_CUFF, n=n, d=AXIS_D, shell=True, cap0=True, cap1=True, rings=rings))

    # 손목 띠
    st = _choose(arm_prof[(arm_prof[:, 0] >= S_STRAP_TOP - 0.5) & (arm_prof[:, 0] <= S_STRAP_BOT + 0.5)], 3, eps=1.0)
    out.append(dict(obj="strap", name="strap", k=K_ARM, n=n, d=AXIS_D, cap0=False, cap1=False,
                    rings=rings_from(st, AXIS_O, AXIS_D, n, _ratio_at, grow=STRAP_LIFT_PX)))

    # 손(손등·손바닥)
    s_end = M["s_map"][M["hand"]].max()
    hp = _profile(M["hand"], AXIS_O, AXIS_D, n, S_STRAP_BOT, s_end, pick="all")
    wid = hp[:, 2] - hp[:, 1]
    hp = hp[:int(np.nonzero(wid >= HAND_END_FRAC * np.median(wid))[0][-1]) + 1]   # 손가락 밑동의 들쭉날쭉한 끝은 손가락 통이 덮는다
    st = _choose(hp, N_HAND, forced=(S_STRAP_BOT, S_STRAP_BOT + 14), eps=1.0)
    out.append(dict(obj="hand", name="hand", k=K_HAND, n=n, d=AXIS_D, cap0=False, cap1=True,
                    rings=rings_from(st, AXIS_O, AXIS_D, n, _ratio_at)))

    # 손가락
    for name, (a, b), seed, joints, extra in FINGERS:
        fm = M["fingers"][name]
        ys, xs = np.nonzero(fm)
        pts = np.stack([xs + 0.5, ys + 0.5], 1)
        base = np.array([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2])
        cov = np.cov((pts - pts.mean(0)).T)
        ev, evec = np.linalg.eigh(cov)
        d = evec[:, 1]
        if np.dot(pts.mean(0) - base, d) < 0:
            d = -d
        fn = (d[1], -d[0])
        t = (pts - base) @ d
        prof = _profile(fm, base, d, fn, t.min(), t.max(), pick="long")
        # 밑동: 폭이 다 차는 곳부터 재고, 그 굵기 그대로 손 안으로 조금 묻는다
        wid = prof[:, 2] - prof[:, 1]
        i0 = int(np.nonzero(wid >= 0.9 * np.median(wid))[0][0])
        root = (prof[0, 0] - FINGER_ROOT_PX, prof[i0, 1], prof[i0, 2])
        prof = np.vstack([root, prof[i0:]])
        cut = None
        if extra:
            # 프레임 아래에서 잘린 손가락: 잘리기 전까지만 재고, 끝마디는 같은 굵기로 이어 붙인다
            okp = [i for i, (s, a_, b_) in enumerate(prof)
                   if max(base[1] + d[1] * s + fn[1] * a_, base[1] + d[1] * s + fn[1] * b_) < M["h"] - 1.5]
            prof = prof[:okp[-1] + 1]
            cut = prof[-1]
        t0, t1 = prof[0, 0], prof[-1, 0] + extra
        forced = [t0 + (t1 - t0) * j for j in joints]
        n_real = N_FINGER - (3 if extra else 0)
        st = _choose(prof, max(n_real, 3), forced=[f for f in forced if f <= prof[-1, 0]], eps=0.7)
        rings = rings_from(st, base, d, fn, lambda s: RATIO_FINGER)
        if extra:
            s, a_, b_ = cut
            for u, k in ((0.55, 0.97), (0.9, 0.6), (1.0, 0.12)):
                ss = s + extra * u
                rings.append(dict(c=(base[0] + d[0] * ss + fn[0] * (a_ + b_) / 2, base[1] + d[1] * ss + fn[1] * (a_ + b_) / 2),
                                  hw=(b_ - a_) / 2 * k, dep=RATIO_FINGER * (b_ - a_) / 2 * k, s=ss,
                                  skin=(name != "index") and u > 0.5))
        out.append(dict(obj="fingers", name=name, k=K_FINGER, n=fn, d=tuple(d), cap0=False, cap1=True, rings=rings,
                        joints=[(float(base[0] + d[0] * f), float(base[1] + d[1] * f)) for f in forced],
                        base=tuple(base), tip=(float(base[0] + d[0] * t1), float(base[1] + d[1] * t1))))
    _cache["t"] = out
    return out


def silhouette(spec, scale=2):
    """통들을 정면에서 본 윤곽(렌더 전에 기준 그림과 견주는 용도)."""
    from PIL import Image, ImageDraw
    M = measure(spec)
    im = Image.new("L", (M["w"] * scale, M["h"] * scale), 0)
    dr = ImageDraw.Draw(im)
    for tb in tubes(spec):
        n = tb["n"]
        L, R = [], []
        for r in tb["rings"]:
            if tb.get("shell"):
                L.append((r["c"][0] + n[0] * r["a"], r["c"][1] + n[1] * r["a"]))
                R.append((r["c"][0] + n[0] * r["b"], r["c"][1] + n[1] * r["b"]))
            else:
                L.append((r["c"][0] - n[0] * r["hw"], r["c"][1] - n[1] * r["hw"]))
                R.append((r["c"][0] + n[0] * r["hw"], r["c"][1] + n[1] * r["hw"]))
        for i in range(len(L) - 1):
            dr.polygon([(x * scale, y * scale) for x, y in (L[i], R[i], R[i + 1], L[i + 1])], fill=255)
    return np.asarray(im.resize((M["w"], M["h"]), Image.LANCZOS)) > 127


# ================================================================== 텍스처 그리기
def paint(spec):
    """정면 투영 텍스처(RGBA). 기준 그림의 픽셀은 쓰지 않고 상수와 윤곽만으로 그린다."""
    from PIL import Image, ImageDraw
    M = measure(spec)
    S = TEX_SCALE
    W, H = int(round(M["w"] * S)), int(round(M["h"] * S))
    sx, sy = W / M["w"], H / M["h"]
    P = lambda pts: [(float(x) * sx, float(y) * sy) for x, y in pts]

    # 바탕: 검은 천. 팔 축을 따라 아래로 갈수록 아주 조금 어두워지는 그라데이션
    yy, xx = np.mgrid[0:H, 0:W]
    u = np.clip(((xx / sx - AXIS_O[0]) * _n()[0] + (yy / sy - AXIS_O[1]) * _n()[1]) / 160 + 0.5, 0, 1)[..., None]
    base = np.array(COL_BODY_LO) * (1 - u) + np.array(COL_BODY) * u
    im = Image.fromarray(base.astype(np.uint8), "RGB")
    dr = ImageDraw.Draw(im)

    def line(pts, col, wpx):
        dr.line(P(pts), fill=col, width=max(1, int(round(wpx * S))), joint="curve")

    def stroke_contour(c, col, wpx, skip_frame=True):
        c = np.asarray(c)
        seg = []
        for p in list(c) + [c[0]]:
            on_frame = skip_frame and (p[0] < 11.6 or p[1] > M["h"] - 1.6 or p[0] > M["w"] - 1.6)
            if on_frame:
                if len(seg) > 1:
                    line(seg, col, wpx)
                seg = []
            else:
                seg.append(p)
        if len(seg) > 1:
            line(seg, col, wpx)

    # 소매 주름 그늘, 손등 힘줄 선
    for l in SLEEVE_WRINKLES:
        line(l, COL_WRINKLE, 2.0)
    for l in HAND_LINES:
        line(l, COL_WRINKLE, 1.6)

    # 손목 띠와 버클
    dr.polygon(P(STRAP_QUAD), fill=COL_STRAP)
    line(STRAP_QUAD + STRAP_QUAD[:2], COL_LINE, STRAP_LINE_W)
    for a, b in STRAP_SLITS:
        line([a, b], COL_BUCKLE, 2.0)
    dr.polygon(P(BUCKLE_RED), fill=COL_BUCKLE_RED)
    dr.polygon(P(BUCKLE_TOP), fill=COL_HILITE)
    for poly in (BUCKLE_TAB, BUCKLE_BAR):
        line(poly + poly[:2], COL_LINE, BUCKLE_EDGE_W * 2)
    line(BUCKLE_QUAD + BUCKLE_QUAD[:2], COL_LINE, BUCKLE_W + BUCKLE_EDGE_W * 2)
    dr.polygon(P(BUCKLE_TAB), fill=COL_BUCKLE)
    dr.polygon(P(BUCKLE_BAR), fill=COL_BUCKLE)
    line(BUCKLE_QUAD + BUCKLE_QUAD[:2], COL_BUCKLE, BUCKLE_W)
    dr.polygon(P(BUCKLE_PIN), fill=COL_BUCKLE)

    # 손목 아래 밝은 면
    dr.polygon(P(HILITE_STREAK), fill=COL_HILITE)
    dr.polygon(P(M["hilite"]), fill=COL_HILITE)

    # 흰 접힌 단: 밝은 면 -> 그늘 면(4개까지) -> 주름 선 -> 테두리 먹선
    dr.polygon(P(M["cuff_c"]), fill=COL_CUFF)
    for c in M["cuff_shade_c"]:
        dr.polygon(P(c), fill=COL_CUFF_SHADE)
    for l in CUFF_FOLDS:
        line(l, COL_CUFF_FOLD, 1.0)
    stroke_contour(M["cuff_c"], COL_LINE, CUFF_LINE_W)

    # 맨 위 고리 구멍
    ex, ey, rx, ry, ang = HOLE_ELLIPSE
    a = math.radians(ang)
    el = [(ex + rx * math.cos(t) * math.cos(a) - ry * math.sin(t) * math.sin(a),
           ey + rx * math.cos(t) * math.sin(a) + ry * math.sin(t) * math.cos(a)) for t in np.linspace(0, 2 * math.pi, 40)]
    dr.polygon(P(el), fill=COL_HOLE)
    line(el, COL_LINE, 2.0)

    # 드러난 손가락 끝마디 살
    dr.polygon(P(M["thumb_skin"]), fill=COL_SKIN)
    stroke_contour(M["thumb_skin"], COL_LINE, INNER_W)
    dr.polygon(P(M["ring_skin"]), fill=COL_SKIN_SHADE)
    dr.polygon(P([(150, INDEX_SKIN_FROM), (260, INDEX_SKIN_FROM + 6), (260, M["h"] + 5), (150, M["h"] + 5)]), fill=COL_SKIN_DARK)
    idx = M["fingers"]["index"]
    # (검지 살은 검지 폭 안에서만 보이도록, 옆 손가락 쪽은 다시 천 색으로 덮는다)
    mc = partlib.contours_of(M["fingers"]["middle"], 30, 0.6)[0] + 0.5
    dr.polygon(P(mc), fill=COL_BODY)
    del idx

    # 바깥 먹선: 전체 윤곽을 따라, 안쪽으로 LINE_W 만큼
    stroke_contour(M["fig_c"], COL_LINE, LINE_W * 2)

    rgba = np.dstack([np.asarray(im), np.full((H, W), 255, np.uint8)])
    return rgba


# ================================================================== 메시
def _ring_verts(tb, r):
    """고리의 정점 (px, py, 깊이 px) 목록. 0·1 번이 왼쪽 옆면, 1~k/2 가 앞쪽, k/2·k/2+1 이 오른쪽 옆면."""
    n, k = tb["n"], tb["k"]
    out = []
    if tb.get("shell"):
        m = k // 2
        for side in (-1, 1):
            for i in range(m):
                u = i / (m - 1)
                t = r["a"] + (r["b"] - r["a"]) * (u if side < 0 else 1 - u)
                q = np.clip((t - r["am"]) / r["ahw"], -1, 1)
                dep = max(r["adep"] * math.sqrt(1 - q * q), CUFF_LIFT_PX)
                out.append((r["c"][0] + n[0] * t, r["c"][1] + n[1] * t, side * dep))
        return out
    # 양옆 끝에 정점 하나가 아니라 좁은 옆면(정점 둘)을 둔다: 정면 윤곽은 그대로고, 옆면에는 먹선이 안 묻는다
    hw = r["hw"] / math.cos(math.pi / k)
    for i in range(k):
        a = math.pi + math.pi / k - 2 * math.pi * i / k
        out.append((r["c"][0] + n[0] * hw * math.cos(a), r["c"][1] + n[1] * hw * math.cos(a),
                    -r["dep"] * math.sin(a)))
    return out


def _tube_mesh(spec, tb):
    M = measure(spec)
    mpp = partlib.get_view(spec)["m_per_px"]
    verts, uvs, faces, ring_of = [], [], [], []
    alt = {}        # (면 번호, 정점 번호) -> 뒤쪽 면에서만 쓰는 UV
    k = tb["k"]
    skin_uv = (SKIN_UV_PX[0] / M["w"], 1 - SKIN_UV_PX[1] / M["h"])
    def inset_uv(r, sgn):
        hw2 = max(r["hw"] - BACK_UV_INSET_PX, r["hw"] * 0.4)
        return ((r["c"][0] + sgn * tb["n"][0] * hw2) / M["w"], 1 - (r["c"][1] + sgn * tb["n"][1] * hw2) / M["h"])

    shell = bool(tb.get("shell"))
    for j, r in enumerate(tb["rings"]):
        for i, (px, py, dep) in enumerate(_ring_verts(tb, r)):
            verts.append(partlib.px_to_world(spec, px, py, dep * mpp))
            if r.get("skin"):
                uvs.append(skin_uv)
            elif not shell and i in (0, k // 2 + 1):
                uvs.append(inset_uv(r, -1.0 if i == 0 else 1.0))     # 옆면의 뒤쪽 정점: 먹선 안쪽 색
            else:
                uvs.append((px / M["w"], 1 - py / M["h"]))            # 정면 투영
            ring_of.append(j)
    for j in range(len(tb["rings"]) - 1):
        for i in range(k):
            a, b = j * k + i, j * k + (i + 1) % k
            faces.append((a, b, b + k, a + k))
            if not shell and i in (0, k // 2):
                # 옆면: 앞쪽 정점(1, k/2)도 이 면에서만 먹선 안쪽 색을 쓴다
                for vi in (a, b, b + k, a + k):
                    r = tb["rings"][vi // k]
                    if vi % k in (1, k // 2) and not r.get("skin"):
                        alt[(len(faces) - 1, vi)] = inset_uv(r, -1.0 if vi % k == 1 else 1.0)
    for end, on in ((0, tb.get("cap0")), (len(tb["rings"]) - 1, tb.get("cap1"))):
        if not on:
            continue
        ids = [end * k + i for i in range(k)]
        c = np.mean([verts[i] for i in ids], 0)
        cu = np.mean([uvs[i] for i in ids], 0)
        verts.append(tuple(c)); uvs.append(tuple(cu)); ring_of.append(end)
        ci = len(verts) - 1
        for i in range(k):
            a, b = ids[i], ids[(i + 1) % k]
            faces.append((b, a, ci) if end == 0 else (a, b, ci))
    return verts, uvs, faces, ring_of, alt


def _rot(p, o, axis, ang):
    p, o, axis = np.asarray(p, float), np.asarray(o, float), np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    v = p - o
    return o + v * math.cos(ang) + np.cross(axis, v) * math.sin(ang) + axis * np.dot(axis, v) * (1 - math.cos(ang))


def build(spec):
    import bpy
    tex = partlib.image_from_array(PART, "arm_glove_tex", paint(spec))
    mat = partlib.flat_material("arm_glove_mat", image=tex)
    mpp = partlib.get_view(spec)["m_per_px"]
    groups = {}
    for tb in tubes(spec):
        groups.setdefault(tb["obj"], []).append(tb)

    objs = {}
    for obj, tbs in groups.items():
        V, U, F, meta, ALT = [], [], [], [], {}
        for tb in tbs:
            v, u, f, ring_of, alt = _tube_mesh(spec, tb)
            off = len(V)
            ALT.update({(fi + len(F), vi + off): uv for (fi, vi), uv in alt.items()})
            V += v; U += u
            F += [tuple(i + off for i in face) for face in f]
            meta.append((tb, off, ring_of))
        if obj == "strap":
            # 버클: 띠 앞면에 얹은 얇은 네모 판(옆면 포함)
            tb = tbs[0]
            dep = -(max(r["dep"] for r in tb["rings"]) + 2.5) * mpp
            q = BUCKLE_QUAD
            base = len(V)
            w, h = spec["ref_size"]
            for lift in (0.0, 0.004):
                for px, py in q:
                    V.append(partlib.px_to_world(spec, px, py, dep + 0.0035 - lift)); U.append((px / w, 1 - py / h))
            F.append((base + 4, base + 5, base + 6, base + 7))
            for i in range(4):
                F.append((base + i, base + (i + 1) % 4, base + 4 + (i + 1) % 4, base + 4 + i))
        ob = partlib.new_mesh_object("arm_glove_" + obj, V, F, mat, U)
        layer = ob.data.uv_layers[0]
        for p in ob.data.polygons:
            p.use_smooth = True
            for li in p.loop_indices:
                uv = ALT.get((p.index, ob.data.loops[li].vertex_index))
                if uv is not None:
                    layer.data[li].uv = uv
        objs[obj] = ob

        if obj == "fingers":
            # 마디별 정점 그룹 + 굽히기 쉐이프키(curl)
            ob.shape_key_add(name="Basis")
            key = ob.shape_key_add(name="curl")
            key.value = 0.0
            ang = math.radians(CURL_DEG)
            for tb, off, ring_of in meta:
                js = [partlib.px_to_world(spec, *j) for j in tb["joints"]]
                bs, tp = partlib.px_to_world(spec, *tb["base"]), partlib.px_to_world(spec, *tb["tip"])
                axis = partlib.px_to_world(spec, tb["n"][0], tb["n"][1])
                o0 = partlib.px_to_world(spec, 0, 0)
                axis = np.array(axis) - np.array(o0)
                dirv = np.array(tp) - np.array(bs)
                L = np.linalg.norm(dirv)
                tj = [np.dot(np.array(j) - np.array(bs), dirv) / L for j in js]
                vg = [ob.vertex_groups.new(name=f"{tb['name']}_{i + 1}") for i in range(3)]
                for li in range(len(ring_of)):
                    vi = off + li
                    p = np.array(V[vi])
                    t = np.dot(p - np.array(bs), dirv) / L
                    seg = 0 if t <= tj[0] + 1e-6 else (1 if t <= tj[1] + 1e-6 else 2)
                    vg[seg].add([vi], 1.0, "REPLACE")
                    q = p
                    if seg == 2:
                        q = _rot(q, js[1], axis, ang)
                    if seg >= 1:
                        q = _rot(q, js[0], axis, ang)
                    key.data[vi].co = tuple(q)
    return objs
