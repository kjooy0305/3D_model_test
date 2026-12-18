"""장신구 모음(accessory) 제작 코드.

만드는 방법 (RULES 6번 범위 안)
- 항목마다 기준 그림에서 **바깥 윤곽 1개(구멍 포함)** 만 딴다. 이 윤곽이 텍스처의 투명 경계(0.5 자르기)가 되고,
  같은 윤곽을 조금 넓혀 단순화한 다각형이 두께 있는 판(앞·뒤·옆면)이 된다.
- 항목 안에서 뚜렷이 구분되는 면(굵은 그늘, 밝은 날, 하이라이트)은 **항목당 4개까지만** 윤곽을 딴다.
- 안쪽 그림은 전부 수치로 새로 그린다:
  · 먹선 = 윤곽에서 안쪽으로 OUTLINE px 까지,   · 테두리선(inset) = 윤곽에서 d px 들여 그은 선,
  · 등줄(ridge) = 윤곽의 가운데 축(폭이 좁은 날·살의 중심선),   · 손으로 적은 선·타원(LINES, ELLIPSES).
- 기준 그림의 픽셀은 텍스처에 들어가지 않는다. 색은 항목별 대표색(중앙값) 네 가지만 잰다.

물체: accessory_<이름> 10개. 원점 = 매달리는 위쪽 끝(윤곽의 맨 위 점). 쉐이프키·웨이트 없음(rigid).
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
OUTER_EPS_PX = 3.4        # 판 다각형 단순화 오차
HOLE_EPS_PX = 3.0
GEO_HOLE_MIN_PX = 420     # 이 넓이 이상의 구멍은 판에도 실제로 뚫어 안쪽 벽을 만든다
INNER_FACE_MAX = 4        # 항목당 안쪽 면 윤곽 개수 상한 (RULES 6번)
INNER_OPEN_PX = {"ink": 3, "mid": 2, "light": 2}   # 이보다 가는 것은 면이 아니라 선으로 보고 뽑지 않는다
INNER_MIN_AREA_PX = 120
INNER_EPS_PX = 1.2
OUTLINE_BAND_PX = 7       # 바깥 먹선 굵기를 잴 때 보는 가장자리 띠의 폭
OUTLINE_MIN_PX, OUTLINE_MAX_PX = 2.0, 4.5
RIDGE_GRAD_MAX = 0.55     # 가운데 축 판정(가장자리까지 거리의 기울기가 이보다 작으면 축)
TEX_SS = 2                # 텍스처를 2배로 그렸다가 줄여 가장자리를 매끈하게

# 항목별 설정
#  thick   : 판 두께(m)
#  base    : mid = 금속 회색 바탕 / dark = 어두운 바탕(천, 검은 태그)
#  outline : 어두운 바탕 항목의 먹선 굵기(px). 금속은 기준 그림에서 잰다
#  inset   : [(윤곽에서 들인 거리 px, 굵기 px, 색)]  금속 테의 안쪽 모서리선
#  ridge   : (최소 반폭 px, 최대 반폭 px, 굵기 px, 색)  날·살의 가운데 등줄
#  inner   : 안쪽 면 종류별 몫(없으면 넓이순 4개)
ITEMS = {
    "cross":       {"thick": 0.0020, "base": "mid", "inset": [(6.5, 1.6, "ink")], "ridge": (6, 40, 2.4, "ink")},
    "earring":     {"thick": 0.0016, "base": "mid", "inset": [(5.5, 1.4, "ink")], "ridge": (4, 30, 2.0, "ink")},
    "bow":         {"thick": 0.0022, "base": "dark", "outline": 3.2, "inset": [], "ridge": None},
    "ribbon":      {"thick": 0.0018, "base": "dark", "outline": 2.6, "inset": [], "ridge": None},
    "medal":       {"thick": 0.0020, "base": "mid", "inset": [], "ridge": None},
    "cross_small": {"thick": 0.0016, "base": "mid", "inset": [], "ridge": (3.5, 30, 2.0, "ink")},
    "charm_a":     {"thick": 0.0014, "base": "mid", "inset": [(6.0, 1.6, "ink")], "ridge": None},
    "charm_b":     {"thick": 0.0014, "base": "mid", "inset": [(6.0, 1.6, "ink")], "ridge": None},
    "chain_tag":   {"thick": 0.0016, "base": "dark", "outline": 2.6, "inset": [(5.0, 2.0, "mid")], "ridge": None},
    "dagger":      {"thick": 0.0030, "base": "mid", "inset": [], "ridge": (3.5, 30, 2.0, "ink"),
                    "inner": {"light": 1, "ink": 3}},
}

# ------------------------------------------------------------------ 손으로 적은 안쪽 무늬 (기준 그림 픽셀 좌표)
# 선: (x0, y0, x1, y1, 굵기px, 색)      색: "ink" 먹선 / "shade" 그늘 / "mid" 중간 회색 / "light" 밝은 면 / "base" 바탕
# 타원: (cx, cy, rx, ry, 테두리 굵기px(0 이면 채움), 색)
MEDAL_C = (1119, 110)     # 메달 원의 중심
MEDAL_STAR = (1109, 115)  # 별 문양의 중심
TAG_SYM = (1687, 637)     # 체인 태그 문양의 중심
LINES = {
    "cross": [],
    "earring": [],
    "bow": [      # 매듭에서 퍼지는 주름
        (750, 48, 703, 93, 3.0, "ink"), (740, 58, 697, 182, 3.0, "ink"), (733, 72, 730, 162, 4.0, "ink"),
        (768, 65, 768, 102, 3.0, "ink"), (778, 68, 810, 202, 4.0, "ink"), (783, 52, 803, 75, 3.0, "ink"),
        (797, 125, 837, 135, 3.0, "ink"), (731, 162, 727, 353, 2.6, "ink"),
    ],
    "ribbon": [],
    "medal": [    # 네 꼭지 별: 꼭지 4개와 허리 4점을 잇는 여덟 변
        (1109, 54, 1123, 101, 2.4, "ink"), (1123, 101, 1168, 115, 2.4, "ink"),
        (1168, 115, 1123, 129, 2.4, "ink"), (1123, 129, 1109, 175, 2.4, "ink"),
        (1109, 175, 1095, 129, 2.4, "ink"), (1095, 129, 1054, 117, 2.4, "ink"),
        (1054, 117, 1095, 101, 2.4, "ink"), (1095, 101, 1109, 54, 2.4, "ink"),
    ],
    "cross_small": [],
    "charm_a": [  # 태그의 줄기와 아래 V 무늬
        (1465, 287, 1465, 327, 2.0, "ink"), (1452, 346, 1465, 363, 2.0, "ink"), (1479, 346, 1465, 363, 2.0, "ink"),
    ],
    "charm_b": [  # 태그의 세로 줄기
        (1565, 265, 1565, 346, 2.4, "ink"),
    ],
    "chain_tag": [  # 태그 문양: 세로 줄기와 꽃잎 넷 (회색 테를 먼저 깔고 그 위에 밝은 속)
        (TAG_SYM[0], 598, TAG_SYM[0], 697, 7.0, "mid"),
        (1666, 614, 1681, 633, 8.0, "mid"), (1705, 611, 1694, 630, 8.0, "mid"),
        (1666, 658, 1683, 644, 8.0, "mid"), (1705, 661, 1691, 644, 8.0, "mid"),
        (TAG_SYM[0], 600, TAG_SYM[0], 695, 3.6, "light"),
        (1667, 615, 1680, 632, 4.6, "light"), (1704, 612, 1695, 629, 4.6, "light"),
        (1667, 657, 1682, 645, 4.6, "light"), (1704, 660, 1692, 645, 4.6, "light"),
    ],
    "dagger": [],
}
ELLIPSES = {
    "cross": [(217, 243, 13, 13, 0, "ink"), (217, 243, 6, 7, 0, "light")],            # 가운데 보석
    "earring": [],
    "bow": [(762, 47, 12, 16, 3.0, "ink")],                                            # 매듭
    "ribbon": [(942, 120, 8, 7, 2.0, "ink")],                                          # 매듭
    "medal": [(MEDAL_C[0], MEDAL_C[1], 77, 77, 2.6, "ink"), (MEDAL_C[0], MEDAL_C[1], 70, 70, 1.6, "ink"),
              (MEDAL_STAR[0], MEDAL_STAR[1], 27, 27, 1.4, "shade"),
              (1110, 32, 5, 5, 1.6, "ink"), (1110, 161, 5, 5, 1.6, "ink"), (1110, 186, 5, 5, 1.6, "ink")],
    "cross_small": [(1293, 119, 8, 8, 0, "ink"), (1293, 119, 5, 5, 0, "light")],     # 가운데 보석
    "charm_a": [(1465, 249, 10, 10, 2.0, "ink"), (1465, 249, 6, 6, 1.4, "ink")],     # 태그의 겹고리
    "charm_b": [(1558, 251, 3, 4, 0, "ink"), (1575, 251, 3, 4, 0, "ink")],           # 태그의 두 점
    "chain_tag": [(TAG_SYM[0], 562, 6, 13, 0, "mid"), (TAG_SYM[0], 720, 3, 4, 0, "light")],
    "dagger": [],
}
# 넓은 면 채움(윤곽 안에서만 칠해진다): (x0, y0, x1, y1, 색)
RECTS = {
    "dagger": [(1765, 250, 1845, 574, "light")],     # 손잡이 아래의 밝은 칼날
}
# 옆면(두께) 색을 담아 두는 텍스처 구석 자리(그림의 빈 곳). 항목 순서대로 한 칸씩
SWATCH_Y_PX = 740
SWATCH_X0_PX = 60
SWATCH_STEP_PX = 40
SWATCH_HALF_PX = 14


# ------------------------------------------------------------------ 재기
def _measure(spec):
    """기준 그림에서 항목별 윤곽·구멍·안쪽 면·대표색을 잰다(형태와 대표색만, 픽셀은 가져오지 않는다)."""
    from scipy import ndimage as ndi
    ref = partlib.load_ref(spec)
    fig = partlib.figure_mask(ref)
    raw = ref.min(-1) < 0.975
    ink, mid, light = partlib.class_masks(ref)
    lum = partlib.luminance(ref)
    st = ndi.generate_binary_structure(2, 1)
    out = {}
    for it in spec["items"]:
        name = it["name"]
        cfg = ITEMS[name]
        x0, y0, x1, y1 = it["rect_px"]
        m = np.zeros_like(fig)
        m[y0:y1, x0:x1] = fig[y0:y1, x0:x1]
        lab, n = ndi.label(m)
        if n > 1:
            sizes = ndi.sum(m, lab, range(1, n + 1))
            m = lab == (1 + int(np.argmax(sizes)))
        smooth = lambda k: ndi.gaussian_filter(k.astype(float), FINE_SMOOTH_PX) > 0.5
        tight = ndi.binary_fill_holes((ref.min(-1) < FINE_EDGE_MAX) & m)
        fine_outer = partlib.contours_of(smooth(tight), 40, FINE_EPS_PX)[0]
        geo_outer = partlib.contours_of(ndi.binary_dilation(m, iterations=GEO_MARGIN_PX), 40, OUTER_EPS_PX)[0]
        # 구멍: 전부 투명으로 뚫고, 큰 것만 판에도 뚫는다
        hl, hn = ndi.label(m & ~raw)
        hareas = ndi.sum(np.ones_like(hl), hl, range(1, hn + 1)) if hn else []
        fine_holes, geo_holes = [], []
        for i in range(1, hn + 1):
            a = int(hareas[i - 1])
            if a < FINE_HOLE_MIN_PX:
                continue
            hm = hl == i
            cs = partlib.contours_of(smooth(hm), 4, FINE_EPS_PX)
            if cs:
                fine_holes.append(cs[0])
            if a >= GEO_HOLE_MIN_PX:
                he = ndi.binary_erosion(hm, iterations=GEO_MARGIN_PX)
                cs = partlib.contours_of(he, 60, HOLE_EPS_PX)
                if cs:
                    geo_holes.append(cs[0])
        solid = m & raw

        def med(mask, fallback):
            p = ref[mask]
            return tuple(np.median(p, 0)) if len(p) > 30 else fallback
        if cfg["base"] == "mid":
            base = med(solid & mid, (0.72, 0.67, 0.65))
            line = med(solid & ink, (0.15, 0.12, 0.12))
        else:
            dark = solid & ink
            base = med(dark, (0.4, 0.22, 0.28))
            line = med(dark & (lum <= np.percentile(lum[dark], 12)), (0.1, 0.05, 0.06))
        mids = solid & mid
        shade = med(mids & (lum <= np.percentile(lum[mids], 25)) if mids.sum() > 30 else mids, base)
        lite = med(solid & light, (0.95, 0.94, 0.94))
        # 바깥 먹선 굵기: 가장자리 띠 안의 먹선 넓이 / 둘레 길이 (어두운 바탕 항목은 상수)
        if cfg["base"] == "mid":
            band = solid & ~ndi.binary_erosion(solid, iterations=OUTLINE_BAND_PX)
            edge = solid & ~ndi.binary_erosion(solid, iterations=1)
            ow = float(np.clip((band & ink).sum() / max(1, edge.sum()), OUTLINE_MIN_PX, OUTLINE_MAX_PX))
        else:
            ow = cfg["outline"]
        # 안쪽 면(항목당 4개까지): 바탕과 다른 밝기의 굵은 덩어리만
        inner_zone = ndi.binary_erosion(m, iterations=int(round(ow)) + 1)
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
            inner.append({"pts": partlib.contours_of(cmk, 10, INNER_EPS_PX)[0], "color": tuple(np.median(ref[cmk], 0)),
                          "class": cname, "area": a})
        top_y = fine_outer[:, 1].min()
        top_x = fine_outer[fine_outer[:, 1] <= top_y + 2.0][:, 0].mean()
        out[name] = {"outer": geo_outer, "geo_holes": geo_holes, "fine_outer": fine_outer, "fine_holes": fine_holes,
                     "inner": inner,
                     "colors": {"base": base, "ink": line, "shade": shade, "light": lite,
                                "mid": med(mids, base)},
                     "origin_px": (float(top_x), float(top_y)), "outline": ow}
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
    PAD = 10
    for i, it in enumerate(spec["items"]):
        name = it["name"]
        cfg, ms = ITEMS[name], meas[name]
        col = {k: _c255(v)[:3] for k, v in ms["colors"].items()}
        ow = ms["outline"]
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
        solid = np.asarray(mk) > 0
        edt = ndi.distance_transform_edt(solid) / S          # 가장자리까지 거리(기준 그림 픽셀 단위)
        im = Image.new("RGB", (cw, ch), col["base"])
        d = ImageDraw.Draw(im)
        for rx0, ry0, rx1, ry1, cn in RECTS.get(name, []):
            d.rectangle([rx0 * S - X0, ry0 * S - Y0, rx1 * S - X0, ry1 * S - Y0], fill=col[cn])
        # 2) 안쪽 면(4개까지)
        for f in ms["inner"]:
            d.polygon(P(f["pts"]), fill=_c255(f["color"])[:3])
        a = np.asarray(im).copy()
        # 3) 등줄: 윤곽의 가운데 축
        if cfg["ridge"]:
            rmin, rmax, rt, rc = cfg["ridge"]
            gy, gx = np.gradient(edt * S)
            ridge = (np.hypot(gx, gy) < RIDGE_GRAD_MAX) & (edt >= rmin) & (edt <= rmax)
            ridge = ndi.binary_dilation(ridge, iterations=max(1, int(round(rt * S / 2)) - 1))
            a[ridge] = col[rc]
        # 4) 테두리선
        for dist, lw, cn in cfg["inset"]:
            a[np.abs(edt - dist) < lw / 2] = col[cn]
        # 5) 손으로 적은 타원·선
        im = Image.fromarray(a)
        d = ImageDraw.Draw(im)
        for cx, cy, rx, ry, lw, cn in ELLIPSES[name]:
            box = [(cx - rx) * S - X0, (cy - ry) * S - Y0, (cx + rx) * S - X0, (cy + ry) * S - Y0]
            if lw > 0:
                d.ellipse(box, outline=col[cn], width=max(1, int(round(lw * S))))
            else:
                d.ellipse(box, fill=col[cn])
        for xa, ya, xb, yb, lw, cn in LINES[name]:
            d.line(P([(xa, ya), (xb, yb)]), fill=col[cn], width=max(1, int(round(lw * S))))
        a = np.asarray(im).copy()
        # 6) 바깥 먹선(구멍 둘레 포함). 윤곽 밖은 먹선 색으로 번지게 두고 투명 처리
        a[edt < ow] = col["ink"]
        near = ndi.binary_dilation(solid, iterations=4 * S)
        reg_rgb = rgb[Y0:Y1, X0:X1]
        reg_rgb[near] = a[near]
        alpha[Y0:Y1, X0:X1][solid] = 255
        # 7) 옆면 색 칸
        sx = SWATCH_X0_PX + i * SWATCH_STEP_PX
        side = col["shade"] if cfg["base"] == "mid" else col["ink"]
        rgb[(SWATCH_Y_PX - SWATCH_HALF_PX) * S:(SWATCH_Y_PX + SWATCH_HALF_PX) * S,
            (sx - SWATCH_HALF_PX) * S:(sx + SWATCH_HALF_PX) * S] = side
        alpha[(SWATCH_Y_PX - SWATCH_HALF_PX) * S:(SWATCH_Y_PX + SWATCH_HALF_PX) * S,
              (sx - SWATCH_HALF_PX) * S:(sx + SWATCH_HALF_PX) * S] = 255
    out_rgb = np.asarray(Image.fromarray(rgb).resize((w, h), Image.LANCZOS))
    out_a = np.asarray(Image.fromarray(alpha).resize((w, h), Image.BOX))
    return np.dstack([out_rgb, np.where(out_a > 127, 255, 0).astype(np.uint8)])


# ------------------------------------------------------------------ 형태 만들기
def _signed_area(pts):
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def _loop(pts):
    pts = np.asarray(pts, float)
    if np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    return pts


def _plate(name, spec, outer_px, holes_px, thick, origin_px, swatch_px, material):
    """윤곽(+구멍)을 두께 thick 의 닫힌 판으로. 앞·뒤 면은 기준 그림 UV, 옆면은 색 칸 UV."""
    from mathutils import Vector
    from mathutils.geometry import tessellate_polygon
    w, h = spec["ref_size"]
    loops = [_loop(outer_px)] + [_loop(p) for p in holes_px]
    # 픽셀 좌표(y 아래)에서 넓이 부호가 음수면 화면에서 반시계. 바깥은 반시계, 구멍은 시계로 맞춘다.
    for i, lp in enumerate(loops):
        ccw_screen = _signed_area(lp) < 0
        if (i == 0) != ccw_screen:
            loops[i] = lp[::-1]
    ox, oy, oz = partlib.px_to_world(spec, origin_px[0], origin_px[1], 0.0)
    flat = np.concatenate(loops)
    n = len(flat)
    verts, uvs = [], []
    for depth in (-thick / 2, thick / 2):           # 앞 면, 뒤 면
        for px, py in flat:
            x, y, z = partlib.px_to_world(spec, px, py, depth)
            verts.append((x - ox, y - oy, z - oz))
            uvs.append((px / w, 1 - py / h))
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
    su = (swatch_px[0] / w, 1 - swatch_px[1] / h)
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
               (SWATCH_X0_PX + i * SWATCH_STEP_PX, SWATCH_Y_PX), mat)
    return meas
