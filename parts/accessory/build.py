"""장신구 모음(accessory) 제작 코드.

만드는 방법 (RULES 6번 범위 안)
- 항목마다 기준 그림에서 **바깥 윤곽 1개(구멍 포함)** 를 따서 두께가 있는 판으로 세운다.
- 항목 안에서 뚜렷이 구분되는 면(굵은 그늘, 밝은 날, 하이라이트)은 **항목당 4개까지만** 윤곽을 딴다.
- 그 밖의 안쪽 선·무늬는 아래 상수(선의 시작·끝·굵기, 타원의 중심·반지름)로 코드가 새로 그린다.
- 기준 그림의 픽셀은 텍스처에 들어가지 않는다. 색은 항목별 대표색(중앙값)만 잰다.

물체: accessory_<이름> 10개. 원점 = 매달리는 위쪽 끝(윤곽의 맨 위 점). 쉐이프키·웨이트 없음(rigid).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tools"))
import numpy as np  # noqa: E402
import partlib  # noqa: E402

PART = "accessory"

# ------------------------------------------------------------------ 형태 상수
OUTER_EPS_PX = 4.0        # 바깥 윤곽 단순화 오차(픽셀). 채점 허용 오차(11px)보다 훨씬 작게
HOLE_EPS_PX = 3.0         # 구멍 윤곽 단순화 오차
GEO_HOLE_MIN_PX = 400     # 이 넓이 이상의 구멍은 형태로 뚫는다
ALPHA_HOLE_MIN_PX = 40    # 그보다 작은 구멍은 텍스처 투명(0.5 경계 자르기)으로 뚫는다
INNER_FACE_MAX = 4        # 항목당 안쪽 면 윤곽 개수 상한 (RULES 6번)
INNER_OPEN_PX = {"ink": 3, "mid": 2, "light": 2}   # 안쪽 면 후보에서 가는 선을 걸러 내는 굵기(이보다 가는 것은 면이 아니라 선)
OUTLINE_BAND_PX = 7       # 바깥 먹선 굵기를 잴 때 보는 가장자리 띠의 폭
OUTLINE_MIN_PX, OUTLINE_MAX_PX = 2.0, 5.5
INNER_MIN_AREA_PX = 120
INNER_EPS_PX = 1.2
TEX_SS = 2                # 텍스처를 2배로 그렸다가 줄여 가장자리를 매끈하게

# 항목별: 두께(m), 바깥 먹선 굵기(px, 보이는 쪽), 바탕 종류(mid = 금속 회색 바탕 / dark = 어두운 바탕)
ITEMS = {
    "cross":       {"thick": 0.0020, "outline": 3.4, "base": "mid"},
    "earring":     {"thick": 0.0016, "outline": 3.4, "base": "mid"},
    "bow":         {"thick": 0.0022, "outline": 3.2, "base": "dark"},
    "ribbon":      {"thick": 0.0018, "outline": 2.6, "base": "dark"},
    "medal":       {"thick": 0.0020, "outline": 3.2, "base": "mid"},
    "cross_small": {"thick": 0.0016, "outline": 2.4, "base": "mid"},
    "charm_a":     {"thick": 0.0014, "outline": 2.6, "base": "mid"},
    "charm_b":     {"thick": 0.0014, "outline": 2.6, "base": "mid"},
    "chain_tag":   {"thick": 0.0016, "outline": 2.6, "base": "dark"},
    "dagger":      {"thick": 0.0030, "outline": 2.4, "base": "mid", "inner": {"light": 1, "ink": 3}},
}

# ------------------------------------------------------------------ 안쪽 선·무늬 상수 (기준 그림 픽셀 좌표)
# 선: (x0, y0, x1, y1, 굵기px, 색 이름)   색 이름: "ink" 먹선 / "shade" 그늘 / "light" 밝은 면
# 타원: (cx, cy, rx, ry, 테두리 굵기px(0 이면 채움), 색 이름)
LINES = {
    "cross": [], "earring": [], "bow": [], "ribbon": [], "medal": [], "cross_small": [],
    "charm_a": [], "charm_b": [], "chain_tag": [], "dagger": [],
}
ELLIPSES = {
    "cross": [], "earring": [], "bow": [], "ribbon": [], "medal": [], "cross_small": [],
    "charm_a": [], "charm_b": [], "chain_tag": [], "dagger": [],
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
        outer = partlib.contours_of(m, 40, OUTER_EPS_PX)[0]
        # 구멍
        hl, hn = ndi.label(m & ~raw)
        geo_holes, alpha_holes = [], []
        hareas = ndi.sum(np.ones_like(hl), hl, range(1, hn + 1)) if hn else []
        for i in range(1, hn + 1):
            a = int(hareas[i - 1])
            if a < ALPHA_HOLE_MIN_PX:
                continue
            hm = hl == i
            if a >= GEO_HOLE_MIN_PX:
                geo_holes.append(partlib.contours_of(hm, 10, HOLE_EPS_PX)[0])
            else:
                alpha_holes.append(partlib.contours_of(hm, 10, 1.0)[0])
        solid = m & raw
        # 대표색
        def med(mask, fallback):
            p = ref[mask]
            return tuple(np.median(p, 0)) if len(p) > 30 else fallback
        if cfg["base"] == "mid":
            base = med(solid & mid, (0.72, 0.67, 0.65))
            line = med(solid & ink, (0.15, 0.12, 0.12))
        else:
            dark = solid & ink
            base = med(dark, (0.4, 0.22, 0.28))
            thr = np.percentile(lum[dark], 12)
            line = med(dark & (lum <= thr), (0.1, 0.05, 0.06))
        mids = solid & mid
        shade = med(mids & (lum <= np.percentile(lum[mids], 25)) if mids.sum() > 30 else mids, base)
        lite = med(solid & light, (0.95, 0.94, 0.94))
        # 안쪽 면(항목당 4개까지): 바탕과 다른 밝기의 굵은 덩어리만
        # 바깥 먹선 굵기: 가장자리 띠 안의 먹선 넓이 / 둘레 길이 (어두운 바탕 항목은 상수 그대로)
        if cfg["base"] == "mid":
            band = solid & ~ndi.binary_erosion(solid, iterations=OUTLINE_BAND_PX)
            edge = solid & ~ndi.binary_erosion(solid, iterations=1)
            ow = float(np.clip((band & ink).sum() / max(1, edge.sum()), OUTLINE_MIN_PX, OUTLINE_MAX_PX))
        else:
            ow = cfg["outline"]
        inner_zone = ndi.binary_erosion(m, iterations=int(round(ow)) + 1)
        st = ndi.generate_binary_structure(2, 1)
        cands = []
        classes = {"ink": ink, "mid": mid, "light": light & raw}
        for cname, cm in classes.items():
            if (cfg["base"] == "mid" and cname == "mid") or (cfg["base"] == "dark" and cname == "ink"):
                continue
            quota = cfg.get("inner", {}).get(cname, INNER_FACE_MAX) if "inner" in cfg else INNER_FACE_MAX
            if quota == 0:
                continue
            c = ndi.binary_opening(cm & inner_zone, st, iterations=INNER_OPEN_PX[cname])
            cl, cn = ndi.label(c)
            if cn == 0:
                continue
            areas = ndi.sum(c, cl, range(1, cn + 1))
            for i in np.argsort(-areas)[:quota]:
                if areas[i] >= INNER_MIN_AREA_PX:
                    # 몫(quota)을 따로 준 종류는 넓이와 상관없이 먼저 뽑히게 한다
                    cands.append((int(areas[i]) + (10 ** 7 if quota < INNER_FACE_MAX else 0), cname, cl, int(i) + 1))
        cands.sort(key=lambda t: -t[0])
        inner = []
        for a, cname, cl, i in cands[:INNER_FACE_MAX]:
            cmk = cl == i
            inner.append({"pts": partlib.contours_of(cmk, 10, INNER_EPS_PX)[0], "color": tuple(np.median(ref[cmk], 0)),
                          "class": cname, "area": a % 10 ** 7})
        top_y = outer[:, 1].min()
        top_x = outer[outer[:, 1] <= top_y + 2.0][:, 0].mean()
        out[name] = {"outer": outer, "geo_holes": geo_holes, "alpha_holes": alpha_holes, "inner": inner,
                     "colors": {"base": base, "ink": line, "shade": shade, "light": lite},
                     "origin_px": (float(top_x), float(top_y)), "outline": ow}
    return out


# ------------------------------------------------------------------ 텍스처 그리기
def _c255(c, a=255):
    return tuple(int(round(float(v) * 255)) for v in c[:3]) + (a,)


def _paint(spec, meas):
    from PIL import Image, ImageDraw
    w, h = spec["ref_size"]
    S = TEX_SS
    im = Image.new("RGBA", (w * S, h * S), (255, 255, 255, 255))
    d = ImageDraw.Draw(im)
    P = lambda pts: [(float(x) * S + S / 2, float(y) * S + S / 2) for x, y in pts]

    def stroke(pts, width, col, closed=True):
        q = P(pts)
        if closed:
            q = q + [q[0], q[1]]
        d.line(q, fill=col, width=max(1, int(round(width * S))), joint="curve")

    for i, it in enumerate(spec["items"]):
        name = it["name"]
        cfg, ms = ITEMS[name], meas[name]
        col = ms["colors"]
        ow = ms["outline"]
        # 1) 바탕: 윤곽 안을 대표색으로(가장자리 밖으로 조금 넘치게 칠해 UV 가 흰색을 집지 않게)
        d.polygon(P(ms["outer"]), fill=_c255(col["base"]))
        stroke(ms["outer"], 8, _c255(col["base"]))
        # 2) 안쪽 면(4개까지)
        for f in ms["inner"]:
            d.polygon(P(f["pts"]), fill=_c255(f["color"]))
        # 3) 상수로 그리는 선·타원
        for cx, cy, rx, ry, lw, cn in ELLIPSES[name]:
            box = [(cx - rx) * S, (cy - ry) * S, (cx + rx) * S, (cy + ry) * S]
            if lw > 0:
                d.ellipse(box, outline=_c255(col[cn]), width=max(1, int(round(lw * S))))
            else:
                d.ellipse(box, fill=_c255(col[cn]))
        for xa, ya, xb, yb, lw, cn in LINES[name]:
            d.line(P([(xa, ya), (xb, yb)]), fill=_c255(col[cn]), width=max(1, int(round(lw * S))))
        # 4) 먹선: 바깥 윤곽과 구멍 둘레 (선 가운데가 가장자리라 보이는 굵기의 2배로 긋는다)
        stroke(ms["outer"], ow * 2, _c255(col["ink"]))
        for hp in ms["geo_holes"]:
            stroke(hp, ow * 2, _c255(col["ink"]))
        for hp in ms["alpha_holes"]:
            stroke(hp, ow * 1.6, _c255(col["ink"]))
            d.polygon(P(hp), fill=(255, 255, 255, 0))
        # 5) 옆면 색 칸
        sx = SWATCH_X0_PX + i * SWATCH_STEP_PX
        side = col["shade"] if cfg["base"] == "mid" else col["ink"]
        d.rectangle([(sx - SWATCH_HALF_PX) * S, (SWATCH_Y_PX - SWATCH_HALF_PX) * S,
                     (sx + SWATCH_HALF_PX) * S, (SWATCH_Y_PX + SWATCH_HALF_PX) * S], fill=_c255(side))
    im = im.resize((w, h), Image.LANCZOS)
    arr = np.asarray(im).copy()
    arr[..., 3] = np.where(arr[..., 3] > 127, 255, 0)
    return arr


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
