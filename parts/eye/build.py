"""눈(캐릭터 기준 왼쪽 눈) 제작 코드.  build(spec) 하나를 내놓는다.

만드는 방법 (RULES 6번을 지키는 방식)
1. 기준 그림에서 **재는 것**: 밝기 등고선(외곽선), 요소 경계 곡선(아래 GUIDE_* 숫자),
   눈동자 타원, 톤 단계별 대표색과 그 기울기(평면 그라데이션).
2. 텍스처는 그 수치로 **새로 그린다**: 등고선을 단순화한 다각형을 밝은 톤부터 어두운 톤 순서로
   칠하고(셀 채색), 색은 톤마다 "대표색 + 평면 그라데이션" 한 벌이다. 기준 그림의 픽셀은 붙이지 않는다.
3. 가려진 곳(속눈썹 밑 피부, 눈꺼풀 밑 눈동자·흰자)은 보이는 곳의 톤을 이어 그려 채운다.
   그래서 시선을 옮기거나 눈을 감아도 빈 곳이 나오지 않는다.

좌표: 아래 숫자는 모두 기준 그림의 픽셀 번호(ix, iy). 월드 좌표는 partlib.px_to_world 로만 바꾼다.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import partlib  # noqa: E402

# ------------------------------------------------------------------ 기준 그림에서 잰 안내 곡선
# 눈동자 타원: 흰자와 만나는 좌우 경계 80여 점에 맞춘 값(오차 1px 안). 위쪽은 속눈썹에, 아래 끝은 눈꺼풀에 가린다.
IRIS = dict(cx=280.86, cy=254.29, rx=101.17, ry=116.31)

# 쌍꺼풀 선과 위 속눈썹을 가르는 선(이 선 아래부터 속눈썹)
GUIDE_SEP = [(0, 240), (40, 236), (70, 222), (90, 210), (110, 195), (130, 180), (160, 170), (220, 158),
             (280, 158), (340, 170), (380, 167), (400, 181), (440, 191), (480, 196), (550, 215)]
# 위 속눈썹 아랫변(이 선 아래부터 눈구멍·눈꼬리 밑)
GUIDE_UNDER = [(0, 300), (65, 288), (70, 286), (80, 282), (90, 277), (100, 272), (110, 266), (120, 260),
               (130, 253), (140, 247), (150, 242), (160, 237), (170, 233), (180, 229), (200, 227), (210, 222),
               (220, 219), (230, 218), (250, 216), (280, 216), (300, 216), (320, 218), (340, 221), (350, 223),
               (365, 226), (380, 229), (400, 236), (410, 238), (420, 241), (430, 245), (440, 248), (450, 252),
               (465, 254), (480, 256), (490, 255), (500, 252), (510, 249), (520, 246), (530, 242), (540, 239),
               (550, 237)]
# 눈구멍 위 경계(보이는 쪽). 안쪽 눈구석에서는 속눈썹 그늘의 왼쪽 변을 따른다.
GUIDE_OPEN_TOP = [(100, 318), (113, 286), (120, 261)]          # 그 오른쪽은 GUIDE_UNDER 를 따른다
# 눈구멍 아래 경계 = 아래 눈꺼풀 선의 가운데. 오른쪽 끝은 눈꼬리로 올라가는 선의 안쪽 변.
GUIDE_LID = [(100, 318), (120, 340), (140, 356), (160, 354), (200, 359), (240, 360), (280, 363), (320, 362),
             (350, 361), (380, 356), (395, 350), (405, 346), (415, 339), (425, 330), (432, 318), (438, 305),
             (443, 290), (446, 275), (448, 262), (452, 251)]
# 눈썹 영역 아래 한계
GUIDE_BROW = [(0, 125), (100, 100), (200, 75), (300, 60), (550, 60)]
# 아래 속눈썹(눈꺼풀 선·잔선·눈꼬리로 올라가는 띠)이 있는 영역
ZONE_LOWER = [(452, 249), (486, 256), (476, 290), (461, 325), (446, 350), (430, 374), (380, 394), (130, 394),
              (130, 350)]

HOLE_X0, HOLE_X1 = 100, 452
# 피부 구멍과 위 속눈썹이 함께 쓰는 세로줄 위치
HOLE_COLS = [100, 113, 120, 128, 140, 160, 180, 200, 240, 280, 320, 350, 380, 395, 405, 415, 425, 432, 438,
             443, 448, 452]
LASH_IN = 7.0          # 피부 구멍 윗변을 속눈썹 아랫변보다 이만큼(px) 안쪽에 숨긴다

TONES = [0.30, 0.45, 0.66, 0.87, 0.915]   # 톤 경계(밝기). 0.45, 0.87 은 채점 도구의 먹선/중간톤 경계와 같다.
S = 2                  # 텍스처 배율(기준 그림 1px = 2 텍셀)
SS = 2                 # 그릴 때 한 번 더 키웠다가 줄인다(계단 방지)
ATLAS = 2048

# 깊이(얼굴 곡면 기준, m). 음수 = 앞.
D_LASH_U, D_LASH_L, D_BROW = -0.0008, -0.0004, -0.0004
D_HL, D_IRIS, D_SCLERA = 0.0007, 0.0010, 0.0018


# ------------------------------------------------------------------ 재기
def _curve(guide, xs):
    g = np.asarray(guide, float)
    return np.interp(xs, g[:, 0], g[:, 1])


def under_y(xs):
    return _curve(GUIDE_UNDER, xs)


def open_top_y(xs):
    xs = np.asarray(xs, float)
    return np.where(xs < 120, _curve(GUIDE_OPEN_TOP, xs), under_y(xs))


def lid_y(xs):
    return _curve(GUIDE_LID, xs)      # 범위 밖은 양 끝 값으로 이어진다


def hole_top_y(xs):
    """피부 구멍의 윗변: 속눈썹 속에 숨긴다. 양 끝에서는 아랫변과 만난다."""
    xs = np.asarray(xs, float)
    inside = np.clip((xs - 120) / 8.0, 0, 1) * np.clip((HOLE_X1 - xs) / 12.0, 0, 1)
    return np.minimum(open_top_y(xs) - LASH_IN * inside, lid_y(xs))


def _poly_mask(pts, shape):
    from PIL import Image, ImageDraw
    im = Image.new("L", (shape[1], shape[0]), 0)
    ImageDraw.Draw(im).polygon([(float(x), float(y)) for x, y in pts], fill=255)
    return np.asarray(im) > 0


def measure(spec):
    """기준 그림을 요소별로 나누고, 요소마다 톤 지도(밝기)와 보이는 영역을 돌려준다."""
    from scipy import ndimage as ndi
    ref = partlib.load_ref(spec)
    lum = partlib.luminance(ref)
    h, w = lum.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    feat = lum < TONES[-1]

    e = IRIS
    in_iris = ((xx - e["cx"]) / e["rx"]) ** 2 + ((yy - e["cy"]) / e["ry"]) ** 2 < 1.0
    in_iris_core = ((xx - e["cx"]) / (e["rx"] - 4)) ** 2 + ((yy - e["cy"]) / (e["ry"] - 4)) ** 2 < 1.0

    opening = (xx >= HOLE_X0) & (xx <= HOLE_X1) & (yy > open_top_y(xx)) & (yy < lid_y(xx) - 1.5)
    brow = (yy < _curve(GUIDE_BROW, xx)) & feat
    lash_u = (yy >= _curve(GUIDE_SEP, xx)) & (yy <= under_y(xx)) & feat & ~opening
    zone_l = _poly_mask(ZONE_LOWER, lum.shape) | ((xx >= 130) & (xx <= HOLE_X1) & (yy >= lid_y(xx) - 1.5) &
                                                    (yy <= lid_y(xx) + 4))
    zone_l &= ~opening & ~lash_u
    lash_l = ndi.binary_dilation(zone_l & (lum < 0.70), iterations=1) & zone_l & feat

    hl = opening & in_iris_core & (lum >= 0.87)
    hl = ndi.binary_opening(hl, iterations=1)
    hl_zone = ndi.binary_dilation(hl, iterations=2) & opening & in_iris
    iris_vis = opening & in_iris & ~hl_zone
    sclera_vis = opening & ~in_iris

    ink_layers = brow | lash_u | lash_l
    skin_vis = ~opening & ~ndi.binary_dilation(ink_layers, iterations=2)
    for x0, y0, x1, y1 in spec.get("ignore_rects", []):      # 눈이 아닌 낙서 선은 그리지 않는다
        skin_vis[max(0, y0 - 6):y1, max(0, x0 - 6):x1 + 6] = False

    def nearest_fill(field, known, max_dist=None, far_value=1.0):
        dist, idx = ndi.distance_transform_edt(~known, return_indices=True)
        out = field[idx[0], idx[1]]
        if max_dist is not None:
            out = np.where(dist <= max_dist, out, far_value)
        return out

    # 피부: 속눈썹·눈썹 밑은 가까운 톤을 4px 까지만 잇고 그 너머는 맨살.
    skin_f = nearest_fill(lum, skin_vis, max_dist=4.0)
    # 눈동자: 가려진 위·아래는 보이는 가장자리의 톤을 이어 채운다.
    iris_known = ndi.binary_erosion(iris_vis, iterations=1)
    iris_f = nearest_fill(lum, iris_known)
    # 흰자: 눈동자 뒤는 같은 높이의 좌우 흰자 톤을 이어 채우고, 나머지는 가까운 톤.
    scl_known = ndi.binary_erosion(sclera_vis, iterations=2)
    scl_f = np.where(scl_known, lum, np.nan)
    for iy in range(h):
        k = np.nonzero(scl_known[iy])[0]
        if len(k) < 2:
            continue
        seg = np.arange(k[0], k[-1] + 1)
        scl_f[iy, seg] = np.interp(seg, k, lum[iy, k])
    filled = ~np.isnan(scl_f)
    scl_f = nearest_fill(np.nan_to_num(scl_f, nan=1.0), filled)
    soft = ndi.gaussian_filter(scl_f, (4.0, 3.0))               # 이어 그린 곳의 줄무늬를 없앤다
    scl_f = np.where(scl_known, scl_f, soft)
    # 위 속눈썹: 톤은 경계선 밖 3px 까지 이어 두고, 그릴 때 안내 곡선 다각형으로 잘라 가장자리를 매끈하게 한다
    lash_zone = (yy >= _curve(GUIDE_SEP, xx)) & (yy <= under_y(xx))
    lash_u_f = nearest_fill(lum, lash_zone, max_dist=3.0, far_value=1.5)
    gx = np.arange(0, w + 1, 5.0)
    lash_clip = [(x, y) for x, y in zip(gx, _curve(GUIDE_SEP, gx) - 0.5)] + \
                [(x, y) for x, y in zip(gx[::-1], under_y(gx[::-1]) + 0.5)]
    skin_soft = ndi.gaussian_filter(skin_f, 2.0)                # 가장 옅은 그늘은 흐린 밝기로 잰다(잡티 방지)

    out = {
        "ref": ref, "lum": lum,
        "skin": dict(field=skin_f, vis=skin_vis, soft=skin_soft),
        "iris": dict(field=iris_f, vis=iris_known),
        "sclera": dict(field=scl_f, vis=scl_known),
        "brow": dict(field=np.where(brow, lum, 1.5), vis=brow),
        "lash_upper": dict(field=lash_u_f, vis=lash_u, clip=lash_clip),
        "lash_lower": dict(field=np.where(lash_l, lum, 1.5), vis=lash_l),
        "highlight": dict(field=np.where(hl_zone, 1.37 - lum, 1.5), vis=hl),   # 밝은 쪽이 도형이 되게 뒤집는다
    }
    return out


# ------------------------------------------------------------------ 그리기
def _fill_contours(field, level, box, scale):
    """field < level 인 영역의 등고선을 단순화한 다각형으로 받아, box 를 scale 배로 키운 판에 칠한 마스크."""
    from PIL import Image, ImageDraw
    x0, y0, x1, y1 = box
    sub = field[y0:y1, x0:x1]
    W, H = (x1 - x0) * scale, (y1 - y0) * scale
    acc = np.zeros((H, W), bool)
    for pts in partlib.contours_of(0.5 + (level - sub), min_area_px=2.0, simplify_px=0.3):
        p = (np.asarray(pts) + 0.5) * scale          # 픽셀 번호 -> 픽셀 좌표(가운데 = +0.5)
        bx0, by0 = np.floor(p.min(0)).astype(int) - 1
        bx1, by1 = np.ceil(p.max(0)).astype(int) + 2
        bx0, by0, bx1, by1 = max(bx0, 0), max(by0, 0), min(bx1, W), min(by1, H)
        if bx1 <= bx0 or by1 <= by0:
            continue
        im = Image.new("L", (bx1 - bx0, by1 - by0), 0)
        ImageDraw.Draw(im).polygon([(float(a - bx0 - 0.5), float(b - by0 - 0.5)) for a, b in p], fill=255)
        acc[by0:by1, bx0:bx1] ^= np.asarray(im) > 0   # 짝홀 채움(구멍 뚫린 도형)
    return acc


def _tone_colors(ref, lum, vis, fallback):
    """톤 단계마다 (평면 그라데이션 계수 3x3, 색 하한, 색 상한). 표본이 적으면 대표색 하나."""
    edges = [0.0] + TONES + [2.0]
    yy, xx = np.nonzero(vis)
    out = []
    for k in range(len(edges) - 1):
        m = (lum[yy, xx] >= edges[k]) & (lum[yy, xx] < edges[k + 1])
        n = int(m.sum())
        if n < 12:
            out.append(None)
            continue
        col = ref[yy[m], xx[m]]
        med = np.median(col, 0)
        coef = np.zeros((3, 3))
        coef[0] = med
        if n >= 400:
            a = np.c_[np.ones(n), xx[m], yy[m]]
            coef = np.linalg.lstsq(a, col, rcond=None)[0]
        lo, hi = np.percentile(col, 8, axis=0), np.percentile(col, 92, axis=0)
        out.append((coef, lo, hi))
    for k in range(len(out)):                       # 표본이 없는 톤은 이웃 톤이나 전체 대표색으로
        if out[k] is None:
            c = fallback[k]
            out[k] = (np.array([c, [0, 0, 0], [0, 0, 0]], float), np.asarray(c, float), np.asarray(c, float))
    return out


def paint(m, name, box, alpha_level=None, levels=None):
    """요소 하나의 텍스처(RGBA, box 를 S 배)를 새로 그린다."""
    from PIL import Image
    ref, lum = m["ref"], m["lum"]
    layer = m[name]
    field, vis = layer["field"], layer["vis"]
    x0, y0, x1, y1 = box
    sc = S * SS
    W, H = (x1 - x0) * sc, (y1 - y0) * sc
    gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
    gx = gx / sc + x0 - 0.5
    gy = gy / sc + y0 - 0.5
    colors = _tone_colors(ref, lum, vis, m["fallback"])
    edges = [0.0] + TONES + [2.0]

    def shade(k, where):
        coef, lo, hi = colors[k]
        c = coef[0] + gx[where][:, None] * coef[1] + gy[where][:, None] * coef[2]
        c = np.clip(c, lo, hi)
        lo_l, hi_l = edges[k] + 0.012, min(edges[k + 1], 1.0) - 0.012
        l = partlib.luminance(c)                    # 톤 경계를 넘지 않게
        return c * (np.clip(l, lo_l, hi_l) / np.maximum(l, 1e-4))[:, None]

    img = np.zeros((H, W, 3), np.float32)
    if levels is None:
        top = len(TONES)
        img[:] = shade(top, np.ones((H, W), bool)).reshape(H, W, 3)
        for k in range(len(TONES) - 1, -1, -1):     # 밝은 톤 위에 어두운 톤을 차례로 덮는다
            f = layer["soft"] if (k == len(TONES) - 1 and "soft" in layer) else field
            mask = _fill_contours(f, TONES[k], box, sc)
            if mask.any():
                img[mask] = shade(k, mask)
    else:                                           # 하이라이트: 밝은 도형 한두 겹
        img[:] = np.asarray(levels[0][1], np.float32)
        for lv, col in levels[1:]:
            mask = _fill_contours(field, lv, box, sc)
            img[mask] = np.asarray(col, np.float32)
    if alpha_level is None:
        alpha = np.ones((H, W), np.float32)
    else:
        alpha = _fill_contours(field, alpha_level, box, sc)
        if "clip" in layer:
            from PIL import Image, ImageDraw
            im = Image.new("L", (W, H), 0)
            ImageDraw.Draw(im).polygon([((x + 0.5 - x0) * sc, (y + 0.5 - y0) * sc) for x, y in layer["clip"]],
                                       fill=255)
            alpha &= np.asarray(im) > 0
        alpha = alpha.astype(np.float32)
    rgba = np.dstack([np.clip(img, 0, 1), alpha])
    rgba = rgba.reshape(H // SS, SS, W // SS, SS, 4).mean((1, 3))   # 줄여서 가장자리를 부드럽게
    if alpha_level is not None:                     # 투명한 곳의 색은 가장자리 색으로(어두운 테 방지)
        from scipy import ndimage as ndi
        known = rgba[..., 3] > 0.5
        if known.any():
            idx = ndi.distance_transform_edt(~known, return_indices=True)[1]
            rgba[..., :3] = np.where(known[..., None], rgba[..., :3], rgba[idx[0], idx[1], :3])
    return (rgba * 255 + 0.5).astype(np.uint8)


class Atlas:
    """요소 텍스처들을 한 장에 모은다(선반식 배치)."""

    def __init__(self, size):
        self.size = size
        self.arr = np.zeros((size, size, 4), np.uint8)
        self.x = self.y = self.row_h = 0
        self.slots = {}

    def add(self, name, rgba, box, pad=8):
        h, w = rgba.shape[:2]
        if self.x + w + pad > self.size:
            self.x, self.y, self.row_h = 0, self.y + self.row_h + pad, 0
        assert self.y + h <= self.size, "atlas full"
        self.arr[self.y:self.y + h, self.x:self.x + w] = rgba
        self.slots[name] = (self.x, self.y, box)
        self.x += w + pad
        self.row_h = max(self.row_h, h)

    def uv(self, name, px, py):
        ox, oy, (x0, y0, x1, y1) = self.slots[name]
        px = min(max(px, x0 + 0.25), x1 - 0.25)
        py = min(max(py, y0 + 0.25), y1 - 0.25)
        return ((ox + (px - x0) * S) / self.size, 1.0 - (oy + (py - y0) * S) / self.size)


# ------------------------------------------------------------------ 메시
def world(spec, px, py, offset):
    x, _, z = partlib.px_to_world(spec, px, py)
    return (x, partlib.surface_y(x, z) + offset, z)


def strip_columns(mask, cols, margin=3.0):
    """세로줄마다 도형의 위·아래 끝(이웃 줄 사이 구간까지 덮게)."""
    ys, xs = np.nonzero(mask)
    tops, bots = [], []
    for i, c in enumerate(cols):
        a = cols[max(i - 1, 0)]
        b = cols[min(i + 1, len(cols) - 1)]
        sel = (xs >= a - 1) & (xs <= b + 1)
        if sel.any():
            tops.append(ys[sel].min() - margin)
            bots.append(ys[sel].max() + 1 + margin)
        else:
            tops.append(np.nan)
            bots.append(np.nan)
    tops, bots = np.array(tops), np.array(bots)
    ok = ~np.isnan(tops)
    idx = np.arange(len(cols))
    tops = np.interp(idx, idx[ok], tops[ok])
    bots = np.interp(idx, idx[ok], bots[ok])
    return tops, bots


def strip_object(spec, atlas, name, slot, mask, cols, offset, mat, rows=3):
    tops, bots = strip_columns(mask, cols)
    pix, faces = [], []
    for c, t, b in zip(cols, tops, bots):
        for r in range(rows):
            pix.append((float(c), float(t + (b - t) * r / (rows - 1))))
    for i in range(len(cols) - 1):
        for r in range(rows - 1):
            a = i * rows + r
            faces.append((a, a + rows, a + rows + 1, a + 1))
    verts = [world(spec, px, py, offset) for px, py in pix]
    uvs = [atlas.uv(slot, px, py) for px, py in pix]
    return partlib.new_mesh_object(name, verts, faces, mat, uvs), pix


def add_blink(ob, spec, pix, moved, offset):
    ob.shape_key_add(name="Basis")
    key = ob.shape_key_add(name="blink")
    key.value = 0.0
    for i, ((px, py), ny) in enumerate(zip(pix, moved)):
        if abs(ny - py) > 1e-6:
            key.data[i].co = world(spec, px, ny, offset)


def build(spec):
    import bpy
    w, h = spec["ref_size"]
    m = measure(spec)
    ref, lum = m["ref"], m["lum"]
    edges = [0.0] + TONES + [2.0]
    m["fallback"] = []
    for k in range(len(edges) - 1):
        sel = (lum >= edges[k]) & (lum < edges[k + 1])
        m["fallback"].append(np.median(ref[sel], 0) if sel.any() else np.full(3, 0.5))

    def bbox(mask, pad):
        ys, xs = np.nonzero(mask)
        return (max(int(xs.min()) - pad, 0), max(int(ys.min()) - pad, 0),
                min(int(xs.max()) + 1 + pad, w), min(int(ys.max()) + 1 + pad, h))

    e = IRIS
    boxes = {
        "skin": (0, 0, w, h),
        "iris": (int(e["cx"] - e["rx"]) - 3, max(int(e["cy"] - e["ry"]) - 3, 0),
                 int(e["cx"] + e["rx"]) + 4, min(int(e["cy"] + e["ry"]) + 4, h)),
        "sclera": (HOLE_X0 - 32, 176, HOLE_X1 + 32, 398),
        "brow": bbox(m["brow"]["vis"], 4),
        "lash_upper": bbox(m["lash_upper"]["vis"], 4),
        "lash_lower": bbox(m["lash_lower"]["vis"], 4),
        "highlight": bbox(m["highlight"]["vis"], 5),
    }
    hl_vis = m["highlight"]["vis"]
    hl_bright = np.median(ref[hl_vis & (lum >= 0.915)], 0)
    hl_soft = np.median(ref[hl_vis & (lum < 0.915)], 0)

    atlas = Atlas(ATLAS)
    atlas.add("skin", paint(m, "skin", boxes["skin"]), boxes["skin"])
    atlas.add("iris", paint(m, "iris", boxes["iris"]), boxes["iris"])
    atlas.add("highlight", paint(m, "highlight", boxes["highlight"], alpha_level=0.5,
                                 levels=[(None, hl_soft), (0.5, hl_soft), (1.37 - 0.915, hl_bright)]),
              boxes["highlight"])
    atlas.add("sclera", paint(m, "sclera", boxes["sclera"]), boxes["sclera"])
    for name in ("brow", "lash_upper", "lash_lower"):
        atlas.add(name, paint(m, name, boxes[name], alpha_level=TONES[-1]), boxes[name])
    img = partlib.image_from_array(spec["part"], "eye_atlas", atlas.arr)
    mat_o = partlib.flat_material("eye_opaque", image=img)
    mat_a = partlib.flat_material("eye_alpha", image=img, use_alpha=True)

    # ---- standin_skin: 눈구멍이 뚫린 피부. 세로줄마다 [위끝, 이마쪽, 속눈썹 윗변, 구멍 위, 구멍 아래, 볼쪽, 아래끝]
    cols = [-30.0, 35.0, 75.0] + [float(c) for c in HOLE_COLS] + [485.0, 520.0, w + 30.0]
    hx = np.clip(cols, HOLE_X0, HOLE_X1)
    top_e, bot_e = hole_top_y(hx), lid_y(hx)
    pix, moved, faces = [], [], []
    for c, t, b in zip(cols, top_e, bot_e):
        sep = min(float(_curve(GUIDE_SEP, min(max(c, 0.0), w))), float(t) - 4.0)   # 속눈썹 윗변(쌍꺼풀 선 아래)
        rows = [-30.0, 110.0, sep, float(t), float(b), float((b + h + 30) / 2), h + 30.0]
        # 감을 때: 구멍 윗변만 아랫변까지 내려온다. 늘어나는 곳은 속눈썹에 가려 있던 맨살뿐이라 쌍꺼풀 선은 그대로다.
        close = [0.0, 0.0, 0.0, float(b - t), 0.0, 0.0, 0.0]
        for r, dy in zip(rows, close):
            pix.append((c, r))
            moved.append(r + dy)
    for i in range(len(cols) - 1):
        for r in (0, 1, 2, 4, 5):                                # 3-4 사이(구멍)는 면이 없다
            a = i * 7 + r
            faces.append((a, a + 7, a + 8, a + 1))
    skin = partlib.new_mesh_object("standin_skin", [world(spec, px, py, 0.0) for px, py in pix], faces, mat_o,
                                   [atlas.uv("skin", px, py) for px, py in pix])
    add_blink(skin, spec, pix, moved, 0.0)

    # ---- eye_sclera
    x0, y0, x1, y1 = boxes["sclera"]
    nx, ny = 7, 4
    pix = [(x0 + (x1 - x0) * i / nx, y0 + (y1 - y0) * j / ny) for j in range(ny + 1) for i in range(nx + 1)]
    faces = [(j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i)
             for j in range(ny) for i in range(nx)]
    partlib.new_mesh_object("eye_sclera", [world(spec, px, py, D_SCLERA) for px, py in pix], faces, mat_o,
                            [atlas.uv("sclera", px, py) for px, py in pix])

    # ---- eye_iris: 타원 원판. 원점을 눈동자 가운데에 두어 location 만 옮기면 시선이 된다.
    cpx, cpy = e["cx"] + 0.5, e["cy"] + 0.5
    origin = np.array(world(spec, cpx, cpy, D_IRIS))
    seg = 40
    pix = [(cpx, cpy)] + [(cpx + e["rx"] * np.cos(a), cpy + e["ry"] * np.sin(a))
                          for a in np.linspace(0, 2 * np.pi, seg, endpoint=False)]
    faces = [(0, 1 + (i + 1) % seg, 1 + i) for i in range(seg)]
    iris = partlib.new_mesh_object("eye_iris", [np.array(world(spec, px, py, D_IRIS)) - origin for px, py in pix],
                                   faces, mat_o, [atlas.uv("iris", px, py) for px, py in pix])
    iris.location = origin

    # ---- eye_highlight: 눈동자의 자식
    x0, y0, x1, y1 = boxes["highlight"]
    nx, ny = 3, 2
    pix = [(x0 + (x1 - x0) * i / nx, y0 + (y1 - y0) * j / ny) for j in range(ny + 1) for i in range(nx + 1)]
    faces = [(j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i)
             for j in range(ny) for i in range(nx)]
    hl = partlib.new_mesh_object("eye_highlight", [np.array(world(spec, px, py, D_HL)) - origin for px, py in pix],
                                 faces, mat_a, [atlas.uv("highlight", px, py) for px, py in pix])
    hl.parent = iris

    # ---- eye_lash_upper: 피부 구멍과 같은 세로줄을 쓰고, 감을 때 구멍 윗변과 함께 내려온다
    lcols = [40.0, 60.0, 80.0] + [float(c) for c in HOLE_COLS] + [465.0, 480.0, 500.0, 525.0, float(w)]
    lash, pix = strip_object(spec, atlas, "eye_lash_upper", "lash_upper", m["lash_upper"]["vis"], lcols,
                             D_LASH_U, mat_a)
    moved = []
    for px, py in pix:
        wgt = float(np.clip((px - 80) / 33.0, 0, 1) * np.clip((478 - px) / 26.0, 0, 1))
        target = float(lid_y(px)) + 4.0 + 0.5 * (py - float(under_y(px)))   # 아랫변이 눈꺼풀 선에 닿고 두께는 절반
        moved.append(py + wgt * (target - py))
    add_blink(lash, spec, pix, moved, D_LASH_U)

    # ---- eye_lash_lower, eye_brow
    strip_object(spec, atlas, "eye_lash_lower", "lash_lower", m["lash_lower"]["vis"],
                 [130.0, 160, 200, 240, 280, 320, 350, 380, 400, 415, 425, 435, 445, 455, 470, 490],
                 D_LASH_L, mat_a)
    bx0, _, bx1, _ = boxes["brow"]
    strip_object(spec, atlas, "eye_brow", "brow", m["brow"]["vis"],
                 [float(v) for v in np.linspace(bx0, bx1, 13)], D_BROW, mat_a)
    bpy.context.view_layer.update()
