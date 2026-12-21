# 레이어 → langcore Studio 캐릭터 팩 (schema 2) 빌드
# 실행: python3 build/build_pack.py   (리깅2D 폴더에서)
# 원본 좌표(마스터 1530x2720)를 논리 캔버스 864x1536 으로 축소해 쓴다. 텍스처는 더 높은 해상도로 둔다.
import json, os, shutil, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage as ndi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYED = os.path.join(ROOT, 'keyed')
MASTER = os.path.join(os.path.dirname(ROOT), 'Crop_and_upscale_character_pose_cf4e5209.png')
PACK_ID = 'mychar'
OUT = os.path.join(ROOT, 'pack')
CHAR_DIR = os.path.join(OUT, 'characters', PACK_ID)
PARTS_DIR = os.path.join(CHAR_DIR, 'parts')
S = 864 / 1530            # 마스터 px → 캔버스 px
CW, CH = 864, 1536
HX0, HY0, HS = 462, 170, 600 / 2048   # 머리 조각(2048) → 마스터

M = Image.open(MASTER).convert('RGB')
Mnp = np.asarray(M).astype(np.float32)

CROPS = {}
parts = []   # rig.json parts
table = []   # 보고용


def load(name):
    return Image.open(os.path.join(KEYED, name + '.png')).convert('RGBA')


def clean_alpha(im, min_px=40):
    """작은 알파 섬(부스러기) 제거 + 완전 투명 픽셀의 색을 가장자리 색으로 채움(밉맵 번짐 방지)."""
    a = np.asarray(im).copy()
    al = a[..., 3]
    lab, n = ndi.label(al > 24)
    if n > 1:
        sz = ndi.sum(np.ones_like(lab), lab, range(1, n + 1))
        drop = np.isin(lab, 1 + np.where(sz < min_px)[0])
        al[drop] = 0
        halo = ndi.binary_dilation(drop, iterations=2) & (lab == 0)
        al[halo] = 0
    solid = al > 8
    if solid.any() and (~solid).any():
        idx = ndi.distance_transform_edt(~solid, return_distances=False, return_indices=True)
        rgb = a[..., :3][idx[0], idx[1]]
        a[..., :3] = np.where(solid[..., None], a[..., :3], rgb)
    return Image.fromarray(a, 'RGBA')


def add_part(pid, im, origin, density, group, z, pivot_m, cols, rows, src_note, name, extra=None, pad=4, min_px=40, crop_like=None):
    """im: RGBA, origin: 텍스처 (0,0) 이 놓이는 마스터 좌표, density: 텍스처 px / 마스터 px."""
    im = clean_alpha(im, min_px)
    a = np.asarray(im)[..., 3]
    ys, xs = np.where(a > 4)
    x0, x1 = max(0, xs.min() - pad), min(im.width, xs.max() + 1 + pad)
    y0, y1 = max(0, ys.min() - pad), min(im.height, ys.max() + 1 + pad)
    if crop_like:
        x0, y0, x1, y1 = CROPS[crop_like]
    CROPS[pid] = (x0, y0, x1, y1)
    crop = im.crop((x0, y0, x1, y1))
    crop.save(os.path.join(PARTS_DIR, pid + '.png'), optimize=True)
    bx = (origin[0] + x0 / density) * S
    by = (origin[1] + y0 / density) * S
    bw = (x1 - x0) / density * S
    bh = (y1 - y0) / density * S
    if pivot_m is None:
        pv = [bx + bw / 2, by + bh / 2]
    else:
        pv = [pivot_m[0] * S, pivot_m[1] * S]
    p = {'id': pid, 'name': name, 'nameZh': name, 'group': group, 'zIndex': z,
         'pivot': [round(pv[0], 2), round(pv[1], 2)], 'meshCols': cols, 'meshRows': rows,
         'src': f'./parts/{pid}.png',
         'bounds': {'x': round(bx, 2), 'y': round(by, 2), 'w': round(bw, 2), 'h': round(bh, 2)},
         'visible': True, 'opacity': 1}
    if extra:
        p.update(extra)
    parts.append(p)
    table.append((pid, group, src_note, crop.size))
    return p


def head_layer(name, dens=2.0):
    """2048 머리 조각 → 마스터의 (462,170)-(1062,770) 을 dens 배 해상도로."""
    n = int(round(600 * dens))
    return load(name).resize((n, n), Image.LANCZOS)


# ---------------------------------------------------------------- 그리기 도구 (눈·입)
SS = 8      # 그릴 때 마스터 1px = 8px
OUTD = 4    # 저장 밀도 (마스터 1px = 4px)


class Pad:
    def __init__(self, box):
        self.box = box
        self.w = int((box[2] - box[0]) * SS)
        self.h = int((box[3] - box[1]) * SS)
        self.rgb = None
        self.im = Image.new('L', (self.w, self.h), 0)
        self.d = ImageDraw.Draw(self.im)

    def P(self, pts):
        return [((x - self.box[0]) * SS, (y - self.box[1]) * SS) for x, y in pts]

    def poly(self, pts, v=255):
        self.d.polygon(self.P(pts), fill=v)

    def ellipse(self, c, rx, ry, v=255):
        (x, y), = self.P([c])
        self.d.ellipse([x - rx * SS, y - ry * SS, x + rx * SS, y + ry * SS], fill=v)

    def stroke(self, pts, w0, w1=None, wm=None, v=255):
        """굵기가 변하는 선: 시작 w0, 가운데 wm, 끝 w1 (마스터 px)."""
        pts = spline(pts, 40)
        n = len(pts)
        w1 = w0 if w1 is None else w1
        wm = (w0 + w1) / 2 if wm is None else wm
        for i, (x, y) in enumerate(self.P(pts)):
            t = i / (n - 1)
            w = (w0 * (1 - t) ** 2 + 2 * wm * t * (1 - t) * 1.0 + w1 * t ** 2) if True else w0
            # 2차 베지어식 보간에 가운데 굵기를 더 강조
            w = w0 * (1 - t) * (1 - 2 * t) + 4 * wm * t * (1 - t) + w1 * t * (2 * t - 1) if 0 <= t <= 1 else w
            w = max(0.15, w)
            r = w * SS / 2
            self.d.ellipse([x - r, y - r, x + r, y + r], fill=v)

    def mask(self, blur=0.6):
        m = self.im.filter(ImageFilter.GaussianBlur(blur * SS / 4)) if blur else self.im
        return np.asarray(m.resize((self.w * OUTD // SS, self.h * OUTD // SS), Image.LANCZOS)).astype(np.float32) / 255


def spline(pts, per=16, closed=False):
    """Catmull-Rom 으로 점을 부드럽게 잇는다."""
    pts = [np.array(p, float) for p in pts]
    if len(pts) < 3:
        return [tuple(p) for p in pts]
    if closed:
        ext = [pts[-1]] + pts + [pts[0], pts[1]]
        segs = len(pts)
    else:
        ext = [pts[0]] + pts + [pts[-1]]
        segs = len(pts) - 1
    out = []
    for i in range(segs):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        for k in range(per):
            t = k / per
            out.append(tuple(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)))
    if not closed:
        out.append(tuple(pts[-1]))
    return out


def rgba(mask, color, alpha=1.0):
    h, w = mask.shape
    a = np.zeros((h, w, 4), np.float32)
    col = np.asarray(color, np.float32)
    a[..., :3] = col if col.ndim == 1 else col
    a[..., 3] = np.clip(mask * alpha, 0, 1) * 255
    return a


def over(dst, src):
    """알파 합성 (float RGBA 0..255)."""
    sa = src[..., 3:4] / 255
    da = dst[..., 3:4] / 255
    oa = sa + da * (1 - sa)
    rgb = (src[..., :3] * sa + dst[..., :3] * da * (1 - sa)) / np.maximum(oa, 1e-6)
    return np.concatenate([rgb, oa * 255], -1)


def to_img(a):
    return Image.fromarray(np.clip(a + 0.5, 0, 255).astype(np.uint8), 'RGBA')


LASH = (46, 39, 42)
LINE = (70, 60, 63)
SOFT = (150, 136, 138)


def build_eye(side, g, z):
    """g: 마스터 좌표로 잰 눈 모양. side: 'R'(화면 왼쪽) / 'L'(화면 오른쪽)."""
    box = g['box']
    cx, cy = g['iris']
    piv = (cx, cy)
    org = (box[0], box[1])
    pre = f'eye_{side}_'
    H, W = int((box[3] - box[1]) * OUTD), int((box[2] - box[0]) * OUTD)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    my = box[1] + yy / OUTD   # 마스터 y
    mx = box[0] + xx / OUTD

    # 흰자 (가려진 윗부분까지 넉넉히; 윗쪽에 속눈썹 그림자)
    p = Pad(box); p.poly(spline(g['sclera'], 12, closed=True)); sm = p.mask(0.5)
    top = min(y for _, y in g['sclera'])
    shade = np.clip((my - top) / 9.0, 0, 1)[..., None]
    col = np.array([203, 192, 196], np.float32) * (1 - shade) + np.array([243, 237, 236], np.float32) * shade
    add_part(pre + 'sclera', to_img(rgba(sm, col)), org, OUTD, 'face', z, piv, 8, 4, '코드로 그림 (마스터 눈 실측)', f'{side} sclera (mask)')

    # 홍채: 눈꺼풀 밑까지 완전한 원판. 위는 어둡고 아래는 밝은 회색
    rx, ry = g['r']
    p = Pad(box); p.ellipse((cx, cy), rx, ry); im_ = p.mask(0.5)
    t = np.clip((my - (cy - ry)) / (2 * ry), 0, 1)
    split = g.get('split', 0.50)
    k = 1 / (1 + np.exp(-(t - split) * 22))          # 위/아래 두 톤의 부드러운 경계
    dark = np.array([92, 81, 86], np.float32); light = np.array([205, 195, 198], np.float32)
    col = dark * (1 - k[..., None]) + light * k[..., None]
    col = col * (1 - 0.10 * np.clip(1 - t * 2.2, 0, 1)[..., None])          # 맨 위 더 어둡게
    iris = rgba(im_, col)
    rr = np.sqrt(((mx - cx) / rx) ** 2 + ((my - cy) / ry) ** 2)
    ring = np.clip((rr - 0.86) / 0.10, 0, 1) * im_                             # 테두리 선
    iris = over(iris, rgba(ring, (58, 49, 53), 0.92))
    px_, py_ = g['pupil']
    p = Pad(box); p.ellipse((px_, py_), 5.2, 5.6); pm = p.mask(1.2)
    iris = over(iris, rgba(pm * im_, (74, 63, 69), 0.85))
    p = Pad(box); p.ellipse((px_, py_ + 1.0), 7.6, 6.6); p.ellipse((px_, py_ + 0.4), 5.9, 5.5, 0); rm = p.mask(1.0)
    iris = over(iris, rgba(rm * im_, (120, 108, 113), 0.55))                 # 동공 둘레 그늘
    add_part(pre + 'iris', to_img(iris), org, OUTD, 'face', z + 1, piv, 6, 6, '코드로 그림 (마스터 색 샘플)', f'{side} iris', {'clipBy': pre + 'sclera'})

    # 하이라이트 (보조: 아래쪽 밝은 얼룩 / 주: 동공 위 점)
    hx, hy = g['hl_sub']
    p = Pad(box); p.poly([(hx - 3.6, hy - 1.2), (hx - 0.4, hy - 3.0), (hx + 3.4, hy + 1.6), (hx + 0.6, hy + 3.2)]); hm = p.mask(1.6)
    add_part(pre + 'highlight_sub', to_img(rgba(hm, (232, 222, 224), 0.75)), org, OUTD, 'face', z + 2, piv, 4, 4, '코드로 그림', f'{side} sub highlight', {'clipBy': pre + 'sclera'})
    hx, hy = g['hl_main']
    p = Pad(box); p.ellipse((hx, hy), 2.7, 2.7); hm = p.mask(0.9)
    add_part(pre + 'highlight_main', to_img(rgba(hm, (250, 246, 246), 0.95)), org, OUTD, 'face', z + 3, piv, 4, 4, '코드로 그림', f'{side} main highlight', {'clipBy': pre + 'sclera'})

    # 눈 옆선: 흰자에 잘리게 해서 눈이 감길 때 흰자와 함께 사라지게 한다
    lay = np.zeros((H, W, 4), np.float32)
    for pts, w0, wm, w1, colr, al in g['rim']:
        p = Pad(box); p.stroke(pts, w0, w1, wm); lay = over(lay, rgba(p.mask(0.5), colr, al))
    add_part(pre + 'rim', to_img(lay), org, OUTD, 'face', z + 3.5, piv, 4, 4, '코드로 그림 (눈 옆선)', f'{side} eye rim', {'clipBy': pre + 'sclera'})

    # 아랫속눈썹
    lay = np.zeros((H, W, 4), np.float32)
    for pts, w0, wm, w1, colr, al in g['lower']:
        p = Pad(box); p.stroke(pts, w0, w1, wm); lay = over(lay, rgba(p.mask(0.5), colr, al))
    add_part(pre + 'lashes_lower', to_img(lay), org, OUTD, 'face', z + 4, piv, 6, 2, '코드로 그림 (마스터 눈 실측)', f'{side} lower lash')

    # 윗속눈썹
    p = Pad(box); p.poly(spline(g['upper'], 10, closed=True))
    for tri in g.get('spikes', []):
        p.poly(tri)
    um = p.mask(0.45)
    lay = rgba(um, LASH)
    for pts, w0, wm, w1, colr, al in g.get('upper_soft', []):
        q = Pad(box); q.stroke(pts, w0, w1, wm); lay = over(rgba(q.mask(0.5), colr, al), lay)
    add_part(pre + 'lashes_upper', to_img(lay), org, OUTD, 'face', z + 5, piv, 8, 4, '코드로 그림 (마스터 눈 실측)', f'{side} upper lash')
    if 'wing_from' in g:
        # 눈꼬리 쪽은 앞머리 위에 그대로 보이게 따로 한 장 (움직임이 같도록 같은 크기의 텍스처)
        wing = lay.copy()
        wing[..., 3] *= np.clip((mx - g['wing_from']) / 4.0, 0, 1)
        add_part(pre + 'lashes_upper_wing', to_img(wing), org, OUTD, 'face', 900, piv, 8, 4, '코드로 그림 (눈꼬리, 앞머리 위)', f'{side} upper lash wing',
                 {'overBangs': False}, crop_like=pre + 'lashes_upper')

    # 쌍꺼풀 선
    p = Pad(box); p.stroke(g['crease'], 0.5, 0.5, 1.5)
    add_part(pre + 'crease', to_img(rgba(p.mask(0.5), SOFT, 0.85)), org, OUTD, 'face', z + 6, piv, 6, 2, '코드로 그림', f'{side} crease')

    # 감은 눈 (엔진이 가운데를 아래로 더 휘게 하므로 거의 평평하게 그린다)
    p = Pad(box); p.stroke(g['closed'], 1.2, 1.6, 4.2)
    for tri in g.get('closed_spikes', []):
        p.poly(tri)
    add_part(pre + 'closed', to_img(rgba(p.mask(0.45), LASH)), org, OUTD, 'face', z + 7, piv, 8, 4, '코드로 그림', f'{side} closed eye')
    return z + 8


def main():
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(PARTS_DIR)

    # ---------------- 몸 레이어 (마스터 해상도 그대로)
    z = 0
    add_part('skirt_robe_back', load('A4_robe_back'), (0, 0), 1, 'body', z, (750, 1010), 16, 14, 'A4_robe_back', 'Robe back hem'); z += 1

    back = load('A1_back_hair')
    # 뒷머리는 둘로 나눈다: 머리에 붙어 도는 윗부분 + 등에 얹혀 몸을 따라가는 긴 아랫부분.
    # (한 장이면 고개를 기울일 때 허리까지 오는 머리 전체가 판자처럼 같이 돌아간다)
    ba_ = np.asarray(back).astype(np.float32)
    yy = np.arange(2720, dtype=np.float32)[:, None]
    lower = ba_.copy(); lower[..., 3] *= np.clip((yy - 520) / 80.0, 0, 1)
    upper = ba_.copy(); upper[..., 3] *= np.clip((700 - yy) / 100.0, 0, 1)
    add_part('skirt_longhair_back', to_img(lower), (0, 0), 1, 'hair', z, (756, 560), 16, 14, 'A1_back_hair (어깨 아래 긴 부분)', 'Long back hair (on the back)',
             {'physicsScale': 0.6}); z += 1
    add_part('back_hair', to_img(upper), (0, 0), 1, 'hair', z, (756, 300), 16, 14, 'A1_back_hair (머리~어깨)', 'Back hair'); z += 1
    body = np.asarray(load('A2_body')).astype(np.float32)
    # 턱 밑 그림자를 목에 직접 그려 넣는다 (마스터의 검은 그림자). 엔진의 neck_shadow 는 72% 로 옅어져서 쓰지 않음
    q = Image.new('L', (1530 * 4, 140 * 4), 0)
    ImageDraw.Draw(q).polygon([((x) * 4, (y - 430) * 4) for x, y in [(700, 430), (820, 430), (820, 466), (797, 471), (780, 484), (763, 494.5), (746, 488), (730, 481), (700, 474)]], fill=255)
    sh = np.asarray(q.resize((1530, 140), Image.LANCZOS)).astype(np.float32) / 255
    skin = (body[430:570, :, :3].mean(2) > 150) & (body[430:570, :, 3] > 128)        # 목 살색 부분만
    sh *= ndi.gaussian_filter(skin.astype(np.float32), 0.6)
    body[430:570, :, :3] = body[430:570, :, :3] * (1 - sh[..., None]) + np.array([27, 20, 24], np.float32) * sh[..., None]
    add_part('body_inner', to_img(body), (0, 0), 1, 'body', z, (757, 512), 16, 36, 'A2_body', 'Body, neck, skirt, legs'); z += 1
    add_part('jacket_torso', load('A3_robe_front'), (0, 0), 1, 'body', z, (757, 800), 14, 12, 'A3_robe_front', 'Robe front'); z += 1
    add_part('hip_pouch_bag_L', load('A7_bag'), (0, 0), 1, 'accessory', z, (812, 968), 10, 16, 'A7_bag', 'Bag'); z += 1

    for pid, src in (('arm_R', 'A5_arm_R'), ('arm_L', 'A6_arm_L')):
        im = load(src)
        a = np.asarray(im)[..., 3]
        ys, xs = np.where(a > 128)
        topband = ys < ys.min() + 70                      # 어깨 쪽 둥근 끝의 중심
        piv = (float(xs[topband].mean()), float(ys.min() + 42))
        print(pid, 'shoulder pivot (master)', [round(v, 1) for v in piv])
        add_part(pid, im, (0, 0), 1, 'body', z, piv, 10, 14, src, pid); z += 1

    # ---------------- 얼굴
    D = 2.0
    HO = (HX0, HY0)
    add_part('face_base', head_layer('B1_face_base'), HO, D, 'head', z, (756, 468), 14, 14, 'B1_face_base', 'Face base (ears attached)'); z += 1

    nm = np.asarray(load('B3_nose_mouth')).copy()
    lab, n = ndi.label(nm[..., 3] > 24)
    objs = ndi.find_objects(lab)
    order = sorted(range(n), key=lambda i: objs[i][0].start)       # 위쪽 = 코
    nose = nm.copy(); nose[~ndi.binary_dilation(lab == order[0] + 1, iterations=6)] = 0
    mouth = nm.copy(); mouth[ndi.binary_dilation(lab == order[0] + 1, iterations=6)] = 0
    dn = 3.0
    rs = lambda arr: Image.fromarray(arr, 'RGBA').resize((int(600 * dn), int(600 * dn)), Image.LANCZOS)
    add_part('nose', rs(nose), HO, dn, 'face', z, None, 2, 2, 'B3_nose_mouth (위쪽 점)', 'Nose', min_px=0); z += 1

    EYE_R = dict(
        box=(636, 338, 732, 402), iris=(693.0, 377.0), r=(20.5, 21.0), pupil=(695.0, 374.5), split=0.47,
        hl_main=(695.2, 369.6), hl_sub=(683.5, 381.5),
        sclera=[(655, 373), (663, 365), (676, 360), (692, 358.5), (708, 360), (718, 365), (718, 372), (715.5, 380), (713.5, 386.5),
                (704, 389.5), (690, 391.5), (678, 393), (671.5, 388.5), (667, 380)],
        upper=[(644.5, 371.4), (652, 364.2), (661, 358.6), (673, 355), (690, 353.4), (705, 354.6), (714, 358), (719.5, 363.5), (722.8, 370.5),
               (720.5, 370.5), (716.5, 367.2), (709, 365), (690, 363.6), (674, 364.6), (665, 367.2), (657, 370.8), (650.5, 372.6)],
        spikes=[],
        upper_soft=[],
        lower=[([(677, 392), (690, 390.8), (705, 388.6), (713.5, 386)], 1.0, 2.0, 1.4, LINE, 0.9),
               ([(682, 394.2), (692, 393.8), (702, 392.4)], 0.5, 1.1, 0.5, SOFT, 0.6)],
        rim=[([(670.5, 366), (671.5, 378), (674, 386.5), (678, 392.2)], 2.0, 1.8, 1.4, LASH, 0.95),
             ([(714.2, 369), (714.6, 378), (713.6, 386)], 1.0, 1.5, 1.2, LINE, 0.9)],
        crease=[(671, 351.6), (690, 348.2), (708, 348.6), (717.5, 353.5)],
        closed=[(652, 380), (670, 381.5), (690, 382), (708, 381), (721, 378.5)],
        closed_spikes=[[(652, 378.5), (657, 381.5), (645.5, 384.5)], [(660, 380.5), (665, 382), (656, 388)]],
    )
    EYE_L = dict(
        box=(770, 324, 868, 390), wing_from=843.0, iris=(813.5, 364.0), r=(20.5, 21.0), pupil=(814.0, 359.5), split=0.44,
        hl_main=(813.2, 355.6), hl_sub=(803.5, 370.0),
        sclera=[(791.5, 358), (797, 351), (808, 347.5), (822, 346.5), (838, 347.5), (849.5, 351.5), (848.5, 358), (845, 365), (840, 370.5),
                (835.5, 377.8), (815, 380), (799.5, 379.6), (794.5, 374), (791.6, 366)],
        upper=[(788.5, 353.4), (794.5, 347), (804, 343.4), (820, 341.7), (838, 343), (850, 346.3), (862.5, 349.7),
               (852, 353.2), (840, 352.6), (820, 352.2), (802, 353.2), (794, 356.2)],
        spikes=[],
        upper_soft=[([(851, 351.5), (848.5, 358), (845.5, 363.5), (841, 368.8)], 5.0, 3.6, 1.6, LASH, 1.0),
                    ([(795, 351.5), (787, 355.5), (779, 360.8)], 2.6, 1.6, 0.4, LASH, 0.9),
                    ([(794, 355.5), (785, 360.5), (777, 366)], 2.2, 1.3, 0.4, LINE, 0.8)],
        lower=[([(793.5, 377.2), (815, 379.4), (836, 377.6)], 1.0, 2.0, 1.2, LINE, 0.9),
               ([(800, 381.6), (814, 382.2), (828, 381.4)], 0.5, 1.1, 0.5, SOFT, 0.6)],
        rim=[([(793.6, 356.5), (794.6, 366), (797, 373.5), (800.5, 378.4)], 1.4, 1.6, 1.3, LINE, 0.95)],
        crease=[(785, 338.2), (803, 335), (822, 335.6)],
        closed=[(790, 367.5), (806, 369.5), (822, 369.8), (840, 368.5), (855, 365)],
        closed_spikes=[[(853, 364), (857.5, 367), (863, 371.5)], [(846, 367.5), (851, 369), (853, 375)]],
    )
    z = build_eye('R', EYE_R, z)
    z = build_eye('L', EYE_L, z)

    # ---------------- 입 (닫힌 입은 원본, 벌린 입은 코드)
    mc = (755.0, 441.2)
    mbox = (738, 430, 772, 462)
    morg = (mbox[0], mbox[1])
    shape = [(744.2, 440.6), (749, 439.2), (755, 438.9), (761, 439.2), (765.8, 440.6), (765.2, 446), (761.5, 451.2), (755, 453.2), (748.5, 451.2), (744.8, 446)]
    p = Pad(mbox); p.poly(spline(shape, 12, closed=True)); cm = p.mask(0.5)
    H, W = cm.shape
    yy = (mbox[1] + np.mgrid[0:H, 0:W][0] / OUTD).astype(np.float32)
    t = np.clip((yy - 439) / 14, 0, 1)[..., None]
    cav = np.array([58, 30, 38], np.float32) * (1 - t) + np.array([92, 44, 54], np.float32) * t
    add_part('mouth_cavity', to_img(rgba(cm, cav)), morg, OUTD, 'face', z, mc, 8, 6, '코드로 그림', 'Mouth cavity (mask)'); z += 1
    p = Pad(mbox); p.ellipse((755, 453.5), 8.2, 5.4); tm = p.mask(0.8)
    add_part('mouth_tongue', to_img(rgba(tm, (206, 124, 132))), morg, OUTD, 'face', z, mc, 6, 4, '코드로 그림', 'Tongue', {'clipBy': 'mouth_cavity'}); z += 1
    p = Pad(mbox); p.poly([(742, 436.5), (768, 436.5), (768, 441.2), (762, 442.3), (755, 442.6), (748, 442.3), (742, 441.2)]); tm = p.mask(0.5)
    add_part('mouth_teeth', to_img(rgba(tm, (248, 244, 242))), morg, OUTD, 'face', z, mc, 6, 2, '코드로 그림', 'Upper teeth', {'clipBy': 'mouth_cavity'}); z += 1
    p = Pad(mbox); p.poly(spline(shape, 12, closed=True))
    inner = [(mc[0] + (x - mc[0]) * 0.86, 446 + (y - 446) * 0.80) for x, y in shape]
    p.poly(spline(inner, 12, closed=True), 0); lm = p.mask(0.4)
    add_part('mouth_lip_open', to_img(rgba(lm, (88, 70, 70))), morg, OUTD, 'face', z, mc, 8, 6, '코드로 그림', 'Open lip line'); z += 1
    p = Pad(mbox); p.ellipse((755, 443.5), 5.0, 5.6); om = p.mask(0.4)
    q = Pad(mbox); q.ellipse((755, 443.5), 3.9, 4.5); im_ = q.mask(0.4)
    pout = over(rgba(om, (88, 70, 70)), rgba(im_, (70, 36, 44)))
    add_part('mouth_pout', to_img(pout), morg, OUTD, 'face', z, mc, 6, 6, '코드로 그림', 'Pout (O/U)'); z += 1
    add_part('mouth_closed', rs(mouth), HO, dn, 'face', z, mc, 8, 4, 'B3_nose_mouth (아래 선)', 'Closed mouth', min_px=0); z += 1

    # ---------------- 눈썹 (좌우로 나눔)
    br = np.asarray(load('B2_brows')).copy()
    lab, n = ndi.label(ndi.binary_dilation(br[..., 3] > 24, iterations=4))
    objs = ndi.find_objects(lab)
    order = sorted(range(n), key=lambda i: -(objs[i][1].stop - objs[i][1].start))[:2]
    order.sort(key=lambda i: objs[i][1].start)                      # 왼쪽(화면) = R
    for pid, i in zip(('brow_R', 'brow_L'), order):
        one = br.copy(); one[lab != i + 1] = 0
        add_part(pid, rs(one), HO, dn, 'face', z, None, 8, 2, 'B2_brows', pid, min_px=0); z += 1

    # ---------------- 옆머리: 머리 상자 아래(y=770)에서 잘린 가닥을 마스터 그림으로 이어 붙임
    lum = Mnp.mean(2); sat = Mnp.max(2) - Mnp.min(2)
    passable = ndi.binary_opening((lum > 150) & (sat < 28), iterations=1)
    EXT = 150                                                       # 상자 아래로 더 쓰는 높이(마스터 px)
    for pid, src, piv in (('hair_side_R', 'B5_side_hair_R', (640, 300)), ('hair_side_L', 'B6_side_hair_L', (880, 300))):
        im = head_layer(src, D)
        a600 = np.asarray(load(src).resize((600, 600), Image.LANCZOS))[..., 3]
        cols = np.where(a600[597] > 128)[0] + HX0
        seed = np.zeros(lum.shape, bool); seed[770:774, cols] = True
        win = np.zeros(lum.shape, bool); win[768:770 + EXT, cols.min() - 90:cols.max() + 90] = True
        reg = ndi.binary_propagation(seed & passable, mask=passable & win)
        reg = ndi.binary_dilation(reg, iterations=3)               # 가닥 외곽선까지
        reg[:769] = False
        y1 = np.where(reg.any(1))[0].max() + 2
        print(pid, 'extended to master y', y1, 'px', int(reg.sum()))
        soft = ndi.gaussian_filter(reg.astype(np.float32), 0.8)
        ext = np.dstack([Mnp, soft * 255])[770:y1, HX0:HX0 + 600]
        ext = Image.fromarray(np.clip(ext, 0, 255).astype(np.uint8), 'RGBA').resize((int(600 * D), int((y1 - 770) * D)), Image.LANCZOS)
        full = Image.new('RGBA', (int(600 * D), int((y1 - HY0) * D)), (0, 0, 0, 0))
        full.alpha_composite(ext, (0, int(600 * D)))
        full.alpha_composite(im, (0, 0))
        arr = np.asarray(full).astype(np.float32)
        # 상자 왼쪽/오른쪽 가장자리에서 잘린 잔머리는 옅게 풀어 준다
        ramp = np.clip(np.arange(arr.shape[1]) / 14.0, 0, 1)
        ramp = np.minimum(ramp, ramp[::-1])
        arr[..., 3] *= ramp[None, :]
        add_part(pid, to_img(arr), HO, D, 'hair', z, piv, 10, 14, f'{src} + 마스터에서 아래 가닥 연장', pid); z += 1

    # ---------------- 앞머리 + 정수리: 상자 위(y<170)는 마스터에서 가져와 붙임 (이마 위 어두운 띠 해결)
    TOP = 80
    bang = head_layer('B4_bangs', D)
    ba = np.asarray(back).astype(np.float32)
    crown_a = ba[TOP:172, HX0:HX0 + 600, 3]
    crown_rgb = np.where((crown_a < 250)[..., None], ba[TOP:172, HX0:HX0 + 600, :3], Mnp[TOP:172, HX0:HX0 + 600])
    crown = Image.fromarray(np.clip(np.dstack([crown_rgb, crown_a]), 0, 255).astype(np.uint8), 'RGBA')
    crown = crown.resize((int(600 * D), int((172 - TOP) * D)), Image.LANCZOS)
    full = Image.new('RGBA', (int(600 * D), int((770 - TOP) * D)), (0, 0, 0, 0))
    full.alpha_composite(crown, (0, 0))
    # 상자 윗변 아래 2px 안쪽에서는 앞머리가 덮도록 (경계선 없이)
    full.alpha_composite(bang, (0, int((HY0 - TOP) * D)))
    add_part('hair_bangs', full, (HX0, TOP), D, 'hair', z, (756, 215), 14, 12, 'B4_bangs + 마스터 정수리(y<170)', 'Bangs + crown'); z += 1

    add_part('bow_head_ribbon_L', head_layer('B7_ribbon', D), HO, D, 'accessory', z, (896, 250), 6, 12, 'B7_ribbon', 'Hair ribbon'); z += 1

    # 옆머리는 얼굴 바로 위, 눈·눈썹 아래에 둔다 (마스터에서 눈꼬리 속눈썹이 옆머리 위에 그려져 있음)
    ids = [q['id'] for q in parts]
    fi = ids.index('face_base')
    order = ids[:fi + 1] + ['hair_side_R', 'hair_side_L'] + [i for i in ids[fi + 1:] if not i.startswith('hair_side') and not i.endswith('_wing')]
    bi = order.index('hair_bangs')
    order[bi + 1:bi + 1] = [i for i in ids if i.endswith('_wing')]
    for q in parts:
        q['zIndex'] = order.index(q['id'])
    parts.sort(key=lambda q: q['zIndex'])
    # ---------------- rig.json / pack.json
    rig = {
        'schema': 2, 'modelName': 'My Character (layer rig)', 'version': '0.1.0',
        'canvasWidth': CW, 'canvasHeight': CH,
        'headPivot': [round(756 * S, 2), round(468 * S, 2)],
        'neckPivot': [round(757 * S, 2), round(512 * S, 2)],
        'eyeLCenter': [round(813.5 * S, 2), round(364 * S, 2)],
        'eyeRCenter': [round(693 * S, 2), round(377 * S, 2)],
        'mouthCenter': [round(755 * S, 2), round(441.2 * S, 2)],
        'bust': False,
        'parts': parts,
    }
    json.dump(rig, open(os.path.join(CHAR_DIR, 'rig.json'), 'w'), ensure_ascii=False, indent=1)
    copy = {'name': '내 캐릭터', 'studioTitle': '내 캐릭터 Studio', 'tagline': f'레이어 분리 2D 리깅 · {len(parts)} 파츠',
            'featureHint': '머리·옆머리·로브 자락·가방·리본 물리, 눈 깜빡임과 입 모양', 'keywords': 'mychar 내 캐릭터 my character'}
    en = {'name': 'My Character', 'studioTitle': 'My Character Studio', 'tagline': f'Layer-separated 2D rig · {len(parts)} parts',
          'featureHint': 'Hair, robe hem, bag and ribbon physics, blink and lip-sync', 'keywords': 'mychar my character'}
    pack = {'schema': 1, 'id': PACK_ID, 'order': -100, 'accent': '#8E3B52', 'assetBase': '.', 'rig': 'rig.json',
            'avatar': {'candidates': ['avatar.png', 'parts/face_base.png'], 'badgeStyle': 'portrait'},
            'render': {'bangsShadow': {'alpha': 0.10, 'offsetY': 6.0}, 'lashBend': True},
            'license': 'All Rights Reserved',
            'i18n': {'zh-CN': en, 'en': en, 'ko': copy}}
    json.dump(pack, open(os.path.join(CHAR_DIR, 'pack.json'), 'w'), ensure_ascii=False, indent=1)
    json.dump({'schema': 1, 'name': {'zh-CN': 'My Character', 'en': 'My Character', 'ko': '내 캐릭터'},
               'description': 'Private character pack (layer-separated 2D rig).', 'author': 'owner', 'license': 'All Rights Reserved',
               'characters': [{'id': PACK_ID, 'pack': f'characters/{PACK_ID}/pack.json'}]},
              open(os.path.join(OUT, 'langcore.json'), 'w'), ensure_ascii=False, indent=1)
    open(os.path.join(CHAR_DIR, 'LICENSE.md'), 'w').write('# 라이선스\n\n이 폴더의 그림(parts/*.png, avatar.png)과 rig.json 은 캐릭터 원작자의 것이며 모든 권리를 보유합니다 (All Rights Reserved).\n원작자의 허락 없이 복제·배포·수정할 수 없습니다.\n')
    M.crop((606, 200, 906, 500)).resize((256, 256), Image.LANCZOS).save(os.path.join(CHAR_DIR, 'avatar.png'))
    json.dump([{'id': t[0], 'group': t[1], 'source': t[2], 'texture': list(t[3])} for t in table],
              open(os.path.join(ROOT, 'build', 'parts_table.json'), 'w'), ensure_ascii=False, indent=1)
    print('parts', len(parts))

    # ---------------- 정적 재조립 확인 (엔진 없이 겹쳐 보기)
    comp = Image.new('RGBA', (1530, 2720), (255, 255, 255, 255))
    hide = ('eye_R_closed', 'eye_L_closed', 'mouth_cavity', 'mouth_tongue', 'mouth_teeth', 'mouth_lip_open', 'mouth_pout')
    for pt in sorted(parts, key=lambda q: q['zIndex']):
        if any(h in pt['id'] for h in hide):
            continue
        t = Image.open(os.path.join(PARTS_DIR, pt['id'] + '.png'))
        b = pt['bounds']
        w, h = max(1, round(b['w'] / S)), max(1, round(b['h'] / S))
        t = t.resize((w, h), Image.LANCZOS)
        if pt.get('clipBy'):
            cb = next(q for q in parts if q['id'] == pt['clipBy'])
            cm_ = Image.open(os.path.join(PARTS_DIR, cb['id'] + '.png'))
            cbb = cb['bounds']
            cm_ = cm_.resize((max(1, round(cbb['w'] / S)), max(1, round(cbb['h'] / S))), Image.LANCZOS)
            lay = Image.new('L', (1530, 2720), 0); lay.paste(cm_.getchannel('A'), (round(cbb['x'] / S), round(cbb['y'] / S)))
            tl = Image.new('RGBA', (1530, 2720), (0, 0, 0, 0)); tl.alpha_composite(t, (round(b['x'] / S), round(b['y'] / S)))
            ta = np.asarray(tl).copy(); ta[..., 3] = (ta[..., 3].astype(np.float32) * np.asarray(lay) / 255).astype(np.uint8)
            comp.alpha_composite(Image.fromarray(ta, 'RGBA'))
        else:
            comp.alpha_composite(t, (round(b['x'] / S), round(b['y'] / S)))
    comp = comp.convert('RGB')
    os.makedirs(os.path.join(ROOT, 'qa'), exist_ok=True)
    sheet = Image.new('RGB', (3060, 2720), 'white'); sheet.paste(M, (0, 0)); sheet.paste(comp, (1530, 0))
    sheet.resize((1530, 1360), Image.LANCZOS).save(os.path.join(ROOT, 'qa', '00_restack_full.png'))
    hb = (462, 70, 1062, 570)
    hs = Image.new('RGB', (1200, 500)); hs.paste(M.crop(hb), (0, 0)); hs.paste(comp.crop(hb), (600, 0))
    hs.resize((1800, 750), Image.LANCZOS).save(os.path.join(ROOT, 'qa', '00_restack_head.png'))
    eb = (630, 320, 880, 460)
    es = Image.new('RGB', (500, 140)); es.paste(M.crop(eb), (0, 0)); es.paste(comp.crop(eb), (250, 0))
    es.resize((2000, 560), Image.LANCZOS).save(os.path.join(ROOT, 'qa', '00_restack_eyes.png'))
    sb = (480, 650, 1040, 1000)
    s2 = Image.new('RGB', (1120, 350)); s2.paste(M.crop(sb), (0, 0)); s2.paste(comp.crop(sb), (560, 0))
    s2.save(os.path.join(ROOT, 'qa', '00_restack_sidehair.png'))


main()
