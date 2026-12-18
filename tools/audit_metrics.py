"""기계 채점(65점 만점): 실루엣 30 + 비율·위치 20 + 색 15.
나머지 35점(필수 요소 25, 인상 10)은 감사관이 매긴다.

사용: python3 tools/audit_metrics.py <part> <round>
결과: parts/<part>/rounds/<round>/metrics.json, sheet.png · sheet_<각도>.png (기준 | 렌더 | 차이)
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import partlib  # noqa: E402

ROOT = partlib.ROOT
TOL_FRAC = 0.006   # 선 위치 허용 오차: 그림 긴 변의 0.6%


def load(path, size):
    im = Image.open(path).convert("RGB")
    if im.size != tuple(size):
        im = im.resize(tuple(size), Image.LANCZOS)
    return np.asarray(im).astype(float) / 255


def rgb_to_lab(rgb):
    lin = partlib.srgb_to_linear(rgb)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def tolerant_f1(a, b, valid, tol):
    """a(기준)·b(렌더) 마스크가 tol 픽셀 안에서 얼마나 겹치는가."""
    a, b = a & valid, b & valid
    if a.sum() == 0 and b.sum() == 0:
        return 1.0
    if a.sum() == 0 or b.sum() == 0:
        return 0.0
    da = ndi.distance_transform_edt(~a)
    db = ndi.distance_transform_edt(~b)
    precision = (da[b] <= tol).mean()
    recall = (db[a] <= tol).mean()
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def layout(mask, valid, w):
    m = mask & valid
    if m.sum() == 0:
        return None
    ys, xs = np.nonzero(m)
    return np.array([np.percentile(xs, 1), np.percentile(xs, 99), np.percentile(ys, 1), np.percentile(ys, 99),
                     xs.mean(), ys.mean()]) / w, m.sum()


def score_view(spec, v, out, first):
    w, h = v["ref_size"]
    ref = load(os.path.join(ROOT, v["reference"]), (w, h))
    ren = load(os.path.join(out, v["name"] + ".png"), (w, h))
    valid = np.ones((h, w), bool)
    for x0, y0, x1, y1 in v.get("ignore_rects", []):
        valid[y0:y1, x0:x1] = False
    tol = TOL_FRAC * max(w, h)
    ri, rm, _ = partlib.class_masks(ref)
    ni, nm, _ = partlib.class_masks(ren)
    use_fig = bool(spec.get("white_background"))   # 흰 배경 위의 물체면 전체 실루엣도 본다
    rf = partlib.figure_mask(ref) if use_fig else (ri | rm)
    nf = partlib.figure_mask(ren) if use_fig else (ni | nm)

    # 실루엣 30
    f_ink = tolerant_f1(ri, ni, valid, tol)
    f_mid = tolerant_f1(rm, nm, valid, tol)
    f_fig = tolerant_f1(rf, nf, valid, tol)
    silhouette = 30 * ((0.25 * f_ink + 0.25 * f_mid + 0.5 * f_fig) if use_fig else (0.5 * f_ink + 0.5 * f_mid))

    # 비율·위치 20
    errs = []
    for a, b in ((ri, ni), (rm, nm), (rf, nf)):
        la, lb = layout(a, valid, max(w, h)), layout(b, valid, max(w, h))
        if la is None or lb is None:
            errs.append(0.0 if la is None and lb is None else 0.05)
            continue
        errs.append(np.abs(la[0] - lb[0]).mean() + abs(np.log(lb[1] / la[1])) * 0.05)
    prop_err = float(np.mean(errs))
    proportion = 20 * float(np.clip(1 - prop_err / 0.04, 0, 1))

    # 색 15
    blur = lambda im: np.stack([ndi.gaussian_filter(im[..., c], 2.0) for c in range(3)], -1)
    de = np.linalg.norm(rgb_to_lab(blur(ref)) - rgb_to_lab(blur(ren)), axis=-1)
    feat = valid & (rf | nf | ri | rm | ni | nm)
    de_mean = float(de[valid].mean())
    de_feature = float(de[feat].mean()) if feat.any() else 0.0
    color = 15 * float(np.clip(1 - (0.5 * de_mean + 0.5 * de_feature - 2) / 20, 0, 1))

    # 비교 시트: 기준 | 렌더 | 차이(빨강 = 기준에만 있음, 파랑 = 렌더에만 있음, 노랑 = 색 차이)
    ra, na = rf | ri | rm, nf | ni | nm
    near_ref = ndi.distance_transform_edt(~ra) <= tol
    near_ren = ndi.distance_transform_edt(~na) <= tol
    diff = np.ones((h, w, 3)) * 0.96
    diff[ra & na] = (0.75, 0.75, 0.75)
    diff[(de > 18) & ra & na] = (0.95, 0.8, 0.2)
    diff[ra & ~near_ren] = (0.9, 0.15, 0.15)
    diff[na & ~near_ref] = (0.15, 0.3, 0.9)
    diff[~valid] = (0.85, 0.95, 0.85)
    sheet = Image.fromarray((np.concatenate([ref, ren, diff], 1) * 255).astype(np.uint8))
    d = ImageDraw.Draw(sheet)
    for i, t in enumerate(("reference " + v["name"], "render", "diff: red=missing blue=extra yellow=color")):
        d.text((i * w + 6, 4), t, fill=(40, 40, 40))
    sheet.save(os.path.join(out, "sheet.png" if first else f"sheet_{v['name']}.png"))
    return {"view": v["name"], "silhouette": round(silhouette, 2), "proportion": round(proportion, 2),
            "color": round(color, 2), "total": round(silhouette + proportion + color, 2),
            "f1_ink": round(f_ink, 4), "f1_mid": round(f_mid, 4), "f1_figure": round(f_fig, 4),
            "layout_error": round(prop_err, 5), "deltaE_mean": round(de_mean, 2),
            "deltaE_feature": round(de_feature, 2), "tolerance_px": round(tol, 2)}


def main():
    part, rnd = sys.argv[1], sys.argv[2]
    spec = partlib.load_spec(part)
    out = os.path.join(ROOT, "parts", part, "rounds", str(rnd))
    rows = [score_view(spec, v, out, i == 0) for i, v in enumerate(spec["views"])]
    wts = np.array([float(v.get("weight", 1.0)) for v in spec["views"]]); wts = wts / wts.sum()
    mean = lambda k: round(float(np.sum([r[k] * w for r, w in zip(rows, wts)])), 2)
    metrics = {"part": part, "round": int(rnd) if str(rnd).isdigit() else rnd,
               "silhouette": mean("silhouette"), "proportion": mean("proportion"), "color": mean("color"),
               "auto_total": round(mean("silhouette") + mean("proportion") + mean("color"), 2), "auto_max": 65,
               "note": "여러 각도는 각도별 점수의 평균(spec 의 views[].weight 가 있으면 가중 평균)", "view_weights": [round(float(w), 3) for w in wts], "views": rows, "detail": rows[0]}
    with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: metrics[k] for k in ("silhouette", "proportion", "color", "auto_total")}, ensure_ascii=False))
    for r in rows:
        print("  ", json.dumps(r, ensure_ascii=False))
    try:   # 확인 페이지 요약도 함께 갱신
        import subprocess
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "make_status.py")], capture_output=True, timeout=60)
    except Exception:
        pass


if __name__ == "__main__":
    main()
