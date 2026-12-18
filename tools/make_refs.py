"""시안 원본에서 부위별 기준 그림을 잘라 reference/ 에 만든다(총괄 전용).
좌표는 화면에 표시된 크기 기준(시트 2000 폭, 전신 1125 폭)으로 적고 원본 배율을 곱한다."""
import json, os
import numpy as np
from PIL import Image
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = "/home/jovyan/work/3D모델용/"
F = {"A": ("Crop_and_upscale_image_section_9f286e79.png", 1.168),   # 머리·눈·팔레트
     "B": ("Crop_and_upscale_image_section_00ef1ee3.png", 1.168),   # 의상·지팡이
     "C": ("Cropping_and_upscaling_image_sec…_aa105539.png", 1.168),  # 팔·가방·부츠·장신구
     "front": ("Crop_and_upscale_character_pose_cf4e5209.png", 1.36),
     "left": ("Crop_and_upscale_character_pose_4e9e0487.png", 1.36),
     "right": ("Crop_and_upscale_character_pose_3ec0ed5b.png", 1.36),
     "back": ("Crop_and_upscale_character_pose_124ed97c.png", 1.36)}
_cache = {}
def img(k):
    if k not in _cache:
        _cache[k] = np.asarray(Image.open(SRC + F[k][0]).convert("RGB")).copy()
    return _cache[k]

def crop(k, box, tighten=True, blank=(), pad=10):
    f = F[k][1]
    x0, y0, x1, y1 = [int(round(v * f)) for v in box]
    a = img(k)[y0:y1, x0:x1].copy()
    for bx in blank:
        bx0, by0, bx1, by1 = [int(round(v * f)) for v in bx]
        a[max(by0 - y0, 0):max(by1 - y0, 0), max(bx0 - x0, 0):max(bx1 - x0, 0)] = 255
    if tighten:
        m = a.min(-1) < 235
        ys, xs = np.nonzero(m)
        ax0, ay0 = max(xs.min() - pad, 0), max(ys.min() - pad, 0)
        ax1, ay1 = min(xs.max() + pad, a.shape[1]), min(ys.max() + pad, a.shape[0])
        a = a[ay0:ay1, ax0:ax1]
        x0, y0 = int(x0 + ax0), int(y0 + ay0)
    return a, (x0, y0, x0 + a.shape[1], y0 + a.shape[0])

PARTS = json.load(open(os.path.join(ROOT, "tools", "refs_table.json"), encoding="utf-8"))

def main():
    os.makedirs(os.path.join(ROOT, "reference"), exist_ok=True)
    thumbs = []
    for part, P in PARTS.items():
        views = []
        if "tray" in P:
            items, x, H = [], 20, 0
            crops = []
            for name, k, box in P["tray"]:
                a, _ = crop(k, box)
                crops.append((name, a)); H = max(H, a.shape[0])
            W = sum(a.shape[1] for _, a in crops) + 20 * (len(crops) + 1)
            canvas = np.full((H + 40, W, 3), 255, np.uint8)
            for name, a in crops:
                canvas[20:20 + a.shape[0], x:x + a.shape[1]] = a
                items.append({"name": name, "rect_px": [x, 20, x + a.shape[1], 20 + a.shape[0]]})
                x += a.shape[1] + 20
            fn = f"reference/{part}_front.png"
            Image.fromarray(canvas).save(os.path.join(ROOT, fn))
            views.append({"name": "front", "yaw": 0, "reference": fn, "ref_size": [W, H + 40], "m_per_px": P["m_per_px"]})
            P["items"] = items
            thumbs.append((part + " front", canvas))
        for V in P.get("views", []):
            a, src = crop(V["src"], V["box"], V.get("tighten", True), V.get("blank", ()))
            fn = f"reference/{part}_{V['name']}.png"
            Image.fromarray(a).save(os.path.join(ROOT, fn))
            f = F[V["src"]][1]
            v = {"name": V["name"], "yaw": V["yaw"], "reference": fn, "ref_size": [a.shape[1], a.shape[0]],
                 "m_per_px": V.get("m_per_px", P.get("m_per_px")), "source": F[V["src"]][0], "source_rect": [int(t) for t in src]}
            if "weight" in V:
                v["weight"] = V["weight"]
            if "origin" in V:
                v["origin_px"] = [round(V["origin"][0] * f - src[0], 1), round(V["origin"][1] * f - src[1], 1)]
            if "ignore" in V:
                v["ignore_rects"] = [[max(int(b[0] * f - src[0]), 0), max(int(b[1] * f - src[1]), 0),
                                      min(int(b[2] * f - src[0]), a.shape[1]), min(int(b[3] * f - src[1]), a.shape[0])] for b in V["ignore"]]
            views.append(v)
            thumbs.append((f"{part} {V['name']}", a))
        spec = {"title": P["title"], "white_background": True, "views": views,
                "detail_refs": [SRC + F[k][0] for k in P.get("detail", [])],
                "tri_budget": P["tri_budget"], "standin_tri_budget": P.get("standin_tri_budget", 0),
                "motion_tests": P.get("motion_tests", {}), "assembly": P.get("assembly", "")}
        if "items" in P:
            spec["items"] = P["items"]
        os.makedirs(os.path.join(ROOT, "parts", part, "rounds"), exist_ok=True)
        json.dump(spec, open(os.path.join(ROOT, "parts", part, "spec.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(part, [(v["name"], v["ref_size"]) for v in views])
    # 확인용 모음
    TH = 300
    ims = []
    for name, a in thumbs:
        im = Image.fromarray(a); im.thumbnail((TH * 3, TH)); ims.append(im)
    W = sum(i.width + 8 for i in ims)
    rows, cur, x = [[]], 0, 0
    for im in ims:
        if x + im.width > 1900: rows.append([]); x = 0
        rows[-1].append(im); x += im.width + 8
    sheet = Image.new("RGB", (1900, (TH + 8) * len(rows)), (200, 220, 200))
    for r, row in enumerate(rows):
        x = 0
        for im in row:
            sheet.paste(im, (x, r * (TH + 8))); x += im.width + 8
    sheet.save(os.path.join(ROOT, "reference", "_contact.png"))

if __name__ == "__main__":
    main()
