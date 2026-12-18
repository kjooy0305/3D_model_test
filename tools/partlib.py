"""부위 작업자가 쓰는 공통 도구.

좌표 약속 (skills/common/RULES.md 와 같음)
- 정면 카메라는 -Y 쪽에서 +Y 를 본다. X = 화면 오른쪽, Z = 위.
- 기준 그림의 픽셀 (px, py) 는 px_to_world() 로 월드 좌표가 된다.
- depth(Y) 가 작을수록 카메라에 가깝다(앞).
"""
import json
import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INK_MAX = 0.45    # 밝기 이 미만 = 먹선(ink)
MID_MAX = 0.87    # 밝기 이 미만 = 중간톤(mid), 이상 = 밝은 면(light)


# ---------------------------------------------------------------- 규격
def load_spec(part):
    with open(os.path.join(ROOT, "parts", part, "spec.json"), encoding="utf-8") as f:
        spec = json.load(f)
    spec["part"] = part
    if "views" not in spec:   # 예전 형식(정면 한 장)
        spec["views"] = [{"name": "front", "yaw": 0, "reference": spec["reference"], "ref_size": spec["ref_size"],
                          "m_per_px": spec["frame_w_m"] / spec["ref_size"][0],
                          "ignore_rects": spec.get("ignore_rects", [])}]
    for v in spec["views"]:
        w, h = v["ref_size"]
        v.setdefault("origin_px", [w / 2, h / 2])
        v.setdefault("ignore_rects", [])
        v["frame_w_m"] = w * v["m_per_px"]
        v["frame_h_m"] = h * v["m_per_px"]
    v0 = spec["views"][0]
    spec["ref_size"], spec["frame_w_m"], spec["frame_h_m"] = v0["ref_size"], v0["frame_w_m"], v0["frame_h_m"]
    spec["reference"] = v0["reference"]
    return spec


def get_view(spec, view=None):
    """view: None(첫 번째) / 이름 / 사전."""
    if view is None:
        return spec["views"][0]
    if isinstance(view, dict):
        return view
    return next(v for v in spec["views"] if v["name"] == view)


def view_axes(view):
    """그 각도에서 화면 오른쪽 방향과 화면 안쪽(카메라에서 멀어지는) 방향의 월드 벡터."""
    a = math.radians(view["yaw"])
    return (math.cos(a), math.sin(a), 0.0), (-math.sin(a), math.cos(a), 0.0)


def px_to_world(spec, px, py, depth=0.0, view=None):
    """기준 그림 픽셀 -> 월드 좌표. depth 는 화면 안쪽으로의 거리(m). 정면(yaw 0)에서는 depth = Y.
    각 각도의 origin_px 픽셀이 월드 원점(0,0,0)에 해당한다."""
    v = get_view(spec, view)
    r, f = view_axes(v)
    u = (px - v["origin_px"][0]) * v["m_per_px"]
    z = (v["origin_px"][1] - py) * v["m_per_px"]
    return (u * r[0] + depth * f[0], u * r[1] + depth * f[1], z)


def world_to_px(spec, x, y, z, view=None):
    """월드 좌표가 그 각도의 기준 그림에서 어느 픽셀에 찍히는지."""
    v = get_view(spec, view)
    r, _ = view_axes(v)
    u = x * r[0] + y * r[1]
    return (v["origin_px"][0] + u / v["m_per_px"], v["origin_px"][1] - z / v["m_per_px"])


def px_len(spec, n_px, view=None):
    """픽셀 길이 -> 미터."""
    return n_px * get_view(spec, view)["m_per_px"]


def surface_y(x, z, radius=0.085):
    """얼굴 곡면 대용: 중심에서 멀수록 뒤(+Y)로 물러나는 구면."""
    d = min(x * x + z * z, radius * radius * 0.99)
    return radius - math.sqrt(radius * radius - d)


# ---------------------------------------------------------------- 색
def luminance(rgb01):
    return 0.2126 * rgb01[..., 0] + 0.7152 * rgb01[..., 1] + 0.0722 * rgb01[..., 2]


def srgb_to_linear(c):
    c = np.asarray(c, dtype=float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


# ---------------------------------------------------------------- 기준 그림 읽기 (형태 추출용)
def load_ref(spec, view=None):
    """기준 그림을 HxWx3 (0~1) 배열로. 형태·위치·대표색을 재는 데만 쓴다.
    이 픽셀을 텍스처에 그대로 붙이는 것은 금지(RULES 6번)."""
    from PIL import Image
    im = Image.open(os.path.join(ROOT, get_view(spec, view)["reference"])).convert("RGB")
    return np.asarray(im).astype(float) / 255


def figure_mask(rgb01):
    """흰 배경이 아닌 곳(물체 전체 실루엣). 안쪽의 흰 면은 구멍 메우기로 포함한다."""
    from scipy import ndimage as ndi
    return ndi.binary_fill_holes(rgb01.min(-1) < 0.975)


def class_masks(rgb01):
    lum = luminance(rgb01)
    ink = lum < INK_MAX
    mid = (lum >= INK_MAX) & (lum < MID_MAX)
    return ink, mid, ~(ink | mid)


def contours_of(mask, min_area_px=20, simplify_px=1.0):
    """불리언 마스크의 외곽선들을 [(px,py),...] 목록으로. 큰 것부터."""
    import contourpy
    pad = np.pad(mask.astype(float), 1)
    gen = contourpy.contour_generator(z=pad, name="serial")
    out = []
    for line in gen.lines(0.5):
        pts = np.asarray(line) - 1.0
        if len(pts) < 4:
            continue
        x, y = pts[:, 0], pts[:, 1]
        area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
        if area < min_area_px:
            continue
        out.append((area, simplify(pts, simplify_px)))
    out.sort(key=lambda t: -t[0])
    return [p for _, p in out]


def simplify(pts, eps):
    """Douglas-Peucker 단순화."""
    pts = np.asarray(pts, dtype=float)
    if len(pts) < 3 or eps <= 0:
        return pts
    keep = np.zeros(len(pts), bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        seg = pts[b] - pts[a]
        n = np.hypot(*seg)
        rel = pts[a + 1:b] - pts[a]
        d = np.hypot(rel[:, 0], rel[:, 1]) if n == 0 else np.abs(seg[0] * rel[:, 1] - seg[1] * rel[:, 0]) / n
        i = int(np.argmax(d))
        if d[i] > eps:
            keep[a + 1 + i] = True
            stack += [(a, a + 1 + i), (a + 1 + i, b)]
    return pts[keep]


# ---------------------------------------------------------------- 블렌더 쪽
def flat_material(name, color=None, image=None, use_alpha=False):
    """빛 영향을 안 받는 단색/텍스처 재질(툰 기본). color 는 '#rrggbb' 또는 0~1 sRGB 튜플."""
    import bpy
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emi = nt.nodes.new("ShaderNodeEmission")
    emi.inputs["Strength"].default_value = 1.0
    if image is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = image
        tex.extension = "EXTEND"
        nt.links.new(tex.outputs["Color"], emi.inputs["Color"])
    else:
        if isinstance(color, str):
            color = hex_rgb(color)
        lin = srgb_to_linear(color[:3])
        emi.inputs["Color"].default_value = (lin[0], lin[1], lin[2], 1.0)
    if image is not None and use_alpha:
        mix = nt.nodes.new("ShaderNodeMixShader")
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        # 알파는 0.5 기준 경계 자르기로만 쓴다(웹·VRM 에서 보이는 것과 감사 렌더를 같게)
        cut = nt.nodes.new("ShaderNodeMath")
        cut.operation = "GREATER_THAN"
        cut.inputs[1].default_value = 0.5
        nt.links.new(tex.outputs["Alpha"], cut.inputs[0])
        nt.links.new(cut.outputs[0], mix.inputs[0])
        nt.links.new(tr.outputs[0], mix.inputs[1])
        nt.links.new(emi.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], out.inputs["Surface"])
        try:
            mat.surface_render_method = "BLENDED"
        except Exception:
            pass
    else:
        nt.links.new(emi.outputs[0], out.inputs["Surface"])
    return mat


def image_from_array(part, name, arr):
    """HxWx4 uint8 배열을 parts/<part>/tex/<name>.png 로 저장하고 블렌더 이미지로 불러온다."""
    import bpy
    from PIL import Image
    d = os.path.join(ROOT, "parts", part, "tex")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, name + ".png")
    Image.fromarray(np.asarray(arr, dtype=np.uint8), "RGBA").save(path)
    img = bpy.data.images.load(path)
    img.name = name
    return img


def new_mesh_object(name, verts, faces, material=None, uvs=None):
    """verts: [(x,y,z)], faces: [(i,j,k,...)], uvs: 정점별 (u,v) 목록(선택)."""
    import bpy
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces])
    me.update()
    if uvs is not None:
        layer = me.uv_layers.new(name="UVMap")
        for loop in me.loops:
            layer.data[loop.index].uv = uvs[loop.vertex_index]
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    if material is not None:
        me.materials.append(material)
    return ob


def polygon_object(name, spec, pts_px, material=None, depth_offset=0.0, curved=True, view=None):
    """픽셀 좌표 다각형(외곽선)을 그 각도의 화면에 평행한 삼각형 메시로. UV 는 기준 그림 프레임 기준.
    depth_offset: 화면 안쪽으로 띄우는 거리(m, 음수 = 카메라 쪽). curved 는 눈·얼굴용 곡면 보정."""
    w, h = get_view(spec, view)["ref_size"]
    from mathutils import Vector
    from mathutils.geometry import tessellate_polygon
    pts = [tuple(p) for p in pts_px]
    if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    verts, uvs = [], []
    for px, py in pts:
        vv = get_view(spec, view)
        u = (px - vv["origin_px"][0]) * vv["m_per_px"]
        z = (vv["origin_px"][1] - py) * vv["m_per_px"]
        d = (surface_y(u, z) if curved else 0.0) + depth_offset
        verts.append(px_to_world(spec, px, py, d, view))
        uvs.append((px / w, 1 - py / h))
    tris = tessellate_polygon([[Vector((px, py, 0)) for px, py in pts]])
    return new_mesh_object(name, verts, tris, material, uvs)
