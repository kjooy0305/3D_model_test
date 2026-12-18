"""부위를 짓고, 감사용 그림을 렌더하고, 구조 보고서와 GLB 를 만든다.

사용: python3 tools/render_part.py <part> <round>
결과: parts/<part>/rounds/<round>/{<각도>,<각도>_<움직임>,quarter,quarter_back}.png, structure.json
      parts/<part>/<part>.glb
"""
import importlib.util
import json
import math
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import partlib  # noqa: E402

ROOT = partlib.ROOT
SS = 2  # 정면 렌더는 기준 그림의 2배 해상도로 뽑고, 채점할 때 줄인다


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 24
    sc.cycles.use_denoising = False
    sc.cycles.max_bounces = 8
    sc.cycles.transparent_max_bounces = 16
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    sc.render.film_transparent = False
    sc.render.image_settings.file_format = "PNG"
    world = bpy.data.worlds.new("w")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
    sc.world = world
    return sc


def add_camera(sc):
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.type = "ORTHO"
    cam.data.clip_start = 0.001
    cam.data.clip_end = 10
    sc.collection.objects.link(cam)
    sc.camera = cam
    return cam


def aim(cam, view, yaw=None, scale=1.0, dist=3.0):
    """그 각도의 기준 그림 프레임과 똑같이 잡는다. yaw 를 주면 프레임 중심은 그대로 두고 각도만 돌린다."""
    a = math.radians(view["yaw"] if yaw is None else yaw)
    w, h = view["ref_size"]
    uc = (w / 2 - view["origin_px"][0]) * view["m_per_px"]
    zc = (view["origin_px"][1] - h / 2) * view["m_per_px"]
    a0 = math.radians(view["yaw"])
    cx, cy = uc * math.cos(a0), uc * math.sin(a0)          # 프레임 중심의 월드 위치
    cam.location = (cx + math.sin(a) * dist, cy - math.cos(a) * dist, zc)
    cam.rotation_euler = (math.radians(90), 0, a)
    cam.data.ortho_scale = max(view["frame_w_m"], view["frame_h_m"]) * scale


def render(sc, path, w, h):
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.render.resolution_percentage = 100
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)


def set_key(name, value):
    for ob in bpy.data.objects:
        if ob.type == "MESH" and ob.data.shape_keys and name in ob.data.shape_keys.key_blocks:
            ob.data.shape_keys.key_blocks[name].value = value


def structure(part, spec):
    dg = bpy.context.evaluated_depsgraph_get()
    objs, total, standin = [], 0, 0
    for ob in bpy.data.objects:
        if ob.type != "MESH":
            continue
        me = ob.evaluated_get(dg).to_mesh()
        me.calc_loop_triangles()
        tris = len(me.loop_triangles)
        ys = [(ob.matrix_world @ v.co).y for v in me.vertices] or [0]
        keys = [k.name for k in ob.data.shape_keys.key_blocks] if ob.data.shape_keys else []
        objs.append({
            "name": ob.name, "tris": tris, "parent": ob.parent.name if ob.parent else None,
            "materials": [m.name for m in ob.data.materials if m],
            "shape_keys": keys, "depth_min_m": round(min(ys), 5), "depth_max_m": round(max(ys), 5),
        })
        if ob.name.startswith("standin_"):
            standin += tris
        else:
            total += tris
    images = [{"name": i.name, "size": list(i.size), "file": os.path.relpath(bpy.path.abspath(i.filepath), ROOT)}
              for i in bpy.data.images if i.source == "FILE"]
    mats = sorted({m for o in objs for m in o["materials"]})
    return {"part": part, "tris_part": total, "tris_standin": standin,
            "tri_budget": spec.get("tri_budget"), "materials": mats, "images": images, "objects": objs}


def main():
    part, rnd = sys.argv[-2], sys.argv[-1]
    spec = partlib.load_spec(part)
    sc = reset()
    path = os.path.join(ROOT, "parts", part, "build.py")
    mod_spec = importlib.util.spec_from_file_location("build", path)
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    mod.build(spec)

    out = os.path.join(ROOT, "parts", part, "rounds", str(rnd))
    os.makedirs(out, exist_ok=True)
    cam = add_camera(sc)
    cam.data.clip_end = 20
    views = spec["views"]
    v0 = views[0]

    info = structure(part, spec)
    with open(os.path.join(out, "structure.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)

    # 1) 채점용: 각도마다 기준 그림과 같은 프레임
    for v in views:
        w, h = v["ref_size"]
        ss = SS if w <= 700 else 1
        aim(cam, v)
        render(sc, os.path.join(out, v["name"] + ".png"), w * ss, h * ss)

    # 2) 움직임 확인용(첫 번째 각도)
    w, h = v0["ref_size"]
    aim(cam, v0)
    tests = spec.get("motion_tests", {})
    for key, val in tests.get("shape_keys", {}).items():
        set_key(key, val)
        render(sc, os.path.join(out, f"{v0['name']}_{key}.png"), w, h)
        set_key(key, 0.0)
    # spec 에 없더라도 쉐이프키가 있으면 한 장씩 남긴다(감사관이 움직임을 눈으로 확인하도록)
    extra = set()
    for ob in bpy.data.objects:
        if ob.type == "MESH" and ob.data.shape_keys:
            extra |= {k.name for k in ob.data.shape_keys.key_blocks[1:]}
    for key in sorted(extra - set(tests.get("shape_keys", {}))):
        set_key(key, 1.0)
        render(sc, os.path.join(out, f"{v0['name']}_{key}.png"), w, h)
        set_key(key, 0.0)
    for name, mv in tests.get("moves", {}).items():
        ob = bpy.data.objects.get(mv["object"])
        if ob is None:
            continue
        base = ob.location.copy()
        ob.location = (base.x + mv["dx_m"], base.y, base.z + mv["dz_m"])
        render(sc, os.path.join(out, f"{v0['name']}_{name}.png"), w, h)
        ob.location = base

    # 3) 비스듬한 각도(입체 구조 확인용): 기준 각도에서 +40도, -140도
    for name, dyaw in (("quarter", 40), ("quarter_back", -140)):
        aim(cam, v0, yaw=v0["yaw"] + dyaw, scale=1.3)
        k = min(2.0, max(min(1.0, 700 / max(w, h)), 420 / min(w, h)))   # 길쭉한 부위도 짧은 변 420px 이상
        render(sc, os.path.join(out, name + ".png"), int(w * k), int(h * k))

    # 4) 웹 확인용 GLB
    bpy.data.objects.remove(cam)
    bpy.ops.export_scene.gltf(filepath=os.path.join(ROOT, "parts", part, part + ".glb"),
                              export_format="GLB", export_apply=False, export_morph=True,
                              export_yup=True, export_cameras=False, export_lights=False)
    print("STRUCTURE", json.dumps({k: info[k] for k in ("tris_part", "tris_standin", "tri_budget")}))


if __name__ == "__main__":
    main()
