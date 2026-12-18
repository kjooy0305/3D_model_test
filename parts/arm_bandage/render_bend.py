"""굽힘 확인 그림: 손가락 마디 2곳과 손목을 굽힌 자세를 회차 폴더에 bend_front.png, bend_quarter.png 로 남긴다.
사용: python3 parts/arm_bandage/render_bend.py <회차>   (렌더 설정은 tools/render_part.py 의 것을 그대로 쓴다)
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
import partlib  # noqa: E402
import render_part as rp  # noqa: E402


def main():
    rnd = sys.argv[-1]
    spec = partlib.load_spec("arm_bandage")
    sc = rp.reset()
    ms = importlib.util.spec_from_file_location("build", os.path.join(HERE, "build.py"))
    mod = importlib.util.module_from_spec(ms)
    ms.loader.exec_module(mod)
    mod.build(spec)
    mod.pose_bend(finger_deg=40.0, wrist_deg=25.0)
    out = os.path.join(HERE, "rounds", str(rnd))
    cam = rp.add_camera(sc)
    cam.data.clip_end = 20
    v0 = spec["views"][0]
    w, h = v0["ref_size"]
    rp.aim(cam, v0)
    rp.render(sc, os.path.join(out, "bend_front.png"), w, h)
    k = min(1.0, 700 / max(w, h))
    for name, yaw in (("bend_quarter", 40), ("bend_side", 90)):
        rp.aim(cam, v0, yaw=v0["yaw"] + yaw, scale=1.3)
        rp.render(sc, os.path.join(out, name + ".png"), int(w * k), int(h * k))


if __name__ == "__main__":
    main()
