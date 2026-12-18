"""회차 기록을 모아 확인 페이지가 읽는 요약을 만든다.

사용: python3 tools/make_status.py
결과: parts/<부위>/status.json, parts/index.json
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAX_ROUNDS = 8


def read(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def main():
    parts_dir = os.path.join(ROOT, "parts")
    index = []
    for part in sorted(os.listdir(parts_dir)):
        spec = read(os.path.join(parts_dir, part, "spec.json"))
        if spec is None:
            continue
        rdir = os.path.join(parts_dir, part, "rounds")
        history = []
        for r in sorted((d for d in os.listdir(rdir) if d.isdigit()), key=int) if os.path.isdir(rdir) else []:
            m = read(os.path.join(rdir, r, "metrics.json"))
            a = read(os.path.join(rdir, r, "audit.json"))
            s = read(os.path.join(rdir, r, "structure.json"))
            if m is None:
                continue
            row = {"round": int(r), "silhouette": m["silhouette"], "proportion": m["proportion"],
                   "color": m["color"], "auto": m["auto_total"], "tris": s["tris_part"] if s else None,
                   "audited": a is not None}
            if a is not None:
                sc = a.get("scores", {})
                row.update({"required": sc.get("required_total"), "impression": sc.get("impression"),
                            "total": a.get("total"), "pass": bool(a.get("pass")),
                            "violations": a.get("violations", []),
                            "findings": [f.get("problem", "") for f in a.get("findings", [])][:5]})
            history.append(row)
        audited = [h for h in history if h["audited"]]
        last = audited[-1] if audited else None
        if last and last["pass"]:
            state = "pass"
        elif os.path.exists(os.path.join(ROOT, "PAUSED")) or (last and last["round"] >= MAX_ROUNDS):
            state = "stopped"
        elif history:
            state = "running"
        else:
            state = "todo"
        status = {"part": part, "title": spec.get("title", part), "state": state,
                  "round": history[-1]["round"] if history else 0,
                  "total": last["total"] if last else None,
                  "tri_budget": spec.get("tri_budget"), "motion_tests": spec.get("motion_tests", {}),
                  "kind": spec.get("kind", "deform"),
                  "views": [v["name"] for v in spec.get("views", [{"name": "front"}])],
                  "has_glb": os.path.exists(os.path.join(parts_dir, part, part + ".glb")),
                  "history": history}
        with open(os.path.join(parts_dir, part, "status.json"), "w", encoding="utf-8") as f:
            json.dump(status, f, ensure_ascii=False, indent=1)
        index.append({"part": part, "title": status["title"], "state": state, "kind": status["kind"],
                      "auto": history[-1]["auto"] if history else None,
                      "round": status["round"], "total": status["total"]})
    with open(os.path.join(parts_dir, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=1)
    print(json.dumps(index, ensure_ascii=False))


if __name__ == "__main__":
    main()
