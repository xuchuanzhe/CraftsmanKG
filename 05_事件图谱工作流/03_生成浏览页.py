"""将事件、技艺和页面资源嵌入一个离线 HTML 文件。"""
import argparse
import base64
import json
from 图谱工具 import BASE, DATA, DEMO, RESULT, read


def embed(value):
    return json.dumps(value, ensure_ascii=False).replace("<", r"\u003c")


def main():
    data = read(RESULT)
    catalog, mapping, units, photos = {}, {}, {}, {}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--技艺", help="06 生成的技艺归并.json，相对本脚本目录")
    args = parser.parse_args()
    path = BASE / args.技艺 if args.技艺 else DATA / "技艺归并.json"
    if args.技艺:
        rows = read(path)
        if len(rows) != len(data) or {r["artisan"] for r in rows} != set(data):
            parser.error("技艺表和图谱不是同一批工匠")
        if (DATA / "技艺归并.json").exists():
            units.update({r["artisan"]: r.get("unit") for r in read(DATA / "技艺归并.json")})
    for r in read(path) if path.exists() else []:
        name = r["artisan"]
        if name not in data or not r.get("category") or not r.get("skill"):
            continue
        extras = r.get("secondary_skills") or []
        for entry in [r] + extras:
            skills = catalog.setdefault(entry["category"], [])
            if entry["skill"] not in skills:
                skills.append(entry["skill"])
        mapping[name] = [r["category"], r["skill"], r.get("confidence"), r.get("basis"),
                         r.get("source"), r.get("primary_method"), r.get("excerpt"), extras]
        units[name] = r.get("unit") or units.get(name)
    for file in (DATA / "人物海报").glob("*.jpg"):
        if file.stem in data:
            photos[file.stem] = "data:image/jpeg;base64," + base64.b64encode(file.read_bytes()).decode()
    meta = dict(catalog=catalog, mapping=mapping, units=units, photos=photos)
    folder = BASE / "页面模板"
    page = (folder / "浏览模板.html").read_text(encoding="utf-8")
    page = page.replace("__GRAPH__", (folder / "动态图谱.js").read_text(encoding="utf-8"))
    page = page.replace("__GRAPH_STYLE__", (folder / "动态图谱.css").read_text(encoding="utf-8"))
    page = page.replace("__SUBTITLE__", "事件图谱 · 虚构示例" if DEMO else "CRAFTSMEN · 事件图谱")
    page = page.replace("__SKILLS__", embed(meta)).replace("__DATA__", embed(data))
    dest = path.parent / "技艺专题浏览.html" if args.技艺 else DATA / "工匠事件浏览.html"
    dest.write_text(page, encoding="utf-8")
    print("浏览页", dest)


if __name__ == "__main__":
    main()
