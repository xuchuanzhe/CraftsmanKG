"""按核心技艺统计人数、事件和有相应记录的人数，不对事件作因果推断。"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import runpy

BASE = Path(__file__).resolve().parent
settings = runpy.run_path(str(BASE / "01_技艺归并.py"))
DATA, GRAPH, read = (settings[k] for k in ("DATA", "GRAPH", "read"))


def summarize(names, graph):
    events = [e for name in names for e in graph[name]]
    coverage = Counter(t for name in names for t in {e["type"] for e in graph[name]})
    return {"人数": len(names), "事件": len(events),
            "时间未定": sum(not e.get("start") for e in events),
            "关系": sum(len(e["links"]) for e in events),
            "事件类型频次": dict(Counter(e["type"] for e in events).most_common()),
            "各类涉及人数": dict(sorted(coverage.items()))}


def analyze(graph, skills):
    if len(skills) != len(graph) or {x["artisan"] for x in skills} != set(graph):
        raise ValueError("技艺表与事件档案名单不一致")
    groups = defaultdict(list)
    subs = defaultdict(list)
    for row in skills:
        cat, skill = row["category"], row["skill"]
        if (cat or skill) and skill not in settings["VOCAB"].get(cat, {}):
            raise ValueError(f"未收录的技艺 {cat} / {skill}")
        groups[cat or "未归并"].append(row["artisan"])
        subs[(cat or "未归并", skill or "未归并")].append(row["artisan"])
    report = {"总计": summarize(graph, graph), "一级大类": {}, "二级技艺": {}}
    for cat in sorted(groups, key=lambda c: (-len(groups[c]), c)):
        report["一级大类"][cat] = summarize(groups[cat], graph)
    for cat, skill in sorted(subs):
        report["二级技艺"][cat + " / " + skill] = summarize(subs[cat, skill], graph)
    for level in ("一级大类", "二级技艺"):
        for key in ("人数", "事件", "时间未定", "关系"):
            if sum(row[key] for row in report[level].values()) != report["总计"][key]:
                raise ValueError(f"{level} 合计不符")
    return report


def render(report):
    total = report["总计"]
    lines = ["# 工匠技艺专题统计", "",
             f"共 {total['人数']} 位工匠，{total['事件']} 条正式事件，其中 {total['时间未定']} 条时间未定。",
             "", "每人按核心技艺计入一组。次要技艺用于浏览，不重复计数。时间未定事件计入总量。", ""]
    for level in ("一级大类", "二级技艺"):
        lines += [f"## {level}", "", "| 技艺 | 人数 | 事件 | 时间未定 | 实体关系 |",
                  "|:---|---:|---:|---:|---:|"]
        for name, row in report[level].items():
            lines.append(f"| {name} | {row['人数']} | {row['事件']} | {row['时间未定']} | {row['关系']} |")
        lines.append("")
    lines += ["## 各类经历涉及的人数", "", "每格为有该类事件的工匠数。同一人有多条同类记录只计一次。", ""]
    labels = list(total["事件类型频次"])
    for i in range(0, len(labels), 5):
        fields = labels[i:i + 5]
        lines += ["| 一级大类 | " + " | ".join(fields) + " |", "|:---|" + "---:|" * len(fields)]
        for cat, stats in report["一级大类"].items():
            values = [str(stats["各类涉及人数"].get(k, 0)) for k in fields]
            lines.append(f"| {cat} | " + " | ".join(values) + " |")
        lines.append("")
    lines.append("报道篇幅与资料完整度不同，事件多不能直接解释为个人能力更强。")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--图谱", type=Path, default=GRAPH / "事件图谱.json")
    parser.add_argument("--归并", type=Path, default=DATA / "技艺归并.json")
    parser.add_argument("--输出", type=Path, default=DATA)
    args = parser.parse_args()
    report = analyze(read(BASE / args.图谱), read(BASE / args.归并))
    dest = BASE / args.输出
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "专题统计.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (dest / "专题统计.md").write_text(render(report), encoding="utf-8")
    print(len(report["一级大类"]), "组，", report["总计"]["人数"], "人，", report["总计"]["事件"], "条事件")


if __name__ == "__main__":
    main()
