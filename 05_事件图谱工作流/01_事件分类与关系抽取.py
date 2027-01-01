"""默认整理事件候选。提供 --请求 时分批在线标注，已有判定文件不会被覆盖。"""
import argparse
import json
import os
from urllib.request import Request, urlopen
from 图谱工具 import BASE, DATA, DEMO, SCHEMA, TYPES, inputs, save, read, verify_link


def classify(name, batch, model):
    prompt = (BASE / "事件抽取提示词.md").read_text(encoding="utf-8")
    query = {"artisan": name, "schema": SCHEMA, "events": batch}
    payload = {"model": model, "response_format": {"type": "json_object"},
               "messages": [{"role": "system", "content": prompt},
                            {"role": "user", "content": json.dumps(query, ensure_ascii=False)}]}
    req = Request("https://api.deepseek.com/chat/completions",
                  data=json.dumps(payload, ensure_ascii=False).encode(),
                  headers={"Authorization": "Bearer " + os.environ["DEEPSEEK_API_KEY"],
                           "Content-Type": "application/json"})
    with urlopen(req, timeout=240) as response:
        choice = json.load(response)["choices"][0]
    if choice.get("finish_reason") != "stop":
        raise ValueError("模型未正常返回，请减小批量")
    return json.loads(choice["message"]["content"])["events"]


def check(items, rows, cache):
    if [(r["id"], r["event"]) for r in rows] != [(e["id"], e["event"]) for e in items]:
        raise ValueError("事件编号、标题或顺序不符")
    for e, r in zip(items, rows):
        if r["type"] not in TYPES and r["type"] != "无事件":
            raise ValueError(f"未知类别 {r['type']}")
        if not isinstance(r["links"], list) or (r["type"] == "无事件" and r["links"]):
            raise ValueError("关系数组格式有误")
        for link in r["links"]:
            verify_link(r["type"], link, e["source"], cache)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--请求", action="store_true")
    parser.add_argument("--批量", type=int, default=10)
    parser.add_argument("--模型", default=os.getenv("DEEPSEEK_MODEL"))
    args = parser.parse_args()
    if args.请求 and (DEMO or not os.getenv("DEEPSEEK_API_KEY") or not args.模型 or args.批量 < 1):
        parser.error("请设置独立数据目录、密钥、模型和正整数批量")
    people, cache = inputs()
    candidates = {}
    for name, events in people.items():
        candidates[name] = [dict(id=e["id"], event=e["event"], start=e["start"], end=e["end"],
                                 sources={ref: cache.get(ref) for ref in e["source"]}) for e in events]
    save(DATA / "过程数据/候选事件.json", candidates)
    path = DATA / "事件判定.json"
    decisions = read(path) if path.exists() else {}
    for name, batch in candidates.items():
        if name in decisions:
            check(people[name], decisions[name], cache)
        elif args.请求:
            rows = []
            for pos in range(0, len(batch), args.批量):
                part = classify(name, batch[pos:pos + args.批量], args.模型)
                check(people[name][pos:pos + args.批量], part, cache)
                rows.extend(part)
            decisions[name] = rows
            save(path, decisions)
    print(f"{len(people)} 人，{sum(map(len, people.values()))} 条候选")
    if people.keys() != decisions.keys():
        raise SystemExit("已生成候选事件，请提供匹配的事件判定.json 或使用 --请求")
    print("分类与关系判定已核对")


if __name__ == "__main__":
    main()
