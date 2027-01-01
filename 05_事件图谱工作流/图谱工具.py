"""数据路径、原句索引和分类约束。"""
import json
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / os.getenv("GRAPH_DATA_DIR", "示例数据")
DEMO = DATA.resolve() == (BASE / "示例数据").resolve()
TIMELINE = BASE.parent / "04_时间轴工作流"
TIME = TIMELINE / ("示例数据" if DEMO else os.getenv("TIMELINE_DATA_DIR", "本地数据/第一批"))
RESULT = DATA / "事件图谱.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


SCHEMA = read(BASE / "事件类型与角色.json")
TYPES = SCHEMA["事件类型"]


def inputs():
    folder = TIME / "归一化时间轴"
    docs = [read(f) for f in sorted(folder.glob("*.json")) if not f.name.startswith("_")]
    rows = read(TIME / "ner_full.json")
    if DEMO:
        example = read(DATA / "补充示例.json")
        docs.append(example["timeline"])
        rows.extend(example["ner"])
    cache = {f"{row['source']}:{row['line_no']}": row for row in rows}
    if not docs or len(cache) != len(rows):
        raise ValueError("时间轴为空或原句编号重复")
    people = {}
    for doc in docs:
        name = doc["artisan"]
        items = doc["events"]
        if name in people or len({e["id"] for e in items}) != len(items):
            raise ValueError(f"{name} 人名或事件编号重复")
        for event in items:
            for ref in event["source"]:
                if ref in cache and cache[ref]["source"] not in doc.get("sources", [cache[ref]["source"]]):
                    raise ValueError(f"{name} 引用了其他档案 {ref}")
        people[name] = items
    return people, cache


def verify_link(typ, link, refs, cache):
    role, label, value, ref = (link[k] for k in ("role", "label", "value", "ref"))
    if role not in SCHEMA["通用角色"] + TYPES[typ]["专用角色"]:
        raise ValueError(f"{typ} 不支持角色 {role}")
    if ref not in refs or ref not in cache:
        raise ValueError(f"关系引用了事件范围外的出处 {ref}")
    row = cache[ref]
    if not value or not any(
        x["text"] == value and x["label"] == label
        and 0 <= x["start"] < x["end"] <= len(row["text"])
        and row["text"][x["start"]:x["end"]] == value for x in row["entities"]
    ):
        raise ValueError(f"{ref} 无法匹配 NER 实体 {label} / {value}")
