"""合并人工与模型标注，按原句去重，导出 Label Studio JSON。"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

BASE = Path(__file__).resolve().parent
RULES = (BASE / "实体标注规范.md").read_text(encoding="utf-8")
LABELS = set(re.findall(r"^- \*\*(.+?)\*\*：", RULES, re.M))
ALIASES = dict.fromkeys(["学历", "学位", "学业背景"], "教育背景")


def load_rows(path):
    raw = path.read_text(encoding="utf-8-sig").strip()
    if not raw:
        raise ValueError(f"{path.name} 为空")
    # 旧批次可能缺少外层方括号，或以逗号分隔多个对象。
    if raw.startswith("["):
        rows = json.loads(raw)
    else:
        rows = []
        decoder = json.JSONDecoder()
        raw = raw.removesuffix("]").rstrip()
        while raw:
            row, end = decoder.raw_decode(raw)
            rows.append(row)
            raw = raw[end:].lstrip().removeprefix(",").lstrip()
    return rows


def locate(text, entity):
    word = entity["text"]
    if not isinstance(word, str) or not word.strip():
        raise ValueError("空实体")
    if "start" in entity or "end" in entity:
        start, end = entity["start"], entity["end"]
    else:
        hits = [m.start() for m in re.finditer("(?=" + re.escape(word) + ")", text)]
        nth = entity.get("occurrence", 1 if len(hits) == 1 else None)
        if type(nth) is not int or not 1 <= nth <= len(hits):
            raise ValueError(f"{word} 出现 {len(hits)} 次，需核对位置")
        start = hits[nth - 1]
        end = start + len(word)
    if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text)
            or text[start:end] != word):
        raise ValueError(f"{word} 与原文位置不符")
    return start, end


def spans(row, text, manual):
    if manual:
        if len(row["annotations"]) != 1:
            raise ValueError("人工记录应含一份已确认的标注")
        entities = [r["value"] for r in row["annotations"][0]["result"]]
    else:
        entities = row["entities"]
    if not isinstance(entities, list):
        raise ValueError("缺少实体数组")
    values = set()
    for entity in entities:
        if manual:
            if not isinstance(entity["labels"], list) or len(entity["labels"]) != 1:
                raise ValueError("人工实体需恰有一个类别")
            label = entity["labels"][0]
        else:
            label = entity["label"]
        label = ALIASES.get(label, label)
        if label not in LABELS:
            raise ValueError(f"未收录的类别 {label}")
        values.add((*locate(text, entity), label))
    result = tuple(sorted(values))
    if any(a[1] > b[0] for a, b in zip(result, result[1:])):
        raise ValueError("标注区间重叠")
    return result


def export(idx, text, values, source):
    results = [{"id": f"e{idx}_{i}", "from_name": "label", "to_name": "text",
                "type": "labels", "value": {"start": start, "end": end,
                "text": text[start:end], "labels": [label]}}
               for i, (start, end, label) in enumerate(values)]
    return {"id": idx, "data": {"text": text}, "meta": {"source": source},
            "annotations": [{"result": results}]}


def convert(root):
    if len(LABELS) != 30:
        raise ValueError("请检查规范中的 30 个类别")
    manual = root / "人工标注.json"
    files = [manual, root / "大模型标注.json", *sorted((root / "标注json").glob("*.json"))]
    groups = defaultdict(list)
    issues, output = [], []
    for file in files:
        if not file.exists():
            continue
        for i, row in enumerate(load_rows(file), 1):
            source = f"{file.name}#{i}"
            text = None
            try:
                text = row["data"]["text"] if file == manual else row["text"]
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("空文本")
                values = spans(row, text, file == manual)
                groups[text].append((file == manual, values, source))
            except (KeyError, TypeError, ValueError) as exc:
                issues.append({"来源": source, "原句": text, "原因": str(exc)})
    if not groups and not issues:
        raise ValueError("未找到标注记录，请检查数据目录")
    for text, candidates in groups.items():
        best = [r for r in candidates if r[0]] or candidates
        if len({r[1] for r in candidates}) > 1:
            conflict = len({r[1] for r in best}) > 1
            issues.append({"来源": [r[2] for r in candidates], "原句": text,
                           "原因": "同优先级冲突，整句暂缓" if conflict else "存在不同标注，采用人工版"})
            if conflict:
                continue
        output.append(export(len(output) + 1, text, best[0][1], best[0][2]))
    for name, data in [("待复核.json", issues), ("标注结果.json", output)]:
        (root / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"保留 {len(output)} 句，复核清单 {len(issues)} 项")
    if not output:
        raise ValueError("没有可导出的有效记录")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--目录", default="示例数据")
    convert(BASE / parser.parse_args().目录)
