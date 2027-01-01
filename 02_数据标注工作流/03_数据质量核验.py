"""只读检查标注内容。可选按旧实验参数复核训练集与测试集重合。"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

BASE = Path(__file__).resolve().parent
RULES = (BASE / "实体标注规范.md").read_text(encoding="utf-8")
LABELS = set(re.findall(r"^- \*\*(.+?)\*\*：", RULES, re.M))


def check(rows):
    if len(LABELS) != 30 or not isinstance(rows, list) or not rows:
        raise ValueError("请检查类别表和输入记录")
    groups = defaultdict(list)
    counts = Counter()
    errors = []
    negatives = 0
    for i, row in enumerate(rows, 1):
        try:
            text = row["data"]["text"]
            if not isinstance(text, str) or not text.strip():
                raise ValueError("空文本")
            groups[text].append(i)
            ann, = row["annotations"]
            results = ann["result"]
            if not isinstance(results, list):
                raise ValueError("缺少标注数组")
            negatives += int(not results)
            intervals = []
            for entry in results:
                value = entry["value"]
                label, = value["labels"]
                a, b = value["start"], value["end"]
                if label not in LABELS:
                    errors.append([i, "非法类别", label])
                counts[label] += 1
                if (type(a) is not int or type(b) is not int or not 0 <= a < b <= len(text)
                        or text[a:b] != value["text"]):
                    errors.append([i, "位置与原文不符", a, b])
                else:
                    intervals.append((a, b))
            intervals.sort()
            if any(x[1] > y[0] for x, y in zip(intervals, intervals[1:])):
                errors.append([i, "重复或重叠区间"])
        except (TypeError, KeyError, ValueError) as exc:
            errors.append([i, str(exc)])
    return {"记录": len(rows), "不同原句": len(groups), "实体": sum(counts.values()),
            "无实体句": negatives, "类别分布": dict(sorted(counts.items())),
            "重复原句行号": [ids for ids in groups.values() if len(ids) > 1],
            "标注问题": errors}


def split_report(rows):
    from sklearn.model_selection import train_test_split
    train, tmp = train_test_split(range(len(rows)), test_size=0.2, random_state=42)
    val, test = train_test_split(tmp, test_size=0.25, random_state=42)
    def overlap(left, right):
        seen = {rows[i]["data"]["text"] for i in left}
        return sorted(i + 1 for i in right if rows[i]["data"]["text"] in seen)
    return {"训练验证测试条数": list(map(len, (train, val, test))),
            "与训练同文的验证行号": overlap(train, val),
            "与训练同文的测试行号": overlap(train, test),
            "与验证同文的测试行号": overlap(val, test)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--目录", default="示例数据")
    parser.add_argument("--输入", help="相对脚本目录的 Label Studio JSON")
    parser.add_argument("--复核划分", action="store_true", help="需安装 scikit-learn")
    args = parser.parse_args()
    root = BASE / args.目录
    source = BASE / args.输入 if args.输入 else root / "标注结果.json"
    report = root / "核验报告.json"
    if source.resolve() == report.resolve():
        parser.error("报告不能覆盖输入文件")
    rows = json.loads(source.read_text(encoding="utf-8-sig"))
    data = check(rows)
    if args.复核划分:
        data["划分复核"] = split_report(rows)
        print("与训练同文的测试记录", len(data["划分复核"]["与训练同文的测试行号"]))
    root.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(rows)} 条，{data['不同原句']} 个不同原句，{data['实体']} 处实体，"
          f"{len(data['标注问题'])} 项标注问题。报告见 {report}")
    if data["重复原句行号"] or data["标注问题"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
