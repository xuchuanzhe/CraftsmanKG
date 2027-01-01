"""按六位编号后的完整姓名匹配名单，同时补充性别。"""
import csv
import json
import os
import re
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / os.getenv("CRAFT_DATA_DIR", "示例数据")


def load_roster(csv_path):
    """唯一名单为 UTF-8 制表符分隔文件。缺失性别保留为空。"""
    genders = {}
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f, delimiter="\t")
        if not {"姓名", "性别"}.issubset(rows.fieldnames or []):
            raise ValueError("名单需包含姓名、性别两列，使用制表符分隔")
        for row in rows:
            name = (row["姓名"] or "").strip()
            gender = (row["性别"] or "").strip() or None
            if not name:
                continue
            if gender and genders.get(name) and genders[name] != gender:
                raise ValueError(f"{name} 的性别记录冲突")
            genders[name] = gender or genders.get(name)
    return genders


def build_anchors(input_dir, roster_file, output_file):
    genders = load_roster(roster_file)
    records = []
    used_ids, used_names = set(), set()
    for file in sorted(input_dir.glob("*.txt")):
        match = re.fullmatch(r"([0-9]{6})([^\d\s]+)", file.stem)
        if not match or match[2] not in genders:
            raise ValueError(f"{file.name} 应为六位编号加名单中的完整姓名，请核对")
        code, name = match.groups()
        if code in used_ids or name in used_names:
            raise ValueError(f"{file.name} 的编号或姓名重复，请核对")
        used_ids.add(code)
        used_names.add(name)
        records.append({
            "filename": file.name,
            "anchor": name,
            "gender": genders[name],
            "source": "filename_roster",
        })
    if not records:
        raise ValueError(f"{input_dir} 中没有 txt 文件")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"匹配 {len(records)} 人，已写入 {output_file}")


if __name__ == "__main__":
    root = DATA / "处理结果"
    build_anchors(root / "清洗后txt", DATA / "大国工匠名单.csv", root / "锚点人物.json")
