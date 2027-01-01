"""调用上一步的核验规则，检查类别和数据划分。只读，不改写标注。"""
import argparse
import json
from pathlib import Path
import runpy

BASE = Path(__file__).resolve().parent
PREV = BASE.parent / "02_数据标注工作流"
DATA = BASE / "本地数据/标注结果.json"
EXAMPLE = PREV / "示例数据/标注结果.json"
CONFIG = json.loads((BASE / "模型配置.json").read_text(encoding="utf-8"))


def inspect(path):
    audit = runpy.run_path(str(PREV / "03_数据质量核验.py"))
    labels = CONFIG["实体类别"]
    if len(labels) != 30 or set(labels) != audit["LABELS"]:
        raise ValueError("模型配置与标注规范的类别不一致")
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    report = audit["check"](rows)
    print(f"{len(rows)} 条记录，{report['实体']} 处实体，覆盖 {len(report['类别分布'])} 类")
    if report["重复原句行号"] or report["标注问题"]:
        raise ValueError("有重复或标注错误，请先用 02 工作流的质量核验脚本定位")
    if len(rows) < 6:
        print("仅检查格式，样本不足以划分训练、验证和测试集")
        return
    split = audit["split_report"](rows)
    print("训练、验证、测试条数", split["训练验证测试条数"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--示例", action="store_true")
    args = parser.parse_args()
    inspect(EXAMPLE if args.示例 else DATA)
