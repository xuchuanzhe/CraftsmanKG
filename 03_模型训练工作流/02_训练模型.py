"""默认只检查配置。用 --检查编码 验证分词和标签，用 --训练 启动单个模型。"""
import argparse
from pathlib import Path
import runpy

BASE = Path(__file__).resolve().parent
PREP = runpy.run_path(str(BASE / "01_检查训练数据.py"))
CONFIG = PREP["CONFIG"]


def main():
    models = CONFIG["模型"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--模型", choices=list(models))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--检查编码", action="store_true")
    mode.add_argument("--训练", action="store_true")
    args = parser.parse_args()
    if args.训练 and not args.模型:
        parser.error("请用 --模型 指定一个模型")
    if args.训练:
        PREP["inspect"](PREP["DATA"])
        target = BASE / "运行结果" / args.模型
        if target.exists() and any(target.iterdir()):
            parser.error("该模型已有运行结果，请先归档，避免覆盖")
    for name in [args.模型] if args.模型 else models:
        path = BASE / "训练脚本" / f"训练_{name}.py"
        if not args.训练 and not args.检查编码:
            compile(path.read_text(encoding="utf-8"), str(path), "exec")
            print(name, models[name]["base"])
            continue
        module = runpy.run_path(str(path))
        labels = CONFIG["实体类别"]
        span = models[name]["arch"] == "w2ner"
        expected = ["O"] + (labels if span else [tag + x for x in labels for tag in ("B-", "I-")])
        if module["LABELS"] != expected or module["NAME"] != name:
            raise ValueError(f"{name} 标签顺序或模型名称不匹配")
        if args.训练:
            module["train"]()
            return
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(module["BASE_MODEL"])
        rows = module["load_labelstudio_data"](PREP["EXAMPLE"])
        dataset = (module["W2NERDataset"](rows, tok, module["MAX_LEN"]) if span
                   else module["NERDataset"](rows, tok, module["MAX_LEN"], module["LABEL2ID"]))
        for idx in range(len(dataset)):
            dataset[idx]
        print(f"{name} 编码完成，{len(dataset)} 句，{len(expected)} 个标签")


if __name__ == "__main__":
    main()
