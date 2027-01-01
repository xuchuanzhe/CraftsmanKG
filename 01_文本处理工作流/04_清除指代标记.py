"""核对每个标记的位置，确认无损后用人名替换标记。"""
import os
import re
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE / os.getenv("CRAFT_DATA_DIR", "示例数据") / "处理结果"
MARKER = re.compile(r"\[([他她])→([^\[\]→\r\n]+)\]")
FRAGMENT = re.compile(r"\[[他她]\s*→|[他她]→[^\n\[]*?\]|→[^\[\]\n]*\]")


def clean_markers(text, source):
    restored = MARKER.sub(r"\1", text)
    # 有锚点的文件在步骤 03 中分句，无锚点的文件保留原排版。
    split_source = "\n".join(
        s.strip() for s in re.split(r"(?<=[。！？\n])", source) if s.strip()
    )
    if restored not in (source, split_source):
        raise ValueError("还原代词后与清洗原文不一致，请重新运行步骤 03")
    result = MARKER.sub(r"\2", text)
    if FRAGMENT.search(result):
        raise ValueError("存在疑似残缺标记，请检查原文和步骤 03 的输出")
    return result


def main(root):
    inputs = root / "指代消解后txt"
    sources = root / "清洗后txt"
    target = root / "最终文本"
    files = sorted(inputs.glob("*.txt"))
    names = {f.name for f in files}
    if not files or names != {f.name for f in sources.glob("*.txt")}:
        raise ValueError("清洗与消解文件列表为空或不一致")
    if {f.name for f in target.glob("*.txt")} - names:
        raise ValueError("最终文本中存在其他批次文件，请使用独立的数据目录")
    batch = {}
    count = 0
    for file in files:
        text = file.read_text(encoding="utf-8-sig")
        source = (sources / file.name).read_text(encoding="utf-8-sig")
        try:
            batch[file.name] = clean_markers(text, source)
        except ValueError as exc:
            raise ValueError(f"{file.name} 复核失败，{exc}") from exc
        count += len(MARKER.findall(text))

    target.mkdir(parents=True, exist_ok=True)
    for name, result in batch.items():
        (target / name).write_text(result, encoding="utf-8")
    print(f"通过 {len(files)} 份，替换 {count} 处，标记残留 0 处。输出到 {target}")


if __name__ == "__main__":
    main(ROOT)
