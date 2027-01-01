"""默认只预览。显式指定 --请求 后按批次提交，已完成批次可续跑。"""
import argparse
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

BASE = Path(__file__).resolve().parent


def request_batch(prompt, lines, model, key):
    payload = {"model": model, "messages": [
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps(lines, ensure_ascii=False)},
    ]}
    req = Request("https://api.deepseek.com/chat/completions",
                  data=json.dumps(payload, ensure_ascii=False).encode(),
                  headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    with urlopen(req, timeout=180) as response:
        raw = json.load(response)["choices"][0]["message"]["content"].strip()
    if raw.startswith(("```", "~~~")):
        raw = "\n".join(raw.splitlines()[1:-1])
    return json.loads(raw)


def check(rows, lines):
    if not isinstance(rows, list) or len(rows) != len(lines):
        raise ValueError("返回条数与原文不一致")
    for row, line in zip(rows, lines):
        if not isinstance(row, dict) or row.get("text") != line or not isinstance(row.get("entities"), list):
            raise ValueError("原句、顺序或实体数组有误，停止写入本批")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--目录", default="示例数据")
    parser.add_argument("--输入", help="相对脚本目录的 txt 文件或文件夹")
    parser.add_argument("--批量", type=int, default=20)
    parser.add_argument("--模型", default=os.getenv("DEEPSEEK_MODEL"))
    parser.add_argument("--请求", action="store_true")
    args = parser.parse_args()
    root = BASE / args.目录
    source = BASE / args.输入 if args.输入 else root / "待标注文本.txt"
    files = sorted(source.glob("*.txt")) if source.is_dir() else [source]
    lines = [line.strip() for f in files for line in f.read_text(encoding="utf-8-sig").splitlines()
             if line.strip()]
    lines = list(dict.fromkeys(lines))
    if not lines or args.批量 < 1:
        parser.error("需要非空文本和正整数批量")
    print(f"{len(files)} 份文本，去重后 {len(lines)} 句，每批最多 {args.批量} 句")
    if not args.请求:
        print("仅预览，未联网。")
        return
    if root.resolve() == (BASE / "示例数据").resolve():
        parser.error("请用 --目录 本地数据 保存真实批次，避免覆盖公开示例")
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key or not args.模型:
        parser.error("请配置 DEEPSEEK_API_KEY 及 --模型")
    prompt = "\n\n".join((BASE / name).read_text(encoding="utf-8")
                         for name in ("标准提示词.md", "实体标注规范.md"))
    root.mkdir(parents=True, exist_ok=True)
    output = root / "大模型标注.json"
    rows = json.loads(output.read_text(encoding="utf-8-sig")) if output.exists() else []
    check(rows, lines[:len(rows)])
    for i in range(len(rows), len(lines), args.批量):
        batch = lines[i:i + args.批量]
        result = request_batch(prompt, batch, args.模型, key)
        check(result, batch)
        rows.extend(result)
        temp = output.with_suffix(".tmp")
        temp.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(output)
        print(f"已保存 {len(rows)}/{len(lines)} 句")


if __name__ == "__main__":
    main()
