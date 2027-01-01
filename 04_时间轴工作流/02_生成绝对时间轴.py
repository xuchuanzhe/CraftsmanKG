"""生成绝对时间轴，保留原句和行号。"""
import os
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / os.getenv("TIMELINE_DATA_DIR", "示例数据")
JSON_DIR = DATA / "文本时间轴json"
OUT_MD = DATA / "绝对时间轴.md"

MAX_SENTENCE_LEN = 120     # 原句过长时截断
MIN_YEAR = 1900            # 早于此年份的视为异常
MAX_YEAR = 2030

NOTE_MARK = {
    "年份区间": "区间",
    "年份不在句首": "年份非句首",
}

# ═══════════════════════════ 工具 ═══════════════════════════
def order_key(sources):
    """工匠排序键：按最早来源文件的批次编号，采集表排在对应编号之后"""
    nums = []
    for s in sources:
        m = re.match(r"^(\d{6})", s)
        if m:
            nums.append(m.group(1))
    return (min(nums) if nums else "999999", sources[0])


def clip(s, n=MAX_SENTENCE_LEN):
    return s if len(s) <= n else s[:n] + "…"


# ═══════════════════════════ 主流程 ═══════════════════════════
def main():
    files = sorted(JSON_DIR.glob("*.json"))
    if not files:
        raise SystemExit(f"未找到 JSON：{JSON_DIR}")
        return

    artisans = []
    for p in files:
        d = json.load(open(p, encoding="utf-8"))
        artisans.append(d)
    artisans.sort(key=lambda d: order_key(d["sources"]))

    total_abs = 0
    dropped = 0
    stat_rows = []

    lines = []
    lines.append("# 绝对时间轴\n")
    lines.append("> 仅按年份排列 1900 至 2030 年间的绝对时间。原句中还可能出现家属或机构的经历。")
    lines.append("")
    lines.append("> **标注**：`区间` = 年份区间挂在起始年；`年份非句首` = 年份出现在实体中部，需人工确认。\n")

    # ── 概览表 ──
    lines.append("## 概览\n")
    lines.append("| 工匠 | 来源文件 | 绝对时间数 | 年份跨度 |")
    lines.append("|:---|:---|---:|:---|")

    body = []
    for d in artisans:
        art = d["artisan"]
        by_year = defaultdict(list)

        for u in d["units"]:
            for t in u["times"]:
                if t["kind"] != "absolute":
                    continue
                y = t.get("year")
                if y is None or not (MIN_YEAR <= y <= MAX_YEAR):
                    dropped += 1
                    continue
                by_year[y].append((t, u))
                total_abs += 1

        if not by_year:
            continue

        years = sorted(by_year)
        span = f"{years[0]}–{years[-1]}" if len(years) > 1 else str(years[0])
        stat_rows.append((art, sum(len(v) for v in by_year.values()), years[0], years[-1]))
        lines.append(f"| {art} | {', '.join(d['sources'])} | "
                     f"{sum(len(v) for v in by_year.values())} | {span} |")

        body.append(f"\n## {art}\n")
        body.append(f"来源：{'、'.join(d['sources'])}　｜　"
                    f"绝对时间 {sum(len(v) for v in by_year.values())} 条　｜　年份跨度 {span}\n")
        for y in years:
            body.append(f"### {y}年\n")
            for t, u in by_year[y]:
                mark = NOTE_MARK.get(t.get("note", ""), "")
                tag = f" `{mark}`" if mark else ""
                body.append(f"- **{t['text']}**{tag}　{clip(u['sentence'])}　"
                            f"`{u['source']}:{u['line_no']}`")
            body.append("")

    lines.append("")
    lines.append(f"**合计**：{len(stat_rows)} 位工匠，{total_abs} 条绝对时间"
                 + (f"，{dropped} 条因年份越界被丢弃" if dropped else "") + "。\n")
    lines.append("---\n")

    OUT_MD.write_text("\n".join(lines + body), encoding="utf-8")

    # ── 控制台统计 ──
    print("=" * 65)
    print("绝对时间轴生成完成")
    print("=" * 65)
    print(f"工匠 {len(stat_rows)} 人，绝对时间 {total_abs} 条")
    if dropped:
        print(f"年份越界丢弃 {dropped} 条")
    cnts = sorted((c for _, c, _, _ in stat_rows), reverse=True)
    if cnts:
        print(f"每工匠绝对时间数: min={cnts[-1]} median={cnts[len(cnts) // 2]} max={cnts[0]}")

    print("\n按绝对时间数量排序，最多显示 15 人:")
    for art, c, y0, y1 in sorted(stat_rows, key=lambda x: -x[1])[:15]:
        print(f"  {art:8s} {c:4d} 条  {y0}–{y1}")

    print(f"\n输出: {OUT_MD}")


if __name__ == "__main__":
    main()
