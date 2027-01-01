"""按工匠渲染时间轴，日期不确定的事件排在末尾。"""
import os
import json
import argparse
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / os.getenv("TIMELINE_DATA_DIR", "示例数据")
NORM_DIR = DATA / "归一化时间轴"
OUT_MD = DATA / "归一化时间轴.md"

MAX_EVIDENCE_LEN = 90
MAX_REASON_LEN = 110

BASIS_MARK = {"anchor": "锚点", "inferred": "推算", "uncertain": "存疑"}


# ═══════════════════════════ 工具 ═══════════════════════════
def clip(s, n):
    s = (s or "").strip()
    return s if len(s) <= n else s[:n] + "…"


def fmt_span(e):
    """把 start / end 渲染成可读的时间区间"""
    s, t = e.get("start"), e.get("end")
    if s is None and t is None:
        return "时间未定"
    if s == t or t is None and e.get("granularity") != "open":
        return str(s)
    if t is None:
        return f"{s} ~ 至今"
    return f"{s} ~ {t}"


def year_of(e):
    """取 start 的年份用于分节"""
    s = e.get("start")
    if not s:
        return None
    return str(s)[:4]


def fmt_sources(e, limit=3):
    srcs = e.get("source") or []
    if not srcs:
        return "（无来源）"
    shown = ", ".join(f"`{s}`" for s in srcs[:limit])
    return shown + (f" 等 {len(srcs)} 处" if len(srcs) > limit else "")


def render_event(e):
    """渲染一条事件"""
    basis = BASIS_MARK.get(e.get("basis"), e.get("basis") or "?")
    head = (f"- **{fmt_span(e)}**　{e.get('event') or '（无描述）'}　"
            f"`{basis}`　{fmt_sources(e)}")

    lines = [head]
    ev = clip(e.get("evidence"), MAX_EVIDENCE_LEN)
    if ev:
        lines.append(f"  - 原句：{ev}")
    reason = clip(e.get("reason"), MAX_REASON_LEN)
    if reason and reason not in ("无", ""):
        label = "推算链" if e.get("basis") == "inferred" else "说明"
        lines.append(f"  - {label}：{reason}")
    return "\n".join(lines)


def render_span_item(e):
    basis = BASIS_MARK.get(e.get("basis"), e.get("basis") or "?")
    if e.get("start") and e.get("end") is None:
        when = f"{e['start']} 起（终点未定）"
    else:
        when = fmt_span(e)
    lines = [f"- **{when}**　{e.get('time_expr') or ''}　`{basis}`　{fmt_sources(e)}"]
    ev = clip(e.get("evidence"), MAX_EVIDENCE_LEN)
    if ev:
        lines.append(f"  - 原句：{ev}")
    reason = clip(e.get("reason"), MAX_REASON_LEN)
    if reason and reason != "无":
        label = "推算链" if e.get("basis") == "inferred" else "说明"
        lines.append(f"  - {label}：{reason}")
    return "\n".join(lines)


# ═══════════════════════════ 主流程 ═══════════════════════════
def main():
    ap = argparse.ArgumentParser(description="渲染归一化时间轴为 Markdown")
    ap.add_argument("--artisan", nargs="*", default=[], help="指定工匠名")
    args = ap.parse_args()

    files = sorted(p for p in NORM_DIR.glob("*.json") if not p.name.startswith("_"))
    if args.artisan:
        files = [p for p in files if p.stem in args.artisan]
    if not files:
        raise SystemExit(f"未找到归一化结果：{NORM_DIR}")
        return

    data = [json.load(open(p, encoding="utf-8")) for p in files]
    data.sort(key=lambda d: d["artisan"])

    lines = []
    lines.append("# 归一化时间轴\n")
    lines.append("> 锚点来自原文，推算需要写明依据。无可靠时间的事件列在末尾。")
    lines.append("")
    # ── 概览 ──
    lines.append("## 概览\n")
    lines.append("| 工匠 | 事件 | 锚点 | 推算 | 存疑 | 时长跨度 | 排除项 | 年份跨度 |")
    lines.append("|:---|---:|---:|---:|---:|---:|---:|:---|")

    body = []
    tot = Counter()
    for d in data:
        events = d.get("events") or []
        spans = d.get("spans") or []
        excluded = d.get("excluded") or []
        basis = Counter(e.get("basis") for e in events)
        tot.update(basis)
        tot["spans"] += len(spans)
        tot["excluded"] += len(excluded)
        tot["events"] += len(events)

        years = [year_of(e) for e in events if year_of(e)]
        span_txt = f"{min(years)}–{max(years)}" if years else "—"

        lines.append(f"| {d['artisan']} | {len(events)} | {basis.get('anchor', 0)} | "
                     f"{basis.get('inferred', 0)} | {basis.get('uncertain', 0)} | "
                     f"{len(spans)} | {len(excluded)} | {span_txt} |")

        # ── 正文 ──
        body.append(f"\n## {d['artisan']}\n")
        body.append(f"来源：{'、'.join(d.get('sources') or [])}　｜　"
                    f"句子 {d.get('sentence_count', '?')} 条　｜　"
                    f"锚点句 {d.get('anchor_count', '?')} 个　｜　"
                    f"分块 {d.get('chunk_count', '?')}　｜　"
                    f"复核前候选 {d.get('pre_consolidate_count', '?')} → 最终 {len(events)}\n")

        by_year = defaultdict(list)
        for e in events:
            by_year[year_of(e)].append(e)

        for y in sorted(k for k in by_year if k):
            body.append(f"### {y} 年\n")
            for e in sorted(by_year[y], key=lambda x: str(x.get("start"))):
                body.append(render_event(e))
            body.append("")

        if None in by_year:
            body.append("### 时间未定\n")
            body.append("原文不足以确定以下事件的日期。\n")
            for e in by_year[None]:
                body.append(render_event(e))
            body.append("")

        if spans:
            body.append("### 时长跨度\n")
            body.append("以下为时长表述归一后的区间，**不作为时间轴节点**：\n")
            for e in spans:
                body.append(render_span_item(e))
            body.append("")

        if excluded:
            body.append("### 排除项\n")
            body.append("以下时间未作为本人的事件收录。\n")
            for e in excluded:
                reason = clip(e.get("reason"), MAX_REASON_LEN)
                body.append(f"- `{e.get('time_expr') or '?'}`　{reason}　{fmt_sources(e)}")
            body.append("")

    lines.append("")
    lines.append(f"**合计**：{len(data)} 位工匠，事件 {tot['events']} 条"
                 f"（锚点 {tot['anchor']} / 推算 {tot['inferred']} / 存疑 {tot['uncertain']}），"
                 f"时长跨度 {tot['spans']} 条，排除项 {tot['excluded']} 条。\n")
    lines.append("---\n")

    if args.artisan:
        output = DATA / "归一化时间轴_选读.md"
    else:
        output = OUT_MD
    output.write_text("\n".join(lines + body), encoding="utf-8")

    print("=" * 65)
    print("归一化时间轴 Markdown 生成完成")
    print("=" * 65)
    print(f"工匠 {len(data)} 位，事件 {tot['events']} 条")
    print(f"  锚点 {tot['anchor']}  推算 {tot['inferred']}  存疑 {tot['uncertain']}")
    print(f"  时长跨度 {tot['spans']}  排除项 {tot['excluded']}")
    print(f"\n输出: {output}")


if __name__ == "__main__":
    main()
