"""按工匠分块抽取事件，合并复核，并从本地原文校验出处。"""
import argparse
import json
import os
import re
from datetime import date
from pathlib import Path
from urllib.request import Request, urlopen

BASE = Path(__file__).resolve().parent
DATA = BASE / os.getenv("TIMELINE_DATA_DIR", "示例数据")
INPUT_DIR = BASE / os.environ["TIMELINE_TEXT_DIR"] if os.getenv("TIMELINE_TEXT_DIR") else DATA / "最终文本"

TIMELINE_JSON_DIR = DATA / "文本时间轴json"
OUT_DIR = DATA / "归一化时间轴"
CHUNK_CHARS = 12000
CONSOLIDATE_BATCH = 45
MIN_LINE_LEN = 6
PROMPT = (BASE / "归一化提示词.md").read_text(encoding="utf-8")
EXTRACT, REVIEW = PROMPT.split("## 第二趟", 1)


def read_sentences(sources):
    """按 source 文件读全部句子，返回 [(文件名, 行号, 句子)]"""
    out = []
    for src in sources:
        if Path(src).name != src:
            raise ValueError("来源需为文件名")
        p = INPUT_DIR / src
        if not p.exists():
            raise FileNotFoundError(p)
        with open(p, encoding="utf-8-sig") as fh:
            for line_no, line in enumerate(fh, 1):
                s = line.strip()
                if len(s) >= MIN_LINE_LEN:
                    out.append((src, line_no, s))
    return out


def read_anchors(artisan_json):
    """从文本时间轴 json 提取 absolute 锚点，按句子聚合"""
    by_sent = {}
    for u in artisan_json["units"]:
        exprs = [t["text"] for t in u["times"] if t["kind"] == "absolute"]
        if not exprs:
            continue
        key = f"{u['source']}:{u['line_no']}"
        by_sent[key] = {
            "exprs": exprs,
            "years": sorted({t["year"] for t in u["times"]
                             if t["kind"] == "absolute" and t.get("year")}),
            "sentence": u["sentence"],
            "source": key,
        }
    return list(by_sent.values())


def global_year_list(anchors):
    """全局锚点年份集合，作为防幻觉的硬约束"""
    years = sorted({y for a in anchors for y in a["years"]})
    return "、".join(str(y) for y in years) if years else "（无）"


def chunk_sentences(sentences, limit=CHUNK_CHARS):
    """按字数分块，保持原文顺序"""
    chunks, cur, size = [], [], 0
    for item in sentences:
        n = len(item[2]) + 24          # 加上行号前缀的估算开销
        if cur and size + n > limit:
            chunks.append(cur)
            cur, size = [], 0
        cur.append(item)
        size += n
    if cur:
        chunks.append(cur)
    return chunks


def format_anchors(anchors, chunk):
    """只列本块出现的锚点，按句子聚合"""
    keys = {f"{src}:{ln}" for src, ln, _ in chunk}
    hit = [a for a in anchors if a["source"] in keys]
    if not hit:
        return "（本段无锚点）"
    return "\n".join(
        f"- {' / '.join(a['exprs'])} ｜ {a['sentence']} ｜ {a['source']}" for a in hit
    )


def format_text(chunk):
    return "\n".join(f"{src}:{ln} | {s}" for src, ln, s in chunk)


def build_user_message(artisan, anchors, chunk, idx, total):
    head = f"工匠：{artisan}"
    if total > 1:
        head += f"\n\n注意：原文分为 {total} 段，本段为第 {idx + 1} 段。" \
                f"请只处理本段出现的时间，跨段重复的事实按同一事件合并。"
    return (f"{head}\n\n"
            f"## 全局锚点年份（硬约束，输出年份只能来自此集合或由此推算）\n\n"
            f"{global_year_list(anchors)}\n\n"
            f"## 本段锚点（NER 识别的绝对时间，需核对归属）\n\n{format_anchors(anchors, chunk)}\n\n"
            f"## 原文（文件名:行号 | 句子）\n\n{format_text(chunk)}\n\n"
            f"请按 System Prompt 的要求输出 JSON。")


# ═══════════════════════════ LLM 调用 ═══════════════════════════
def build_sentence_index(sentences):
    """(文件名, 行号) -> 原句，用于本地回填 evidence"""
    return {(src, ln): sent for src, ln, sent in sentences}


def _bigrams(s):
    s = (s or "").strip()
    return {s[i:i + 2] for i in range(len(s) - 1)} or {s}


def _sim(a, b):
    """事件描述的字符 bigram Jaccard 相似度"""
    A, B = _bigrams(a), _bigrams(b)
    return len(A & B) / len(A | B) if A and B else 0.0


def dedup_exact(events, threshold=0.85):
    """
    本地去重：同 (start, end) 且事件描述相似度 ≥ threshold 视为同一事实。
    第一趟后用 0.85（只去几乎完全重复的），语义合并交给第二趟 LLM。
    """
    merged, order = [], []
    rank = {"anchor": 0, "inferred": 1, "uncertain": 2}
    for e in events:
        hit = None
        for k in order:
            m = merged[k]
            if m.get("start") == e.get("start") and m.get("end") == e.get("end") \
                    and _sim(m.get("event"), e.get("event")) >= threshold:
                hit = k
                break
        if hit is None:
            merged.append(dict(e, source=list(e.get("source") or [])))
            order.append(len(merged) - 1)
            continue
        m = merged[hit]
        for s in (e.get("source") or []):
            if s not in m["source"]:
                m["source"].append(s)
        if rank.get(e.get("basis"), 9) < rank.get(m.get("basis"), 9):
            m["basis"], m["reason"] = e.get("basis"), e.get("reason")
    return [merged[k] for k in order]


class Ctx:
    """单个工匠的上下文"""

    def __init__(self, artisan):
        self.artisan = artisan
        d = json.load(open(TIMELINE_JSON_DIR / f"{artisan}.json", encoding="utf-8"))
        self.sources = d["sources"]
        self.sentences = read_sentences(self.sources)
        self.anchors = read_anchors(d)
        self.chunks = chunk_sentences(self.sentences)
        self.index = build_sentence_index(self.sentences)
        for unit in d["units"]:
            if self.index.get((unit["source"], unit["line_no"])) != unit["sentence"]:
                raise ValueError("锚点与原文不符，请重新运行步骤 01")
        self.events = []
        self.spans = []


def finalize(ctx, events, excluded, spans, pre_consolidate):
    """排序、编号、回填原句、落盘"""
    events.sort(key=lambda e: (e.get("start") is None, e.get("start") or ""))
    for i, e in enumerate(events, 1):
        e["id"] = f"E{i:03d}"
    verify(ctx, events, spans, excluded)

    result = {
        "artisan": ctx.artisan,
        "sources": ctx.sources,
        "sentence_count": len(ctx.sentences),
        "anchor_count": len(ctx.anchors),
        "chunk_count": len(ctx.chunks),
        "pre_consolidate_count": pre_consolidate,
        "event_count": len(events),
        "span_count": len(spans),
        "excluded_count": len(excluded),
        "events": events,
        "spans": spans,
        "excluded": excluded,
    }
    (OUT_DIR / f"{ctx.artisan}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

    basis = {}
    for e in events:
        basis[e.get("basis", "?")] = basis.get(e.get("basis", "?"), 0) + 1
    print(f"[{ctx.artisan}] 完成：事件 {len(events)}（{basis}），"
             f"跨度 {len(spans)}，排除 {len(excluded)}")
    return result



def verify(ctx, events, spans, excluded):
    years = {a["source"]: {str(y) for y in a["years"]} for a in ctx.anchors}
    for item in events + spans + excluded:
        refs = item.get("source") or []
        if isinstance(refs, str):
            refs = [refs]
        refs = list(dict.fromkeys(part.strip() for ref in refs
                                  for part in re.split(r"[,，;；、]", ref) if part.strip()))
        if not refs:
            raise ValueError(f"{ctx.artisan} 缺少出处")
        sentences = []
        for ref in refs:
            file, _, number = ref.rpartition(":")
            if not number.isdigit() or (file, int(number)) not in ctx.index:
                raise ValueError(f"无法回查 {ref}")
            sentences.append(ctx.index[file, int(number)])
        item["source"] = refs
        item["evidence"] = sentences[0]
    for e in events:
        basis = e.get("basis")
        if not e.get("event") or basis not in {"anchor", "inferred", "uncertain"}:
            raise ValueError("事件描述或时间依据无效")
        start, end = e.get("start"), e.get("end")
        if basis == "uncertain":
            if start is not None or end is not None:
                raise ValueError("时间未定的事件不能填写日期")
            e["start"] = e["end"] = None
            continue
        if not start:
            raise ValueError("已定位事件须填写起始时间")
        for value in (start, end):
            if value is None:
                continue
            if not re.fullmatch(r"\d{4}(-\d{2}){0,2}", value):
                raise ValueError(f"日期格式错误 {value}")
            date.fromisoformat(value + {4: "-01-01", 7: "-01", 10: ""}[len(value)])
            if basis == "anchor" and not any(value[:4] in years.get(ref, set()) for ref in e["source"]):
                raise ValueError(f"年份 {value} 没有对应锚点")
        if end and end[:min(len(start), len(end))] < start[:min(len(start), len(end))]:
            raise ValueError("结束时间早于起始时间")
        if basis == "inferred" and not any(ref in years for ref in e["source"]):
            raise ValueError("推算事件需同时引用锚点所在行")
        if basis == "inferred" and not (e.get("reason") or "").strip():
            raise ValueError("推算时间须附推算链")


def request(system, message, model):
    payload = {"model": model, "response_format": {"type": "json_object"},
               "messages": [{"role": "system", "content": system},
                            {"role": "user", "content": message}],
               "max_tokens": 16000, "temperature": 0}
    req = Request("https://api.deepseek.com/chat/completions",
                  data=json.dumps(payload, ensure_ascii=False).encode(),
                  headers={"Content-Type": "application/json",
                           "Authorization": "Bearer " + os.environ["DEEPSEEK_API_KEY"]})
    with urlopen(req, timeout=240) as res:
        choice = json.load(res)["choices"][0]
    if choice.get("finish_reason") != "stop":
        raise ValueError("响应未正常结束，请检查输出限制或缩小分块")
    return json.loads(choice["message"]["content"])


def process(ctx, model):
    def get(tag, system, message):
        name = f"{ctx.artisan}_{tag}.json"
        if model:
            result = request(system, message, model)
            raw = DATA / "模型返回"
            raw.mkdir(exist_ok=True)
            (raw / name).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            result = json.loads((DATA / "示例返回" / name).read_text(encoding="utf-8"))
        for key in (["events"] if tag.startswith("复核") else ["events", "spans", "excluded"]):
            if not isinstance(result.get(key), list):
                raise ValueError(f"{name} 缺少数组 {key}")
        return result

    excluded = []
    for i, chunk in enumerate(ctx.chunks):
        message = build_user_message(ctx.artisan, ctx.anchors, chunk, i, len(ctx.chunks))
        part = get(f"抽取{i+1}", EXTRACT, message)
        verify(ctx, part["events"], part["spans"], part["excluded"])
        ctx.events.extend(part["events"])
        ctx.spans.extend(part["spans"])
        excluded.extend(part["excluded"])
    candidates = dedup_exact(ctx.events)
    candidates.sort(key=lambda e: (e.get("start") is None, e.get("start") or ""))
    reviewed = []
    for i in range(0, len(candidates), CONSOLIDATE_BATCH):
        group = candidates[i:i + CONSOLIDATE_BATCH]
        message = json.dumps({"artisan": ctx.artisan, "events": group}, ensure_ascii=False)
        part = get(f"复核{i // CONSOLIDATE_BATCH + 1}", REVIEW, message)
        if not part["events"]:
            raise ValueError("复核后事件为空，请检查返回内容")
        verify(ctx, part["events"], [], [])
        reviewed.extend(part["events"])
    return finalize(ctx, dedup_exact(reviewed), excluded, ctx.spans, len(candidates))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--工匠", nargs="+")
    parser.add_argument("--请求", action="store_true")
    parser.add_argument("--模型", default=os.getenv("DEEPSEEK_MODEL"))
    parser.add_argument("--续跑", action="store_true")
    args = parser.parse_args()
    demo = DATA.resolve() == (BASE / "示例数据").resolve()
    if args.请求 and (demo or not os.getenv("DEEPSEEK_API_KEY") or not args.模型):
        parser.error("在线处理请使用独立数据目录，并提供密钥和模型名")
    names = sorted(f.stem for f in TIMELINE_JSON_DIR.glob("*.json"))
    if not names or set(args.工匠 or []) - set(names):
        parser.error("找不到相应工匠，请核对步骤 01 的产物")
    expected = {}
    for row in json.loads((DATA / "ner_full.json").read_text(encoding="utf-8")):
        expected.setdefault(row["source"], []).append((row["source"], row["line_no"], row["text"]))
    OUT_DIR.mkdir(exist_ok=True)
    for name in dict.fromkeys(args.工匠 or names):
        if args.续跑 and (OUT_DIR / f"{name}.json").exists():
            continue
        ctx = Ctx(name)
        if ctx.sentences != [line for src in ctx.sources for line in expected[src]]:
            raise ValueError(f"{name} 的原文有变动，请重新运行步骤 01")
        if demo or args.请求:
            process(ctx, args.模型 if args.请求 else None)
        else:
            print(f"{name} 共 {len(ctx.chunks)} 块，仅预览，未联网")


if __name__ == "__main__":
    main()
