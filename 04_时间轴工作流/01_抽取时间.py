"""从已核对的 NER 缓存或 MacBERT+CRF 权重生成每位工匠的时间实体。"""
import argparse
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / os.getenv("TIMELINE_DATA_DIR", "示例数据")
INPUT_DIR = BASE / os.environ["TIMELINE_TEXT_DIR"] if os.getenv("TIMELINE_TEXT_DIR") else DATA / "最终文本"

OUT_DIR = DATA / "文本时间轴json"
NER_CACHE = DATA / "ner_full.json"
TRAIN = BASE.parent / "03_模型训练工作流"
MODEL_DIR = TRAIN / "运行结果/MacBERT+CRF"
CONFIG = json.loads((TRAIN / "模型配置.json").read_text(encoding="utf-8"))
BASE_MODEL = CONFIG["模型"]["MacBERT+CRF"]["base"]
ENTITY_TYPES = CONFIG["实体类别"]
MAX_LEN = 128
BATCH_SIZE = 32
MIN_LINE_LEN = 6
TIME_LABELS = {"时间点", "时间段"}

LABELS = ["O"]
for _e in ENTITY_TYPES:
    LABELS.append(f"B-{_e}")
    LABELS.append(f"I-{_e}")
ID2LABEL = {i: l for i, l in enumerate(LABELS)}
NUM_LABELS = len(LABELS)

YEAR_RE = re.compile(r"(1[6-9]\d{2}|20\d{2})")
AGE_RE = re.compile(r"^\d{1,3}岁$|^[零一二两三四五六七八九十]{1,3}岁$")

# 时长：数量 + 时间单位，可带前后缀
_NUM = r"(?:\d+(?:\.\d+)?|[零一二两三四五六七八九十百千万几数半]+)"
DURATION_RE = re.compile(
    rf"^(?:近|约|超过|长达|足足|前后|整整|历时|大|小)?\s*{_NUM}\s*[个多余几来半]*\s*"
    rf"(?:月|年|天|日|周|星期|小时|分钟|秒|昼夜|夜|工作日|载|春秋|世纪)"
    rf"(?:半|多|来|余|左右|的时间|时间|间|内|里|以来)?$"
)
# 历时型表述：NNNN多年 / NNNN多年前 / NNNN多年历史（历史长度，非个人时间轴）
ELAPSED_RE = re.compile(r"^\d{4}多年(前|历史|来)?$|^\d{4}年(前|历史)$")

# 网页抓取残留的时间戳
TIMESTAMP_RE = re.compile(r"\d{4}-\d{2}-\d{2}\s*\d{2}:\d{2}|\d{4}-\d{2}-\d{2}\d{2}:\d{2}")
# 赛事届次：2022第四届 / 2025第七届
SESSION_RE = re.compile(r"\d{4}第?[零一二三四五六七八九十\d]+届")
# 量纲噪声：时间标签下混入的长度/数量/温度单位
UNIT_NOISE_RE = re.compile(
    r"\d\s*(米|公里|千米|毫米|微米|厘米|分米|纳米|平方米|立方米|克|千克|公斤|吨|"
    r"升|毫升|度|摄氏度|个|人|次|项|台|套|件|倍|%|％|万|亿|元)"
)
RELATIVE_WORDS = (
    "去年", "今年", "明年", "前年", "上个月", "下个月", "本月", "当月",
    "第二年", "第三年", "次年", "同年", "年底", "年初", "月末", "月初",
    "上半年", "下半年", "当时", "此时", "那时", "后来", "此后", "随后",
    "不久", "近期", "近年来", "如今", "目前", "现在", "过去", "未来",
    "当天", "第二天", "次日", "当晚", "几天", "数月", "上世纪", "世纪",
)
# 朝代/历史时期，不属于工匠个人时间轴
DYNASTY_RE = re.compile(r"^(明|清|汉|唐|宋|元|秦|隋|晋|商|周|春秋|战国|近代|现代|当代|民国)")


def classify_time(text: str, label: str):
    """
    把时间实体分为 absolute / relative / duration / age / invalid
    返回 (kind, note)，note 非空表示该判定存疑，供人工核查
    """
    t = text.strip()

    if AGE_RE.match(t):
        return "age", ""

    # ── 噪声：时间戳 / 届次 / 量纲 / 朝代 / 历时 ──
    if TIMESTAMP_RE.search(t):
        return "invalid", "网页时间戳"
    if SESSION_RE.search(t):
        return "invalid", "赛事届次"
    if UNIT_NOISE_RE.search(t) and not re.search(r"年|月|日", t):
        return "invalid", "量纲"
    if DYNASTY_RE.match(t) and not YEAR_RE.search(t):
        return "invalid", "朝代"
    if ELAPSED_RE.match(t):
        return "duration", "历史跨度"

    if re.fullmatch(_NUM + r"(?:年|个月|月|天|周)(?:之)?[前后]", t):
        return "relative", "相对间隔"

    # ── 含4位年份 → 绝对时间 ──
    if YEAR_RE.search(t):
        note = ""
        if re.search(r"\d{4}\s*[～~、,，]\s*\d{4}", t) or re.search(r"\d{4}\s*[-至到]\s*\d{4}", t):
            note = "年份区间"
        elif not re.match(r"^(1[6-9]\d{2}|20\d{2})", t):
            note = "年份不在句首"
        return "absolute", note

    # ── 相对时间 ──
    if any(w in t for w in RELATIVE_WORDS):
        return "relative", ""
    if DURATION_RE.match(t):
        return "duration", ""
    # 纯月日（3月2日）、纯月（3月）归为相对，需推理层补年份
    if re.match(r"^\d{1,2}月(\d{1,2}日)?", t):
        return "relative", "缺年份"
    # "30年来" 这类带助词的长表述
    if re.search(r"(年|月|天|日|周|小时)(来|多|余|间|里|内|后|前)$", t):
        return "duration", ""
    return "relative", "未归类"


def extract_year(text: str):
    m = YEAR_RE.search(text)
    return int(m.group(1)) if m else None


# ═══════════════════════════ 模型 ═══════════════════════════

def load_model(model_dir):
    global torch, DEVICE
    import torch
    import torch.nn as nn
    from transformers import AutoModel, AutoTokenizer
    from TorchCRF import CRF
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class MacBertCRF(nn.Module):
        def __init__(self, model_name, num_labels, dropout=0.1):
            super().__init__()
            self.macbert = AutoModel.from_pretrained(model_name)
            self.dropout = nn.Dropout(dropout)
            self.classifier = nn.Linear(self.macbert.config.hidden_size, num_labels)
            self.crf = CRF(num_tags=num_labels, batch_first=True)

        def forward(self, input_ids, attention_mask):
            outputs = self.macbert(input_ids=input_ids, attention_mask=attention_mask)
            emissions = self.classifier(self.dropout(outputs.last_hidden_state))
            return self.crf.decode(emissions, mask=attention_mask.bool())


    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = MacBertCRF(BASE_MODEL, NUM_LABELS)
    state = torch.load(str(model_dir / "pytorch_model.bin"), map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()
    return model, tokenizer


def decode_batch(texts, model, tokenizer):
    """批量推理，返回每个句子的实体列表"""
    enc = tokenizer(
        texts, max_length=MAX_LEN, padding="max_length", truncation=True,
        return_offsets_mapping=True, return_tensors="pt",
    )
    input_ids = enc["input_ids"].to(DEVICE)
    attention_mask = enc["attention_mask"].to(DEVICE)
    offsets = enc["offset_mapping"]

    with torch.no_grad():
        preds = model(input_ids, attention_mask)

    results = []
    for bi, text in enumerate(texts):
        offs = offsets[bi].tolist()
        mask = attention_mask[bi].bool().tolist()
        pred_ids = preds[bi]

        entities = []
        cur_type = cur_start = cur_end = None
        p = 0
        for pos, (os_, oe_) in enumerate(offs):
            if not mask[pos]:
                continue
            if os_ == 0 and oe_ == 0:
                p += 1
                continue
            label = ID2LABEL[pred_ids[p]]
            p += 1

            if label == "O":
                if cur_type:
                    entities.append({"text": text[cur_start:cur_end], "label": cur_type,
                                     "start": cur_start, "end": cur_end})
                    cur_type = cur_start = cur_end = None
            elif label.startswith("B-"):
                if cur_type:
                    entities.append({"text": text[cur_start:cur_end], "label": cur_type,
                                     "start": cur_start, "end": cur_end})
                cur_type, cur_start, cur_end = label[2:], os_, oe_
            elif label.startswith("I-"):
                if cur_type and label[2:] == cur_type:
                    cur_end = max(cur_end, oe_)
        if cur_type:
            entities.append({"text": text[cur_start:cur_end], "label": cur_type,
                             "start": cur_start, "end": cur_end})
        results.append(entities)
    return results


# ═══════════════════════════ 工匠名归并 ═══════════════════════════
def read_units(input_dir, artisan_map):
    """读入全部句子，保留 source + line_no"""
    units = []
    for f in sorted(os.listdir(input_dir)):
        if not f.endswith(".txt"):
            continue
        art = artisan_map.get(f)
        if not art:
            continue
        with open(input_dir / f, encoding="utf-8-sig") as fh:
            for line_no, line in enumerate(fh, 1):
                s = line.strip()
                if len(s) < MIN_LINE_LEN:
                    continue
                units.append({"artisan": art, "source": f, "line_no": line_no, "sentence": s})
    return units


# ═══════════════════════════ 主流程 ═══════════════════════════

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--推理", action="store_true", help="运行模型并更新本地缓存")
    parser.add_argument("--权重", type=Path, default=MODEL_DIR)
    args = parser.parse_args()
    files = sorted(INPUT_DIR.glob("*.txt"))
    mapping = {}
    for path in files:
        match = re.fullmatch(r"[0-9]{6}([^\d\s]+)", path.stem)
        if not match or match[1] in mapping.values():
            parser.error(f"{path.name} 不符合六位编号和唯一姓名的要求")
        mapping[path.name] = match[1]
    if not mapping:
        parser.error(f"未找到最终文本 {INPUT_DIR}")
    units = read_units(INPUT_DIR, mapping)
    if {u["source"] for u in units} != set(mapping):
        parser.error("存在没有有效原句的文件，请检查每行至少 6 字的要求")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if {f.stem for f in OUT_DIR.glob("*.json")} - set(mapping.values()):
        parser.error("目录中有其他批次结果，请另选数据目录")
    if not args.推理:
        if not NER_CACHE.exists():
            parser.error("没有缓存，请指定 --推理")
        cache = json.loads(NER_CACHE.read_text(encoding="utf-8"))
        if len(cache) != len(units):
            parser.error("缓存与正文条数不符，请重新推理")
        for u, c in zip(units, cache):
            if (c["source"], c["line_no"], c["text"]) != (u["source"], u["line_no"], u["sentence"]):
                parser.error(f"缓存与 {u['source']} 第 {u['line_no']} 行不符，请重新推理")
            for e in c["entities"]:
                if not 0 <= e["start"] < e["end"] <= len(c["text"]) or c["text"][e["start"]:e["end"]] != e["text"]:
                    parser.error("缓存实体位置与原文不一致")
            u["entities"] = c["entities"]
    else:
        if DATA.resolve() == (BASE / "示例数据").resolve():
            parser.error("请指定 TIMELINE_DATA_DIR，避免覆盖示例缓存")
        model, tokenizer = load_model(BASE / args.权重)
        t0 = time.time()
        for i in range(0, len(units), BATCH_SIZE):
            batch = units[i:i + BATCH_SIZE]
            ents = decode_batch([u["sentence"] for u in batch], model, tokenizer)
            for u, e in zip(batch, ents):
                u["entities"] = e
            done = min(i + BATCH_SIZE, len(units))
            if (i // BATCH_SIZE) % 20 == 0 or done == len(units):
                el = time.time() - t0
                print(f"  [{done}/{len(units)}] {done / el:.1f} 句/秒")

        json.dump([{"text": u["sentence"], "source": u["source"], "line_no": u["line_no"],
                    "entities": u["entities"]} for u in units],
                  open(NER_CACHE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"  NER 缓存已写入: {NER_CACHE}")

    # ── 筛时间实体 + 分类 ──
    by_artisan = {name: [] for name in mapping.values()}
    kind_counter = Counter()
    note_counter = Counter()
    unit_id = Counter()

    for u in units:
        times = []
        for e in u["entities"]:
            if e["label"] not in TIME_LABELS:
                continue
            kind, note = classify_time(e["text"], e["label"])
            kind_counter[kind] += 1
            if note:
                note_counter[f"{kind}:{note}"] += 1
            item = {"text": e["text"], "label": e["label"],
                    "start": e["start"], "end": e["end"], "kind": kind}
            if note:
                item["note"] = note
            if kind == "absolute":
                item["year"] = extract_year(e["text"])
            times.append(item)

        if not times:
            continue

        unit_id[u["artisan"]] += 1
        by_artisan[u["artisan"]].append({
            "unit_id": unit_id[u["artisan"]],
            "artisan": u["artisan"],
            "source": u["source"],
            "line_no": u["line_no"],
            "sentence": u["sentence"],
            "times": times,
        })

    # ── 写 JSON ──
    print(f"\n写入 {len(by_artisan)} 个工匠 JSON...")
    for art, us in sorted(by_artisan.items()):
        out = {
            "artisan": art,
            "unit_count": len(us),
            "sources": [f for f, name in mapping.items() if name == art],
            "units": us,
        }
        with open(OUT_DIR / f"{art}.json", "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=1)

    # ── 统计 ──
    total_units = sum(len(v) for v in by_artisan.values())
    print("\n" + "=" * 65)
    print("统计")
    print("=" * 65)
    print(f"含时间实体的句子: {total_units} / {len(units)}")
    print(f"时间实体总数: {sum(kind_counter.values())}")
    print("\nkind 分布:")
    for k, v in kind_counter.most_common():
        print(f"  {k:10s} {v:6d}  ({v / sum(kind_counter.values()) * 100:.1f}%)")

    abs_per_artisan = sorted(
        sum(1 for u in us for t in u["times"] if t["kind"] == "absolute")
        for us in by_artisan.values()
    )
    if abs_per_artisan:
        print(f"\n每工匠绝对时间数: min={abs_per_artisan[0]} "
              f"median={abs_per_artisan[len(abs_per_artisan) // 2]} "
              f"max={abs_per_artisan[-1]}")

    if note_counter:
        print("\n时间分类备注:")
        for k, v in note_counter.most_common():
            print(f"  {k:24s} {v:5d}")

    print(f"\n输出目录: {OUT_DIR}")


if __name__ == "__main__":
    main()
