"""同一测试集评估八种模型，并对排除训练同文后的子集补充评分。"""
import json
import sys
import time
import argparse
import logging
from pathlib import Path
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import train_test_split
from seqeval.metrics import precision_score, recall_score, f1_score, classification_report

from TorchCRF import CRF

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("reeval")

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "模型配置.json").read_text(encoding="utf-8"))
TYPES_30 = CONFIG["实体类别"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEED = 42
VAL_RATIO = 0.15
TEST_RATIO = 0.05
MAX_LEN = 128
BATCH_SIZE = 16

# 34 类（旧顺序）—— 已删除的 4 类混在其中
TYPES_34_OLD = [
    "专业", "任务内容", "企业", "会议论坛", "传播主题", "其他人物", "国家级机构",
    "地点", "基层单位", "头衔", "教育背景", "学术成果", "工作室", "工匠人物",
    "技术成果", "技术方向", "技艺技能", "政治荣誉", "教育机构", "文字传媒报道",
    "方法", "时间段", "时间点", "物质资源", "班组", "知识产权", "研究机构",
    "职务", "职称", "荣誉", "视频传媒报道", "评选奖项", "赛事", "项目",
]
DROPPED_4 = {"会议论坛", "传播主题", "文字传媒报道", "视频传媒报道"}

VALID_30 = set(TYPES_30)


def bio_labels(types):
    """['O', 'B-x', 'I-x', ...]"""
    out = ["O"]
    for t in types:
        out.append(f"B-{t}")
        out.append(f"I-{t}")
    return out


# ═══════════════════════════ 模型定义 ═══════════════════════════
class EncoderCRF(nn.Module):
    """BERT/RoBERTa/MacBERT + Linear + CRF"""

    def __init__(self, model_name, num_labels, enc_attr, dropout=0.1):
        super().__init__()
        self.enc_attr = enc_attr
        self.encoder = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.encoder.config.hidden_size, num_labels)
        self.crf = CRF(num_tags=num_labels, batch_first=True)

    def forward(self, input_ids, attention_mask, labels=None):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        emissions = self.classifier(self.dropout(out.last_hidden_state))
        mask = attention_mask.bool()
        if labels is not None:
            return -self.crf(emissions, labels, mask=mask).mean()
        return self.crf.decode(emissions, mask=mask)


class EncoderBiLSTMCRF(nn.Module):
    """BERT + BiLSTM + Linear + CRF"""

    def __init__(self, model_name, num_labels, bilstm_hidden=256, bilstm_layers=1,
                 bilstm_dropout=0.1):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        h = self.bert.config.hidden_size
        self.bilstm = nn.LSTM(h, bilstm_hidden, num_layers=bilstm_layers,
                              batch_first=True, bidirectional=True,
                              dropout=bilstm_dropout if bilstm_layers > 1 else 0)
        self.output_proj = nn.Linear(bilstm_hidden * 2, h)
        self.dropout = nn.Dropout(bilstm_dropout)
        self.classifier = nn.Linear(h, num_labels)
        self.crf = CRF(num_tags=num_labels, batch_first=True)

    def forward(self, input_ids, attention_mask, labels=None):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        lstm_out, _ = self.bilstm(out.last_hidden_state)
        lstm_out = self.dropout(self.output_proj(lstm_out))
        emissions = self.classifier(lstm_out)
        mask = attention_mask.bool()
        if labels is not None:
            return -self.crf(emissions, labels, mask=mask).mean()
        return self.crf.decode(emissions, mask=mask)


class EncoderSoftmax(nn.Module):
    """BERT + Linear + softmax（无 CRF）"""

    def __init__(self, model_name, num_labels, dropout=0.1):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)

    def forward(self, input_ids, attention_mask, labels=None):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return self.classifier(self.dropout(out.last_hidden_state))


class EncoderW2NER(nn.Module):
    """BERT + Biaffine span 分类"""

    def __init__(self, model_name, num_labels, hidden_dropout=0.1):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        h = self.bert.config.hidden_size
        self.start_mlp = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Dropout(hidden_dropout))
        self.end_mlp = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Dropout(hidden_dropout))
        self.W = nn.Parameter(torch.Tensor(num_labels, h, h))
        self.U = nn.Parameter(torch.Tensor(num_labels, h))
        self.V = nn.Parameter(torch.Tensor(num_labels, h))
        self.b = nn.Parameter(torch.Tensor(num_labels))

    def forward(self, input_ids, attention_mask, offsets=None, threshold=0.3, max_span_len=16):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state
        s = self.start_mlp(hidden)
        e = self.end_mlp(hidden)
        # biaffine: s_i^T W_l e_j + U_l^T s_i + V_l^T e_j + b_l
        biaffine = torch.einsum("bih,lhk,bjk->bijl", s, self.W, e)
        logits = biaffine + torch.einsum("bih,lh->bil", s, self.U).unsqueeze(2) \
            + torch.einsum("bjh,lh->bjl", e, self.V).unsqueeze(1) + self.b

        results = []
        for bi in range(input_ids.size(0)):
            valid = int(attention_mask[bi].sum().item())
            off = offsets[bi]
            preds = []
            for st in range(1, valid - 1):
                for en in range(st, min(st + max_span_len, valid)):
                    if en == valid - 1:
                        continue
                    probs = torch.softmax(logits[bi, st, en], dim=-1)
                    mx, lid = probs.max(dim=-1)
                    if lid.item() != 0 and mx.item() > threshold:
                        if st < len(off) and en < len(off):
                            preds.append((st, en, off[st][0], off[en][1], lid.item(), mx.item()))
            preds.sort(key=lambda x: x[5], reverse=True)
            keep, used = [], set()
            for ts, te, cs, ce, lid, p in preds:
                if any(t in used for t in range(ts, te + 1)):
                    continue
                keep.append((cs, ce, lid))
                used.update(range(ts, te + 1))
            results.append(keep)
        return results


# ═══════════════════════════ 数据 ═══════════════════════════
def load_data(data_path):
    """加载并按 SEED=42 复现划分，与所有训练日志一致"""
    data = json.load(open(data_path, encoding="utf-8-sig"))
    samples = []
    for item in data:
        text = item["data"].get("text", "")
        ents = []
        for ann in item.get("annotations", []):
            for r in ann.get("result", []):
                v = r.get("value", {})
                if v.get("labels") and v.get("text"):
                    for lb in v["labels"]:
                        ents.append({"start": v.get("start", 0), "end": v.get("end", 0),
                                     "text": v["text"], "type": lb})
        samples.append({"text": text, "entities": ents})

    import random
    random.seed(SEED)
    np.random.seed(SEED)
    tr, tmp = train_test_split(samples, test_size=VAL_RATIO + TEST_RATIO, random_state=SEED)
    va, te = train_test_split(tmp, test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
                              random_state=SEED)
    return tr, va, te


class NERDataset(Dataset):
    def __init__(self, samples, tokenizer, label2id, max_len=MAX_LEN,
                 span_mode=False, bio2id=None, use_ignore=False):
        self.samples = samples
        self.tok = tokenizer
        self.label2id = label2id
        self.max_len = max_len
        # span_mode：W2NER 的标签空间是 ['O']+类型（无 B-/I-），
        # 不能用 B-{type} 查表，gold 需按字符区间直接生成 BIO 序列。
        # bio2id 由调用方传入，保证与解读 gold 用的 bio_id2label 严格一致。
        self.span_mode = span_mode
        self.bio2id = bio2id or {}
        self.use_ignore = use_ignore

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        text = s["text"]
        if len(text) > self.max_len * 4:
            text = text[: self.max_len * 4]
        enc = self.tok(text, max_length=self.max_len, padding="max_length",
                       truncation=True, return_offsets_mapping=True, return_tensors="pt")
        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)
        offsets = enc["offset_mapping"].squeeze(0).tolist()
        # softmax 模型训练时用 -100 填充（CrossEntropyLoss ignore_index），
        # CRF 模型用 O 填充（TorchCRF 要求标签值合法）。与各自训练口径一致。
        fill = -100 if self.use_ignore else 0
        labels = torch.full((self.max_len,), fill, dtype=torch.long)

        if self.span_mode:
            for ent in s["entities"]:
                if ent["type"] not in VALID_30:
                    continue
                first = True
                for i, (os_, oe_) in enumerate(offsets):
                    if i == 0 or (os_ == 0 and oe_ == 0):
                        continue
                    if os_ >= ent["start"] and oe_ <= ent["end"]:
                        key = f"B-{ent['type']}" if first else f"I-{ent['type']}"
                        labels[i] = self.bio2id.get(key, 0)
                        first = False
        else:
            for ent in s["entities"]:
                b = f"B-{ent['type']}"
                if b not in self.label2id:
                    continue
                first = True
                for i, (os_, oe_) in enumerate(offsets):
                    if i == 0 or (os_ == 0 and oe_ == 0):
                        continue
                    if os_ >= ent["start"] and oe_ <= ent["end"]:
                        labels[i] = self.label2id[b if first else f"I-{ent['type']}"]
                        first = False

        if not self.use_ignore:
            labels[0] = 0
            sep = attention_mask.nonzero(as_tuple=True)[0]
            if len(sep):
                labels[sep[-1].item()] = 0

        return {"input_ids": input_ids, "attention_mask": attention_mask,
                "labels": labels, "offsets": offsets}


def collate(batch):
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "labels": torch.stack([b["labels"] for b in batch]),
        "offsets": [b["offsets"] for b in batch],
    }


# ═══════════════════════════ 推理 ═══════════════════════════
def sanitize(lbl):
    """34 类预测中已删除的 4 类 → 丢弃当 O（主口径）"""
    if lbl == "O":
        return "O"
    t = lbl[2:]
    if t in DROPPED_4:
        return "O"
    return lbl


def run_seq(model, loader, id2label, kind):
    """序列标注模型推理，返回 (pred标签序列, gold标签序列)"""
    model.eval()
    all_p, all_t = [], []
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(DEVICE)
            am = batch["attention_mask"].to(DEVICE)
            gold = batch["labels"]

            if kind == "softmax":
                logits = model(ids, am)
                preds = logits.argmax(-1).cpu().tolist()
            else:
                preds = model(ids, am, labels=None)

            for i in range(ids.size(0)):
                n = int(am[i].sum().item())
                if kind == "softmax":
                    # 对齐官方评估脚本口径：mask=(labels != -100)。
                    # 训练时 padding / [CLS] / [SEP] 的标签均为 -100，
                    # 从不参与监督；softmax 无 CRF 约束，这些位置推理时
                    # 输出任意标签，必须排除，否则产生大量伪实体。
                    keep = [j for j in range(n) if gold[i][j].item() != -100]
                else:
                    # CRF 模型 gold 全为合法标签（含 O），按有效长度取即可
                    keep = list(range(n))
                all_p.append([sanitize(id2label[preds[i][j]]) for j in keep])
                all_t.append([id2label[gold[i][j].item()] for j in keep])
    return all_p, all_t


def run_span(model, loader, id2label, bio_id2label):
    """W2NER 推理：span → 转成字符级 BIO 序列以便与 gold 对齐
    id2label：模型输出用的 ['O']+类型；bio_id2label：gold 用的 BIO 标签表
    """
    model.eval()
    all_p, all_t = [], []
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(DEVICE)
            am = batch["attention_mask"].to(DEVICE)
            gold = batch["labels"]
            spans = model(ids, am, offsets=batch["offsets"])
            for i in range(ids.size(0)):
                n = int(am[i].sum().item())
                offs = batch["offsets"][i]
                # 建 char -> token 索引
                char2tok = {}
                for ti in range(n):
                    cs, ce = offs[ti]
                    if cs == 0 and ce == 0:
                        continue
                    for c in range(cs, ce):
                        char2tok[c] = ti
                pred = ["O"] * n
                for cs, ce, lid in spans[i]:
                    t = id2label[lid]
                    if t in DROPPED_4 or t == "O":
                        continue
                    toks = sorted({char2tok[c] for c in range(cs, ce) if c in char2tok})
                    for k, ti in enumerate(toks):
                        if 0 < ti < n:
                            pred[ti] = f"B-{t}" if k == 0 else f"I-{t}"
                all_p.append(pred)
                all_t.append([bio_id2label[gold[i][j].item()] for j in range(n)])
    return all_p, all_t


def score(all_p, all_t):
    return {
        "precision": round(float(precision_score(all_t, all_p)), 4),
        "recall": round(float(recall_score(all_t, all_p)), 4),
        "f1": round(float(f1_score(all_t, all_p)), 4),
    }


def build_model(spec, num_labels):
    """num_labels 对 W2NER 是 31（O+30类），其余是 BIO 的 61/69"""
    if spec["arch"] == "crf":
        return EncoderCRF(spec["base"], num_labels, "encoder")
    if spec["arch"] == "bilstm":
        return EncoderBiLSTMCRF(spec["base"], num_labels)
    if spec["arch"] == "softmax":
        return EncoderSoftmax(spec["base"], num_labels)
    if spec["arch"] == "w2ner":
        return EncoderW2NER(spec["base"], num_labels)
    raise ValueError(spec["arch"])


def label_space(spec, types):
    """W2NER 用 ['O'] + types，其余用 BIO"""
    return (["O"] + list(types)) if spec["arch"] == "w2ner" else bio_labels(types)


def load_weights(model, ckpt_dir, spec):
    """按权重实际形状校验标签数，避免顺序/数量错配"""
    wpath = ckpt_dir / "pytorch_model.bin"
    if not wpath.exists():
        wpath = ckpt_dir / "model.safetensors"
    if wpath.suffix == ".safetensors":
        from safetensors.torch import load_file
        sd = load_file(str(wpath))
    else:
        sd = torch.load(wpath, map_location="cpu", weights_only=True)

    # 键名适配：各训练脚本的编码器属性名不同
    #   MacBERT→macbert / RoBERTa→roberta / BERT→bert / ERNIE→ernie
    #   softmax 模型用 bert（HF 原生 BertForTokenClassification）
    remap = {}
    if spec["arch"] == "crf":
        # EncoderCRF 统一用 self.encoder，需把各脚本的编码器属性名归一
        for k, v in sd.items():
            nk = k
            for old in ("macbert.", "roberta.", "bert.", "ernie."):
                if k.startswith(old):
                    nk = "encoder." + k[len(old):]
                    break
            remap[nk] = v
    else:
        # bilstm / softmax / w2ner 的编码器属性名都是 self.bert，原样加载
        remap = dict(sd)

    # 旧版 transformers 用 LayerNorm.gamma/beta，当前版本用 weight/bias
    fixed = {}
    for k, v in remap.items():
        nk = k
        if k.endswith(".LayerNorm.gamma"):
            nk = k[: -len(".gamma")] + ".weight"
        elif k.endswith(".LayerNorm.beta"):
            nk = k[: -len(".beta")] + ".bias"
        fixed[nk] = v
    remap = fixed

    head = remap.get("classifier.weight")
    if head is not None and hasattr(model, "classifier") \
            and head.shape[0] != model.classifier.out_features:
        raise RuntimeError(f"分类头形状不符：权重 {head.shape[0]} vs 模型 "
                           f"{model.classifier.out_features}")
    if spec["arch"] == "w2ner":
        w = remap.get("W")
        if w is not None and w.shape[0] != model.W.shape[0]:
            raise RuntimeError(f"W2NER 标签数不符：权重 {w.shape[0]} vs 模型 {model.W.shape[0]}")

    missing, unexpected = model.load_state_dict(remap, strict=False)
    # 排除与任务无关的层：
    #   pooler 是 BertForTokenClassification 用不到的（仅句分类用）
    #   position_ids / num_batches_tracked 是缓冲区
    ignore = ("position_ids", "num_batches_tracked", "pooler.")
    crit = [k for k in missing if not any(t in k for t in ignore)]
    if crit:
        # 缺失关键权重意味着模型在随机初始化下推理，分数无意义，必须报错
        raise RuntimeError(f"关键权重缺失 {len(crit)} 项，判定加载失败: {crit[:5]}")
    return model, len(missing), len(unexpected)



def metrics(pred, gold, indices):
    if not indices:
        return None
    p = [pred[i] for i in indices]
    g = [gold[i] for i in indices]
    report = classification_report(g, p, output_dict=True, zero_division=0)
    return {**score(p, g), "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
            "support": int(report["micro avg"]["support"]), "samples": len(indices)}


def evaluate(spec, folder, types, test, keep, heldout):
    labels = label_space(spec, types)
    tok = AutoTokenizer.from_pretrained(spec["base"])
    model = build_model(spec, len(labels))
    load_weights(model, folder, spec)
    model.to(DEVICE)
    bio = bio_labels(types)
    span = spec["arch"] == "w2ner"
    dataset = NERDataset(test, tok, {l: i for i, l in enumerate(labels)}, span_mode=span,
                         bio2id={l: i for i, l in enumerate(bio)}, use_ignore=spec["arch"] == "softmax")
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate)
    id2label = dict(enumerate(labels))
    if span:
        p, g = run_span(model, loader, id2label, dict(enumerate(bio)))
    else:
        p, g = run_seq(model, loader, id2label, spec["arch"])
    if len(p) != len(test) or len(g) != len(test):
        raise ValueError("预测条数与测试集不一致")
    return {"训练类别": len(types), "全部": metrics(p, g, range(len(test))),
            "排除训练同文": metrics(p, g, keep),
            "排除训练及验证同文": metrics(p, g, heldout)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--模型", nargs="+", choices=list(CONFIG["模型"]))
    parser.add_argument("--历史权重", help="旧训练工作流目录，配合历史数据使用")
    parser.add_argument("--数据", default="本地数据/标注结果.json")
    parser.add_argument("--输出", default="运行结果/统一评估.json")
    args = parser.parse_args()
    train, val, test = load_data(HERE / args.数据)
    seen = {s["text"] for s in train}
    keep = [i for i, s in enumerate(test) if s["text"] not in seen]
    val_seen = {s["text"] for s in val}
    heldout = [i for i in keep if test[i]["text"] not in val_seen]
    results = {}
    path = HERE / args.输出
    if path.resolve() == (HERE / args.数据).resolve():
        parser.error("不要用评估结果覆盖数据")
    path.parent.mkdir(exist_ok=True, parents=True)
    for name in args.模型 or CONFIG["模型"]:
        spec = CONFIG["模型"][name]
        folder = HERE / "运行结果" / name
        types = TYPES_30
        if args.历史权重:
            folder = HERE / args.历史权重 / spec["legacy"]
            if spec["classes"] == 34:
                types = TYPES_34_OLD
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        results[name] = evaluate(spec, folder, types, test, keep, heldout)
        print(name, results[name], flush=True)
        path.write_text(json.dumps({"划分": [len(train), len(val), len(test)],
                                    "种子": SEED, "模型": results},
                                   ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
