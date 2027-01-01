"""BERT+W2NER 训练实现。通过上级目录的 02_训练模型.py 运行。"""
from pathlib import Path
import json
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    AutoTokenizer,
    AutoModel,
    get_linear_schedule_with_warmup,
)
from sklearn.model_selection import train_test_split
import random
from collections import Counter
from datetime import datetime

# ==================== 配置区 ====================
ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "模型配置.json").read_text(encoding="utf-8"))
NAME = "BERT+W2NER"
TRAIN_DATA_PATH = ROOT / "本地数据/标注结果.json"
BASE_MODEL = CONFIG["模型"][NAME]["base"]
OUTPUT_DIR = str(ROOT / "运行结果" / NAME)

# 30类实体体系（2026-05-13 最终版）
# 学历/学位/学业背景 合并为"教育背景"
# 已从数据中删除：传播主题、视频传媒报道、文字传媒报道、会议论坛
ENTITY_TYPES = CONFIG["实体类别"]

# W2NER: 不用BIO，直接用实体类型
LABELS = ["O"] + ENTITY_TYPES  # 31 labels (O + 30 types)
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for i, l in enumerate(LABELS)}
NUM_LABELS = len(LABELS)  # 31

MAX_LEN = 128
MAX_SPAN_LEN = 16          # 最大span长度，超过此长度的span不参与损失计算
BATCH_SIZE = 8             # W2NER显存占用大，batch需缩小
EPOCHS = 20
LEARNING_RATE = 2e-5
BERT_LR = 1e-5
BIAFFINE_LR = 1e-4
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
PATIENCE = 6
VAL_RATIO = 0.15
TEST_RATIO = 0.05

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ==================== 模型定义 ====================
class BertW2NER(nn.Module):
    """
    BERT + 双仿射跨度分类（项目中沿用 W2NER 名称）

    架构：
        input_ids/attention_mask
              ↓
        BERT编码 → last_hidden_state (batch, seq_len, 768)
              ↓
        start_mlp → start_reps (batch, seq_len, 768)
        end_mlp   → end_reps   (batch, seq_len, 768)
              ↓
        Biaffine打分 → span_logits (batch, seq_len, seq_len, num_labels)
              ↓
        解码：对每个 (start, end) 位置对，预测实体类型或O

    注意：
        - W2NER不使用BIO标签，直接对span分类
        - Biaffine能建模span之间的交互（二阶关系）
    """
    def __init__(self, model_name, num_labels, hidden_dropout=0.1):
        super().__init__()
        self.num_labels = num_labels
        self.bert = AutoModel.from_pretrained(model_name)
        hidden_size = self.bert.config.hidden_size  # 768

        # Biaffine Layer: 预测 (start, end, label)
        # start 和 end 各过一个 MLP 得到 d 维表示
        self.start_mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(hidden_dropout)
        )
        self.end_mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(hidden_dropout)
        )

        # Biaffine: s_i^T W_l e_j + U_l^T s_i + V_l^T e_j + b_l
        self.W = nn.Parameter(torch.Tensor(num_labels, hidden_size, hidden_size))
        self.U = nn.Parameter(torch.Tensor(num_labels, hidden_size))
        self.V = nn.Parameter(torch.Tensor(num_labels, hidden_size))
        self.b = nn.Parameter(torch.Tensor(num_labels))

        nn.init.xavier_uniform_(self.W)
        nn.init.xavier_uniform_(self.U)
        nn.init.xavier_uniform_(self.V)
        nn.init.zeros_(self.b)

    def forward(self, input_ids, attention_mask, spans=None):
        """
        spans: List[List[Tuple]] - token-level spans [(start_token, end_token, label_id)]
               用于计算损失（仅在训练时使用）
        """
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state  # [batch, seq_len, hidden_size]

        # Biaffine 预测
        span_logits = self._biaffine(hidden, attention_mask)  # [batch, seq_len, seq_len, num_labels]

        if spans is not None:
            loss = self._compute_loss(span_logits, spans, attention_mask)
            return loss
        else:
            return span_logits

    def _biaffine(self, hidden, attention_mask):
        """
        计算所有 (start, end) 位置对的 biaffine 分数
        hidden: [batch, seq_len, hidden_size]
        返回: [batch, seq_len, seq_len, num_labels]
        """
        # [batch, seq_len, hidden]
        start_reps = self.start_mlp(hidden)
        end_reps = self.end_mlp(hidden)

        # Biaffine: [batch, seq_len, seq_len, num_labels]
        biaffine_part = torch.einsum('bik,lkm,bjm->bijl', start_reps, self.W, end_reps)
        linear_start = torch.einsum('bik,lk->bil', start_reps, self.U)
        linear_end = torch.einsum('bjk,lk->bjl', end_reps, self.V)
        span_logits = biaffine_part + linear_start.unsqueeze(2) + linear_end.unsqueeze(1) + self.b

        return span_logits  # [batch, seq_len, seq_len, num_labels]

    def _compute_loss(self, span_logits, token_spans_list, attention_mask):
        """
        计算 Enhanced Loss:
        - Cross-Entropy: 学习正负样本分类
        - Positive Margin: 正样本的正确logit应比第二名高 POS_MARGIN
        - Negative Margin: 负样本的O-logit应比其他所有类别高 NEG_MARGIN

        span_logits: [batch, seq_len, seq_len, num_labels]
        token_spans_list: List of List of (start_token, end_token, label_id)
        """
        batch_size, seq_len, _, num_labels = span_logits.shape
        total_loss = 0.0
        device = span_logits.device

        # ===== 核心超参数 =====
        POS_MARGIN = 1.5   # 正样本：正确label的logit应比第二名高1.5
        NEG_MARGIN = 2.0   # 负样本：O的logit应比其他类别高2.0
        NEG_POS_RATIO = 5.0  # 负:正 = 5:1

        for b in range(batch_size):
            logits = span_logits[b]  # [seq_len, seq_len, num_labels]
            token_spans = token_spans_list[b]

            if not token_spans:
                # 没有实体，只计算O的损失
                # 随机采样一些负span
                n_neg = 10
                all_cand = [(s, e) for s in range(1, seq_len - 1)
                                    for e in range(s, min(s + MAX_SPAN_LEN, seq_len - 1))]
                if not all_cand:
                    continue
                neg_indices = random.sample(range(len(all_cand)), min(n_neg, len(all_cand)))
                neg_start = torch.tensor([all_cand[i][0] for i in neg_indices], dtype=torch.long, device=device)
                neg_end = torch.tensor([all_cand[i][1] for i in neg_indices], dtype=torch.long, device=device)
                neg_labels = torch.zeros(len(neg_indices), dtype=torch.long, device=device)
                all_logits = logits[neg_start, neg_end]
                ce_loss = F.cross_entropy(all_logits, neg_labels, reduction='mean')
                total_loss += ce_loss
                continue

            # 构建正样本集合
            pos_spans = set((s, e) for s, e, l in token_spans)
            pos_start = torch.tensor([s for s, e, l in token_spans], dtype=torch.long, device=device)
            pos_end = torch.tensor([e for s, e, l in token_spans], dtype=torch.long, device=device)
            pos_labels = torch.tensor([l for s, e, l in token_spans], dtype=torch.long, device=device)

            # ===== 负采样 =====
            all_cand = [(s, e) for s in range(1, seq_len - 1)
                                for e in range(s, min(s + MAX_SPAN_LEN, seq_len - 1))
                                if (s, e) not in pos_spans]
            n_neg = min(int(len(token_spans) * NEG_POS_RATIO), len(all_cand))
            if n_neg == 0:
                n_neg = 1
            neg_indices = random.sample(range(len(all_cand)), max(n_neg, 1)) if all_cand else []
            if neg_indices:
                neg_start = torch.tensor([all_cand[i][0] for i in neg_indices], dtype=torch.long, device=device)
                neg_end = torch.tensor([all_cand[i][1] for i in neg_indices], dtype=torch.long, device=device)
                neg_labels = torch.zeros(n_neg, dtype=torch.long, device=device)  # 负样本label=O
            else:
                neg_start = torch.tensor([], dtype=torch.long, device=device)
                neg_end = torch.tensor([], dtype=torch.long, device=device)
                neg_labels = torch.tensor([], dtype=torch.long, device=device)

            # ===== 合并所有样本 =====
            all_starts = torch.cat([pos_start, neg_start])
            all_ends = torch.cat([pos_end, neg_end])
            all_labels = torch.cat([pos_labels, neg_labels])
            all_logits = logits[all_starts, all_ends]  # [num_total, num_labels]

            # ===== CE Loss =====
            ce_loss = F.cross_entropy(all_logits, all_labels, reduction='mean')

            # ===== Positive Margin Loss =====
            pos_logits_correct = logits[pos_start, pos_end, pos_labels]
            logits_exclude = logits[pos_start, pos_end].clone()
            logits_exclude[torch.arange(len(pos_labels), device=device), pos_labels] = float('-inf')
            pos_logits_wrong_max = logits_exclude.max(dim=1).values
            pos_margin_loss = F.relu(pos_logits_wrong_max + POS_MARGIN - pos_logits_correct).mean()

            # ===== Negative Margin Loss =====
            if len(neg_start) > 0:
                neg_logits_o = logits[neg_start, neg_end, 0]  # [n_neg]
                neg_logits_exclude_o = logits[neg_start, neg_end].clone()
                neg_logits_exclude_o[:, 0] = float('-inf')
                neg_logits_max_other = neg_logits_exclude_o.max(dim=1).values
                neg_margin_loss = F.relu(neg_logits_max_other + NEG_MARGIN - neg_logits_o).mean()
            else:
                neg_margin_loss = torch.tensor(0.0, device=device)

            # ===== 总损失 =====
            loss = ce_loss + 0.5 * pos_margin_loss + 0.5 * neg_margin_loss
            total_loss += loss

        return total_loss / batch_size


# ==================== 数据加载 ====================
def load_labelstudio_data(file_path):
    """加载 LabelStudio 数据，返回 (text, char_spans) 列表"""
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    samples = []
    for item in data:
        text = item["data"].get("text", "")
        char_spans = []  # character-level: (start, end, label_id)
        for ann in item.get("annotations", []):
            for result in ann.get("result", []):
                value = result.get("value", {})
                start = value.get("start", 0)
                end = value.get("end", 0)
                labels = value.get("labels", [])
                ent_text = value.get("text", "")
                if labels and ent_text:
                    label = labels[0]
                    if label in LABEL2ID:
                        char_spans.append((start, end, LABEL2ID[label]))
        samples.append({"text": text, "char_spans": char_spans})
    return samples


class W2NERDataset(Dataset):
    def __init__(self, samples, tokenizer, max_len):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def _char_to_token_spans(self, char_spans, offsets):
        """将 character-level spans 转换为 token-level spans"""
        char_to_first = {}
        char_to_last = {}
        for tok_idx, (off_s, off_e) in enumerate(offsets):
            if off_s == off_e == 0:
                continue
            for c in range(off_s, off_e):
                char_to_first[c] = tok_idx
                char_to_last[c] = tok_idx

        token_spans = []
        for (cs, ce, label_id) in char_spans:
            if cs in char_to_first and (ce - 1) in char_to_last:
                s_tok = char_to_first[cs]
                e_tok = char_to_last[ce - 1]
                # 跳过 [CLS] 和 [SEP]
                if 0 < s_tok <= e_tok < self.max_len - 1:
                    token_spans.append((s_tok, e_tok, label_id))
        return token_spans

    def __getitem__(self, idx):
        sample = self.samples[idx]
        text = sample["text"]
        char_spans = sample["char_spans"]

        if len(text) > self.max_len * 4:
            text = text[:self.max_len * 4]

        encoding = self.tokenizer(
            text,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_offsets_mapping=True,
            return_tensors="pt"
        )

        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)
        offsets = encoding["offset_mapping"].squeeze(0).tolist()

        # dataset 层直接转为 token-level spans，干净传递
        token_spans = self._char_to_token_spans(char_spans, offsets)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_spans": token_spans,
            "text": text,
            "offsets": offsets
        }


def collate_fn(batch):
    return {
        "input_ids": torch.stack([item["input_ids"] for item in batch]),
        "attention_mask": torch.stack([item["attention_mask"] for item in batch]),
        "token_spans": [item["token_spans"] for item in batch],
        "texts": [item["text"] for item in batch],
        "offsets": [item["offsets"] for item in batch]
    }


# ==================== 评估 ====================
def decode_spans(span_logits, attention_mask, offsets, id2label, threshold=0.3, max_span_len=16):
    """
    解码：从 span_logits 中提取实体
    span_logits: [seq_len, seq_len, num_labels]
    返回: List of (start_char, end_char, label)

    使用token级去重叠 + 按概率排序

    2026-05-13 修复：sigmoid → softmax
      训练时使用 cross_entropy（内部 softmax），推理时必须一致使用 softmax，
      否则 sigmoid 独立计算概率导致大量假阳性（Precision 崩溃）。
      softmax 后非O最大概率超过阈值即视为正样本，阈值从0.4调整为0.3
      （softmax 概率天然分散到31类，0.3已经是很高的置信度）。
    """
    seq_len = span_logits.shape[0]
    valid_len = attention_mask.sum().item()

    preds = []
    for start in range(1, valid_len - 1):  # 跳过 [CLS] 和 [SEP]
        for end in range(start, min(start + max_span_len, valid_len)):
            if end == valid_len - 1:
                continue  # 跳过 [SEP]
            scores = span_logits[start, end]  # [num_labels]
            probs = torch.softmax(scores, dim=-1)  # 与训练时的CE保持一致
            # 找非O标签中概率最高的
            max_label = 0
            max_prob = probs[0].item()  # O的概率
            for lid in range(1, len(probs)):
                if probs[lid].item() > max_prob:
                    max_label = lid
                    max_prob = probs[lid].item()

            if max_label != 0 and max_prob > threshold:  # 不是 O
                label = id2label[max_label]
                if start < len(offsets) and end < len(offsets):
                    char_start = offsets[start][0]
                    char_end = offsets[end][1]
                    preds.append((start, end, char_start, char_end, label, max_prob))

    # 按概率排序，去除token级重叠（保留概率最高的）
    preds.sort(key=lambda x: x[5], reverse=True)
    non_overlap = []
    used_tokens = set()
    for (tok_start, tok_end, cs, ce, label, prob) in preds:
        overlap = False
        for t in range(tok_start, tok_end + 1):
            if t in used_tokens:
                overlap = True
                break
        if not overlap:
            non_overlap.append((cs, ce, label))
            for t in range(tok_start, tok_end + 1):
                used_tokens.add(t)

    return non_overlap


def evaluate_w2ner(model, dataloader, id2label, device):
    """
    W2NER 评估：span-level micro P/R/F1（学术界标准）

    评估口径说明：
      - W2NER天然是span级预测，评估也是span级
      - 一个实体被算作TP，当且仅当 (start_char, end_char, label) 三者完全匹配
      - 这是entity-level micro F1，与seqeval计算的口径一致
      - 与BERT+BiLSTM+CRF的评估结果可直接对比
    """
    model.eval()
    all_tp = 0
    all_fp = 0
    all_fn = 0

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_spans_list = batch["token_spans"]
            texts = batch["texts"]
            offsets_list = batch["offsets"]

            span_logits = model(input_ids, attention_mask)

            batch_size = span_logits.shape[0]
            for b in range(batch_size):
                logits = span_logits[b].cpu()
                mask = attention_mask[b].cpu()
                offsets = offsets_list[b]
                token_spans = token_spans_list[b]

                pred_spans = decode_spans(logits, mask, offsets, id2label, threshold=0.3)

                # token-level spans -> 转换回字符位置以便比较
                true_spans = set()
                for (cs, ce, label_id) in token_spans:
                    true_spans.add((offsets[cs][0], offsets[ce][1], id2label[label_id]))

                pred_spans_set = set()
                for (cs, ce, label) in pred_spans:
                    pred_spans_set.add((cs, ce, label))

                # 统计
                for span in pred_spans_set:
                    if span in true_spans:
                        all_tp += 1
                    else:
                        all_fp += 1
                for span in true_spans:
                    if span not in pred_spans_set:
                        all_fn += 1

    precision = all_tp / (all_tp + all_fp) if (all_tp + all_fp) > 0 else 0.0
    recall = all_tp / (all_tp + all_fn) if (all_tp + all_fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {"precision": precision, "recall": recall, "f1": f1}


def analyze_per_class_w2ner(model, dataloader, id2label, device):
    """按类别分析"""
    model.eval()
    tp_counter = Counter()
    fp_counter = Counter()
    fn_counter = Counter()

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_spans_list = batch["token_spans"]
            offsets_list = batch["offsets"]
            texts = batch["texts"]

            span_logits = model(input_ids, attention_mask)

            batch_size = span_logits.shape[0]
            for b in range(batch_size):
                logits = span_logits[b].cpu()
                mask = attention_mask[b].cpu()
                offsets = offsets_list[b]
                token_spans = token_spans_list[b]

                pred_spans = decode_spans(logits, mask, offsets, id2label, threshold=0.3)

                true_spans = [(offsets[cs][0], offsets[ce][1], id2label[l]) for (cs, ce, l) in token_spans]
                pred_spans_set = set([(cs, ce, label) for (cs, ce, label) in pred_spans])
                true_spans_set = set(true_spans)

                for span in pred_spans_set:
                    if span in true_spans_set:
                        tp_counter[span[2]] += 1
                    else:
                        fp_counter[span[2]] += 1
                for span in true_spans_set:
                    if span not in pred_spans_set:
                        fn_counter[span[2]] += 1

    return tp_counter, fp_counter, fn_counter


def print_per_class_analysis(tp, fp, fn, log):
    all_types = sorted(set(tp.keys()) | set(fp.keys()) | set(fn.keys()))
    all_types = [t for t in all_types if t != "O"]
    log.info(f"\n{'类别':<18} {'TP':>6} {'FP':>6} {'FN':>6} {'P':>8} {'R':>8} {'F1':>8}")
    log.info("-" * 70)
    results = []
    for entity_type in all_types:
        t = tp.get(entity_type, 0)
        f = fp.get(entity_type, 0)
        n = fn.get(entity_type, 0)
        p = t / (t + f) if (t + f) > 0 else 0
        r = t / (t + n) if (t + n) > 0 else 0
        f1_val = 2 * p * r / (p + r) if (p + r) > 0 else 0
        results.append((entity_type, t, f, n, p, r, f1_val))
    results.sort(key=lambda x: x[6])
    for entity_type, t, f, n, p, r, f1_val in results:
        log.info(f"{entity_type:<18} {t:>6} {f:>6} {n:>6} {p:>8.3f} {r:>8.3f} {f1_val:>8.3f}")
    log.info("-" * 70)
    log.info("问题最大的类别（F1最低的5个）:")
    for entity_type, t, f, n, p, r, f1_val in results[:5]:
        if t + f > 0 and t + n > 0:
            issue = "Precision过低" if p < r else "Recall过低" if r < p else ""
            log.info(f"  - {entity_type}: F1={f1_val:.3f} {issue}")


# ==================== 主训练 ====================
def train():
    import sys, logging

    class FlushFileHandler(logging.FileHandler):
        def emit(self, record):
            super().emit(record)
            self.flush()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(OUTPUT_DIR, f"training_log_{ts}.txt")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[
            FlushFileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(sys.stdout)
        ]
    )
    log = logging.getLogger()

    log.info("=" * 60)
    log.info("BERT + W2NER NER 训练")
    log.info(f"基座: {BASE_MODEL}")
    log.info(f"解码器: W2NER Biaffine Span Classifier")
    log.info(f"实体类别: {len(ENTITY_TYPES)} 类（不含BIO）")
    log.info(f"标签总数: {NUM_LABELS}（含O）")
    log.info(f"最大span长度: {MAX_SPAN_LEN}")
    log.info(f"设备: {DEVICE}")
    log.info(f"输出目录: {OUTPUT_DIR}")
    log.info("=" * 60)

    # 1. 加载数据
    log.info("\n[1/7] 加载数据...")
    samples = load_labelstudio_data(TRAIN_DATA_PATH)
    log.info(f"  样本总数: {len(samples)}")

    train_samples, temp_samples = train_test_split(
        samples, test_size=VAL_RATIO + TEST_RATIO, random_state=SEED
    )
    val_samples, test_samples = train_test_split(
        temp_samples,
        test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
        random_state=SEED
    )
    log.info(f"  训练集: {len(train_samples)} | 验证集: {len(val_samples)} | 测试集: {len(test_samples)}")

    # 统计正负样本比例
    total_spans = sum(len(s["char_spans"]) for s in samples)
    log.info(f"  平均每样本实体数: {total_spans / len(samples):.1f}")

    # 2. 加载模型
    log.info(f"\n[2/7] 加载基座: {BASE_MODEL}...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = BertW2NER(BASE_MODEL, NUM_LABELS)
    model.to(DEVICE)

    # 参数量统计
    bert_params = sum(p.numel() for p in model.bert.parameters())
    biaffine_params = (sum(p.numel() for p in model.start_mlp.parameters()) +
                       sum(p.numel() for p in model.end_mlp.parameters()) +
                       sum(p.numel() for p in [model.W, model.U, model.V, model.b]))
    total_params = bert_params + biaffine_params
    log.info(f"  BERT参数量: {bert_params / 1e6:.1f}M")
    log.info(f"  Biaffine参数量: {biaffine_params / 1e6:.1f}M")
    log.info(f"  总参数量: {total_params / 1e6:.1f}M")

    # 检查显存
    if torch.cuda.is_available():
        free_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        log.info(f"  GPU显存总量: {free_mem:.1f}GB")

    # 3. 创建数据集
    log.info("\n[3/7] 创建数据集...")
    train_dataset = W2NERDataset(train_samples, tokenizer, MAX_LEN)
    val_dataset = W2NERDataset(val_samples, tokenizer, MAX_LEN)
    test_dataset = W2NERDataset(test_samples, tokenizer, MAX_LEN)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE,
                            collate_fn=collate_fn, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE,
                             collate_fn=collate_fn, num_workers=0)

    # 4. 优化器（两组学习率）
    log.info("\n[4/7] 设置优化器...")
    optimizer = AdamW([
        {"params": model.bert.parameters(), "lr": BERT_LR},
        {"params": model.start_mlp.parameters(), "lr": BIAFFINE_LR},
        {"params": model.end_mlp.parameters(), "lr": BIAFFINE_LR},
        {"params": [model.W, model.U, model.V, model.b], "lr": BIAFFINE_LR}
    ], weight_decay=WEIGHT_DECAY)

    total_steps = len(train_loader) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    log.info(f"  BERT学习率: {BERT_LR}")
    log.info(f"  Biaffine层学习率: {BIAFFINE_LR}")
    log.info(f"  总步数: {total_steps}, 预热步数: {warmup_steps}")

    # 5. 训练循环
    log.info(f"\n[5/7] 开始训练...")
    best_f1 = -1.0
    best_epoch = 0
    patience_counter = 0

    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0
        step_count = 0

        log.info(f"\n{'=' * 60}")
        log.info(f"Epoch {epoch + 1}/{EPOCHS}")
        log.info(f"{'=' * 60}")

        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            token_spans = batch["token_spans"]

            optimizer.zero_grad()
            loss = model(input_ids, attention_mask, token_spans)

            if torch.isnan(loss) or torch.isinf(loss):
                log.info(f"  [警告] Loss 异常: {loss.item():.4f}，跳过此步")
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()
            step_count += 1

            if (batch_idx + 1) % 20 == 0:
                log.info(f"  Step {batch_idx + 1}, Loss: {epoch_loss / step_count:.4f}")

        avg_loss = epoch_loss / step_count
        log.info(f"\nEpoch {epoch + 1} 平均损失: {avg_loss:.4f}")

        # 验证
        val_metrics = evaluate_w2ner(model, val_loader, ID2LABEL, DEVICE)
        log.info(f"\n验证集评估 (span-level micro F1):")
        log.info(f"  Precision: {val_metrics['precision']:.4f}")
        log.info(f"  Recall:    {val_metrics['recall']:.4f}")
        log.info(f"  F1 Score:  {val_metrics['f1']:.4f}")

        if val_metrics['f1'] > best_f1:
            best_f1 = val_metrics['f1']
            best_epoch = epoch + 1
            patience_counter = 0

            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "pytorch_model.bin"))
            tokenizer.save_pretrained(OUTPUT_DIR)

            config = {
                "model_type": "BERT_W2NER",
                "base_model": BASE_MODEL,
                "entity_types_count": len(ENTITY_TYPES),
                "num_labels": NUM_LABELS,
                "max_span_len": MAX_SPAN_LEN,
                "batch_size": BATCH_SIZE,
                "epochs": EPOCHS,
                "bert_lr": BERT_LR,
                "biaffine_lr": BIAFFINE_LR,
                "warmup_ratio": WARMUP_RATIO,
                "weight_decay": WEIGHT_DECAY,
                "best_f1": round(best_f1, 4),
                "best_epoch": best_epoch,
                "timestamp": ts
            }
            with open(os.path.join(OUTPUT_DIR, "training_config.json"), "w", encoding="utf-8") as f:
                json.dump(config, f, ensure_ascii=False, indent=2)

            log.info(f"  ✓ 保存最佳模型，F1 = {best_f1:.4f} (Epoch {best_epoch})")
        else:
            patience_counter += 1
            log.info(f"  未提升 ({patience_counter}/{PATIENCE})")
            if patience_counter >= PATIENCE:
                log.info(f"\n早停触发（连续{PATIENCE}轮未提升），训练结束")
                break

    # 6. 测试集评估
    log.info(f"\n{'=' * 60}")
    log.info(f"[6/7] 测试集评估（加载最佳模型）")
    log.info(f"{'=' * 60}")

    model.load_state_dict(torch.load(os.path.join(OUTPUT_DIR, "pytorch_model.bin")))
    model.to(DEVICE)
    test_metrics = evaluate_w2ner(model, test_loader, ID2LABEL, DEVICE)
    log.info(f"\n测试集评估结果:")
    log.info(f"  Precision: {test_metrics['precision']:.4f}")
    log.info(f"  Recall:    {test_metrics['recall']:.4f}")
    log.info(f"  F1 Score:  {test_metrics['f1']:.4f}")

    tp, fp, fn = analyze_per_class_w2ner(model, test_loader, ID2LABEL, DEVICE)
    print_per_class_analysis(tp, fp, fn, log)

    # 7. 保存最终结果
    final_results = {
        "model_type": "BERT_W2NER",
        "base_model": BASE_MODEL,
        "decoder": "W2NER_Biaffine",
        "best_val_f1": round(best_f1, 4),
        "best_epoch": best_epoch,
        "test_precision": round(test_metrics['precision'], 4),
        "test_recall": round(test_metrics['recall'], 4),
        "test_f1": round(test_metrics['f1'], 4),
        "timestamp": ts
    }
    with open(os.path.join(OUTPUT_DIR, "final_results.json"), "w", encoding="utf-8") as f:
        json.dump(final_results, f, ensure_ascii=False, indent=2)

    log.info(f"\n{'=' * 60}")
    log.info("训练完成！")
    log.info(f"  最佳验证F1: {best_f1:.4f}（Epoch {best_epoch}）")
    log.info(f"  测试集F1:   {test_metrics['f1']:.4f}")
    log.info(f"  模型已保存到: {OUTPUT_DIR}")
    log.info(f"  训练日志: {log_path}")
    log.info(f"{'=' * 60}")

    log.info(f"\n[训练完成] 最佳F1={best_f1:.4f}，日志已保存至: {log_path}")
