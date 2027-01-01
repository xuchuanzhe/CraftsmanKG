"""BERT+BiLSTM+CRF 训练实现。通过上级目录的 02_训练模型.py 运行。"""
from pathlib import Path
import json
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    AutoTokenizer,
    AutoModel,
    get_linear_schedule_with_warmup,
)
from sklearn.model_selection import train_test_split
from seqeval.metrics import precision_score, recall_score, f1_score
from TorchCRF import CRF
import random
from collections import Counter
from datetime import datetime

# ==================== 配置区 ====================
ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "模型配置.json").read_text(encoding="utf-8"))
NAME = "BERT+BiLSTM+CRF"
TRAIN_DATA_PATH = ROOT / "本地数据/标注结果.json"
BASE_MODEL = CONFIG["模型"][NAME]["base"]
OUTPUT_DIR = str(ROOT / "运行结果" / NAME)

# BiLSTM超参数
BILSTM_HIDDEN = 256       # BiLSTM 单向隐藏维度（双向=512）
BILSTM_LAYERS = 1         # BiLSTM 层数
BILSTM_DROPOUT = 0.1      # BiLSTM 输出的 Dropout

# 30类实体体系（2026-05-13 最终版）
# 学历/学位/学业背景 合并为"教育背景"
# 已从数据中删除：传播主题、视频传媒报道、文字传媒报道、会议论坛
ENTITY_TYPES = CONFIG["实体类别"]

# 总计：30类实体，61标签（含O）

LABELS = ["O"]
for e in ENTITY_TYPES:
    LABELS.append(f"B-{e}")
    LABELS.append(f"I-{e}")

LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for i, l in enumerate(LABELS)}
NUM_LABELS = len(LABELS)

MAX_LEN = 128
BATCH_SIZE = 8
EPOCHS = 20
LEARNING_RATE = 2e-5
BERT_LR = 1e-5
BILSTM_LR = 1e-4
CRF_LR = 1e-4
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
class BertBiLSTMCRF(nn.Module):
    """
    BERT + BiLSTM + CRF

    架构：
        input_ids/attention_mask
              ↓
        BERT编码 → last_hidden_state (batch, seq_len, 768)
              ↓
        BiLSTM → (batch, seq_len, bilstm_hidden*2)  # 双向拼接
              ↓
        Dropout
              ↓
        线性分类器 → (batch, seq_len, num_labels)
              ↓
        CRF → Viterbi解码

    注意：
        - BERT全程freeze？不，这里全参数训练（和BERT+CRF保持一致）
        - BiLSTM默认1层、双向256维，复杂度适中，不至于过拟合
    """
    def __init__(self, model_name, num_labels, bilstm_hidden=256,
                 bilstm_layers=1, bilstm_dropout=0.1):
        super().__init__()
        self.num_labels = num_labels
        self.bilstm_hidden = bilstm_hidden

        # BERT编码器
        self.bert = AutoModel.from_pretrained(model_name)
        bert_hidden = self.bert.config.hidden_size  # 768 for bert-base-chinese

        # BiLSTM层
        # batch_first=True: 输入/输出 shape = (batch, seq, feature)
        self.bilstm = nn.LSTM(
            input_size=bert_hidden,
            hidden_size=bilstm_hidden,
            num_layers=bilstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=bilstm_dropout if bilstm_layers > 1 else 0
        )

        # 输出投影：BiLSTM双向拼接后维度翻倍
        self.output_proj = nn.Linear(bilstm_hidden * 2, bert_hidden)

        self.dropout = nn.Dropout(bilstm_dropout)
        self.classifier = nn.Linear(bert_hidden, num_labels)
        self.crf = CRF(num_tags=num_labels, batch_first=True)

    def forward(self, input_ids, attention_mask, labels=None):
        # BERT编码
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        bert_hidden = outputs.last_hidden_state  # (batch, seq_len, 768)

        # BiLSTM序列建模
        lstm_out, _ = self.bilstm(bert_hidden)  # (batch, seq_len, 512)
        lstm_out = self.output_proj(lstm_out)     # (batch, seq_len, 768) 投影回原维度
        lstm_out = self.dropout(lstm_out)

        # 分类
        emissions = self.classifier(lstm_out)     # (batch, seq_len, num_labels)

        # CRF mask：排除[CLS]和[SEP]位置
        mask = attention_mask.bool()
        # TorchCRF要求mask[:, 0] = True（[CLS]位置），我们已在数据对齐时设为O，没问题

        if labels is not None:
            # TorchCRF.forward() 返回 log-likelihood（负值），取负得 NLL（正值）
            loss = -self.crf(emissions, labels, mask=mask)
            return loss.mean()
        else:
            preds = self.crf.decode(emissions, mask=mask)
            return preds

# ==================== 数据加载（CRF版，与BERT_CRF一致）====================
def align_labels_with_tokens_crf(text, entities, tokenizer, max_len, label2id):
    """
    CRF版本标签对齐：
    - [CLS]（position 0）→ O
    - [SEP] → O
    - padding → O（被mask屏蔽）
    - 满足 TorchCRF mask[:, 0] = True 约束
    """
    if len(text) > max_len * 4:
        text = text[:max_len * 4]

    encoding = tokenizer(
        text,
        max_length=max_len,
        padding="max_length",
        truncation=True,
        return_offsets_mapping=True,
        return_tensors="pt"
    )

    input_ids = encoding["input_ids"].squeeze(0)
    attention_mask = encoding["attention_mask"].squeeze(0)
    offsets = encoding["offset_mapping"].squeeze(0).tolist()

    labels = torch.full((max_len,), 0, dtype=torch.long)  # 默认 O

    for ent in entities:
        b_label = f"B-{ent['type']}"
        i_label = f"I-{ent['type']}"
        if b_label not in label2id:
            continue
        b_label_id = label2id[b_label]
        i_label_id = label2id[i_label]
        first_token = True
        for idx, (off_start, off_end) in enumerate(offsets):
            if idx == 0:
                continue  # [CLS]
            if off_start == off_end == 0:
                continue  # [SEP] / padding
            if off_start >= ent["start"] and off_end <= ent["end"]:
                if first_token:
                    labels[idx] = b_label_id
                    first_token = False
                else:
                    labels[idx] = i_label_id

    # [CLS] = O
    labels[0] = 0
    # [SEP] = O（最后一个attention_mask=1的位置）
    sep_pos = attention_mask.nonzero(as_tuple=True)[0][-1].item()
    labels[sep_pos] = 0

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }

def load_labelstudio_data(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    samples = []
    for item in data:
        text = item["data"].get("text", "")
        entities = []
        for ann in item.get("annotations", []):
            for result in ann.get("result", []):
                value = result.get("value", {})
                start = value.get("start", 0)
                end = value.get("end", 0)
                labels = value.get("labels", [])
                ent_text = value.get("text", "")
                if labels and ent_text:
                    for label in labels:
                        entities.append({
                            "start": start,
                            "end": end,
                            "text": ent_text,
                            "type": label
                        })
        samples.append({"text": text, "entities": entities})
    return samples

class NERDataset(Dataset):
    def __init__(self, samples, tokenizer, max_len, label2id):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.label2id = label2id

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        result = align_labels_with_tokens_crf(
            sample["text"],
            sample["entities"],
            self.tokenizer,
            self.max_len,
            self.label2id
        )
        return result

def collate_fn(batch):
    return {
        "input_ids": torch.stack([item["input_ids"] for item in batch]),
        "attention_mask": torch.stack([item["attention_mask"] for item in batch]),
        "labels": torch.stack([item["labels"] for item in batch])
    }

# ==================== 评估 ====================
def decode_and_evaluate(model, dataloader, id2label, device):
    """
    正确的 NER 评估函数（学术界标准 entity-level micro F1）
    
    使用 seqeval.metrics：
      - 传入完整的 BIO 标签序列（包含 "O" 标签）
      - seqeval 会自动解析 B-/I- 标签，按实体 span 计算 TP/FP/FN
      - f1_score() 默认返回 micro F1（所有实体类别汇总后计算）
    
    返回：
      {"precision": micro_P, "recall": micro_R, "f1": micro_F1}
    """
    model.eval()
    all_preds = []   # List[List[str]]，每个样本的完整预测标签序列
    all_labels = []   # List[List[str]]，每个样本的完整真实标签序列

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            pred_sequences = model.forward(input_ids, attention_mask, labels=None)

            batch_size = input_ids.size(0)
            for i in range(batch_size):
                seq_len = attention_mask[i].sum().item()
                # 只取有效长度内的标签（不包含 padding）
                # 注意：不跳过 [CLS]/[SEP]，因为 align_labels_with_tokens_crf 
                # 已经把 [CLS] 和最后一个有效位标记为 "O"
                pred_labels = [id2label[pred_sequences[i][j]] for j in range(seq_len)]
                true_labels = [id2label[labels[i][j].item()] for j in range(seq_len)]
                all_preds.append(pred_labels)
                all_labels.append(true_labels)

    if not all_preds:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    # seqeval 的 f1_score 默认计算 micro F1（学术界标准）
    precision = precision_score(all_labels, all_preds)
    recall = recall_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)

    return {"precision": precision, "recall": recall, "f1": f1}

def analyze_per_class(model, dataloader, id2label, device):
    model.eval()
    tp_counter = Counter()
    fp_counter = Counter()
    fn_counter = Counter()

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            pred_sequences = model.forward(input_ids, attention_mask, labels=None)

            mask = attention_mask.bool()
            for i in range(len(pred_sequences)):
                valid_indices = mask[i].nonzero(as_tuple=True)[0].tolist()
                for j_idx, j in enumerate(valid_indices):
                    if j == valid_indices[0] or j == valid_indices[-1]:
                        continue
                    pred_label = id2label[pred_sequences[i][j_idx]]
                    true_label = id2label[labels[i][j].item()]
                    if true_label == "O":
                        continue
                    entity_type = true_label.split("-", 1)[-1]
                    if pred_label == true_label:
                        tp_counter[entity_type] += 1
                    else:
                        fp_counter[pred_label.split("-", 1)[-1]] += 1
                        fn_counter[entity_type] += 1

    return tp_counter, fp_counter, fn_counter

def print_per_class_analysis(tp, fp, fn):
    all_types = sorted(set(tp.keys()) | set(fp.keys()) | set(fn.keys()))
    logging.info(f"\n{'类别':<18} {'TP':>6} {'FP':>6} {'FN':>6} {'P':>8} {'R':>8} {'F1':>8}")
    logging.info("-" * 70)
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
        logging.info(f"{entity_type:<18} {t:>6} {f:>6} {n:>6} {p:>8.3f} {r:>8.3f} {f1_val:>8.3f}")
    logging.info("-" * 70)
    logging.info("问题最大的类别（F1最低的5个）:")
    for entity_type, t, f, n, p, r, f1_val in results[:5]:
        if t + f > 0 and t + n > 0:
            issue = "Precision过低" if p < r else "Recall过低" if r < p else ""
            logging.info(f"  - {entity_type}: F1={f1_val:.3f} {issue}")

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
    log.info("BERT+BiLSTM+CRF NER 训练")
    log.info(f"基座: {BASE_MODEL}")
    log.info(f"BiLSTM: hidden={BILSTM_HIDDEN}, layers={BILSTM_LAYERS}, dropout={BILSTM_DROPOUT}")
    log.info(f"实体类别: {len(ENTITY_TYPES)} 类")
    log.info(f"标签总数: {NUM_LABELS}（含O）")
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

    # 2. 加载模型
    log.info(f"\n[2/7] 加载模型: {BASE_MODEL} + BiLSTM({BILSTM_HIDDEN}x2, {BILSTM_LAYERS}层)...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = BertBiLSTMCRF(
        BASE_MODEL, NUM_LABELS,
        bilstm_hidden=BILSTM_HIDDEN,
        bilstm_layers=BILSTM_LAYERS,
        bilstm_dropout=BILSTM_DROPOUT
    )
    model.to(DEVICE)

    # 参数量统计
    bert_params = sum(p.numel() for p in model.bert.parameters())
    bilstm_params = sum(p.numel() for p in model.bilstm.parameters())
    other_params = sum(p.numel() for p in model.output_proj.parameters()) + \
                   sum(p.numel() for p in model.classifier.parameters()) + \
                   sum(p.numel() for p in model.crf.parameters())
    total_params = bert_params + bilstm_params + other_params
    log.info(f"  BERT参数量: {bert_params / 1e6:.1f}M")
    log.info(f"  BiLSTM参数量: {bilstm_params / 1e3:.1f}K")
    log.info(f"  分类器+CRF参数量: {other_params / 1e3:.1f}K")
    log.info(f"  总参数量: {total_params / 1e6:.1f}M")
    log.info(f"  （对比 BERT+CRF: ~102.3M）")

    # 3. 创建数据集
    log.info("\n[3/7] 创建数据集...")
    train_dataset = NERDataset(train_samples, tokenizer, MAX_LEN, LABEL2ID)
    val_dataset = NERDataset(val_samples, tokenizer, MAX_LEN, LABEL2ID)
    test_dataset = NERDataset(test_samples, tokenizer, MAX_LEN, LABEL2ID)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                             collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE,
                            collate_fn=collate_fn, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE,
                            collate_fn=collate_fn, num_workers=0)

    # 4. 优化器（三组学习率）
    log.info("\n[4/7] 设置优化器...")
    optimizer = AdamW([
        {"params": model.bert.parameters(),       "lr": BERT_LR},
        {"params": model.bilstm.parameters(),      "lr": BILSTM_LR},
        {"params": model.output_proj.parameters(), "lr": BILSTM_LR},
        {"params": model.classifier.parameters(),  "lr": CRF_LR},
        {"params": model.crf.parameters(),         "lr": CRF_LR},
    ], weight_decay=WEIGHT_DECAY)

    total_steps = len(train_loader) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    log.info(f"  BERT学习率: {BERT_LR}")
    log.info(f"  BiLSTM/投影层学习率: {BILSTM_LR}")
    log.info(f"  分类器/CRF学习率: {CRF_LR}")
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
            labels = batch["labels"].to(DEVICE)

            optimizer.zero_grad()
            loss = model(input_ids, attention_mask, labels)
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
        val_metrics = decode_and_evaluate(model, val_loader, ID2LABEL, DEVICE)
        log.info(f"\n验证集评估:")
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
                "model_type": "BERT_BiLSTM_CRF",
                "base_model": BASE_MODEL,
                "bilstm_hidden": BILSTM_HIDDEN,
                "bilstm_layers": BILSTM_LAYERS,
                "bilstm_dropout": BILSTM_DROPOUT,
                "entity_types_count": len(ENTITY_TYPES),
                "num_labels": NUM_LABELS,
                "bert_lr": BERT_LR,
                "bilstm_lr": BILSTM_LR,
                "task_lr": CRF_LR,
                "batch_size": BATCH_SIZE,
                "epochs": EPOCHS,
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
    test_metrics = decode_and_evaluate(model, test_loader, ID2LABEL, DEVICE)
    log.info(f"\n测试集评估结果:")
    log.info(f"  Precision: {test_metrics['precision']:.4f}")
    log.info(f"  Recall:    {test_metrics['recall']:.4f}")
    log.info(f"  F1 Score:  {test_metrics['f1']:.4f}")

    tp, fp, fn = analyze_per_class(model, test_loader, ID2LABEL, DEVICE)
    print_per_class_analysis(tp, fp, fn)

    # 7. 保存最终结果
    final_results = {
        "model_type": "BERT_BiLSTM_CRF",
        "base_model": BASE_MODEL,
        "bilstm_hidden": BILSTM_HIDDEN,
        "bilstm_layers": BILSTM_LAYERS,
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
