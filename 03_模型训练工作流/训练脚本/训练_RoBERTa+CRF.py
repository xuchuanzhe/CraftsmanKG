"""RoBERTa+CRF 训练实现。通过上级目录的 02_训练模型.py 运行。"""
from pathlib import Path
import json
import logging
import os
import random
import sys
from collections import Counter
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from seqeval.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from TorchCRF import CRF

# ==================== 配置区 ====================
ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "模型配置.json").read_text(encoding="utf-8"))
NAME = "RoBERTa+CRF"
TRAIN_DATA_PATH = ROOT / "本地数据/标注结果.json"
BASE_MODEL = CONFIG["模型"][NAME]["base"]
OUTPUT_DIR = str(ROOT / "运行结果" / NAME)

# 实体类别（30类，2026-05-13最终版，与BERT_BiLSTM_CRF完全一致）
# 已删除4类：传播主题、视频传媒报道、文字传媒报道、会议论坛
ENTITY_TYPES = CONFIG["实体类别"]

# BIO标签（30类×2 + O = 61标签）
# 构建顺序与BERT_BiLSTM_CRF完全一致：["O"] + [B-X, I-X交替]
LABELS = ["O"]
for e in ENTITY_TYPES:
    LABELS.append(f"B-{e}")
    LABELS.append(f"I-{e}")

LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for i, l in enumerate(LABELS)}
NUM_LABELS = len(LABELS)  # 61

# 超参数
MAX_LEN = 128
BATCH_SIZE = 16
EPOCHS = 20
ROBERTA_LR = 1e-5   # 主干精细微调
CLASSIFIER_LR = 5e-4  # 分类头较快收敛
CRF_LR = 1e-3        # CRF转移矩阵需要更大学习率
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
PATIENCE = 6
VAL_RATIO = 0.15
TEST_RATIO = 0.05

# 随机种子（与其他模型保持SEED=42，保证数据划分完全一致，结果可比）
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ==================== 模型定义 ====================
class RoBERTaCRF(nn.Module):
    """
    RoBERTa + CRF NER 模型

    架构：
        input_ids / attention_mask
                ↓
        RoBERTa编码 → last_hidden_state (batch, seq_len, 768)
                ↓
        Dropout (0.1)
                ↓
        Linear(768 → num_labels)  → emissions (batch, seq_len, num_labels)
                ↓
        CRF（训练时计算负对数似然，推理时Viterbi解码）

    不需要BiLSTM：RoBERTa的WWM预训练+动态masking已提供充分的序列上下文表征。
    CRF的价值在于建模B-/I-标签间的合法转移约束，提升实体边界一致性。
    """
    def __init__(self, model_name: str, num_labels: int, dropout: float = 0.1):
        super().__init__()
        self.num_labels = num_labels

        # RoBERTa编码器
        self.roberta = AutoModel.from_pretrained(model_name)
        hidden_size = self.roberta.config.hidden_size  # 768

        # 分类头（直接接CRF，不经过BiLSTM）
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

        # CRF层（TorchCRF）
        # batch_first=True：输入shape为 (batch, seq_len, num_labels)
        self.crf = CRF(num_tags=num_labels, batch_first=True)

    def forward(self, input_ids, attention_mask, labels=None):
        """
        训练阶段（labels不为None）：返回CRF负对数似然loss
        推理阶段（labels为None）：返回Viterbi解码序列 List[List[int]]
        """
        # RoBERTa编码
        outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = outputs.last_hidden_state  # (batch, seq_len, 768)

        # 分类头
        sequence_output = self.dropout(sequence_output)
        emissions = self.classifier(sequence_output)  # (batch, seq_len, num_labels)

        # CRF mask（只对attention_mask=1的位置计算CRF）
        # TorchCRF要求：mask[:, 0]必须全为True（第一个token，即[CLS]）
        mask = attention_mask.bool()

        if labels is not None:
            # 训练：计算CRF负对数似然，返回标量loss
            # TorchCRF的forward()返回batch中每条序列的log-likelihood（shape: batch,）
            # 取负后求均值得到batch平均NLL loss
            loss = -self.crf(emissions, labels, mask=mask)
            return loss.mean()
        else:
            # 推理：Viterbi解码，返回List[List[int]]
            pred_sequences = self.crf.decode(emissions, mask=mask)
            return pred_sequences


# ==================== 数据加载 ====================
def load_labelstudio_data(file_path: str):
    """
    加载Label Studio JSON格式标注数据
    返回：List[{"text": str, "entities": List[{"start", "end", "text", "type"}]}]
    """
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
                labels_list = value.get("labels", [])
                ent_text = value.get("text", "")
                if labels_list and ent_text:
                    for label in labels_list:
                        entities.append({
                            "start": start,
                            "end": end,
                            "text": ent_text,
                            "type": label
                        })
        samples.append({"text": text, "entities": entities})
    return samples


def align_labels_crf(text: str, entities: list, tokenizer, max_len: int, label2id: dict):
    """
    CRF版标签对齐（全O填充，不使用-100）

    规则：
    - 所有位置默认为O（label_id=0）
    - [CLS]（position 0）→ O
    - [SEP]（最后一个attention_mask=1的位置）→ O
    - padding → O（被CRF mask屏蔽，不参与loss计算，但值必须合法）
    - 满足TorchCRF要求：mask[:, 0] = True

    注意：当实体的type不在LABEL2ID中时（如已删除的4类），跳过该实体。
    """
    # 防止超长文本导致tokenizer报错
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

    # 初始化全O（值=0）
    labels = torch.zeros(max_len, dtype=torch.long)

    for ent in entities:
        b_label = f"B-{ent['type']}"
        i_label = f"I-{ent['type']}"
        if b_label not in label2id:
            # 跳过已删除的实体类型（传播主题、会议论坛等）
            continue

        b_id = label2id[b_label]
        i_id = label2id[i_label]
        first_token = True

        for idx, (off_start, off_end) in enumerate(offsets):
            if idx == 0:
                continue  # [CLS] 保持O
            if off_start == 0 and off_end == 0:
                continue  # [SEP] 或 padding
            if off_start >= ent["start"] and off_end <= ent["end"]:
                if first_token:
                    labels[idx] = b_id
                    first_token = False
                else:
                    labels[idx] = i_id

    # 强制确保[CLS]=O和[SEP]=O（即便上面逻辑已经跳过）
    labels[0] = 0
    sep_positions = attention_mask.nonzero(as_tuple=True)[0]
    if len(sep_positions) > 0:
        labels[sep_positions[-1].item()] = 0

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }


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
        return align_labels_crf(
            sample["text"],
            sample["entities"],
            self.tokenizer,
            self.max_len,
            self.label2id
        )


def collate_fn(batch):
    return {
        "input_ids": torch.stack([item["input_ids"] for item in batch]),
        "attention_mask": torch.stack([item["attention_mask"] for item in batch]),
        "labels": torch.stack([item["labels"] for item in batch])
    }


# ==================== 评估（学术界标准 entity-level micro F1）====================
def decode_and_evaluate(model, dataloader, id2label, device):
    """
    正确的NER评估函数：entity-level micro F1（学术界标准）

    实现要点：
    - CRF.decode()返回的是Viterbi最优路径，已保证BIO序列合法性
    - 只取attention_mask=1的token（排除padding），包含[CLS]和[SEP]（标记为O，不影响实体识别）
    - 传给seqeval的是完整字符串标签序列（如["O","B-工匠人物","I-工匠人物","O",...]）
    - seqeval.metrics.f1_score() 按实体span计算TP/FP/FN，不是按token计算
      TP：预测span与真实span完全匹配（起止位置+实体类型均一致）
      FP：预测了不存在的span，或类型预测错误
      FN：漏预测了真实span

    返回：{"precision": float, "recall": float, "f1": float, "loss": float}
    """
    model.eval()
    all_preds = []   # List[List[str]]
    all_true = []    # List[List[str]]
    total_loss = 0.0

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            # 计算CRF loss（用于记录，不反向传播）
            loss = model(input_ids, attention_mask, labels=labels)
            total_loss += loss.item()

            # Viterbi解码
            pred_sequences = model(input_ids, attention_mask, labels=None)

            batch_size = input_ids.size(0)
            for i in range(batch_size):
                # 只取有效长度（attention_mask=1的部分），排除padding
                seq_len = attention_mask[i].sum().item()

                pred_labels = [id2label[pred_sequences[i][j]] for j in range(seq_len)]
                true_labels = [id2label[labels[i][j].item()] for j in range(seq_len)]

                all_preds.append(pred_labels)
                all_true.append(true_labels)

    if not all_preds:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "loss": 0.0}

    # seqeval entity-level micro F1（学术界标准）
    p = precision_score(all_true, all_preds)
    r = recall_score(all_true, all_preds)
    f1 = f1_score(all_true, all_preds)
    avg_loss = total_loss / len(dataloader)

    return {"precision": p, "recall": r, "f1": f1, "loss": avg_loss}


def print_classification_report(model, dataloader, id2label, device, log):
    """
    输出seqeval entity-level逐类P/R/F1报告
    使用seqeval.metrics.classification_report：每类指标均为span-level（精确匹配）
    """
    model.eval()
    all_preds = []
    all_true = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            pred_sequences = model(input_ids, attention_mask, labels=None)

            batch_size = input_ids.size(0)
            for i in range(batch_size):
                seq_len = attention_mask[i].sum().item()
                all_preds.append([id2label[pred_sequences[i][j]] for j in range(seq_len)])
                all_true.append([id2label[labels[i][j].item()] for j in range(seq_len)])

    if not all_preds:
        log.info("  无有效预测，跳过逐类分析")
        return

    report = classification_report(all_true, all_preds, digits=4)
    log.info("\n" + "=" * 70)
    log.info("逐类别评估报告（seqeval entity-level，span精确匹配）")
    log.info("=" * 70)
    log.info(report)
    log.info("=" * 70)


# ==================== 主训练 ====================
def train():
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    log_path = os.path.join(OUTPUT_DIR, f"training_log_{ts}.txt")

    # 日志配置：同时输出到文件和控制台
    class FlushFileHandler(logging.FileHandler):
        def emit(self, record):
            super().emit(record)
            self.flush()

    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[
            FlushFileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(sys.stdout)
        ]
    )
    log = logging.getLogger()

    log.info("=" * 65)
    log.info("RoBERTa+CRF NER 训练")
    log.info(f"基座:       {BASE_MODEL}")
    log.info(f"架构:       RoBERTa → Dropout(0.1) → Linear → CRF")
    log.info(f"实体类别:   {len(ENTITY_TYPES)} 类（30类，2026-05-13最终版）")
    log.info(f"标签总数:   {NUM_LABELS}（含O）")
    log.info(f"设备:       {DEVICE}")
    log.info(f"输出目录:   {OUTPUT_DIR}")
    log.info("=" * 65)

    # ── 1. 加载数据 ──────────────────────────────────────────────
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
    log.info(f"  注：SEED={SEED}，与其他模型数据划分完全一致，结果可直接横向比较")

    # ── 2. 加载模型 ──────────────────────────────────────────────
    log.info(f"\n[2/7] 加载基座: {BASE_MODEL}...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = RoBERTaCRF(BASE_MODEL, NUM_LABELS, dropout=0.1)
    model.to(DEVICE)

    roberta_params = sum(p.numel() for p in model.roberta.parameters())
    classifier_params = sum(p.numel() for p in model.classifier.parameters())
    crf_params = sum(p.numel() for p in model.crf.parameters())
    total_params = roberta_params + classifier_params + crf_params
    log.info(f"  RoBERTa参数量:  {roberta_params / 1e6:.1f}M")
    log.info(f"  分类头参数量:   {classifier_params / 1e3:.1f}K")
    log.info(f"  CRF参数量:      {crf_params}（{NUM_LABELS}×{NUM_LABELS}转移矩阵 + 边界权重）")
    log.info(f"  总参数量:       {total_params / 1e6:.1f}M")

    # ── 3. 创建数据集 ─────────────────────────────────────────────
    log.info("\n[3/7] 创建数据集...")
    train_dataset = NERDataset(train_samples, tokenizer, MAX_LEN, LABEL2ID)
    val_dataset = NERDataset(val_samples, tokenizer, MAX_LEN, LABEL2ID)
    test_dataset = NERDataset(test_samples, tokenizer, MAX_LEN, LABEL2ID)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        collate_fn=collate_fn, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE,
        collate_fn=collate_fn, num_workers=0
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE,
        collate_fn=collate_fn, num_workers=0
    )
    log.info(f"  训练批次数: {len(train_loader)} | 验证批次数: {len(val_loader)} | 测试批次数: {len(test_loader)}")

    # ── 4. 优化器（三组差分学习率）────────────────────────────────
    log.info("\n[4/7] 设置优化器（差分学习率）...")
    optimizer = AdamW(
        [
            {"params": model.roberta.parameters(),    "lr": ROBERTA_LR},
            {"params": model.classifier.parameters(), "lr": CLASSIFIER_LR},
            {"params": model.crf.parameters(),        "lr": CRF_LR},
        ],
        weight_decay=WEIGHT_DECAY
    )

    total_steps = len(train_loader) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    log.info(f"  RoBERTa学习率:  {ROBERTA_LR}")
    log.info(f"  分类头学习率:   {CLASSIFIER_LR}")
    log.info(f"  CRF学习率:      {CRF_LR}")
    log.info(f"  总训练步数:     {total_steps}  预热步数: {warmup_steps}")

    # ── 5. 训练循环 ───────────────────────────────────────────────
    log.info(f"\n[5/7] 开始训练（最多{EPOCHS}轮，early stopping patience={PATIENCE}）...")
    log.info("=" * 65)

    best_f1 = -1.0
    best_epoch = 0
    patience_counter = 0

    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0.0
        step_count = 0

        log.info(f"\n{'─' * 65}")
        log.info(f"Epoch {epoch + 1}/{EPOCHS}")
        log.info(f"{'─' * 65}")

        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            optimizer.zero_grad()
            loss = model(input_ids, attention_mask, labels=labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()
            step_count += 1

            if (batch_idx + 1) % 50 == 0:
                log.info(f"  Step {batch_idx + 1:>4}/{len(train_loader)},  "
                         f"Loss: {epoch_loss / step_count:.4f}")

        avg_loss = epoch_loss / step_count
        log.info(f"\nEpoch {epoch + 1} 平均损失: {avg_loss:.4f}")

        # 验证集评估
        val_metrics = decode_and_evaluate(model, val_loader, ID2LABEL, DEVICE)
        log.info(f"\n[验证集] entity-level micro F1（学术界标准）:")
        log.info(f"  Precision: {val_metrics['precision']:.4f}")
        log.info(f"  Recall:    {val_metrics['recall']:.4f}")
        log.info(f"  F1 Score:  {val_metrics['f1']:.4f}  "
                 f"（loss={val_metrics['loss']:.4f}）")

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            best_epoch = epoch + 1
            patience_counter = 0

            # 保存最佳checkpoint
            # 使用torch.save保存state_dict，加载时需要同架构实例化
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "pytorch_model.bin"))
            tokenizer.save_pretrained(OUTPUT_DIR)

            config = {
                "model_type": "RoBERTa_CRF",
                "base_model": BASE_MODEL,
                "architecture": "RoBERTa → Dropout(0.1) → Linear → CRF",
                "entity_types_count": len(ENTITY_TYPES),
                "num_labels": NUM_LABELS,
                "roberta_lr": ROBERTA_LR,
                "classifier_lr": CLASSIFIER_LR,
                "crf_lr": CRF_LR,
                "batch_size": BATCH_SIZE,
                "max_len": MAX_LEN,
                "epochs": EPOCHS,
                "warmup_ratio": WARMUP_RATIO,
                "weight_decay": WEIGHT_DECAY,
                "best_val_f1": round(best_f1, 4),
                "best_epoch": best_epoch,
                "seed": SEED,
                "timestamp": ts,
            }
            with open(os.path.join(OUTPUT_DIR, "training_config.json"), "w", encoding="utf-8") as f:
                json.dump(config, f, ensure_ascii=False, indent=2)

            log.info(f"  ✓ 保存最佳模型  F1={best_f1:.4f}  (Epoch {best_epoch})")
        else:
            patience_counter += 1
            log.info(f"  F1未提升 ({patience_counter}/{PATIENCE})，当前最佳 F1={best_f1:.4f} (Epoch {best_epoch})")
            if patience_counter >= PATIENCE:
                log.info(f"\n早停触发（连续{PATIENCE}轮未提升），训练结束")
                break

    # ── 6. 测试集评估 ─────────────────────────────────────────────
    log.info(f"\n{'=' * 65}")
    log.info(f"[6/7] 测试集评估（加载最佳Checkpoint: Epoch {best_epoch}）")
    log.info(f"{'=' * 65}")

    # 重新实例化模型并加载最佳权重
    best_model = RoBERTaCRF(BASE_MODEL, NUM_LABELS, dropout=0.1)
    best_model.load_state_dict(
        torch.load(os.path.join(OUTPUT_DIR, "pytorch_model.bin"), map_location=DEVICE)
    )
    best_model.to(DEVICE)

    test_metrics = decode_and_evaluate(best_model, test_loader, ID2LABEL, DEVICE)
    log.info(f"\n[测试集] entity-level micro F1（学术界标准，seqeval span精确匹配）:")
    log.info(f"  Precision:  {test_metrics['precision']:.4f}")
    log.info(f"  Recall:     {test_metrics['recall']:.4f}")
    log.info(f"  F1 Score:   {test_metrics['f1']:.4f}")
    log.info(f"  CRF Loss:   {test_metrics['loss']:.4f}")

    # ── 7. 逐类分析（seqeval span-level）────────────────────────────
    log.info(f"\n[7/7] 逐类别精细分析（seqeval entity-level precision/recall/F1）")
    print_classification_report(best_model, test_loader, ID2LABEL, DEVICE, log)

    # ── 保存最终结果 ──────────────────────────────────────────────
    final_results = {
        "model_type": "RoBERTa_CRF",
        "base_model": BASE_MODEL,
        "architecture": "RoBERTa → Dropout(0.1) → Linear → CRF",
        "best_val_f1": round(best_f1, 4),
        "best_epoch": best_epoch,
        "test_precision": round(test_metrics["precision"], 4),
        "test_recall": round(test_metrics["recall"], 4),
        "test_f1": round(test_metrics["f1"], 4),
        "test_crf_loss": round(test_metrics["loss"], 4),
        "eval_standard": "seqeval entity-level micro F1 (span exact match)",
        "seed": SEED,
        "timestamp": ts,
    }
    result_path = os.path.join(OUTPUT_DIR, f"test_results_{ts}.json")
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(final_results, f, ensure_ascii=False, indent=2)

    log.info(f"\n{'=' * 65}")
    log.info("训练完成！")
    log.info(f"  最佳验证F1:  {best_f1:.4f}  (Epoch {best_epoch})")
    log.info(f"  测试集F1:    {test_metrics['f1']:.4f}  (entity-level micro, seqeval)")
    log.info(f"  模型权重:    {os.path.join(OUTPUT_DIR, 'pytorch_model.bin')}")
    log.info(f"  训练日志:    {log_path}")
    log.info(f"  评测结果:    {result_path}")
    log.info(f"{'=' * 65}")
