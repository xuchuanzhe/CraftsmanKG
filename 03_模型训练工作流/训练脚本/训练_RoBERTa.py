"""RoBERTa 训练实现。通过上级目录的 02_训练模型.py 运行。"""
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
    AutoModelForTokenClassification,
    get_linear_schedule_with_warmup,
)
from sklearn.model_selection import train_test_split
from seqeval.metrics import precision_score, recall_score, f1_score
from collections import Counter
from datetime import datetime

# ==================== 配置区 ====================
ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "模型配置.json").read_text(encoding="utf-8"))
NAME = "RoBERTa"
TRAIN_DATA_PATH = ROOT / "本地数据/标注结果.json"
BASE_MODEL = CONFIG["模型"][NAME]["base"]
OUTPUT_DIR = str(ROOT / "运行结果" / NAME)

ENTITY_TYPES = CONFIG["实体类别"]

# BIO标签
LABELS = ["O"]
for entity in ENTITY_TYPES:
    LABELS.append(f"B-{entity}")
    LABELS.append(f"I-{entity}")

LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for i, label in enumerate(LABELS)}
NUM_LABELS = len(LABELS)

# 训练超参数
MAX_LEN = 128
BATCH_SIZE = 16
EPOCHS = 20
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
PATIENCE = 6
VAL_RATIO = 0.15
TEST_RATIO = 0.05

# Focal Loss
FOCAL_GAMMA = 2.5
USE_CLASS_WEIGHT = True

# 设备 & 随机种子
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ==================== Focal Loss ====================
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None, ignore_index=-100):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.ignore_index = ignore_index

    def forward(self, logits, targets):
        mask = (targets != self.ignore_index)
        active_logits = logits[mask]
        active_targets = targets[mask]

        if active_targets.numel() == 0:
            return logits.sum() * 0

        probs = torch.softmax(active_logits, dim=-1)
        target_probs = probs.gather(1, active_targets.unsqueeze(1)).squeeze(1)
        focal_weight = (1 - target_probs) ** self.gamma

        if self.alpha is not None:
            alpha_t = self.alpha[active_targets]
            focal_weight = alpha_t * focal_weight

        loss = -focal_weight * torch.log(target_probs + 1e-8)
        return loss.mean()

# ==================== 数据加载 ====================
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

def align_labels_with_tokens(text, entities, tokenizer, max_len, label2id):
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

    labels = torch.full((max_len,), -100, dtype=torch.long)

    for ent in entities:
        b_label = f"B-{ent['type']}"
        i_label = f"I-{ent['type']}"
        if b_label not in label2id:
            continue

        b_label_id = label2id[b_label]
        i_label_id = label2id[i_label]
        first_token = True

        for idx, (off_start, off_end) in enumerate(offsets):
            if off_start == off_end == 0:
                continue
            if off_start >= ent["start"] and off_end <= ent["end"]:
                if first_token:
                    labels[idx] = b_label_id
                    first_token = False
                else:
                    labels[idx] = i_label_id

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
        result = align_labels_with_tokens(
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
    model.eval()
    all_preds = []
    all_labels = []
    total_loss = 0

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits

            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
            total_loss += loss.item()

            preds = torch.argmax(logits, dim=-1)
            mask = (labels != -100)

            for i in range(len(preds)):
                valid_indices = mask[i].nonzero(as_tuple=True)[0]
                seq_preds = [id2label[preds[i][j].item()] for j in valid_indices.tolist()]
                seq_labels = [id2label[labels[i][j].item()] for j in valid_indices]
                all_preds.append(seq_preds)
                all_labels.append(seq_labels)

    precision = precision_score(all_labels, all_preds)
    recall = recall_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    avg_loss = total_loss / len(dataloader)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "loss": avg_loss
    }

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

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=-1)
            mask = (labels != -100)

            for i in range(len(preds)):
                for j in range(len(preds[i])):
                    if not mask[i][j]:
                        continue
                    pred_label = id2label[preds[i][j].item()]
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

    print("\n" + "=" * 70)
    print(f"{'类别':<18} {'TP':>6} {'FP':>6} {'FN':>6} {'P':>8} {'R':>8} {'F1':>8}")
    print("-" * 70)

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
        print(f"{entity_type:<18} {t:>6} {f:>6} {n:>6} {p:>8.3f} {r:>8.3f} {f1_val:>8.3f}")

    print("=" * 70)
    print("问题最大的类别（F1最低的5个）:")
    for entity_type, t, f, n, p, r, f1_val in results[:5]:
        if t + f > 0 and t + n > 0:
            issue = "Precision过低" if p < r else "Recall过低" if r < p else ""
            print(f"  - {entity_type}: F1={f1_val:.3f} {issue}")

# ==================== 主训练 ====================
def train():
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(OUTPUT_DIR, f"training_log_{ts}.txt")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 重定向print到文件
    import sys
    original_stdout = sys.stdout

    class Tee:
        def __init__(self, filepath):
            self.file = open(filepath, "w", encoding="utf-8")

        def write(self, msg):
            self.file.write(msg)
            self.file.flush()
            original_stdout.write(msg)
            original_stdout.flush()

        def flush(self):
            self.file.flush()
            original_stdout.flush()

        def isatty(self):
            return False

    sys.stdout = Tee(log_path)

    print("=" * 60)
    print("RoBERTa NER 训练")
    print(f"基座: {BASE_MODEL}")
    print(f"实体类别: {len(ENTITY_TYPES)} 类")
    print(f"标签总数: {NUM_LABELS}（含O）")
    print(f"设备: {DEVICE}")
    print(f"输出目录: {OUTPUT_DIR}")
    print("=" * 60)

    # 1. 加载数据
    print("\n[1/7] 加载数据...")
    samples = load_labelstudio_data(TRAIN_DATA_PATH)
    print(f"  样本总数: {len(samples)}")

    train_samples, temp_samples = train_test_split(
        samples, test_size=VAL_RATIO + TEST_RATIO, random_state=SEED
    )
    val_samples, test_samples = train_test_split(
        temp_samples,
        test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
        random_state=SEED
    )
    print(f"  训练集: {len(train_samples)} | 验证集: {len(val_samples)} | 测试集: {len(test_samples)}")

    # 2. 加载模型
    print(f"\n[2/7] 加载基座: {BASE_MODEL}...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForTokenClassification.from_pretrained(
        BASE_MODEL,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    model.to(DEVICE)
    print(f"  参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

    # 3. 创建数据集
    print("\n[3/7] 创建数据集...")
    train_dataset = NERDataset(train_samples, tokenizer, MAX_LEN, LABEL2ID)
    val_dataset = NERDataset(val_samples, tokenizer, MAX_LEN, LABEL2ID)
    test_dataset = NERDataset(test_samples, tokenizer, MAX_LEN, LABEL2ID)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                             collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE,
                            collate_fn=collate_fn, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE,
                            collate_fn=collate_fn, num_workers=0)

    # 4. 计算/加载类别权重
    print("\n[4/7] 计算类别权重...")
    weight_path = os.path.join(OUTPUT_DIR, "class_weights.json")

    if os.path.exists(weight_path):
        print(f"  发现已有权重文件，加载...")
        with open(weight_path, "r", encoding="utf-8") as f:
            saved = json.load(f)
            class_weights = torch.tensor(saved["weights"], dtype=torch.float32).to(DEVICE)
        print(f"  权重来源: {saved.get('note', '已保存权重')}")
    else:
        label_counts = Counter()
        for sample in train_samples:
            for ent in sample["entities"]:
                if ent["type"] in ENTITY_TYPES:
                    label_counts[ent["type"]] += 1

        class_weights = []
        o_weight = 0.5
        for label in LABELS:
            if label == "O":
                class_weights.append(o_weight)
            else:
                count = label_counts.get(label.lstrip("BI-"), 1)
                weight = (sum(label_counts.values()) / count) ** 0.5
                class_weights.append(min(weight, 3.0))

        class_weights = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)

        weight_data = {
            "labels": LABELS,
            "weights": class_weights.cpu().tolist(),
            "o_weight": o_weight,
            "note": "由训练集样本统计生成，同批次实验统一使用"
        }
        with open(weight_path, "w", encoding="utf-8") as f:
            json.dump(weight_data, f, ensure_ascii=False, indent=2)
        print(f"  权重已保存至: {weight_path}")

    print(f"  O标签权重: {class_weights[0]:.4f}, 其他权重范围: {class_weights[1:].min():.4f}-{class_weights[1:].max():.4f}")

    # 5. 优化器和调度器
    print("\n[5/7] 设置优化器和调度器...")
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    total_steps = len(train_loader) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    print(f"  总步数: {total_steps}, 预热步数: {warmup_steps}")

    # 6. 训练循环
    print(f"\n[6/7] 开始训练...")
    print("=" * 60)

    best_f1 = -1.0
    best_epoch = 0
    patience_counter = 0

    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0
        step_count = 0

        print(f"\n{'=' * 60}")
        print(f"Epoch {epoch + 1}/{EPOCHS}")
        print(f"{'=' * 60}")

        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            optimizer.zero_grad()

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = nn.CrossEntropyLoss(ignore_index=-100)(
                outputs.logits.view(-1, NUM_LABELS), labels.view(-1)
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()
            step_count += 1

            if (batch_idx + 1) % 20 == 0:
                print(f"  Step {batch_idx + 1}, Loss: {epoch_loss / step_count:.4f}")

        avg_loss = epoch_loss / step_count
        print(f"\nEpoch {epoch + 1} 平均损失: {avg_loss:.4f}")

        # 验证
        val_metrics = decode_and_evaluate(model, val_loader, ID2LABEL, DEVICE)
        print(f"\n验证集评估:")
        print(f"  Precision: {val_metrics['precision']:.4f}")
        print(f"  Recall:    {val_metrics['recall']:.4f}")
        print(f"  F1 Score:  {val_metrics['f1']:.4f}")

        if val_metrics['f1'] > best_f1:
            best_f1 = val_metrics['f1']
            best_epoch = epoch + 1
            patience_counter = 0

            model.save_pretrained(OUTPUT_DIR)
            tokenizer.save_pretrained(OUTPUT_DIR)

            config = {
                "base_model": BASE_MODEL,
                "entity_types_count": len(ENTITY_TYPES),
                "num_labels": NUM_LABELS,
                "learning_rate": LEARNING_RATE,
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

            print(f"  ✓ 保存最佳模型，F1 = {best_f1:.4f} (Epoch {best_epoch})")
        else:
            patience_counter += 1
            print(f"  未提升 ({patience_counter}/{PATIENCE})")
            if patience_counter >= PATIENCE:
                print(f"\n早停触发（连续{PATIENCE}轮未提升），训练结束")
                break

    # 7. 测试集评估
    print(f"\n{'=' * 60}")
    print(f"[7/7] 测试集评估（加载最佳模型）")
    print(f"{'=' * 60}")

    model = AutoModelForTokenClassification.from_pretrained(OUTPUT_DIR).to(DEVICE)
    test_metrics = decode_and_evaluate(model, test_loader, ID2LABEL, DEVICE)
    print(f"\n测试集评估结果:")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall:    {test_metrics['recall']:.4f}")
    print(f"  F1 Score:  {test_metrics['f1']:.4f}")

    tp, fp, fn = analyze_per_class(model, test_loader, ID2LABEL, DEVICE)
    print_per_class_analysis(tp, fp, fn)

    # 保存最终结果
    final_results = {
        "model_type": "RoBERTa_NER",
        "base_model": BASE_MODEL,
        "best_val_f1": round(best_f1, 4),
        "best_epoch": best_epoch,
        "test_precision": round(test_metrics['precision'], 4),
        "test_recall": round(test_metrics['recall'], 4),
        "test_f1": round(test_metrics['f1'], 4),
        "timestamp": ts
    }
    with open(os.path.join(OUTPUT_DIR, "final_results.json"), "w", encoding="utf-8") as f:
        json.dump(final_results, f, ensure_ascii=False, indent=2)

    print(f"\n{'=' * 60}")
    print("训练完成！")
    print(f"  最佳验证F1: {best_f1:.4f}（Epoch {best_epoch}）")
    print(f"  测试集F1:   {test_metrics['f1']:.4f}")
    print(f"  模型已保存到: {OUTPUT_DIR}")
    print(f"  训练日志: {log_path}")
    print(f"{'=' * 60}")

    sys.stdout = original_stdout
    print(f"\n[训练完成] 最佳F1={best_f1:.4f}，日志已保存至: {log_path}")
