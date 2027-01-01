# -*- coding: utf-8 -*-
"""
指代消解 v1.0
=========================
两阶段代词消解：
  Step1: DeBERTa RexUIE 模型判断"他/她"是否指锚点人物
  Step2: LAC 提取上下文中所有人名，逐一问模型"他/她"是否也可能指这些人，是则跳过

输入：清洗后txt/*.txt + 锚点人物.json（需含 gender 字段）
输出：指代消解后txt/*.txt（格式：[代词→替换名]）

运行环境：paper_nlp
"""

import os
import re
import json
import time
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# ═══ Windows DLL 路径补丁（必须在 import torch 之前） ═══
BASE = Path(__file__).resolve().parent
DATA = BASE / os.getenv("CRAFT_DATA_DIR", "示例数据")
ANCHOR_FILE = DATA / "处理结果/锚点人物.json"
INPUT_DIR = DATA / "处理结果/清洗后txt"
OUTPUT_DIR = DATA / "处理结果/指代消解后txt"
if os.name == "nt":
    dirs = (Path(sys.prefix) / "Lib/site-packages/torch/lib", Path(sys.prefix) / "Library/bin")
    _dll_handles = [os.add_dll_directory(str(d)) for d in dirs if d.is_dir()]

from LAC import LAC

# ═══ 环境补丁 ═══
os.environ['MODELSCOPE_SKIP_INST_DEPENDENCY'] = '1'
try:
    import transformers.utils.import_utils as _iu
    _iu.is_accelerate_available = lambda: True
    _iu.is_torch_available     = lambda: True
except Exception:
    pass

from modelscope.pipelines import pipeline


# ═══ 配置 ═══
PRONOUNS   = ['他', '她']
EXCLUDE    = ['他们', '她们', '它们', '我们', '你们', '大家']

# 固化搭配
ZHI_FIXED  = frozenset([
    '之后', '之前', '之间', '之一', '之余', '之处', '总之', '之类',
    '其次', '尤其', '其它', '其余', '其它', '与其',
    '其实', '其他', '其中', '其间',
])

MODEL_ID = (str(BASE / os.environ["REX_MODEL_DIR"]) if os.getenv("REX_MODEL_DIR")
            else "iic/nlp_deberta_rex-uninlu_chinese-base")
TASK_NAME  = 'rex-uninlu'

# ── Step2 互斥开关 ──
USE_STEP2 = True    # True = 启用互斥扫描
                   # False = 只保留 Step1（快，但可能误替换）

# ── 上下文窗口配置 ──
CTX_BEFORE = 150   # 代词前最多取150字
CTX_AFTER  = 100   # 代词后最多取100字

# ── PER 标签误识别黑名单（LAC 把这些词标记为 PER 但实际非人名）─
PER_FALSE_POSITIVES = frozenset([
    '吉他', '钢琴', '小提琴', '琵琶', '二胡', '古筝', '笛子', '箫',
    '琵琶', '阮', '柳琴', '月琴', '三弦', '马头琴', '冬不拉',
    '萨克斯', '手风琴', '口琴', '竖琴', '架子鼓', '贝斯',
])

# ── 同位语跳过正则 ──
APPOSITIVE_RE = re.compile(r'^(.{0,30}?)(?:他|她)(?:叫|字|名)')

SENT_BREAK = re.compile(r'(?<=[。！？\n])')


# ═══════════════════════════════════════════════════════════════
#  输出工具
# ═══════════════════════════════════════════════════════════════

class Printer:
    """控制台彩色输出"""
    RESET  = '\033[0m'
    BOLD   = '\033[1m'
    GREEN  = '\033[92m'
    YELLOW = '\033[93m'
    CYAN   = '\033[96m'
    GRAY   = '\033[90m'

    @staticmethod
    def section(title):
        print(f"\n{'='*60}")
        print(f"{Printer.BOLD}{Printer.CYAN}{title}{Printer.RESET}")
        print(f"{'='*60}")

    @staticmethod
    def info(label, content=""):
        line = f"  {Printer.GRAY}[{label}]{Printer.RESET}"
        if content:
            print(f"{line} {content}")
        else:
            print(line)

    @staticmethod
    def ok(label, content=""):
        line = f"  {Printer.GREEN}[OK] {label}{Printer.RESET}"
        if content:
            print(f"{line} {content}")
        else:
            print(line)


# ═══════════════════════════════════════════════════════════════
#  RexUIE 模型封装
# ═══════════════════════════════════════════════════════════════

class RexUIEClient:
    """封装 RexUIE 模型调用，含互斥验证"""

    def __init__(self, max_workers=1):
        print(f"{Printer.CYAN}[初始化] 正在加载 DeBERTa RexUIE 模型...{Printer.RESET}")
        self.model = pipeline(TASK_NAME, model=MODEL_ID)
        print(f"{Printer.GREEN}[初始化] 模型加载成功！{Printer.RESET}")
        print(f"{Printer.CYAN}[初始化] 正在加载 LAC 人名提取模型...{Printer.RESET}")
        self._lac = LAC(mode='lac')
        print(f"{Printer.GREEN}[初始化] LAC 加载成功！{Printer.RESET}")
        self._executor = ThreadPoolExecutor(max_workers=max_workers)

        # 预热
        _ = self.model(
            input='[CLASSIFY]他是工人。问："他"指"张三"吗？是的',
            schema={'问："他"指"张三"吗？是的': None}
        )
        print(f"{Printer.GREEN}[初始化] 模型预热完毕{Printer.RESET}")

    # ── 问模型二选一 ───────────────────────────────────────────
    def _ask(self, context, pronoun, target):
        """
        问模型：context 中 pronoun 是否指 target？
        返回: True / False
        """
        query = f'[CLASSIFY]{context}。问："{pronoun}"指"{target}"吗？是的'
        schema = {query: None}
        try:
            result = self.model(input=query, schema=schema)
            output = str(result.get('output', ''))
            return '是的' in output
        except Exception as e:
            raise RuntimeError("模型调用失败") from e

    # ── 代词是否应替换 ────────────────────────────────────────
    def should_replace(self, context, pronoun, anchor_name):
        """
        两阶段判断：
          Step1: 问模型 context 中 pronoun 是否指 anchor_name
          Step2: 若Step1为是，用LAC提取上下文中其他人名，逐一问模型，
                 若pronoun也可能指其他人，则返回False
        返回: True=替换, False=跳过
        """
        # Step1: 锚点判断
        if not self._ask(context, pronoun, anchor_name):
            return False

        # Step2: 互斥扫描
        if not USE_STEP2:
            return True

        other_names = self._extract_other_names(context, anchor_name)
        if not other_names:
            return True

        for name in other_names:
            if self._ask(context, pronoun, name):
                return False

        return True

    # ── 从上下文提取除锚点外的其他人名 ─────────────────────────
    def _extract_other_names(self, text, anchor_name):
        """用LAC提取文本中的PER人名，排除锚点人物本人"""
        words, tags = self._lac.run(text)
        names = []
        for word, tag in zip(words, tags):
            if tag == 'PER' and word != anchor_name and len(word) >= 2:
                if word in PER_FALSE_POSITIVES:
                    continue
                names.append(word)
        seen = set()
        unique = []
        for n in names:
            if n not in seen:
                seen.add(n)
                unique.append(n)
        return unique


# ═══════════════════════════════════════════════════════════════
#  主处理器
# ═══════════════════════════════════════════════════════════════

class AnchorOnlyCorefResolver:

    def __init__(self, anchor_path):
        Printer.section("指代消解 v1.0")
        print(f"  上下文窗口: 前{CTX_BEFORE}字 + 后{CTX_AFTER}字")
        print(f"  Step2互斥: {'开启' if USE_STEP2 else '关闭'}")
        print(f"  锚点文件: {anchor_path}")

        with open(anchor_path, 'r', encoding='utf-8') as f:
            raw = json.load(f)
        self.anchor_map = {item['filename']: item for item in raw}
        print(f"  加载锚点: {len(self.anchor_map)} 个文件")

        self.client = RexUIEClient(max_workers=1)

    # ── 性别过滤 ──
    def _gender_mismatch(self, pronoun, anchor_gender):
        if anchor_gender is None:
            return False
        if anchor_gender == '男' and pronoun == '她':
            return True
        if anchor_gender == '女' and pronoun == '他':
            return True
        return False

    # ── 固化搭配判断 ──
    def _is_fixed(self, text, start, end):
        ctx_start = max(0, start - 15)
        ctx_end   = min(len(text), end + 10)
        window    = text[ctx_start:ctx_end]
        if any(w in window for w in ZHI_FIXED):
            return True
        if start + 1 < len(text):
            if text[start:start + 2] in ZHI_FIXED:
                return True
        if start > 0 and text[start - 1] in '尤因如及':
            return True
        if end < len(text) and text[end] in '中样种些里实后此':
            return True
        return False

    # ── 同位语判断 ──
    def _is_appositive(self, text, start):
        snippet = text[max(0, start - 30):start + 5]
        return bool(APPOSITIVE_RE.match(snippet))

    # ── 处理单个段落 ──
    def _resolve_paragraph(self, paragraph, anchor_name, anchor_gender):
        if not paragraph.strip():
            return paragraph

        sentences = [s.strip() for s in SENT_BREAK.split(paragraph) if s.strip()]
        resolved  = []

        for sent in sentences:
            pronoun_positions = []
            for match in re.finditer(
                rf"(?<![a-zA-Z])({'|'.join(PRONOUNS)})(?![a-zA-Z])",
                sent
            ):
                pronoun = match.group()
                start   = match.start()
                end     = match.end()

                # 句内过滤（性别、固化、复数、同位语）
                if self._gender_mismatch(pronoun, anchor_gender):
                    continue
                if self._is_fixed(sent, start, end):
                    continue
                if end < len(sent) and sent[end] == '们':
                    continue
                if self._is_appositive(sent, start):
                    continue

                pronoun_positions.append((start, end, pronoun))

            if not pronoun_positions:
                resolved.append(sent)
                continue

            # 构建上下文并并发判断
            futures = {}
            for start, end, pronoun in pronoun_positions:
                ctx_start = max(0, start - CTX_BEFORE)
                ctx_end   = min(len(sent), end + CTX_AFTER)
                context   = sent[ctx_start:ctx_end]
                future = self.client._executor.submit(
                    self.client.should_replace,
                    context, pronoun, anchor_name
                )
                futures[future] = (start, end, pronoun)

            decisions = {}
            for future in as_completed(futures):
                start, end, pronoun = futures[future]
                try:
                    decisions[(start, end)] = future.result()
                except Exception as exc:
                    raise RuntimeError("指代消解推理失败") from exc

            # 倒序替换，右侧插入不改变左侧的原始坐标
            result = sent
            for start, end, pronoun in sorted(pronoun_positions, key=lambda x: x[0], reverse=True):
                if decisions.get((start, end)):
                    marker = f"[{pronoun}→{anchor_name}]"
                    result = result[:start] + marker + result[end:]

            resolved.append(result)

        return '\n'.join(resolved)

    # ── 处理单个文件 ──
    def process_file(self, file_path, output_dir):
        filename    = os.path.basename(file_path)
        anchor_info = self.anchor_map.get(filename)

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except Exception as e:
            return filename, False, f"读取失败: {e}"

        if not anchor_info or not anchor_info.get('anchor'):
            out = os.path.join(output_dir, filename)
            with open(out, 'w', encoding='utf-8') as f:
                f.write(content)
            return filename, True, "跳过（无锚点）"

        anchor_name   = anchor_info['anchor']
        anchor_gender = anchor_info.get('gender', None)
        paragraphs_raw = [p for p in content.split('\n') if p.strip()]

        Printer.info(f"处理", f"{filename} | 锚点:{anchor_name}({anchor_gender}) | 段落:{len(paragraphs_raw)}")

        resolved_paragraphs = []
        for para in paragraphs_raw:
            res_para = self._resolve_paragraph(para, anchor_name, anchor_gender)
            resolved_paragraphs.append(res_para)

        out = os.path.join(output_dir, filename)
        with open(out, 'w', encoding='utf-8') as f:
            f.write('\n'.join(resolved_paragraphs))

        Printer.ok("完成", f"{filename} → {out}")
        return filename, True, "成功"


# ═══════════════════════════════════════════════════════════════
#  主入口
# ═══════════════════════════════════════════════════════════════

if __name__ == '__main__':

    # ══ 配置：只处理前N个文件（0=全部）═
    MAX_FILES   = 0   # ← 改成数字可分批，如 1、3、5

    Printer.section("指代消解 v1.0 启动")
    print(f"  输入目录: {INPUT_DIR}")
    print(f"  输出目录: {OUTPUT_DIR}")
    print(f"  锚点文件: {ANCHOR_FILE}")
    print(f"  处理文件数: {MAX_FILES if MAX_FILES else '全部'}")

    resolver = AnchorOnlyCorefResolver(anchor_path=ANCHOR_FILE)

    inp = Path(INPUT_DIR)
    out = Path(OUTPUT_DIR)
    out.mkdir(parents=True, exist_ok=True)

    files = sorted(inp.glob('*.txt'))[:MAX_FILES] if MAX_FILES else sorted(inp.glob('*.txt'))

    Printer.section(f"开始处理 {len(files)} 个文件")

    t0 = time.time()
    ok_cnt, fail_cnt = 0, 0
    for i, fp in enumerate(files, 1):
        _, ok, msg = resolver.process_file(str(fp), str(out))
        if ok:
            ok_cnt += 1
        else:
            fail_cnt += 1
        elapsed = time.time() - t0
        print(f"  [{i}/{len(files)}] {msg} | 累计: {elapsed:.1f}秒")

    total_elapsed = time.time() - t0
    Printer.section("全部完成")
    print(f"  处理文件: {len(files)} | 成功: {ok_cnt} | 失败: {fail_cnt}")
    print(f"  总耗时: {total_elapsed:.1f}秒")
    print(f"  输出目录: {out.absolute()}")

    if fail_cnt:
        raise SystemExit(1)
