# -*- coding: utf-8 -*-
"""
文本清洗 - 正则过滤模块

功能：对大国工匠文本进行正则过滤，清洗掉无意义行（定义段落、专利字段、元数据、URL等）

输入：大国工匠txt/*.txt（原始文本）
输出：清洗后txt/*.txt（清洗后的文本）

依赖：re, os, pathlib
"""

import re
import os
from pathlib import Path


# ═══ 跨行定义清理规则 ═══
CROSS_LINE_PATTERNS = [
    # 大国工匠定义段落
    (r'["\u201c\u201d\u2018\u2019]大国工匠["\u201c\u201d\u2018\u2019]指的是有5年以上一线生产现场工作经历.*?是我国战略人才的杰出代表。',
     re.DOTALL),
    # 工匠五力段落
    (r'工匠五力这些能力是工匠精神的重要组成部分.*?关键素质和能力。["\u201c\u201d\u2018\u2019]',
     re.DOTALL),
]


# ═══ 专利关键词列表 ═══
PATENT_KEYWORDS = [
    '数据库', '申请号', '代理机构', '发明人', '申请人',
    '申请（专利权）人', '申请人所在国家', '公开日期', '摘要',
    '公开公告号', '公开日期（公开）', '申请人（专利权）',
    '来源', '公开日期（授权）', '成果简介', '学科分类号',
    '成果类别', '成果水平', '在线公开时间',
    # 补充：含/的专利字段（申请人所在国家/地区/组织）
    '申请人所在国家/地区/组织',
    # 补充：专利日期字段（格式：公开（公告）日:）
    '公开（公告）日',
    '公开（公告）日:',
]


# ═══ 无营养段落关键词 ═══
MEANINGLESS_PARAGRAPHS = [
    '时代背景及精神特质',
    '工匠五力这些能力是工匠精神的重要组成部分',
]


def remove_cross_line_definitions(text):
    """
    阶段1：跨行定义清理

    用正则删除定义性段落（跨多行）

    参数：
        text: str - 原始文本
    返回：
        str - 清理后的文本
    """
    for pattern, flags in CROSS_LINE_PATTERNS:
        text = re.sub(pattern, '', text, flags=flags)
    return text


def preprocess_lines(lines):
    """
    阶段2：行级预处理

    - 去除首尾空白
    - 合并全角空格
    - 长度过滤

    参数：
        lines: list - 按换行符分割的行列表
    返回：
        list - 预处理后的行列表
    """
    processed = []
    for line in lines:
        # 去除首尾空白
        line = line.strip()
        # 合并全角空格
        line = re.sub(r'[　\s]+', '', line)
        # 长度过滤
        if len(line) >= 6:
            processed.append(line)
    return processed


def clean_line(line, prev_line=None, prev_prev_line=None):
    """
    阶段3：深度逻辑清洗

    对单行进行规则过滤

    参数：
        line: str - 当前行
        prev_line: str - 前一行（用于三行文献结构联动检测）
        prev_prev_line: str - 前前一行（用于三行文献结构联动检测）
    返回：
        str - 清洗后的行，None表示删除
    """
    # 元数据整行删除
    if re.match(r'^(作者|单位|文献来源)[ :：]', line):
        return None

    # 三行文献结构联动删除（《书名》+ 作者行 + 来源行）
    if prev_prev_line and prev_line:
        if (re.match(r'^[《<]', prev_prev_line) and
            re.match(r'^(作者|单位|文献来源)[ :：]', prev_line)):
            return None

    # 单行书名号删除
    if re.match(r'^[《<].*[》>]$', line):
        return None

    # 纯数字行删除
    if line.isdigit():
        return None

    # 专利字段删除（关键词开头）
    patent_pattern = r'^(' + '|'.join(re.escape(k) for k in PATENT_KEYWORDS) + r')[ :：]'
    if re.match(patent_pattern, line):
        return None

    # 专利摘要步骤清理（S\d+ 或 本发明）
    if re.match(r'^[Ss]\d+', line) or '本发明' in line:
        return None

    # 序号点开头
    if re.match(r'^\d+[.．]', line):
        return None

    # 案例/视频模式（案例 + 数字 或 视频 + 数字/括号）
    if re.search(r'(案例|视频)([一二三四五六七八九十]|[1-2]\d|20|[1-9])', line):
        return None

    # 五力关键词
    if re.search(r'引领力|攻关力|创新力|实践力|传承力', line):
        return None

    # 新闻报道
    if '的新闻报道' in line:
        return None

    # 履历/技能信息
    if re.search(r'履历信息|技能知识', line):
        return None

    # URL链接
    if re.search(r'https?://[^\s]+|www\.[^\s]+', line):
        return None

    # 编辑信息
    if re.match(r'^(编辑|初审|终审|责任编辑)[:：]', line):
        return None

    # 责任编辑
    if '责任编辑/' in line or '责任编辑/' in line:
        return None

    # 记者信息
    if re.match(r'^记者[:：]', line):
        return None

    # 图片来源
    if re.match(r'^图片来源[:：]', line):
        return None

    # 来源于
    if re.match(r'^来源于', line):
        return None

    # 括号中的作者单位
    if re.match(r'^\(作者单位：', line):
        return None

    # 括号中的责任编辑
    if re.match(r'^\(责任编辑', line):
        return None

    # 括号中的责编
    if re.match(r'^\(责编：', line):
        return None

    # 无营养段落关键词
    for mp in MEANINGLESS_PARAGRAPHS:
        if mp in line:
            return None

    # ═══ 补充规则：行级抽样检查发现的漏网问题 ═══

    # 1. 【录音采访】行删除
    if re.match(r'^【出录音：', line):
        return None

    # 2. 【标题类】行删除（如【绝活看点】【影像故事】【人物档案】等）
    # 修改：从≤15字扩展到≤30字，覆盖漏网的16-30字标题
    if re.match(r'^【[^】]+】$', line) and len(line) <= 30:
        return None

    # 3. 【xxx】内含来源/编辑信息
    if re.search(r'^【来源[：:]|^【责任编辑|^【编辑[：:]|】来源', line):
        return None

    # 4. 方括号编辑信息（[编辑：xxx]）
    if re.match(r'^\[编辑[：:]', line):
        return None

    # 5. 新闻来源：人民网、工人日报、新华网等
    if re.match(r'^(人民网|工人日报|新华网|光明网|经济日报|人民日报|中青报|新京报|华西都市报|新甘肃|齐鲁晚报|河南日报|大河报)[-·]?', line):
        return None

    # 6. 信息来源/消息来源/资料来源（行首）
    if re.match(r'^(信息来源|消息来源|资料来源)[：:]', line):
        return None

    # 7. 发布时间 + 来源 组合行
    if re.match(r'^发布时间[：:]', line) and re.search(r'来源[：:】]', line):
        return None

    # 8. 中国网/记者 + 摄影（图片来源信息）
    if re.search(r'网记者.*摄影|摄影[/·].*记者|^摄影[/·]', line):
        return None

    # 9. 编前语/宣传活动大段
    if re.search(r'中国梦·大国工匠篇|大型主题宣传活动|国家互联网信息办公室|中华全国总工会联合开展', line):
        return None

    # 10. 发明人（公开）字段
    if re.match(r'^发明人（公开）[：:]?', line):
        return None

    # 11. 图片来源（中间位置）
    if re.search(r'图片来源[：:]', line):
        return None

    # 12. （原载于xxx）
    if re.match(r'^（原载于', line):
        return None

    # 13. （资料来源xxx）
    if re.match(r'^（资料来源', line):
        return None

    # 14. 记者|xxx格式
    if re.match(r'^记者[|]', line):
        return None

    # 15. 视频来源：xxx
    if re.match(r'^视频来源[：:]', line):
        return None

    # 16. 斜杠编辑格式（[/]）
    if re.search(r'^[/].*编辑', line):
        return None

    # 17. 独立记者/摄影行（短行，包含记者+摄影/摄）
    if len(line) < 80 and re.search(r'记者.*[摄 photography]', line):
        return None

    # 18. 独立记者行（短行，以xx记者yy结尾）
    if len(line) < 50 and re.search(r'\S+记者\S+$', line):
        return None

    # 19. 括号包裹的记者信息（(xx记者yy)）
    if re.match(r'^\(.*记者.*\)$', line):
        return None

    # 20. 短新闻来源行（包含"记者"且长度较短）
    if len(line) < 80 and re.search(r'记者', line):
        return None
    
    # 21. 网记者模式（xx网记者yy）
    if re.search(r'\S+网记者\S+', line):
        return None
    
    # 纯符号/乱码删除（去除标点后为空）
    text_only = re.sub(r'[^\w\u4e00-\u9fa5]', '', line)
    if len(text_only) < 2:
        return None

    return line


def filter_text(text):
    """
    文本清洗主函数

    参数：
        text: str - 原始文本
    返回：
        str - 清洗后的文本
    """
    # 阶段1：跨行定义清理
    text = remove_cross_line_definitions(text)

    # 阶段2：行级预处理
    lines = text.split('\n')
    lines = preprocess_lines(lines)

    # 阶段3：深度逻辑清洗
    result = []
    for i, line in enumerate(lines):
        prev_line = lines[i - 1] if i > 0 else None
        prev_prev_line = lines[i - 2] if i > 1 else None

        cleaned = clean_line(line, prev_line, prev_prev_line)
        if cleaned is not None:
            result.append(cleaned)

    return '\n'.join(result)


def read_with_encoding(file_path):
    """
    多编码读取文件

    尝试 utf-8-sig -> utf-8 -> gbk -> utf-16

    参数：
        file_path: str - 文件路径
    返回：
        str - 文件内容
    """
    encodings = ['utf-8-sig', 'utf-8', 'gbk', 'utf-16']

    for encoding in encodings:
        try:
            with open(file_path, 'r', encoding=encoding) as f:
                return f.read()
        except (UnicodeDecodeError, UnicodeError):
            continue

    # 最后尝试忽略错误
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()
    except Exception:
        return None


def batch_filter(input_dir, output_dir, print_every=10):
    """
    批量文本清洗

    参数：
        input_dir: str - 输入目录路径
        output_dir: str - 输出目录路径
        print_every: int - 每处理多少个文件打印一次进度
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)

    # 创建输出目录
    output_path.mkdir(parents=True, exist_ok=True)

    # 获取所有txt文件
    txt_files = list(input_path.glob('*.txt'))

    if not txt_files:
        print(f"[警告] 输入目录 {input_dir} 中没有找到txt文件")
        return

    total = len(txt_files)
    success = 0
    failed = []

    print(f"[开始] 共 {total} 个文件待处理")
    print("=" * 50)

    for idx, file_path in enumerate(txt_files, 1):
        print(f"[{idx}/{total}] 正在处理：{file_path.name}")

        # 多编码读取
        text = read_with_encoding(file_path)
        if text is None:
            print(f"  [失败] 无法读取文件：{file_path.name}")
            failed.append(file_path.name)
            continue

        # 清洗文本
        try:
            cleaned = filter_text(text)

            # 写入输出文件
            output_file = output_path / file_path.name
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(cleaned)

            success += 1

            # 进度打印
            if idx % print_every == 0 or idx == total:
                print(f"[进度] 已完成：{idx}/{total}，成功率：{success}/{idx}")

        except Exception as e:
            print(f"  [失败] 处理异常：{e}")
            failed.append(file_path.name)

    # 统计报告
    print("=" * 50)
    print(f"[完成] 共 {total} 个文件")
    print(f"  成功：{success} 个")
    print(f"  失败：{len(failed)} 个")
    if failed:
        print(f"  失败文件：{', '.join(failed)}")
    print(f"  输出目录：{output_path.absolute()}")


# ═══ 可调参数 ═══
BASE = Path(__file__).resolve().parent
DATA = BASE / os.getenv("CRAFT_DATA_DIR", "示例数据")
INPUT_DIR = DATA / "原始文本"
OUTPUT_DIR = DATA / "处理结果/清洗后txt"
PRINT_EVERY = 10  # 每处理多少个文件打印一次进度


# ═══ 主入口 ═══
if __name__ == '__main__':
    print("=" * 50)
    print("文本清洗 - 正则过滤模块")
    print("=" * 50)
    batch_filter(INPUT_DIR, OUTPUT_DIR, PRINT_EVERY)
