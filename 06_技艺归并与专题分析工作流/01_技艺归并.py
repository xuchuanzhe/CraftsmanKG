"""按人汇总正式事件的原句，并应用原文核对表。"""
import csv
import json
import os
import re
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / os.getenv("SKILL_DATA_DIR", "示例数据")
DEMO = DATA.resolve() == (BASE / "示例数据").resolve()
TIME = BASE.parent / "04_时间轴工作流" / ("示例数据" if DEMO else os.getenv("TIMELINE_DATA_DIR", "本地数据/第一批"))
GRAPH = BASE.parent / "05_事件图谱工作流" / ("示例数据" if DEMO else os.getenv("GRAPH_DATA_DIR", "本地数据/第一批"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


VOCAB = read(BASE / "技艺词表.json")
CATEGORY = {skill: cat for cat, terms in VOCAB.items() for skill in terms}
ADMIN_RE = re.compile(
    r"(书记|主任|班长|组长|队长|院长|校长|代表|委员|主席|顾问|导师|教练|裁判|"
    r"专家|骨干|带头|负责人|主管|经理|总监|会长|理事|馆员|研究员|教授|教师|"
    r"老师|师傅|徒弟|学徒|工人|员工|职工|成员|队员|牵头|副总|首席|助理|秘书|"
    r"干事|专员|临时工|保洁|领衔人|总指挥|总师|总协调|中层干部|管理岗|设计岗|"
    r"技术员|调试主力|驻站工匠|核心|部长|所长|工段长|单元长|责任人|操作者|"
    r"人员|主力|尖子|正式工|清扫工|农民工)"
)
# 纯噪声：机构名、地名、泛指词
NOISE_RE = re.compile(
    r"^(国|市|市长|省|县|区|部|厂|公司|集团|系统|行业|领域|事业|界|"
    r"专业技能|实际操作技能|传统技艺|绝学学科|非遗技艺|技能工艺师|技术研究|"
    r"产学研用|数据化|翻译|编程|画电路图|应用专业软件|磨刀技巧|五笔打字|"
    r"工程制图软件|精益制造|装备制造|机械制造|交通运输|国防科技工业|"
    r"航天领域|航天事业|航天系统|航天精密|工艺美术界|工艺美术行业|"
    r"服饰文化|智能检测技术|中国电科|中国中车|陆军侦察兵|智慧港口|"
    r"兼职培训师|.*兼职培训师|.*工作室领衔人|.*总装的领军人)$")
# 机构名：含「公司/集团/厂/院」的，整体过滤
ORG_RE = re.compile(r"(公司|集团|有限|股份|事业部|分厂|车间|研究院|研究所|大学|学院|"
                    r"博物馆|中心|协会|学会|委员会|电科|中车|电网|油田|工厂)")

def match_vocab(term):
    """返回 (一级, 二级) 或 None。二级按词表顺序匹配，先命中先得。"""
    for cat, subs in VOCAB.items():
        for sub, pat in subs.items():
            if re.search(pat, term):
                return cat, sub
    return None



def collect(graph):
    ner = read(TIME / "ner_full.json")
    if DEMO:
        ner.extend(read(GRAPH / "补充示例.json")["ner"])
    index = {f"{r['source']}:{r['line_no']}": r for r in ner}
    if len(index) != len(ner):
        raise ValueError("NER 来源编号重复")
    evidence = {name: {} for name in graph}
    for name, events in graph.items():
        for e in events:
            for ref, sentence in e["sources"].items():
                if ref not in index or index[ref]["text"] != sentence:
                    raise ValueError(f"{ref} 事件与 NER 缓存不一致")
                evidence[name][ref] = index[ref]
    extra = DATA / "补充证据.json"
    for row in read(extra) if extra.exists() else []:
        ref = f"{row['source']}:{row['line_no']}"
        if ref in index and row != dict(index[ref], artisan=row["artisan"]):
            raise ValueError(f"{ref} 与缓存原文或实体冲突")
        evidence[row["artisan"]][ref] = row
    return evidence


def classify(name, rows):
    votes, terms = Counter(), []
    for ref, row in sorted(rows.items()):
        seen = set()
        for ent in row["entities"]:
            word, label = ent["text"], ent["label"]
            if label not in {"技艺技能", "技术方向", "职务"} or word in seen:
                continue
            if not word or row["text"][ent["start"]:ent["end"]] != word:
                raise ValueError(f"{ref} 实体边界有误")
            if NOISE_RE.match(word) or ORG_RE.search(word) or (label == "职务" and ADMIN_RE.search(word)):
                continue
            seen.add(word)
            hit = match_vocab(word)
            skill = hit[1] if hit else None
            terms.append(dict(term=word, skill=skill, source=ref))
            if skill:
                votes[skill] += 1
    ranked = votes.most_common()
    top = ranked[0][1] if ranked else 0
    ratio = top / sum(votes.values()) if top else 0
    tied = len(ranked) > 1 and ranked[1][1] == top
    skill = ranked[0][0] if top and not tied else None
    confidence = ("待核" if not skill else "高" if top >= 3 and ratio >= .6
                  else "中" if top >= 2 and ratio >= .5 else "低")
    result = dict(artisan=name, category=CATEGORY.get(skill), skill=skill,
                  primary_method="自动归并" if skill else "未归并", confidence=confidence,
                  vote_count=top, vote_ratio=round(ratio, 3), votes=dict(ranked),
                  candidate=skill, terms=terms, secondary_skills=[])
    if skill:
        hit = next(t for t in terms if t["skill"] == skill)
        result.update(source=hit["source"], excerpt=rows[hit["source"]]["text"],
                      basis=f"候选词“{hit['term']}”命中词表，合计 {top} 票")
    return result


def main():
    evidence = collect(read(GRAPH / "事件图谱.json"))
    results = {n: classify(n, evidence[n]) for n in sorted(evidence)}
    path = DATA / "原文核对.csv"
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as f:
            checks = list(csv.DictReader(f))
        reviewed = set()
        for item in sorted(checks, key=lambda r: r["层级"] != "核心"):
            name, kind, skill, basis, ref = (item[k].strip() for k in ("工匠", "层级", "技艺", "依据", "出处"))
            if not basis or skill not in CATEGORY or ref not in evidence.get(name, {}):
                raise ValueError(f"请核对 {name}、{skill} 和出处 {ref}")
            row = results[name]
            proof = dict(category=CATEGORY[skill], skill=skill, basis=basis, source=ref,
                         excerpt=evidence[name][ref]["text"])
            if kind == "核心" and name not in reviewed:
                row.update(proof, primary_method="原文核对" if row["votes"] else "原文补录")
                reviewed.add(name)
            elif (kind == "次要" and row["skill"] and row["skill"] != skill
                  and all(x["skill"] != skill for x in row["secondary_skills"])):
                row["secondary_skills"].append(proof)
            else:
                raise ValueError(f"{name} 的核心或次要技艺重复、缺失或层级错误")
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "技艺归并.json").write_text(json.dumps(list(results.values()), ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    print("核心技艺来源", dict(Counter(r["primary_method"] for r in results.values())))


if __name__ == "__main__":
    main()
