"""核对事件与证据，执行人工判定表，保留每条时间轴记录的去向。"""
from collections import Counter
from 图谱工具 import DATA, RESULT, TYPES, inputs, read, save, verify_link


def dates(items, notes):
    dated = [e for e in items if e.get("start")]
    if not dated:
        return None, None, "unknown"
    main = max(dated, key=lambda e: len(e["start"]))
    if len({(e["start"], e.get("end")) for e in dated}) == 1:
        return main["start"], main.get("end"), main.get("granularity")
    if all(e.get("end") == e["start"] for e in dated):
        if all(main["start"].startswith(e["start"]) for e in dated):
            return main["start"], main["start"], main.get("granularity")
        if len({e["start"][:4] for e in dated}) == 1:
            notes.append("日期表述不一致，保留共同年份。")
            return main["start"][:4], main["start"][:4], "year"
    notes.append("日期存在分歧，保留原始记录，暂不指定时间。")
    return None, None, "unknown"


def main():
    people, cache = inputs()
    decisions = read(DATA / "事件判定.json")
    file = DATA / "融合判定.json"
    rules = read(file) if file.exists() else {}
    restore = rules.get("恢复分类", {})
    exclude = rules.get("隔离", {})
    extra = rules.get("实体补挂", {})
    edits = rules.get("标题与类型修订", {})
    groups = rules.get("同一事件", [])
    items, audit, dropped = {}, {}, []
    for name, events in people.items():
        by_id = {r["id"]: r for r in decisions[name]}
        if len(by_id) != len(decisions[name]) or set(by_id) != {e["id"] for e in events}:
            raise ValueError(f"{name} 判定与时间轴不匹配")
        for e in events:
            r = by_id[e["id"]]
            uid = name + "-" + e["id"]
            if e["event"] != r["event"] or uid in items:
                raise ValueError(f"{uid} 标题或编号不一致")
            if r["type"] not in TYPES and r["type"] != "无事件":
                raise ValueError(f"{uid} 未知类型")
            items[uid] = (name, e, r)

    used = set()
    for group in groups:
        if (len(group) < 2 or set(group) - items.keys() or len(set(group)) != len(group)
                or used.intersection(group) or len({items[i][0] for i in group}) != 1):
            raise ValueError(f"不合法的融合组 {group}")
        used.update(group)
    if set(exclude).intersection(used) or (set(restore) | set(exclude) | set(extra) | set(edits)) - items.keys():
        raise ValueError("判定表有冲突或引用未知编号")
    if any(items[i][2]["type"] != "无事件" or typ not in TYPES for i, typ in restore.items()):
        raise ValueError("恢复分类只用于将无事件改为正式类别")
    if set(restore) & set(exclude) or (set(edits) | set(extra)) & set(exclude):
        raise ValueError("同一记录不可同时隔离和恢复、修订或补挂")
    if set(edits).intersection(used - {g[0] for g in groups}):
        raise ValueError("融合后的标题和类别请写在组内第一个编号上")

    result = {name: [] for name in people}
    for ids in groups + [[i] for i in items if i not in used]:
        uid = ids[0]
        name = items[uid][0]
        valid = [i for i in ids if restore.get(i, items[i][2]["type"]) in TYPES]
        refs = list(dict.fromkeys(ref for i in ids for ref in items[i][1]["source"]))
        reason = exclude.get(uid)
        if uid in exclude and not reason:
            raise ValueError(f"{uid} 隔离需填写理由")
        if any(not items[i][1]["source"] for i in ids) or not all(cache.get(r, {}).get("text") for r in refs):
            reason = "缺失原句或出处"
        if not valid and not reason:
            reason = items[uid][2].get("note") or "未确认本人事件"
        if reason:
            if uid in edits or uid in extra or uid in restore:
                raise ValueError(f"{uid} 无法应用修订，请先处理排除原因 {reason}")
            if len(ids) > 1:
                raise ValueError(f"融合组需先核实全部成员 {ids}，{reason}")
            dropped.append(dict(id=uid, event=items[uid][1], reason=reason))
            audit[uid] = {"处理": "排除", "原因": reason}
            continue
        lead = valid[0]
        typ = restore.get(lead, items[lead][2]["type"])
        title = items[lead][1]["event"]
        if len({restore.get(i, items[i][2]["type"]) for i in valid}) > 1 and uid not in edits:
            raise ValueError(f"{uid} 融合类别冲突，请在标题与类型修订中明确类别")
        if uid in edits:
            typ, title = edits[uid]
        if typ not in TYPES or not title:
            raise ValueError(f"{uid} 类别或标题无效")
        sources = {r: cache[r]["text"] for r in refs}
        notes, records, links = [], [], {}
        start, end, granularity = dates([items[i][1] for i in ids], notes)
        for i in ids:
            _, e, r = items[i]
            records.append(dict(id=e["id"], title=e["event"], basis=e["basis"],
                                expression=e.get("time_expr"), reason=e.get("reason"), refs=e["source"],
                                originalStart=e["start"], originalEnd=e["end"], originalType=r["type"],
                                subject=name, note=r.get("note")))
            status = "恢复" if i in restore else "保留"
            if len(ids) > 1:
                status = "融合主记录" if i == uid else "并入"
            audit[i] = {"处理": status, "目标": uid}
            for link, allowed in ([(x, e["source"]) for x in r["links"]]
                                  + [(x, refs) for x in extra.get(i, [])]):
                verify_link(typ, link, allowed, cache)
                role, label, value = (link[k] for k in ("role", "label", "value"))
                if value == name and label in ("工匠人物", "其他人物"):
                    continue
                if typ == "出生事件" and role in ("出生地", "发生于地点"):
                    role = "出生或籍贯相关地点"
                obj = links.setdefault((role, value), dict(role=role, label=label, value=value, refs=[]))
                if label != obj["label"] and label not in obj.setdefault("otherLabels", []):
                    obj["otherLabels"].append(label)
                if link["ref"] not in obj["refs"]:
                    obj["refs"].append(link["ref"])
        result[name].append(dict(id=uid, subject=name, type=typ, title=title, start=start, end=end,
                                 granularity=granularity, records=records, sources=sources,
                                 links=list(links.values()), originalIds=ids, notes=notes, issues=[], rejected=[]))

    for rows in result.values():
        rows.sort(key=lambda e: (not e["start"], e["start"] or "", e["id"]))
    events = [e for rows in result.values() for e in rows]
    reduced = sum(len(g) - 1 for g in groups)
    if set(audit) != set(items) or len(items) != len(events) + reduced + len(dropped):
        raise ValueError("输入输出数量不守恒")
    stats = dict(工匠=len(result), 输入=len(items), 排除=len(dropped), 融合组=len(groups),
                 合并减少=reduced, 事件=len(events), 时间未定=sum(not e["start"] for e in events),
                 空实体=sum(not e["links"] for e in events), 关系=sum(len(e["links"]) for e in events),
                 类型=Counter(e["type"] for e in events))
    for file, obj in [("处理明细", audit), ("排除记录", dropped), ("统计", stats)]:
        save(DATA / "过程数据" / (file + ".json"), obj)
    save(RESULT, result)
    print(stats)


if __name__ == "__main__":
    main()
