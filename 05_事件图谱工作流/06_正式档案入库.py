"""从单文件 HTML 提取正式事件，构建本地 SQLite，生成 Neo4j 导入脚本。默认不连接任何服务。"""
import argparse
import json
import os
from pathlib import Path
import runpy
import sqlite3
import tempfile

BASE = Path(__file__).resolve().parent
PAGE = BASE.parent / "静态HTML/工匠事件浏览.html"
OUTPUT = BASE / "本地数据/正式档案"
SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE artisan(name TEXT PRIMARY KEY, unit TEXT, category TEXT, skill TEXT);
CREATE TABLE event(id TEXT PRIMARY KEY, person TEXT NOT NULL REFERENCES artisan(name),
                   title TEXT NOT NULL, type TEXT NOT NULL, start TEXT, end TEXT);
CREATE TABLE evidence(ref TEXT PRIMARY KEY, sentence TEXT NOT NULL);
CREATE TABLE event_source(event_id TEXT REFERENCES event(id), ref TEXT REFERENCES evidence(ref),
                          PRIMARY KEY(event_id,ref));
CREATE TABLE argument(id INTEGER PRIMARY KEY, event_id TEXT REFERENCES event(id),
                      role TEXT NOT NULL, label TEXT NOT NULL, value TEXT NOT NULL,
                      UNIQUE(event_id,role,value));
CREATE TABLE argument_source(argument_id INTEGER REFERENCES argument(id), ref TEXT REFERENCES evidence(ref),
                             PRIMARY KEY(argument_id,ref));
CREATE INDEX by_person ON event(person,start);
CREATE INDEX by_type ON event(type);
CREATE INDEX by_value ON argument(value);
CREATE VIEW trace AS
SELECT e.person,e.id,e.start,e.title,a.role,a.label,a.value,s.ref,s.sentence
FROM event e JOIN argument a ON e.id=a.event_id
JOIN argument_source r ON r.argument_id=a.id
JOIN evidence s ON s.ref=r.ref;
"""


def extract(page):
    text = page.read_text(encoding="utf-8-sig")
    def block(key):
        marker = f'<script type="application/json" id="{key}">'
        if text.count(marker) != 1:
            raise ValueError(f"无法定位 {key} 数据")
        return json.loads(text.split(marker, 1)[1].split("</script>", 1)[0])
    return block("data"), block("meta")


def build(db, graph, meta):
    db.executescript(SCHEMA)
    refs = {}
    for person, events in graph.items():
        category, skill = meta["mapping"][person][:2]
        db.execute("INSERT INTO artisan VALUES(?,?,?,?)", (person, meta["units"].get(person), category, skill))
        for event in events:
            eid = event["id"]
            if event["subject"] != person or not event["sources"]:
                raise ValueError(f"主体或出处异常 {eid}")
            db.execute("INSERT INTO event VALUES(?,?,?,?,?,?)",
                       (eid, person, event["title"], event["type"], event["start"], event["end"]))
            for ref, sentence in event["sources"].items():
                if not sentence or refs.setdefault(ref, sentence) != sentence:
                    raise ValueError(f"空原句或同一出处的原文冲突 {ref}")
                db.execute("INSERT OR IGNORE INTO evidence VALUES(?,?)", (ref, sentence))
                db.execute("INSERT INTO event_source VALUES(?,?)", (eid, ref))
            for item in event["links"]:
                if not item["refs"] or not item["value"]:
                    raise ValueError(f"关系缺少证据 {eid}")
                aid = db.execute("INSERT INTO argument(event_id,role,label,value) VALUES(?,?,?,?)",
                                 (eid, item["role"], item["label"], item["value"])).lastrowid
                for ref in item["refs"]:
                    if item["value"] not in event["sources"][ref]:
                        raise ValueError(f"实体未匹配引用原句 {eid} {ref}")
                    db.execute("INSERT INTO argument_source VALUES(?,?)", (aid, ref))
    if db.execute("PRAGMA foreign_key_check").fetchall() or db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
        raise ValueError("数据库完整性检查失败")
    counts = {k: db.execute(f"SELECT COUNT(*) FROM {k}").fetchone()[0]
              for k in ("artisan", "event", "argument", "evidence", "trace")}
    if db.execute("SELECT COUNT(*) FROM trace WHERE instr(sentence,value)=0").fetchone()[0]:
        raise ValueError("实体回查失败")
    expected = (len(graph), sum(map(len, graph.values())),
                sum(len(e["links"]) for rows in graph.values() for e in rows), len(refs),
                sum(len(a["refs"]) for rows in graph.values() for e in rows for a in e["links"]))
    if tuple(counts.values()) != expected:
        raise ValueError("档案与数据库数量不一致")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--重建", action="store_true", help="更新本脚本生成的数据库及导出文件")
    args = parser.parse_args()
    graph, meta = extract(PAGE)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    names = ["工匠档案.sqlite3", "事件图谱.json", "事件图谱.cypher"]
    if not args.重建 and any((OUTPUT / name).exists() for name in names):
        parser.error("输出已存在，确认需要更新时再加 --重建")
    with tempfile.TemporaryDirectory(dir=OUTPUT) as tmp:
        folder = Path(tmp)
        db = sqlite3.connect(folder / names[0])
        try:
            with db:
                counts = build(db, graph, meta)
        finally:
            db.close()
        (folder / names[1]).write_text(json.dumps(graph, ensure_ascii=False), encoding="utf-8")
        export = runpy.run_path(str(BASE / "04_导出Neo4j.py"))["export"]
        export(folder)
        for name in names:
            os.replace(folder / name, OUTPUT / name)
    print(counts)
    print(OUTPUT)


if __name__ == "__main__":
    main()
