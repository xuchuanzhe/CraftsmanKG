"""核对图谱、统计和原句。可选 --浏览器 检查离线页面的交互。"""
import argparse
import json
import shutil
import subprocess
import tempfile
import os
from pathlib import Path
from 图谱工具 import DATA, RESULT, DEMO, inputs, read


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify():
    people, cache = inputs()
    graph = read(RESULT)
    stats = read(DATA / "过程数据/统计.json")
    excluded = read(DATA / "过程数据/排除记录.json")
    expected = {name + "-" + e["id"] for name, events in people.items() for e in events}
    seen = [e["id"] for e in excluded]
    check(set(graph) == set(people), "工匠名单不符")
    for name, rows in graph.items():
        check(rows == sorted(rows, key=lambda e: (not e["start"], e["start"] or "", e["id"])), "时间顺序")
        for e in rows:
            check(e["subject"] == name and e["type"] != "无事件", e["id"])
            seen.extend(e["originalIds"])
            check(e["sources"] and all(cache[r]["text"] == s for r, s in e["sources"].items()), "证据原句")
            for link in e["links"]:
                for ref in link["refs"]:
                    check(link["value"] in e["sources"][ref], "实体不在原句中")
    check(set(seen) == expected and len(seen) == len(expected), "事件去向缺失或重复")
    events = [e for rows in graph.values() for e in rows]
    check(len(events) == stats["事件"] and sum(len(e["links"]) for e in events) == stats["关系"], "统计不一致")
    html = (DATA / "工匠事件浏览.html").read_text(encoding="utf-8")
    raw = html.split('id="data">', 1)[1].split("</script>", 1)[0]
    check(json.loads(raw) == graph, "浏览页数据过期")
    cypher = (DATA / "事件图谱.cypher").read_text(encoding="utf-8")
    check(all(json.dumps(e["id"], ensure_ascii=False) in cypher for e in events), "导出缺少事件")
    if DEMO:
        check((len(people), len(seen), len(events), stats["关系"]) == (2, 7, 5, 4), "示例数量")
        check(len(graph["苏禾"][0]["links"][0]["refs"]) == 2, "合并后出处丢失")
        check(not graph["林知远"][1]["links"] and not graph["林知远"][-1]["start"], "空实体与未定日期")
    print("通过数据、来源、事件去向与导出检查")
    return html


TEST = """
<script>
try {
 const assertView=(ok,msg)=>{if(!ok)throw Error(msg)}
 assertView($('list').children.length,'个人档案')
 tabs[1].click()
 assertView(document.querySelector('.member'),'专题')
 if(names.length>1){
   tabs[2].click()
   assertView(document.querySelectorAll('.compare .line').length===2,'比较')
 }
 tabs[0].click()
 const person=names.find(n=>data[n].some(e=>e.links.length))
 if(person){
   $('person').value=person;render()
   tabs[3].click()
   const nodes=k=>document.querySelectorAll('#scene [data-kind="'+k+'"]')
   const hit=el=>el.dispatchEvent(new MouseEvent('click',{bubbles:true}))
   assertView(nodes('event').length===data[person].length,'事件节点')
   const i=data[person].findIndex(e=>e.links.length)
   hit(nodes('event')[i])
   hit(nodes('entity')[0])
   assertView($('facts').querySelector('.selectedSource'),'原句定位')
   $('goRecord').click()
   assertView(mode===0,'返回档案')
 }
 document.body.textContent='BROWSER_PASS'
} catch(e){document.body.textContent='BROWSER_FAIL '+String(e)}
</script>
"""


def browser_test(html):
    candidates = [shutil.which(n) for n in ("google-chrome", "chromium", "chrome", "msedge")]
    for env in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
        if env in os.environ:
            for suffix in ("Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe"):
                candidates.append(Path(os.environ[env]) / suffix)
    browser = next((str(p) for p in candidates if p and Path(p).is_file()), None)
    check(browser, "未找到 Chrome 或 Edge")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        test = Path(tmp) / "check.html"
        test.write_text(html + TEST, encoding="utf-8")
        proc = subprocess.run([browser, "--headless", "--disable-gpu", "--disable-background-networking",
                               "--no-first-run", "--user-data-dir=" + str(Path(tmp) / "profile"),
                               "--dump-dom", test.as_uri()], capture_output=True, timeout=75,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        check(b"<body>BROWSER_PASS" in proc.stdout, proc.stdout[-220:].decode(errors="replace"))
        print("通过个人档案、专题、比较、动态图谱和证据定位检查")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--浏览器", action="store_true")
    args = parser.parse_args()
    html = verify()
    if args.浏览器:
        browser_test(html)
