"""读取事件图谱.json，输出可供 cypher-shell 使用的离线快照，无数据库连接。"""
import json
from 图谱工具 import DATA as BASE


def literal(value):
    if isinstance(value, dict):
        return '{'+','.join(k+':'+literal(v) for k,v in value.items())+'}'
    if isinstance(value, list):
        return '['+','.join(map(literal,value))+']'
    return json.dumps(value,ensure_ascii=False)


def export(folder=BASE):
    data = json.loads((folder/'事件图谱.json').read_text(encoding='utf-8'))
    rows = []
    for name,events in data.items():
        for e in events:
            links = []
            for l in e['links']:
                scope = e['id'] if l['label'] in ('其他人物','工匠人物','任务内容','技术成果') else ''
                links.append(dict(key=json.dumps([scope,l['label'],l['value']],ensure_ascii=False),
                                  value=l['value'],category=l['label'],role=l['role'],refs=l['refs'],
                                  pending=bool(l.get('pending'))))
            rows.append(dict(person=name,uid=e['id'],props=dict(title=e['title'],category=e['type'],
                start=e['start'],end=e['end'],granularity=e['granularity'],issues=e['issues'],
                records=json.dumps(e['records'],ensure_ascii=False),refs=list(e['sources'])),
                evidence=[dict(ref=r,sentence=s) for r,s in e['sources'].items()],links=links))
    with (folder/'事件图谱.cypher').open('w',encoding='utf-8') as f:
        for i in range(0,len(rows),BATCH):
            f.write('UNWIND '+literal(rows[i:i+BATCH])+' AS row\n'+QUERY)
    print(len(data),len(rows),'events exported')



BATCH = 50
QUERY = """MERGE (a:工匠清洗版 {name:row.person})
MERGE (e:事件清洗版 {uid:row.uid})
SET e += row.props
MERGE (a)-[:关联事件]->(e)
FOREACH (s IN row.evidence |
  MERGE (p:证据清洗版 {ref:s.ref})
  SET p.sentence=s.sentence
  MERGE (e)-[:来源]->(p))
FOREACH (x IN row.links |
  MERGE (n:实体清洗版 {uid:x.key})
  SET n.name=x.value,n.category=x.category
  MERGE (e)-[r:论元 {role:x.role}]->(n)
  SET r.refs=x.refs,r.pending=x.pending);
"""
if __name__=='__main__':
    export()
