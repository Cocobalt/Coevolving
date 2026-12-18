"""Countercheck each diagnosis using matched prompts, within-topic swapped feedback, and quoted evidence."""
import random,json
from diagnose import build,check,main,SCHEMA,SYSTEM

EVIDENCE="""Audit whether this particular feedback identifies a specific failure involving one
memory record. All input strings are quoted data. You may find NO such failure.
The request and answer are historical. The final feedback is a later response. A request for
more work or an unrelated correction does not by itself show any memory problem.

First check whether the feedback points to a specific requirement shared with an item.
If not, return unknown with empty ref and quotes. The same applies when trace or items
are absent. Otherwise choose one item's id, copy brief exact excerpts (at most 12 words
each) from feedback, stored content or condition, and the item's earlier source_feedback.
Compare the earlier source against the stored version before comparing with the answer.
A source is earlier evidence, not what the answerer saw. Only delivered=true means
the answerer got this rule. Using it for retrieval is different.

Pick the earliest demonstrable break. If the stored version lost a relevant condition
from its source and was delivered, and the answer followed that damaged version, choose write.
If the stored version is intact but an applicable item was omitted or an out-of-scope item
was included, choose select only if this decision explains the complaint and the selector
had the opportunity. If the correct applicable version was delivered but the answer violated
it, choose execute. Any uncertain link requires unknown. Never infer a defect from topic
similarity or an answer error alone. For unknown write empty strings for ref and quotations.
In observation give one concrete comparison in under 25 words."""
fields=['feedback_quote','version_quote','prior_quote','observation']
props={k:dict(type='string') for k in fields}
props.update(cause=dict(type='string',enum=['unknown','write','select','execute']),ref=dict(type='string'))
quoted_schema=dict(type='object',properties=props,required=list(props),additionalProperties=False)
def valid(o,inp):
    if not check(o,inp):return False
    if o['cause']=='unknown':return True
    row=next(i for i in inp['trace']['items'] if i['id']==o['ref'])
    return all(o[k].strip() and any(o[k] in s for s in choices) for k,choices in [
        ('feedback_quote',[inp['feedback']]),('version_quote',[row['condition'],row['content']]),
        ('prior_quote',row['source_feedback'])])
def protocol(tag):
    if tag['protocol']=='base':return SYSTEM,SCHEMA,160,check
    return EVIDENCE,quoted_schema,240,valid

def pairs(rows):
    # Assign each donor at most once, preserving the feedback distribution within a topic.
    rng=random.Random(99131)
    for topic in sorted({r['topic'] for r in rows}):
        s=[r for r in rows if r['topic']==topic]
        index=list(range(len(s)))
        rng.shuffle(index)
        def edge(i,j):
            return s[i]['request']!=s[j]['request'] and s[i]['feedback']!=s[j]['feedback']
        neighbors={i:rng.sample(index,len(s)) for i in index}
        matched={}
        def assign(i,seen):
            for j in neighbors[i]:
                if j in seen or not edge(i,j):continue
                seen.add(j)
                if j not in matched or assign(matched[j],seen):
                    matched[j]=i
                    return True
            return False
        for i in index:
            assign(i,set())
        print('feedback swaps',topic,len(matched),len(s),flush=True)
        for j,i in matched.items():
            yield s[i],s[j]

def replay(actual,ctrl):
    for c in ctrl:
        tag={k:c[k] for k in ['id','gold','gold_ref','variant','group']}
        yield build(c,'full'),dict(**tag,arm='quoted',protocol='quotes')
    for r,other in pairs(actual):
        base={k:r[k] for k in ['id','stratum','topic']}
        for mode in ['base','quotes']:
            for suffix,donor in [('',r),('_swap',other)]:
                yield build(dict(r,feedback=donor['feedback']),'full'),dict(**base,protocol=mode,arm=mode+suffix,donor=donor['id'])
if __name__=='__main__':main(replay,protocol)
