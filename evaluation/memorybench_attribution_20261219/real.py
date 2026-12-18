"""Privately restore recorded Coevolving decisions, linked answers and observed feedback."""
import argparse, os, sqlite3, json
from pathlib import Path
from collections import Counter
DOMS=['Legal','Academic&Knowledge','Open-Domain']

def short(text,limit=260):
    return text if len(text)<=limit else text[:limit]+'…'

def walk(db,topic,c):
    mem={f"m{i}@{v}":(cond,content,json.loads(src)) for i,v,cond,content,src in db.execute(
        "SELECT id,version,condition,content,sources FROM memories WHERE target='task'")}
    from itertools import groupby
    events=db.execute("SELECT id,request,role,kind,body,reply_to FROM events WHERE request LIKE 'service/%' ORDER BY id")
    archive={}
    for key,g in groupby(events,key=lambda x:x[1]):
        requests=[]
        details={}
        for ix,_,role,kind,body,parent in g:
            if kind=='request':requests.append(dict(role=role,content=body))
            else: details[kind]=(f'e{ix}',body,parent)
        p,plan,_=details['prepare']
        ctx,actor,p0=details['delivered_context']
        aid,answer,ctx0=details['answer']
        fid,raw,a0=details['feedback']
        rid,update,_=details['refine']
        assert (p,ctx,aid)==(p0,ctx0,a0) and key.startswith(f'service/{topic}/')
        pre,post=json.loads(plan),json.loads(update)
        assert post.get('feedback_ref')==fid and post.get('answer_ref')==aid
        fb=json.loads(raw)['text']
        archive[fid]=(raw,fb,aid)
        c['events']+=1
        c['used_all']+=bool(pre.get('method_uses'))
        c['reviewed_all']+=bool(post.get('reviewed_methods'))
        if not fb.strip():continue
        actor_msgs=json.loads(actor)
        extra=len(actor_msgs)-len(requests)
        pos=next((i for i,m in enumerate(requests) if m['role']!='system'),len(requests))
        assert extra in (0,2) and actor_msgs[:pos]+actor_msgs[pos+extra:]==requests
        materials=[]
        if extra:
            content=actor_msgs[pos+1]['content']
            materials=json.JSONDecoder().raw_decode(content[content.index('['):])[0]
        delivered=[x['ref'] for x in materials]
        assert delivered==[x['ref'] for x in pre.get('delivered_items',[])], key
        chosen=[x for x in delivered if x in mem]
        used=[x['ref'] for x in pre.get('method_uses',[])]
        allowed=list(dict.fromkeys(v for v in pre.get('selection_ids',{}).values() if v in mem))
        assert set(chosen+used)<=set(allowed)
        blocked=[r['ref'] for r in pre.get('delivery_review',[]) if any(
            reason in ('Executor supplementary-context budget exceeded','Supplement exceeds the executor window after reserving its answer')
            for reason in r['omitted_for'])]
        order=list(dict.fromkeys(chosen+used+[x for x in blocked if x in allowed]+allowed))
        refs={f'R{j}':ref for j,ref in enumerate(order[:4],1)}
        items=[]
        src_refs={}
        for label,ref in refs.items():
            cond,body,sources=mem[ref]
            if ref in chosen:
                mat=materials[delivered.index(ref)]
                assert mat['condition']==cond and mat['content']==body
            proof=[]
            src_refs[label]=[]
            for s in sources:
                ev,_,coords=s.partition(':')
                if ev not in archive or ev==fid:
                    c['non_prior_feedback_sources']+=1
                    continue
                doc,text,ans=archive[ev]
                if coords:
                    lo,hi=map(int,coords.split('-'))
                    try: quote=json.loads('"'+doc[lo:hi]+'"')
                    except ValueError:
                        c['invalid_span']+=1
                        continue
                else:quote=text
                if not quote or quote not in text:
                    c['invalid_span']+=1
                    continue
                src_refs[label].append(s)
                proof.append(short(quote))
                if len(proof)==3:break
            items.append(dict(id=label,condition=cond,content=body,source_feedback=proof,delivered=ref in chosen))
        other=[short(x['text'],190) for x in materials if 'text' in x][:4]
        ran=any(s.get('tool') in ('select','finalize') for s in pre.get('steps',[]))
        fail=bool(blocked) or 'output (length)' in pre.get('reason','')
        trace=dict(items=items,other_material=other,selector_ran=ran,budget_blocked=fail)
        meta=dict(signal=post.get('signal'),used=bool(used),reviewed=bool(post.get('reviewed_methods')),
                  refs=refs,sources=src_refs,used_refs=used,all_selectable=allowed,delivered=delivered,
                  blocked_refs=blocked,prepare_status=pre.get('status'),prepare_error=pre.get('reason'),
                  prepare_ref=p,context_ref=ctx,answer_ref=aid,feedback_ref=fid,refine_ref=rid)
        c.update(text=1,selectable=int(bool(allowed)),selected=int(bool(chosen)),used=int(bool(used)),
                 reviewed=int(meta['reviewed']),only_ground=int(bool(used) and not chosen),
                 budget_blocked=int(fail),delivery_budget=int(bool(blocked)),selector_ran=int(ran),
                 items=len(items),items_with_source=sum(bool(i['source_feedback']) for i in items),
                 pool_clipped=int(len(order)>4),no_delivery=int(not delivered),other=int(bool(other)))
        request='\n\n'.join(m['role']+': '+m['content'] for m in requests)
        yield dict(id=key,topic=topic,request=request,answer=answer,feedback=fb,trace=trace,meta=meta)

if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshots', type=Path, help='Directory with one <topic>.sqlite per domain')
    parser.add_argument('out', type=Path)
    args=parser.parse_args()
    DIR=args.out
    DIR.mkdir(parents=True,exist_ok=True)
    stats={'topics':{}}
    total=Counter()
    tmp=DIR/'real.jsonl.part'
    with tmp.open('w') as dest:
        for topic in DOMS:
            c=Counter()
            path=(args.snapshots/(topic+'.sqlite')).resolve()
            db=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)
            for row in walk(db,topic,c):
                dest.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
            db.close()
            stats['topics'][topic]=dict(c)
            total+=c
            print(topic,c,flush=True)
    tmp.replace(DIR/'real.jsonl')
    stats['total']=dict(total)
    (DIR/'coverage.json').write_text(json.dumps(stats,indent=2)+'\n')
    print('total',total)
