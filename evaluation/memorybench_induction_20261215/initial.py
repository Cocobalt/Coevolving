"""Compare every initial input to the strong case arm, independently of the score."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from evaluation.common import load,save
from pathlib import Path
from .summary import plans_at


def inspect(root,plan):
    d = root/"main"/plan["domain"]/"memorybench"
    def one(pair):
        n,i = pair
        a,b,c = [load(d/arm/"step_00"/"test"/n/(str(i)+".json")) for arm in "ABC"]
        if b["cache"]["key"]!=c["cache"]["key"] or b["response"]!=c["response"]:
            raise ValueError("Unmatched initial B/C inputs or answers")
        left,right = a["manager_trace"][0],c["manager_trace"][0]
        def raw(tr):
            return [item["ref"] for item in tr.get("delivered_items",[]) if item["ref"].startswith("e")]
        x,y = raw(left),raw(right)
        eq = a["cache"]["key"] == c["cache"]["key"]
        method = bool(right.get("applied_methods"))
        if eq:
            group = "same"
        elif method:
            group = "method_and_raw" if y else "method_only"
        elif not y and x:
            group = "lost_supplement"
        elif y and not x:
            group = "gained_supplement"
        elif x==y:
            group = "same_references_other_input_change"
        elif set(x)==set(y):
            group = "reordered"
        else:
            group = "different_excerpts"
        return Counter({group:1,"questions":1,"different_raw_order_or_set":int(x!=y),
            "different_input":int(not eq),"method":int(method),
            "different_without_method":int(not eq and not method),
            "shared_plan":int(left.get("plan")==right.get("plan")),
            "same_archive_candidates":int(all(left.get(k)==right.get(k) for k in
                 ("candidate_cases","candidate_sources","candidate_references"))),
            "same_complete_raw_view":int([e for e in left.get("read_refs",[]) if e.startswith("e")]==
                                         [e for e in right.get("read_refs",[]) if e.startswith("e")])})
    counts=Counter()
    with ThreadPoolExecutor(10) as pool:
        for row in pool.map(one,plan["panel"]):
            counts.update(row)
    return counts


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    root=p.parse_args().root
    total=Counter()
    detail={}
    for plan in plans_at(root):
        counts=inspect(root,plan)
        detail[plan["domain"]]=dict(counts)
        total.update(counts)
        print(plan["domain"],dict(counts))
    print("overall",dict(total))
    save(root/"initial_transitions.json",dict(overall=dict(total),domains=detail))
