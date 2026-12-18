"""No-library AutoSkill and a train-dev-selected hybrid evidence retriever.

All service ingestion follows the recorded *own* answer. Neither method sees the
held-out rubric. AutoSkill's learning and search use the MemoryBench-vendored SDK.
"""
import json

from evaluation.common import load, save
from continual_harness import memorybench as mb
from continual_harness.base_harness import Stage
from continual_harness.base_prepare import _pack
from continual_harness.storage import compact, RecoverableAction


def history(data, n, i):
    row = data[n].row(i, "shared-log")
    return mb.public_messages(mb.decode(row["dialog_bm25" if "dialog_bm25" in row else "dialog"]))


def tune(factory, data, dev, path):
    """Recall a hidden paired request from its real response to feedback on disjoint training material."""
    if path.exists():
        return load(path)["sparse_weight"]
    weights = (1.0, .25, 4.0)
    scores = {}
    queries = []
    with factory.open() as h:
        s = h.store
        with s.transaction():
            for n, i in dev:
                msgs = history(data,n,i)
                first = next((k for k,x in enumerate(msgs) if x["role"]=="assistant"),None)
                if first is None:
                    continue
                request = "\n".join(x["content"] for x in msgs[:first] if x["role"]=="user")
                if not request.strip():
                    continue
                ref = s.event(f"dev/{n}/{i}", "user","request",request)
                fb = next((x["content"] for x in msgs[first+1:] if x["role"]=="user" and x["content"].strip()),None)
                if fb:
                    queries.append((ref,s.counter.clip(fb,384)))
            for w in weights:
                s.sparse_weight = w
                rr = []
                for ref, q in queries:
                    hits = s.search_archive(q, interactions_only=True)
                    rank = next((j for j,x in enumerate(hits,1) if x["ref"].split(":")[0]==ref),None)
                    rr.append(1/rank if rank else 0)
                scores[w] = sum(rr)/len(rr) if rr else None
    best = max(scores,key=scores.get) if queries else 1.
    save(path,dict(metric="retrieval MRR@10 from follow-up to originating request",
                   sparse_weight=best, n_pairs=len(queries), n_dev=len(dev), scores=scores, ids=dev))
    print("retrieval development",len(queries),scores,"selected",best,flush=True)
    return best


class Reader:
    sparse_weight = 1.
    name = "RAG"

    def attach(self,h):
        m = h.manager
        s = h.store
        s.sparse_weight = self.sparse_weight
        regular = m.decide

        def decide(role, observed, view, supplement):
            if role!="prepare":
                return regular(role,observed,view,supplement)
            stage = Stage(m,role,observed)
            tr = stage.trace
            tr.update(baseline=self.name,read_refs=[],candidate_versions=[],delivered_versions=[],
                      read_versions=[],read_cases=[],delivery_lineage=[])
            req = observed["request"]
            exclude = [x["ref"] for x in req]
            query = next(x["text"] for x in reversed(req) if x["role"]=="user")
            q = m.counter.clip(query,384)
            docs = []
            if self.name!="Vanilla" or m.static_material:
                docs = s.search_references(q,exclude_events=exclude)
                stage.charge("search",target="reference",returned_refs=[x["ref"] for x in docs])
            hits = list(docs)
            skills = []
            if self.name=="RAG":
                cases = s.search_archive(q,exclude_events=exclude,interactions_only=True,scope_keys=m.scope_keys)
                stage.charge("search",target="interaction",returned_refs=[x.get("case_ref") or x["ref"] for x in cases])
                hits.extend(cases)
            elif self.name=="AutoSkill":
                messages = [dict(role=x["role"],content=x["text"]) for x in req]
                found = self.agent.retrieve_memory(query,messages=messages)
                text, records = self.agent._render_context_and_trace(query,found)
                ids = [dict(id=v["id"],version=v["version"]) for v in records]
                stage.charge("search",target="autoskill",returned_refs=ids)
                tr["retrieved_skills"] = ids
                if text.strip():
                    card = dict(kind="conditional_skills",text=text,skills=ids)
                    if m.counter.count(compact(card)) <= stage.read_left:
                        stage.read(card)
                        skills.append(card)
            cards, read, _ = _pack(stage,hits,stage.read_left) if hits else ([],set(),set())
            tr["read_refs"] = sorted(read)
            tr["read_cases"] = [x["case_ref"] for x in cards if "case_ref" in x]
            tr["candidate_references"] = [x["ref"] for x in docs]
            chosen = []
            for card in cards + skills:
                trial = compact(chosen+[card])
                if m.actor_counter.count(trial) <= m.limits.view:
                    chosen.append(card)
            while chosen and m.validate_delivery:
                try:
                    m.validate_delivery(compact(chosen))
                    break
                except RecoverableAction:
                    chosen.pop()
            entries = [dict(ref=e["ref"]) for card in chosen for e in card.get("excerpts",[])]
            tr["delivered_skills"] = [i for card in chosen for i in card.get("skills",[])]
            tr.update(status="accepted",outcome="external",selected=entries,
                      delivered_items=entries+tr["delivered_skills"])
            return entries, (compact(chosen) if chosen else ""), tr
        m.decide = decide

    def observe(self,h,event,row):
        # The service transaction already committed request, answer and feedback to the raw archive.
        pass


class Skills(Reader):
    name = "AutoSkill"

    def __init__(self,args,root,factory):
        from src.agent.autoskill import AutoSkillAgent, AutoSkillAgentConfig
        from autoskill.llm.generic import GenericChatLLM
        from autoskill.embeddings.generic import GenericEmbedding
        self.root = root
        config = load(args.benchmark_root/"code/configs/memory_systems/autoskill_without_library.json")
        config.update(memory_cache_dir=str(root.resolve()),user_id="memorybench",skill_scope="user",include_libraries=False)
        config["llm_config"].update(model=args.actor_model,vllm_base_url=args.actor_url)
        config["autoskill_llm_config"].update(model=args.manager_model,base_url=args.manager_url,max_tokens=2048)
        config["autoskill_embeddings_config"].update(model=args.embedding_model,base_url=args.embedding_url)
        # A single SDK instance per process. Use the same local endpoints and metering,
        # without replacing SDK extraction, maintenance, retrieval or query rewriting.
        def post(sdk, *, payload, stream):
            if stream:
                raise ValueError("Nonstreaming SDK required")
            call = dict(payload,model=args.manager_model,chat_template_kwargs={"enable_thinking":False})
            r = factory.client._post(args.manager_url, "/chat/completions", "autoskill_manager", call)
            return json.dumps(r,ensure_ascii=False)
        def embed(sdk,texts):
            return [factory.embed([t[:10000]])[0] for t in texts]
        GenericChatLLM._post_json = post
        GenericEmbedding.embed = embed
        self.agent = AutoSkillAgent(AutoSkillAgentConfig(**config))
        if self.agent.query_rewriter is None:
            raise RuntimeError("AutoSkill rewrite setup failed")
        save(root/"parameters.json",config)

    def ingest(self,event,messages,actual_feedback=None):
        from src.agent.autoskill import _normalize_messages, _top_reference_from_hits
        receipt = self.root/"events"/(event+".json")
        if receipt.exists():
            return
        agent = self.agent
        norm = _normalize_messages(messages)[-agent.config.ingest_window:]
        q = next((x["content"] for x in reversed(norm) if x["role"]=="user"),"")
        hits = agent.retrieve_memory(q,messages=norm) if q else []
        metadata = dict(channel="memorybench_on_policy" if actual_feedback is not None else "memorybench_off_policy",
                        conversation_idx=event,extraction_reference=_top_reference_from_hits(
                            hits,user_id=agent.config.user_id))
        if actual_feedback is not None:
            metadata["observed_feedback"] = actual_feedback
            if not actual_feedback.get("text") and actual_feedback.get("actions"):
                norm.append(dict(role="user",content=compact(dict(actions=actual_feedback["actions"]))))
        updated = agent.sdk.ingest(user_id=agent.config.user_id,messages=norm,metadata=metadata)
        save(receipt,dict(event=event,updated=[dict(id=k.id,version=str(k.version)) for k in updated or []],
                          answer_ref=(actual_feedback or {}).get("reply_to")))

    def observe(self,h,event,row):
        answer, = row["answers"]
        fb = answer["feedback"]
        if fb is None or fb["reply_to"]!=answer["ref"]:
            raise ValueError("Missing actual feedback")
        self.ingest(event,row["dialog"],fb)


def make(arm,args,plan,data,factory,root,warm):
    if arm=="MemRSI":
        from . import memrsi
        return memrsi.make(arm,args,plan,data,factory,root,warm)
    if arm=="Vanilla":
        reader = Reader()
        reader.name = arm
        return reader
    if arm=="RAG":
        reader = Reader()
        if plan["retrieval_dev"]:
            reader.sparse_weight = tune(factory,data,plan["retrieval_dev"],root/"selection.json")
        else:
            reader.sparse_weight = plan.get("sparse_weight",1.)
            save(root/"selection.json",dict(n_dev=0,sparse_weight=reader.sparse_weight,selection="fixed"))
        return reader
    reader = Skills(args,root,factory)
    for j,(n,i) in enumerate(warm):
        reader.ingest(f"warm/{n}/{i}",history(data,n,i))
        if not j or (j+1)%10==0:
            print(plan["domain"],"AutoSkill warm",j+1,flush=True)
    return reader
