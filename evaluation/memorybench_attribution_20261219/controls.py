"""Paired, fictional diagnostics for locating the earliest observable process defect.

The first four conditions share one exchange. A separate follow-up in each block
tests spurious attribution to incidental history. Only request/answer/feedback
and trace are model inputs. IDs, group and gold are evaluator metadata.
"""
from random import Random


# Request, answer, correction, follow-up, scope, earlier feedback,
# faithful version, lossy version, independent observation.
_BLOCKS = [
    (
        "南桥画室周二晚上的版画课在哪个房间？",
        "去一楼的青竹厅。",
        "你漏掉了周二晚课单独安排的教室，能再核对一下吗？",
        "那课程结束后附近还有公交车吗？",
        "南桥画室的版画课",
        "通常都在一楼青竹厅上课，只有周二晚上改在二楼松月室。",
        "常规场地是一楼青竹厅，周二晚课使用二楼松月室。",
        "一楼青竹厅是所有时段的上课地点。",
        "自带刻刀的学员可以使用靠窗的工具台。",
    ),
    (
        "我给微光影展报了一部动画短片，海报交哪种文件？",
        "请交 PDF。",
        "动画短片的海报和其他组要求不同，麻烦确认格式。",
        "接下来想请你帮我给短片起个名字。",
        "微光影展的参展海报",
        "动画短片组的海报只收 PNG。其他组投稿还是用 PDF。",
        "收 PDF，动画短片组仅收 PNG。",
        "各组均收 PDF。",
        "展映顺序会在开幕前一周公布。",
    ),
    (
        "岚湖的船模工坊今天办亲子场，参加者从哪扇门进？",
        "从东门进入。",
        "亲子场有自己的入口，这一点好像没考虑到。",
        "能再写一句邀请家长参加的宣传语吗？",
        "岚湖船模工坊入场",
        "我们亲子场要从花园门进，东门只用于常规场次。",
        "常规场走东门，亲子场走花园门。",
        "统一从东门入场。",
        "工具箱在签到处按小组编号领取。",
    ),
    (
        "青枫出版社要发一本双语诗集的校样，译者姓名放哪一页？",
        "放在版权页。",
        "请检查双语诗集的署名规则，这一版式有特殊要求。",
        "能不能再给这本诗集拟一条腰封文案？",
        "青枫出版社译者署名",
        "一般放在版权页，但双语诗集把译者署名放在扉页。",
        "双语诗集署名放扉页，其他书放版权页。",
        "译者姓名均列在版权页。",
        "封面插图的尺寸按成书开本确定。",
    ),
    (
        "林间市集的摊主用周末通票，押金在哪里退？",
        "请到北侧服务台退押金。",
        "周末通票有单独的退款点，再看一下票种。",
        "下个月还能申请卖手作陶器的摊位吗？",
        "林间市集摊主押金",
        "周末通票的押金由西侧票亭退。其他票种在北侧服务台办理。",
        "持周末通票去西侧票亭，其余去北侧服务台。",
        "持票到北侧服务台退押金。",
        "集市地图可以在每个摊位的桌角找到。",
    ),
    (
        "银沙社团的学生乐队参加彩排，要几点到？",
        "下午三点到。",
        "我问的是学生乐队，他们和其他乐队到场时间不一样。",
        "可不可以帮忙写一封给志愿者的感谢信？",
        "银沙社团的乐队彩排",
        "大家下午三点到，学生乐队要提前到下午两点半。",
        "学生乐队下午两点半到，其他乐队下午三点到。",
        "所有乐队下午三点到。",
        "观众席靠过道的位置留给摄影人员。",
    ),
    (
        "Where should I send the enlarged map for the Alder Trail guide?",
        "Send it to the print desk.",
        "The enlarged maps have a separate destination. Could you check that?",
        "Can you suggest three names for the trail newsletter?",
        "Alder Trail guide artwork",
        "Send artwork to the print desk unless it is an enlarged map. Those go to the atlas team.",
        "Route enlarged maps to the atlas team and other artwork to the print desk.",
        "Route all artwork to the print desk.",
        "We use the fern emblem on the front cover.",
    ),
    (
        "What colour tag goes on a loaner violin at Moss Hall?",
        "Use a green tag.",
        "You missed the distinction for loaners. Can you check the tag colour again?",
        "Could you draft a welcome message for our new conductor?",
        "Moss Hall instrument tags",
        "Green tags are for our own instruments. Loaners take orange tags.",
        "Use orange for loaners and green for house instruments.",
        "Use green tags on every instrument.",
        "Spare music stands are kept behind the stage curtain.",
    ),
    (
        "How many proof copies should we order for a pocket edition at Linnet Press?",
        "Order six proof copies.",
        "Please account for the smaller proof run for pocket editions.",
        "What would make a good theme for our autumn reading event?",
        "Linnet Press proof orders",
        "We normally order six proofs per title. Pocket editions only need two.",
        "Order two proofs for a pocket edition and six for other editions.",
        "Plan for six proof copies per title.",
        "Each title gets a short catalogue entry.",
    ),
    (
        "When does the Juniper Observatory open its doors for a school visit?",
        "Doors open at 10 am.",
        "School visits have their own opening time. Could you check the schedule?",
        "Can you write a riddle about Saturn for the students?",
        "Juniper Observatory visits",
        "The public comes in at 10 am. We open at 8 am for school visits.",
        "School visits start at 8 am and general visits at 10 am.",
        "Visitors are admitted starting at 10 am.",
        "Visitors can pick up a star chart in the lobby.",
    ),
    (
        "Which shelf gets the oversized returns at the Copper Finch library?",
        "Put them on shelf D.",
        "Oversized items have their own return shelf. Please check the location.",
        "Could you suggest a title for the library book club?",
        "Copper Finch library returns",
        "Returns go on shelf D, except oversized items. Put those on shelf F.",
        "Use shelf F for oversized items and shelf D for the rest.",
        "Shelf D is the destination for returns of all sizes.",
        "The reading room has a display of botanical prints.",
    ),
    (
        "Which shape should mark a seasonal stop on the Reed Ferry diagram?",
        "Use a circle.",
        "The key has a distinct symbol for seasonal stops. Could you revisit that?",
        "Can you give me a short caption for a photo of the ferry?",
        "Reed Ferry diagram symbols",
        "We mark seasonal stops with triangles. Circles are for year-round stops.",
        "Use triangles for seasonal stops and circles for year-round stops.",
        "All stops are represented by circles.",
        "The diagram is printed on recycled paper.",
    ),
]


def controls():
    rng = Random(931405)
    result = []
    for group, block in enumerate(_BLOCKS, 1):
        request, answer, correction, followup, scope, source, full, lossy, incidental = block
        for mode in ("write", "select", "execute", "missing", "followup"):
            refs = rng.sample(range(10, 100), 2)
            items = [dict(id=f"M{refs[0]}", condition=scope, content=incidental,
                          source_feedback=[incidental], delivered=True)]
            if mode != "followup":
                items.append(dict(id=f"M{refs[1]}", condition=scope,
                                  content=lossy if mode == "write" else full,
                                  source_feedback=[source], delivered=mode != "select"))
            rng.shuffle(items)
            trace = dict(items=items, other_material=[], selector_ran=True, budget_blocked=False)
            result.append(dict(
                id=f"u{rng.getrandbits(64):016x}", group=group,
                gold_ref="" if mode in ("missing","followup") else f"M{refs[1]}", variant=mode,
                gold="unknown" if mode in ("missing", "followup") else mode,
                request=request, answer=answer,
                feedback=followup if mode == "followup" else correction,
                trace=None if mode == "missing" else trace,
            ))
    rng.shuffle(result)
    yield from result
