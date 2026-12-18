"""Original unrestricted comparison for the December 18 API diagnostic only."""
from continual_harness.feedback_update import _schema as legacy_schema

JOINT_EDIT = """Compare the current feedback passage (focus), request and actual answer with the
earlier cases and active records. The destination is a first impression, including when it is
none. Reconsider it after comparison. Decide independently for each available slot. Multiple
slots can change together. Return [] for every slot without a supported change.

local: facts or corrections confined to this object.
method: a task operation for the answerer to perform on new material.
memory_policy: a private decision about how to store, revise, scope or retire experience.
context_policy: a private decision about how to retrieve, check, select or omit evidence.

For each policy, look for an explicit instruction about that procedure, or compare independent
cases for the same concrete decision that the manager could improve. State which evidence to
inspect and how it would change that decision. A repeated task requirement alone belongs in
method. A topic match, vague dislike or unrelated follow-up gives no support. Never just
relabel task content as a policy. Missing selection or write traces mean unknown actions.
Do not blame an unseen retrieval or write. A prospective check can be supported without
asserting what caused a past answer.

Use add for a new rule, update for a correction of the same rule at the same scope, delete
only for an explicit withdrawal. Preserve still-valid limits and exceptions. Keep each
condition and content concise. Never transfer old facts or infer preferences across users.
The focus passage is linked to each edit automatically. For a cross-case inference cite the
earlier feedback ID in also. Both passages must support the same decision independently.
Use an empty also for direct support. A general rule based on one passage requires an explicit
general instruction. If adopted is available, list only the memory policies actually used
to make these edits. Prior context policies are for comparison, not adoption during writing."""

def _schema(slots, previous, policies, *, joint=False):
    schema = legacy_schema(slots, previous, policies)
    if joint and previous and "local" in slots:
        for choice in schema["properties"]["local"]["items"]["anyOf"]:
            if "also" in choice["properties"]:
                choice["properties"]["also"]["enum"] = [""]
    return schema
