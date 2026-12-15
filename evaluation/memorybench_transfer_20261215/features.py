"""Post-hoc audit features. These patterns are never used by Prepare or Update."""
import re

# First verbal feedback on first exposure to a service row. The three topics
# were chosen by inspecting the archived data and do not estimate prevalence.
THEMES = {
    "JRE-L": (r"\binstitutions?\b|\baffiliations?\b",),
    "JuDGE": (r"审判人员|审判长|审判员|书记员|人民陪审员",),
    "LimitGen-Syn": (r"data collection", r"pre[- ]?processing"),
}


def cue(dataset, text):
    return all(re.search(term, text, re.IGNORECASE) for term in THEMES[dataset])
