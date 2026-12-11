"""Keep machine-generated artifacts out of the presentation reports directory."""
from pathlib import Path

REPORTS = Path(__file__).resolve().parents[2] / "results"


def artifact_path(value):
    path = Path(value).resolve()
    reports = REPORTS.resolve()
    if path == reports or reports in path.parents:
        raise ValueError("results/ is reserved for Markdown reports; write experiment artifacts to experimens/.")
    return path
