"""Matplotlib charts for the Results Dashboard (rendered to PNG files)."""
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no GUI needed
import matplotlib.pyplot as plt  # noqa: E402

GREEN = "#1f7a4d"
GREY = "#5b6b62"


def _style(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, fontsize=11, color="#1c2a22", loc="left")
    ax.set_xlabel(xlabel, color=GREY)
    ax.set_ylabel(ylabel, color=GREY)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=GREY)


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def build(records, out_dir):
    """Create charts from history records. Returns [{title, file, alt}, ...]."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):
        old.unlink()
    made = []

    if records:
        counts = Counter(r["module"] for r in records)
        names = {"detection": "Disease detection", "severity": "Severity", "risk": "Risk"}
        keys = [k for k in ("detection", "severity", "risk") if counts.get(k)]
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.bar([names[k] for k in keys], [counts[k] for k in keys], color=GREEN)
        _style(ax, "Analyses run, by module", ylabel="Count")
        ax.yaxis.get_major_locator().set_params(integer=True)
        _save(fig, out_dir / "analyses_by_module.png")
        made.append({"title": "Analyses by module", "file": "analyses_by_module.png",
                     "alt": "Bar chart of analyses run per module"})

    labels = Counter(r["details"].get("label") for r in records
                     if r["module"] == "detection" and r["details"].get("label"))
    if labels:
        top = labels.most_common(8)
        fig, ax = plt.subplots(figsize=(5.6, 3.2))
        ax.barh([t[0][:38] for t in reversed(top)], [t[1] for t in reversed(top)], color=GREEN)
        _style(ax, "Most frequent predicted classes", xlabel="Count")
        ax.xaxis.get_major_locator().set_params(integer=True)
        _save(fig, out_dir / "detected_classes.png")
        made.append({"title": "Predicted classes", "file": "detected_classes.png",
                     "alt": "Horizontal bar chart of most frequently predicted classes"})

    sev = [r["details"]["severity_percent"] for r in reversed(records)
           if r["module"] == "severity" and "severity_percent" in r["details"]]
    if sev:
        fig, ax = plt.subplots(figsize=(5.6, 3.2))
        ax.bar(range(1, len(sev) + 1), sev, color=GREEN)
        _style(ax, "Measured severity per analysis", xlabel="Analysis number (oldest first)",
               ylabel="Lesion area (%)")
        ax.set_ylim(0, max(100, max(sev) * 1.05))
        _save(fig, out_dir / "severity_values.png")
        made.append({"title": "Measured severity", "file": "severity_values.png",
                     "alt": "Bar chart of measured lesion area percentage per analysis"})

    risk = [r["details"] for r in reversed(records) if r["module"] == "risk"]
    cats = Counter(d.get("category") for d in risk if d.get("category"))
    scores = [d["score"] for d in risk if "score" in d]
    if cats:
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.bar(list(cats.keys()), list(cats.values()), color=GREEN)
        _style(ax, "Predicted risk categories", ylabel="Count")
        ax.yaxis.get_major_locator().set_params(integer=True)
        _save(fig, out_dir / "risk_values.png")
        made.append({"title": "Risk categories", "file": "risk_values.png",
                     "alt": "Bar chart of predicted risk categories"})
    elif scores:
        fig, ax = plt.subplots(figsize=(5.6, 3.2))
        ax.plot(range(1, len(scores) + 1), scores, marker="o", color=GREEN)
        _style(ax, "Predicted risk score", xlabel="Analysis number (oldest first)", ylabel="Score")
        _save(fig, out_dir / "risk_values.png")
        made.append({"title": "Risk scores", "file": "risk_values.png",
                     "alt": "Line chart of predicted risk scores"})
    return made
