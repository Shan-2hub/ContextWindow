from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent

def make_chart(result: dict) -> Path:
    quality = result["quality_comparison"]
    labels = ["Truncation only", "Rolling summary"]
    scores = [quality["truncation_only"]["accuracy"] * 100, quality["rolling_summary"]["accuracy"] * 100]
    fig, ax = plt.subplots(figsize=(8.4, 4.7))
    bars = ax.bar(labels, scores)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Exact-match recall (%)")
    ax.set_title("Recall of five seeded facts after 200 conversation turns")
    ax.grid(axis="y", alpha=.22)
    for bar, score in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width()/2, score + 2, f"{score:.0f}%", ha="center", weight="bold")
    fig.tight_layout()
    out = ROOT / "reports" / "quality_delta.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out
