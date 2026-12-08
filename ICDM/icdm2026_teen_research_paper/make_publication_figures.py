"""Create publication-ready versions of the three figures used by main.tex."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image, ImageChops, ImageEnhance, ImageFilter


HERE = Path(__file__).resolve().parent


def save_pipeline() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(7.15, 2.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3)
    ax.axis("off")

    boxes = [
        (0.15, "Forum comments\n(2018--2024)"),
        (2.15, "LLM sentiment\nscoring"),
        (4.15, "Daily sentiment\nfactor $S_t$"),
        (6.15, "60-day feature\nsequence"),
        (8.15, "Two-layer LSTM\nnext-day forecast"),
    ]
    for x, label in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, 1.05), 1.65, 0.85,
                boxstyle="round,pad=0.08,rounding_size=0.08",
                linewidth=1.0, edgecolor="#333333", facecolor="#f4f6f8",
            )
        )
        ax.text(x + 0.825, 1.475, label, ha="center", va="center")
    for x in (1.82, 3.82, 5.82, 7.82):
        ax.annotate("", xy=(x + 0.28, 1.475), xytext=(x, 1.475),
                    arrowprops={"arrowstyle": "-|>", "lw": 1.0, "color": "black"})

    ax.annotate("Market features: closing price and daily change",
                xy=(6.98, 1.95), xytext=(6.98, 2.55), ha="center",
                arrowprops={"arrowstyle": "-|>", "lw": 0.9, "color": "black"})
    ax.text(5.0, 0.48,
            "Matched ablation: identical settings; only the sentiment input changes",
            ha="center", va="center", fontsize=8.5)
    fig.tight_layout(pad=0.15)
    fig.savefig(HERE / "pipeline_hq.pdf", bbox_inches="tight")
    fig.savefig(HERE / "pipeline_hq.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def enhance(source: str, target: str) -> None:
    image = Image.open(HERE / source).convert("RGB")
    background = Image.new("RGB", image.size, "white")
    bbox = ImageChops.difference(image, background).getbbox()
    if bbox:
        margin = 20
        bbox = (max(0, bbox[0] - margin), max(0, bbox[1] - margin),
                min(image.width, bbox[2] + margin), min(image.height, bbox[3] + margin))
        image = image.crop(bbox)
    image = image.resize((image.width * 2, image.height * 2), Image.Resampling.LANCZOS)
    image = ImageEnhance.Contrast(image).enhance(1.06)
    image = image.filter(ImageFilter.UnsharpMask(radius=1.2, percent=135, threshold=2))
    image.save(HERE / target, format="PNG", dpi=(600, 600), optimize=True)


def save_shap_summary() -> None:
    """Keep the original SHAP points and replace blurred labels with vector text."""
    image = Image.open(HERE / "shap_summary_source.jpg").convert("RGB")
    # Remove empty outer margins from the clearer archived export.
    image = image.crop((60, 10, 1320, 640))
    width = 7.15
    fig = plt.figure(figsize=(width, width * image.height / image.width))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.imshow(image)
    ax.axis("off")

    # The archived files contain only this raster plot, not the SHAP arrays.
    # Cover its blurred annotations while leaving every plotted point unchanged.
    fig.patches.extend([
        Rectangle((0, 0), 0.91, 0.125, transform=fig.transFigure,
                  facecolor="white", edgecolor="none", zorder=3),
        Rectangle((0, 0.12), 0.12, 0.79, transform=fig.transFigure,
                  facecolor="white", edgecolor="none", zorder=3),
        Rectangle((0.90, 0), 0.10, 1, transform=fig.transFigure,
                  facecolor="white", edgecolor="none", zorder=3),
        Rectangle((0.12, 0.91), 0.78, 0.09, transform=fig.transFigure,
                  facecolor="white", edgecolor="none", zorder=3),
    ])

    fig.text(0.51, 0.962, "SHAP Summary: Sentiment-Enhanced LSTM",
             ha="center", va="center", fontsize=13, zorder=4)

    fig.text(0.112, 0.725, "Closing price", ha="right", va="center",
             fontsize=8.2, zorder=4)
    fig.text(0.112, 0.522, "Price change", ha="right", va="center",
             fontsize=8.2, zorder=4)
    fig.text(0.112, 0.317, "Sentiment", ha="right", va="center",
             fontsize=8.2, zorder=4)

    x_positions = [0.214, 0.374, 0.533, 0.692, 0.851]
    x_labels = ["-0.02", "-0.01", "0.00", "0.01", "0.02"]
    fig.lines.append(plt.Line2D([0.124, 0.884], [0.123, 0.123],
                                transform=fig.transFigure, color="#555555",
                                linewidth=0.65, zorder=4))
    for x, label in zip(x_positions, x_labels):
        fig.lines.append(plt.Line2D([x, x], [0.123, 0.116],
                                    transform=fig.transFigure, color="#555555",
                                    linewidth=0.55, zorder=4))
        fig.text(x, 0.088, label, ha="center", va="center",
                 fontsize=8.5, zorder=4)
    fig.text(0.51, 0.035, "SHAP value (impact on model output)",
             ha="center", va="center", fontsize=9.5, zorder=4)

    colorbar_ax = fig.add_axes((0.928, 0.124, 0.008, 0.79), zorder=4)
    gradient = np.linspace(0, 1, 512).reshape(-1, 1)
    cmap = LinearSegmentedColormap.from_list(
        "shap", ["#1696f3", "#7040c8", "#ff0051"]
    )
    colorbar_ax.imshow(gradient, aspect="auto", origin="lower", cmap=cmap)
    colorbar_ax.axis("off")
    fig.text(0.941, 0.916, "High", ha="left", va="center", fontsize=8, zorder=4)
    fig.text(0.941, 0.121, "Low", ha="left", va="center", fontsize=8, zorder=4)
    fig.text(0.975, 0.520, "Feature value", rotation=90,
             ha="center", va="center", fontsize=9, zorder=4)

    fig.savefig(HERE / "shap_summary_vector.pdf", dpi=600)
    fig.savefig(HERE / "shap_summary_vector.png", dpi=600)
    plt.close(fig)


def main() -> None:
    save_pipeline()
    save_shap_summary()
    enhance("temporal_shap_side_by_side_v5.png", "temporal_shap_hq.png")


if __name__ == "__main__":
    main()
