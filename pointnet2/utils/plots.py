"""Plots used by the notebooks."""
import matplotlib.pyplot as plt
import numpy as np


def plot_pairs(photos, clouds, titles):
    """One column per sample: photo, the face cloud from the front, and from the side.

    photos: uint8 [3, H, W]; clouds: [N, 7] (xyz, normals, curvature). Colour shows curvature. In a
    correct cloud the face is upright, and in the side view the nose points right.
    """
    fig, axes = plt.subplots(3, len(photos), figsize=(2.8 * len(photos), 8.4), squeeze=False)
    for column, (photo, c, title) in enumerate(zip(photos, clouds, titles)):
        axes[0, column].imshow(np.asarray(photo).transpose(1, 2, 0))
        axes[0, column].set_title(title)
        c = np.asarray(c)
        for row, across in ((1, 0), (2, 2)):   # front: x across; side: z across
            order = np.argsort(c[:, 2] if row == 1 else -c[:, 0])
            axes[row, column].scatter(c[order, across], c[order, 1], c=c[order, 6], s=3, cmap="viridis")
            axes[row, column].set(xlim=(-1, 1), ylim=(-1, 1), aspect="equal")
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
    for row, name in enumerate(("photo", "depth, front", "depth, side")):
        axes[row, 0].set_ylabel(name)
    plt.tight_layout(); plt.show()


def plot_scores(panels, threshold_far=0.01):
    """Score histograms. panels: {method: {"different people": scores, "same person": ..., attack: ...}}."""
    fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 3.8), squeeze=False)
    lowest = min(np.min(scores) for groups in panels.values() for scores in groups.values())
    bins = np.linspace(min(lowest, -0.2), 1.001, 60)
    for ax, (method, groups) in zip(axes[0], panels.items()):
        for name, scores in groups.items():
            filled = name in ("different people", "same person")
            ax.hist(scores, bins=bins, density=True, label=name, alpha=0.5 if filled else 1,
                    histtype="stepfilled" if filled else "step", linewidth=1.8)
        ax.axvline(np.quantile(groups["different people"], 1 - threshold_far), color="black", ls="--", lw=1)
        ax.set(title=method, xlabel="similarity (dashed: accept threshold)")
    axes[0, 0].legend(fontsize=8)
    plt.tight_layout(); plt.show()
