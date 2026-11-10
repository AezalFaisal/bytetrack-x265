"""Tables and figures for the paper."""
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

matplotlib.rcParams.update({"font.family": "serif", "font.size": 9, "axes.grid": True,
                            "grid.alpha": 0.3, "figure.dpi": 150, "savefig.bbox": "tight"})


def knee(df, metric="HOTA", tracker="byte"):
    """Knee of the metric-rate curve: the QP step with the largest loss per halving
    of bitrate. df needs columns qp, kbps, <metric>, tracker."""
    d = df[(df.tracker == tracker) & df.qp.notna() & (df.qp > 0)].sort_values("qp")
    rows = []
    for (_, a), (_, b) in zip(d.iterrows(), d.iloc[1:].iterrows()):
        halvings = np.log2(a.kbps / b.kbps)
        rows.append({"step": f"QP{int(a.qp)}->QP{int(b.qp)}", "drop": a[metric] - b[metric],
                     "halvings": halvings, "drop_per_halving": (a[metric] - b[metric]) / halvings})
    t = pd.DataFrame(rows)
    return t, (t.loc[t.drop_per_halving.idxmax(), "step"] if len(t) else None)


def plot_rate_curves(df, path, metrics=("HOTA", "MOTA", "IDF1"), trackers=None):
    trackers = trackers or list(df.tracker.unique())
    fig, axs = plt.subplots(1, len(metrics), figsize=(2.4 * len(metrics), 2.2))
    for ax, m in zip(np.atleast_1d(axs), metrics):
        for t in trackers:
            d = df[(df.tracker == t) & df.kbps.notna() & (df.qp > 0)].sort_values("kbps")
            ax.plot(d.kbps, d[m], marker="o", ms=3, label=t)
            clean = df[(df.tracker == t) & (df.variant == "clean")]
            if len(clean):
                ax.axhline(float(clean[m].iloc[0]), ls="--", lw=0.7, color=ax.lines[-1].get_color())
        ax.set_xscale("log"); ax.set_xlabel("Bitrate (kbps)"); ax.set_ylabel(m)
    np.atleast_1d(axs)[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path); return fig


def plot_split(df, path, tracker="byte"):
    d = df[(df.tracker == tracker) & (df.qp > 0)].sort_values("qp")
    fig, axs = plt.subplots(1, 2, figsize=(5, 2.2))
    axs[0].plot(d.qp, d.DetA, marker="o", ms=3, label="DetA")
    axs[0].plot(d.qp, d.AssA, marker="s", ms=3, label="AssA")
    axs[0].set_xlabel("QP"); axs[0].set_ylabel("Score"); axs[0].legend(fontsize=7)
    if "AP50" in d:
        axs[1].plot(d.qp, d.AP50, marker="o", ms=3, color="C2")
        axs[1].set_xlabel("QP"); axs[1].set_ylabel("Detection AP50")
    fig.tight_layout(); fig.savefig(path); return fig


def loss_split(df, tracker="byte"):
    """Share of the HOTA loss (vs the LL anchor) carried by DetA and AssA.
    HOTA = sqrt(DetA*AssA), so log HOTA splits exactly into two halves."""
    d = df[df.tracker == tracker].set_index("variant")
    ref = d.loc["LL"]
    rows = []
    for v, r in d.iterrows():
        if v in ("clean", "LL") or r.qp is None or not r.qp > 0:
            continue
        if min(r.DetA, r.AssA) <= 0:
            ld = la = tot = np.nan          # tracker collapsed; the split is undefined
        else:
            ld = 0.5 * np.log(ref.DetA / r.DetA)
            la = 0.5 * np.log(ref.AssA / r.AssA)
            tot = ld + la
        rows.append({"variant": v, "qp": r.qp, "HOTA_loss": ref.HOTA - r.HOTA,
                     "det_share_%": 100 * ld / tot if tot and np.isfinite(tot) else np.nan,
                     "ass_share_%": 100 * la / tot if tot and np.isfinite(tot) else np.nan})
    return pd.DataFrame(rows).sort_values("qp")
