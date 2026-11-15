"""
Paper figures (vector PDF, IEEE single-column width) from the result CSVs.

  Fig. 2  fig_quality.pdf    E2: median amplification over uniform guessing vs F, per encoding
                             (p=3 solid with IQR band, p=1 dashed); simulated annealing (binary
                             energy) for reference; dashed line = uniform guessing.
  Fig. 3  fig_resources.pdf  (a) E3: median heavy-hex two-qubit gates vs F, exact penalty,
                             K=4 (solid) and K=8 (dashed); (b) E6: mean restriction loss and
                             zero-loss share vs K.
  Fig. 4  fig_noise.pdf      E4 vs ESP: (a) retention (noisy / noiseless P(opt)), binary only,
                             where every bitstring is valid so retention is well defined; (b) noisy
                             amplification over uniform guessing, all encodings (retention is not
                             meaningful when the noiseless P(opt) is already below uniform).
                             E5 hardware points with 95% intervals are added when available.

Palette: categorical slots 1-3 of the reference palette (validated: CVD dE >= 9.2, normal
>= 27.6; aqua below 3:1 contrast -> every series also has its own marker, line style and a
legend, so identity never relies on color alone, also in grayscale print).

Usage (from repo root): python experiments/make_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                             # noqa: E402
import pandas as pd                                                         # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R, OUT = ROOT / "results", ROOT / "paper" / "figures"
COL_W = 3.45                       # IEEE column width (in)

STYLE = {  # fixed order: slot 1 blue, slot 2 orange, slot 3 aqua
    "binary": dict(color="#2a78d6", marker="o", label="Binary"),
    "onehot_xy": dict(color="#eb6834", marker="s", label="One-hot + XY"),
    "onehot_penalty": dict(color="#1baf7a", marker="^", label="One-hot + penalty"),
}
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dd"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "lines.linewidth": 1.4, "lines.markersize": 4.5,
})


def ring(**kw):
    """Markers get a thin surface-colored ring so overlapping points stay separable."""
    return dict(markeredgecolor="white", markeredgewidth=0.8, **kw)


# ----------------------------------------------------------------------------- Fig. 2
def fig_quality():
    q, c = pd.read_csv(R / "e2_qaoa.csv"), pd.read_csv(R / "e2_classical.csv")
    k = ["topo", "rho", "ftype", "F", "i"]
    m = q.merge(c[k + ["uniform_p_opt"]], on=k)
    m["amp"] = m.p_opt / m.uniform_p_opt
    r = m[(m.method == "qaoa") & (m.stage == "refined")]
    fig, ax = plt.subplots(figsize=(COL_W, 2.25))
    ax.axhline(1, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.text(6.08, 1, "uniform\nguessing", color=MUTED, fontsize=6.5, va="center", ha="left")
    for enc, st in STYLE.items():
        for p, ls, lw, alpha in ((3, "-", 1.4, 1.0), (1, (0, (2, 2)), 1.0, 0.85)):
            g = r[(r.enc == enc) & (r.p == p)].groupby("F").amp
            med = g.median()
            ax.plot(med.index, med.values, ls=ls, lw=lw, color=st["color"], alpha=alpha,
                    marker=st["marker"] if p == 3 else None, **(ring() if p == 3 else {}),
                    label=f"{st['label']}" if p == 3 else None)
            if p == 3:
                ax.fill_between(med.index, g.quantile(0.25).values, g.quantile(0.75).values,
                                color=st["color"], alpha=0.12, lw=0)
    sa = m[(m.method == "sa") & (m.enc == "binary")].groupby("F").amp.median()
    ax.plot(sa.index, sa.values, color=INK, lw=1.0, ls=(0, (1, 1.5)), marker="D", markersize=3.5,
            **ring(), label="Simulated annealing (per read)")
    ax.set_yscale("log")
    ax.set_xticks([3, 4, 5, 6])
    ax.set_xlim(2.8, 6.75)
    ax.set_xlabel("Flows restored jointly, $F$")
    ax.set_ylabel("$P(\\mathrm{opt})$ / uniform guessing")
    h, lab = ax.get_legend_handles_labels()
    h.append(plt.Line2D([], [], color=MUTED, lw=1.0, ls=(0, (2, 2))))
    lab.append("QAOA $p{=}1$ (dashed); $p{=}3$ solid")
    ax.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 1.32), ncol=2, handlelength=2.2,
              columnspacing=1.0)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_quality.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------- Fig. 3
def fig_resources():
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL_W, 2.0), gridspec_kw=dict(width_ratios=[1.35, 1]))
    for fname, ls, k in (("e3_resources_cover.csv", "-", 4), ("e3_resources_cover_k8.csv", (0, (3, 2)), 8)):
        d = pd.read_csv(R / fname)
        for enc, st in STYLE.items():
            g = d[d.enc == enc].groupby("F").hh_twoq.median()
            a.plot(g.index, g.values, ls=ls, color=st["color"], marker=st["marker"],
                   **ring(), label=st["label"] if k == 4 else None)
    a.set_yscale("log")
    a.set_xticks([2, 3, 4, 5, 6])
    a.set_xlabel("$F$")
    a.set_ylabel("Two-qubit gates (heavy-hex)")
    a.set_title("(a) solid $K{=}4$, dashed $K{=}8$", loc="left", color=INK)
    fig.legend(*a.get_legend_handles_labels(), loc="upper center", ncol=3, handlelength=1.6,
               fontsize=6.5, bbox_to_anchor=(0.5, 1.0), columnspacing=0.9)
    e6 = pd.read_csv(R / "e6_candidate_restriction.csv")
    g = e6.groupby("K").agg(loss=("loss", "mean"), zero=("loss", lambda x: (x <= 1e-9).mean()))
    b.plot(g.index, 100 * g.loss, color=INK, marker="o", **ring(), label="mean loss")
    b.plot(g.index, 100 * (1 - g.zero), color=MUTED, marker="x", ls=(0, (2, 2)), lw=1.0,
           label="instances with loss")
    b.set_xticks(list(g.index))
    b.set_xlabel("Options per flow, $K$")
    b.set_ylabel("%")
    b.set_title("(b) restriction loss", loc="left", color=INK)
    b.legend(loc="upper right", handlelength=1.6, fontsize=6.5)
    fig.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "fig_resources.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------- Fig. 4
def fig_noise():
    d = pd.read_csv(R / "e4_noise.csv")
    s = d[d.simulated]
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL_W, 1.95), sharex=True)
    g = s[s.enc == "binary"]
    st = STYLE["binary"]
    a.plot(g.esp, g.retention, ls="none", color=st["color"], marker=st["marker"], alpha=0.85, **ring(),
           label="Binary (sim.)")
    a.axhline(1, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    a.set_ylabel(r"Retention of $P(\mathrm{opt})$")
    a.set_title("(a) binary: noisy / noiseless", loc="left", color=INK)
    for enc, st in STYLE.items():
        g = s[s.enc == enc]
        b.plot(g.esp, g.noisy_amp, ls="none", color=st["color"], marker=st["marker"], alpha=0.85, **ring(),
               label=st["label"])
    b.axhline(1, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    b.text(2e-13, 1.25, "uniform guessing", color=MUTED, fontsize=6, va="bottom")
    b.set_yscale("log")
    b.set_ylabel(r"Noisy $P(\mathrm{opt})$ / uniform")
    b.set_title("(b) all encodings", loc="left", color=INK)
    hw = R / "e5_hardware.csv"
    if hw.exists():
        e5 = pd.read_csv(hw)
        ideal = e5[e5.source == "ideal"].set_index("circuit").p_opt
        for src, mk, col, lab in (("HW ibm_kingston", "*", INK, "ibm_kingston"),
                                  ("HW AQT IBEX Q1", "P", "#6250d6", "AQT IBEX Q1")):
            h = e5[e5.source == src]
            if h.empty or "esp" not in h or h.esp.isna().all():
                continue
            ret = h.p_opt.values / ideal.loc[h.circuit].values
            a.errorbar(h.esp, ret, yerr=[ret - h.ci_lo.values / ideal.loc[h.circuit].values,
                                         h.ci_hi.values / ideal.loc[h.circuit].values - ret],
                       ls="none", color=col, marker=mk, markersize=6.5, elinewidth=0.8, capsize=1.5,
                       label=f"{lab} (HW)", zorder=5)
            amp = h.amp.values
            b.errorbar(h.esp, amp, yerr=[amp - h.ci_lo.values / h.uniform.values, h.ci_hi.values / h.uniform.values - amp],
                       ls="none", color=col, marker=mk, markersize=6.5, elinewidth=0.8, capsize=1.5, zorder=5)
    for ax in (a, b):
        ax.set_xscale("log")
        ax.set_xlabel("ESP")
    a.legend(loc="upper left", handlelength=1.2, fontsize=6.2)
    b.legend(loc="lower left", handlelength=1.2, fontsize=6.2)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(OUT / "fig_noise.pdf")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig_quality()
    fig_resources()
    fig_noise()
    print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))


if __name__ == "__main__":
    main()
