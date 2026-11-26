"""
Every number quoted in the paper, computed from the result CSVs (no number is typed into the paper by hand).

Writes
  paper/numbers.tex           \\newcommand macros, e.g. \\EtwoAmpBinaryFsixPthree
  results/frozen_numbers.csv  macro, value, raw value, source, definition
Never type a result into the paper by hand; use a macro from here.

Usage (from repo root): python experiments/make_numbers.py
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
WORD = {0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
        8: "eight", 9: "nine", 10: "ten", 12: "twelve", 16: "sixteen", 20: "twenty"}
ENC = {"binary": "Binary", "onehot_xy": "Xy", "onehot_penalty": "Pen"}
QUANTUM_TOPOS = ("polska", "nobel-germany")

rows: list[dict] = []


def r_half_up(x: float, nd: int) -> str:
    """Conventional rounding (62.5 -> 63), not Python's round-half-to-even."""
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def put(name: str, value, src: str, desc: str, fmt: str = "{:.2f}"):
    assert name.isalpha(), f"macro name must be letters only: {name}"
    assert not any(r["macro"] == name for r in rows), f"duplicate macro {name}"
    if isinstance(value, str):
        text = value
    elif fmt == "pct":
        text = f"{r_half_up(100 * value, 0)}\\%"
    elif fmt == "pct1":
        text = f"{r_half_up(100 * value, 1)}\\%"
    elif fmt == "amp":                       # 1 decimal; 2 significant digits below 1
        text = r_half_up(value, 1) if value >= 1 else f"{float(f'{value:.2g}'):g}"
    elif fmt == "int":
        text = f"{int(Decimal(repr(float(value))).quantize(Decimal(1), rounding=ROUND_HALF_UP)):,}".replace(",", "{,}")
    elif fmt == "sci":
        m, e = f"{value:.1e}".split("e")
        text = f"${m}\\times10^{{{int(e)}}}$"
    elif fmt in ("{:.0f}", "{:.1f}", "{:.2f}", "{:.3f}", "{:.4f}"):
        text = r_half_up(value, int(fmt[3]))
    else:
        text = fmt.format(value)
    rows.append(dict(macro=name, text=text, value=value if not isinstance(value, str) else np.nan,
                     source=src, definition=desc))


def rng(lo, hi, fmt="{:.1f}", unit=""):
    return f"{fmt.format(lo)}{unit}--{fmt.format(hi)}{unit}"


# ----------------------------------------------------------------------------- E1
def e1():
    d = pd.read_csv(R / "e1_raw.csv")
    d = d[d.built]
    put("EoneInstances", len(d), "e1_raw.csv", "E1 instances (pruned candidates, all topologies)", "int")
    q = d[d.topo.isin(QUANTUM_TOPOS)]
    put("EoneCoupledQ", q.coupled.mean(), "e1_raw.csv", "share coupled, polska+nobel-germany, all rho/F", "pct")
    hi = q[q.rho >= 0.7]
    put("EoneCoupledQhi", hi.coupled.mean(), "e1_raw.csv", "share coupled, polska+nobel, rho>=0.7", "pct")
    pol = d[(d.topo == "polska") & (d.rho == 0.9)]
    put("EoneCoupledPolskaNine", pol.coupled.mean(), "e1_raw.csv", "share coupled, polska rho=0.9", "pct")
    put("EoneGreedySubPolskaNine", (~pol.greedy_optimal).mean(), "e1_raw.csv",
        "greedy CSPF suboptimal share, polska rho=0.9", "pct")
    c = hi[hi.coupled]
    put("EoneGreedySubCoupled", (~c.greedy_optimal).mean(), "e1_raw.csv",
        "greedy suboptimal share among coupled instances, polska+nobel rho>=0.7", "pct")
    put("EoneGreedyGapMedCoupled", c[~c.greedy_optimal].greedy_gap.median(), "e1_raw.csv",
        "median greedy gap when suboptimal (coupled, polska+nobel, rho>=0.7)", "pct1")
    # service outcome where sequential CSPF is suboptimal (decision flows only)
    sv = c[~c.greedy_optimal]
    put("EoneSvcN", len(sv), "e1_raw.csv", "coupled instances (polska+nobel, rho>=0.7) where greedy is suboptimal", "int")
    put("EoneSvcMoreDrops", (sv.greedy_dropped > sv.opt_dropped).mean(), "e1_raw.csv",
        "share of those where greedy drops more flows than the optimum", "pct")
    put("EoneSvcFewerDrops", (sv.greedy_dropped < sv.opt_dropped).mean(), "e1_raw.csv",
        "share of those where greedy drops fewer flows than the optimum", "pct")
    put("EoneSvcRestOpt", sv.opt_restored.mean(), "e1_raw.csv",
        "mean share of decision-flow demand restored by the optimum (same instances)", "pct")
    put("EoneSvcRestGreedy", sv.greedy_restored.mean(), "e1_raw.csv",
        "mean share of decision-flow demand restored by greedy (same instances)", "pct")
    o = d[~d.topo.isin(QUANTUM_TOPOS)]
    put("EoneCoupledOther", o.coupled.mean(), "e1_raw.csv", "share coupled, geant+janos-us", "pct")
    put("EoneMilpMsMax", 1000 * d.opt_time_s.max(), "e1_raw.csv", "max candidate-MILP time (ms), E1", "int")
    put("EoneMilpMsMed", 1000 * d.opt_time_s.median(), "e1_raw.csv", "median candidate-MILP time (ms), E1", "{:.0f}")


# ----------------------------------------------------------------------------- E2
def e2():
    q, c = pd.read_csv(R / "e2_qaoa.csv"), pd.read_csv(R / "e2_classical.csv")
    k = ["topo", "rho", "ftype", "F", "i"]
    m = q.merge(c[k + ["uniform_p_opt", "uniform_tts99"]], on=k)
    m["amp"] = m.p_opt / m.uniform_p_opt
    put("EtwoInstances", c.shape[0], "e2_classical.csv", "E2 evaluation instances (48 per F)", "int")
    # encoding effect vs depth effect (conclusion, lesson 1)
    mr = m[(m.method == "qaoa") & (m.stage == "refined")]
    med = mr.groupby(["enc", "F", "p"]).amp.median().unstack("p")
    put("EtwoDepthEffectMax", (med[3] / med[1]).max(), "e2_qaoa.csv",
        "largest median-amplification ratio p=3 / p=1 over encodings and F", "{:.1f}")
    enc = med[3].unstack("enc")
    er = enc["binary"] / enc["onehot_penalty"]
    put("EtwoEncEffectRange", rng(er.min(), er.max(), "{:,.0f}").replace(",", "{,}"), "e2_qaoa.csv",
        "median amplification binary / one-hot+penalty at p=3, range over F")
    rq = q[(q.method == "qaoa") & (q.stage == "refined")]
    n_inst = rq.groupby("enc").apply(lambda g: g[k].drop_duplicates().shape[0])
    put("EtwoBinaryInstances", n_inst["binary"], "e2_qaoa.csv", "E2 instances run with binary (F=3-6)", "int")
    assert n_inst["onehot_penalty"] == n_inst["onehot_xy"]
    put("EtwoOnehotInstances", n_inst["onehot_xy"], "e2_qaoa.csv", "E2 instances run with each one-hot encoding (F=3-5)", "int")
    r = m[(m.method == "qaoa") & (m.stage == "refined")]
    for (enc, F, p), g in r.groupby(["enc", "F", "p"]):
        tag = f"{ENC[enc]}F{WORD[int(F)]}P{WORD[int(p)]}"
        put(f"EtwoAmp{tag}", g.amp.median(), "e2_qaoa.csv", f"median P(opt)/uniform, refined, {enc} F={F} p={int(p)}", "amp")
        if p == 3:
            put(f"EtwoBeat{tag}", (g.amp > 1).mean(), "e2_qaoa.csv", f"share beating uniform, {enc} F={F} p=3", "pct")
            put(f"EtwoFeas{tag}", g.p_feasible.median(), "e2_qaoa.csv", f"median P(feasible), {enc} F={F} p=3", "{:.2f}")
            put(f"EtwoPopt{tag}", g.p_opt.median(), "e2_qaoa.csv", f"median P(opt), {enc} F={F} p=3", "{:.3f}")
            put(f"EtwoTts{tag}", g.tts99.median(), "e2_qaoa.csv", f"median TTS99 (shots), {enc} F={F} p=3", "int")
    for F, g in c.groupby("F"):
        put(f"EtwoUniTtsF{WORD[int(F)]}", g.uniform_tts99.median(), "e2_classical.csv", f"median uniform TTS99, F={F}", "int")
        put(f"EtwoGreedyOptF{WORD[int(F)]}", g.greedy_optimal.mean(), "e2_classical.csv", f"greedy optimal share, F={F}", "pct")
    put("EtwoMilpMsMax", 1000 * c.milp_s.max(), "e2_classical.csv", "max MILP time (ms), E2 instances", "{:.0f}")
    t = m[(m.method == "qaoa") & (m.stage == "transfer") & (m.p == 3) & (m.enc == "binary")]
    tm = t.groupby("F").amp.median()
    put("EtwoTransferBinaryRange", rng(tm.min(), tm.max()), "e2_qaoa.csv",
        "median amp, transferred (no refinement) binary p=3, range over F")
    sa = m[m.method == "sa"]
    for enc in ("binary", "onehot_xy"):
        s = sa[sa.enc == enc].groupby("F").p_opt.median()
        put(f"EtwoSaPopt{ENC[enc]}Range", rng(s.min(), s.max(), "{:.2f}"), "e2_qaoa.csv",
            f"median SA per-read P(opt), {enc}, range over F")
    st = sa[sa.enc == "binary"].groupby("F").tts99.median()
    put("EtwoSaTtsBinaryRange", rng(st.min(), st.max(), "{:.0f}"), "e2_qaoa.csv", "median SA TTS99 (reads), binary, range over F")
    pen = r[(r.enc == "onehot_penalty") & (r.p == 3)].groupby("F").p_feasible.median()
    put("EtwoFeasPenRange", rng(pen.min(), pen.max(), "{:.3f}"), "e2_qaoa.csv", "median P(feasible) one-hot penalty p=3, range")
    xy = r[(r.enc == "onehot_xy") & (r.p == 3)].groupby("F").p_feasible.median()
    put("EtwoFeasXyRange", rng(xy.min(), xy.max(), "{:.2f}"), "e2_qaoa.csv", "median P(feasible) XY p=3, range")


# ----------------------------------------------------------------------------- P2 (capacity encoding)
def p2():
    U = pd.read_csv(R / "p2_unbalanced_grid.csv")
    best = U.groupby(["F", "norm", "l1", "l2"]).gs_optimal.mean().groupby("F").max()
    for F, v in best.items():
        put(f"PtwoUnbBestOptF{WORD[int(F)]}", v, "p2_unbalanced_grid.csv",
            f"unbalanced: best (hindsight) ground-state-optimal share on dev, F={F}", "pct")
    S = pd.read_csv(R / "p2_capacity_structure.csv")
    sl = S[S.method == "slack"].groupby(["enc", "F"]).qubits.median()
    un = S[S.method == "unbalanced"].groupby(["enc", "F"]).qubits.median()
    ratio = (sl / un)
    put("PtwoSlackRatioRange", rng(ratio.min(), ratio.max()), "p2_capacity_structure.csv",
        "slack/no-slack median qubit ratio, range over encodings and F", )
    import re
    delta = float(re.search(r"^DELTA = ([0-9.]+)", (ROOT / "experiments" / "p2_capacity_encoding_choice.py")
                            .read_text(encoding="utf-8"), re.M).group(1))
    put("PtwoSlackDelta", delta, "p2_capacity_encoding_choice.py",
        "slack resolution assumed for the qubit count, as a fraction of the largest demand", "pct")
    cov = S[S.method == "cover"]
    ex = cov.groupby(["enc", "F"]).exceeded.apply(lambda s: s.fillna(False).astype(bool).mean())
    for F in (8, 10):
        put(f"PtwoCoverExceedPenF{WORD[F]}", ex[("onehot_penalty", F)], "p2_capacity_structure.csv",
            f"share of dev instances whose exact-cover expansion exceeds 200k terms, one-hot, F={F}", "pct")
        put(f"PtwoCoverExceedBinaryF{WORD[F]}", ex[("binary", F)], "p2_capacity_structure.csv",
            f"same, binary, F={F}", "pct")


# ----------------------------------------------------------------------------- E3
def e3():
    for cap in ("cover", "unbalanced"):
        d = pd.read_csv(R / f"e3_resources_{cap}.csv")
        if cap == "cover":
            n = d.groupby(["enc", "F"]).size()
            assert n.nunique() == 1, "E3 must have the same number of instances per (encoding, F)"
            put("EthreePerF", n.iloc[0], "e3_resources_cover.csv", "E3 instances per encoding and F", "int")
        g = d.groupby(["enc", "F"])[["qubits", "hh_twoq", "a2a_twoq", "max_degree", "terms"]].median()
        for (enc, F), v in g.iterrows():
            tag = f"{'Cov' if cap == 'cover' else 'Unb'}{ENC[enc]}F{WORD[int(F)]}"
            put(f"EthreeTwoq{tag}", v.hh_twoq, f"e3_resources_{cap}.csv", f"median heavy-hex 2q gates p=1, {cap}, {enc}, F={F}", "int")
            put(f"EthreeQubits{tag}", v.qubits, f"e3_resources_{cap}.csv", f"qubits, {cap}, {enc}, F={F}", "int")
        ov = (d.hh_twoq / d.a2a_twoq).replace([np.inf], np.nan)
        put(f"EthreeHhOverhead{'Cov' if cap == 'cover' else 'Unb'}", rng(d.groupby(['enc', 'F']).apply(
            lambda x: (x.hh_twoq / x.a2a_twoq).median()).min(), d.groupby(['enc', 'F']).apply(
            lambda x: (x.hh_twoq / x.a2a_twoq).median()).max(), unit="$\\times$"),
            f"e3_resources_{cap}.csv", f"heavy-hex / all-to-all 2q-gate ratio (median per enc,F), range, {cap}")
        b = d[(d.enc == "binary") & (d.F == 3)].hh_twoq
        if cap == "cover":
            m4 = d.groupby(["F", "enc"]).hh_twoq.median().unstack("enc")
            r4 = m4["binary"] / m4[["onehot_penalty", "onehot_xy"]].min(axis=1)
            put("EthreeBinOverOnehotCovKfourRange", rng(r4.min(), r4.max(), "{:.1f}", unit="$\\times$"),
                "e3_resources_cover.csv", "binary / best one-hot median heavy-hex 2q gates at K=4, range over F")
            put("EthreeBinaryFthreeRange", rng(b.min(), b.max(), "{:.0f}"), "e3_resources_cover.csv",
                "range of heavy-hex 2q gates over binary F=3 instances (cover)")
    # qubit-versus-gate trade-off at K = 8 (same evaluation cells, instances built with K = 8)
    for cap in ("cover", "unbalanced"):
        f = R / f"e3_resources_{cap}_k8.csv"
        d = pd.read_csv(f)
        g = d.groupby(["enc", "F"])[["qubits", "hh_twoq", "a2a_twoq", "max_degree"]].median()
        c = "Cov" if cap == "cover" else "Unb"
        for (enc, F), v in g.iterrows():
            put(f"EthreeTwoq{c}{ENC[enc]}F{WORD[int(F)]}Keight", v.hh_twoq, f.name,
                f"median heavy-hex 2q gates p=1, {cap}, {enc}, F={F}, K=8", "int")
            put(f"EthreeQubits{c}{ENC[enc]}F{WORD[int(F)]}Keight", v.qubits, f.name,
                f"qubits, {cap}, {enc}, F={F}, K=8", "int")
        # cells with an instance above the term cap (recorded, not built) are excluded from the ratio,
        # because their median would omit the largest instance
        exc = d["exceeded"].fillna(False).astype(bool) if "exceeded" in d else pd.Series(False, index=d.index)
        if cap == "cover":
            put("EthreeKeightExceeded", int(exc.sum()), f.name,
                "K=8 exact-penalty instances above the 2e5-term cap (not built)", "int")
            put("EthreeKeightMaxF", int(d.F.max()), f.name, "largest F in the K=8 exact-penalty sweep", "int")
        bad_F = set(d.loc[exc, "F"])
        onehot = g.loc[["onehot_penalty", "onehot_xy"]].hh_twoq.groupby(level=1).min()
        ratio = (g.loc["binary"].hh_twoq / onehot).drop(index=list(bad_F), errors="ignore")
        put(f"EthreeBinOverOnehot{c}KeightMax", ratio.max(), f.name,
            f"max over complete F of binary / best one-hot heavy-hex 2q gates, {cap}, K=8", "{:.1f}")
        put(f"EthreeBinOverOnehot{c}KeightArgF", int(ratio.idxmax()), f.name,
            f"F at which that maximum occurs, {cap}, K=8", "int")
        put(f"EthreeOnehotBest{c}KeightArgmax", onehot[ratio.idxmax()], f.name,
            f"best one-hot median heavy-hex 2q gates at that F, {cap}, K=8", "int")


# ----------------------------------------------------------------------------- E4
def e4():
    d = pd.read_csv(R / "e4_noise.csv")
    s = d[d.simulated].copy()
    put("EfourCircuits", len(d), "e4_noise.csv", "E4 circuits", "int")
    put("EfourSimulated", len(s), "e4_noise.csv", "E4 circuits noise-simulated", "int")
    put("EfourExcluded", (~d.simulated).sum(), "e4_noise.csv", "E4 circuits above the 10k 2q-gate cap", "int")
    ex = d[~d.simulated]
    put("EfourExclEspMax", ex.esp.max(), "e4_noise.csv", "largest ESP among excluded circuits", "sci")
    sb = s[s.enc == "binary"]
    put("EfourBinarySimN", len(sb), "e4_noise.csv", "simulated binary circuits under noise", "int")
    put("EfourBinaryBelowN", int((sb.noisy_amp < 1).sum()), "e4_noise.csv",
        "simulated binary circuits whose noisy amplification is below uniform guessing", "int")
    put("EfourSpearmanTwoq", spearmanr(s.twoq, s.retention)[0], "e4_noise.csv", "Spearman(2q gates, retention)", "{:.2f}")
    put("EfourSpearmanEsp", spearmanr(s.esp, s.retention)[0], "e4_noise.csv", "Spearman(ESP, retention)", "{:.2f}")
    hi, lo = s[s.esp > 10 ** -0.2], s[(s.esp > 1e-8) & (s.esp <= 1e-3)]
    put("EfourRetHighEsp", hi.retention.median(), "e4_noise.csv", "median retention, ESP>0.63", "{:.2f}")
    put("EfourRetLowEsp", lo.retention.median(), "e4_noise.csv", "median retention, 1e-8<ESP<=1e-3", "{:.2f}")
    for (enc, F, p), g in s.groupby(["enc", "F", "p"]):
        tag = f"{ENC[enc]}F{WORD[int(F)]}P{WORD[int(p)]}"
        put(f"EfourAmp{tag}", g.noisy_amp.median(), "e4_noise.csv", f"median noisy amp, {enc} F={F} p={p}", "amp")
        put(f"EfourBeat{tag}", (g.noisy_amp > 1).mean(), "e4_noise.csv", f"share beating uniform under noise, {enc} F={F} p={p}", "pct")
        put(f"EfourNsim{tag}", len(g), "e4_noise.csv", f"simulated circuits (denominator), {enc} F={F} p={p}", "int")
        put(f"EfourNbeat{tag}", (g.noisy_amp > 1).sum(), "e4_noise.csv", f"simulated circuits beating uniform, {enc} F={F} p={p}", "int")
        put(f"EfourRet{tag}", g.retention.median(), "e4_noise.csv", f"median retention, {enc} F={F} p={p}", "{:.2f}")
        put(f"EfourTwoq{tag}", g.twoq.median(), "e4_noise.csv", f"median FakeFez 2q gates of simulated circuits, {enc} F={F} p={p}", "int")
        if enc != "binary":
            ps = (g.noisy_p_opt / g.noisy_p_valid) / g.uniform_p_opt
            put(f"EfourPsAmp{tag}", ps.median(), "e4_noise.csv", f"median post-selected amp, {enc} F={F} p={p}", "amp")
            put(f"EfourValid{tag}", g.noisy_p_valid.median(), "e4_noise.csv", f"median valid-shot share, {enc} F={F} p={p}", "pct")
    w = s.pivot_table(index=["enc", "F", "topo", "rho", "ftype", "i"], columns="p", values="noisy_p_opt").dropna()
    fr = (w[2] > w[1]).groupby(level=[0, 1]).mean()
    put("EfourDepthGainRange", rng(fr.min(), fr.max(), "{:.0%}").replace("%", "\\%"), "e4_noise.csv",
        "share of instances where noisy p=2 beats p=1, range over configurations")


# ----------------------------------------------------------------------------- E6
def e6():
    d = pd.read_csv(R / "e6_candidate_restriction.csv")
    put("EsixScenarios", d[["topo", "rho", "ftype", "F", "i"]].drop_duplicates().shape[0], "e6_candidate_restriction.csv",
        "E6 scenarios", "int")
    for K, g in d.groupby("K"):
        put(f"EsixLossK{WORD[int(K)]}", g.loss.mean(), "e6_candidate_restriction.csv", f"mean restriction loss, K={K}", "pct1")
        put(f"EsixZeroK{WORD[int(K)]}", (g.loss <= 1e-9).mean(), "e6_candidate_restriction.csv", f"zero-loss share, K={K}", "pct")


# ----------------------------------------------------------------------------- E7
def e7():
    d = pd.read_csv(R / "e7_unbalanced.csv")
    e2 = pd.read_csv(R / "e2_qaoa.csv")
    e2 = e2[(e2.method == "qaoa") & e2.F.isin([3, 4])]
    kk = ["topo", "rho", "ftype", "F", "i", "enc", "p", "stage"]
    m = d.merge(e2[kk + ["p_opt", "found_opt"]], on=kk, suffixes=("", "_c"))
    inst = d.drop_duplicates(["setting", "topo", "rho", "ftype", "F", "i"])
    put("EsevenInstances", d[["topo", "rho", "ftype", "F", "i"]].drop_duplicates().shape[0], "e7_unbalanced.csv",
        "E7 evaluation instances (F=3,4)", "int")
    for (st, F), g in inst.groupby(["setting", "F"]):
        put(f"EsevenGsOpt{st[0]}{WORD[int(st[1])]}F{WORD[int(F)]}", g.gs_optimal.mean(), "e7_unbalanced.csv",
            f"unbalanced ground state optimal share, eval, {st}, F={F}", "pct")
    r = m[(m.stage == "refined") & (m.p == 3) & m.enc.isin(["binary", "onehot_xy"])]
    ratios, pvals = [], []
    for (st, enc, F), g in r.groupby(["setting", "enc", "F"]):
        ratios.append(np.median(g.p_opt_c / np.maximum(g.p_opt, 1e-12)))
        pvals.append(wilcoxon(g.p_opt_c, g.p_opt).pvalue)
    put("EsevenRatioRange", rng(min(ratios), max(ratios), unit="$\\times$"), "e7_unbalanced.csv",
        "median P(opt) ratio exact/unbalanced, binary+XY, p=3, range over settings and F")
    put("EsevenMaxP", max(pvals), "e7_unbalanced.csv", "largest Wilcoxon p, binary+XY, p=3", "{:.4f}")
    fo = m[(m.stage == "refined") & m.enc.isin(["binary", "onehot_xy"])].groupby(["setting", "enc", "F", "p"]).found_opt.mean()
    put("EsevenFoundMin", fo.min(), "e7_unbalanced.csv", "lowest found-optimum share (1024 shots), unbalanced, binary+XY", "pct")
    # depth: mean P(opt) of binary at F=4, p=1 and p=3, exact vs each unbalanced setting
    b4 = m[(m.stage == "refined") & (m.enc == "binary") & (m.F == 4)]
    for p in (1, 3):
        g = b4[b4.p == p]
        put(f"EsevenExactBinaryFfourPopt{WORD[p]}", g.groupby("setting").p_opt_c.mean().iloc[0], "e7_unbalanced.csv",
            f"mean P(opt), exact penalty, binary F=4 p={p}", "{:.3f}")
        for st, gg in g.groupby("setting"):
            put(f"EsevenU{WORD[int(st[1])]}BinaryFfourPopt{WORD[p]}", gg.p_opt.mean(), "e7_unbalanced.csv",
                f"mean P(opt), unbalanced {st}, binary F=4 p={p}", "{:.3f}")
        # medians (the paper's summary statistic elsewhere); one exact row per instance
        ex = g.drop_duplicates(["topo", "rho", "ftype", "F", "i"]).p_opt_c
        put(f"EsevenExactBinaryFfourMedPopt{WORD[p]}", ex.median(), "e7_unbalanced.csv",
            f"median P(opt), exact penalty, binary F=4 p={p}", "{:.3f}")
        for st, gg in g.groupby("setting"):
            put(f"EsevenU{WORD[int(st[1])]}BinaryFfourMedPopt{WORD[p]}", gg.p_opt.median(), "e7_unbalanced.csv",
                f"median P(opt), unbalanced {st}, binary F=4 p={p}", "{:.4f}")
    pen = m[(m.stage == "refined") & (m.p == 3) & (m.enc == "onehot_penalty") & (m.setting == "U1")]
    put("EsevenPenUoneWin", (pen.p_opt > pen.p_opt_c).mean(), "e7_unbalanced.csv",
        "share where unbalanced U1 beats exact, one-hot penalty, p=3, F=3,4", "pct")


# ----------------------------------------------------------------------------- pre-processing cost, if available
def build():
    f = R / "build_times.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    put("EbuildMaxS", (d.cover_s + d.poly_s).max(), f.name,
        "max time to enumerate minimal sets + expand the Hamiltonian, one core, K=4, F<=6 (s)", "{:.2f}")
    put("EbuildCoversMax", d.n_covers.max(), f.name, "max minimal overloading sets per instance, K=4, F<=6", "int")
    put("EbuildTermsMax", d.terms.max(), f.name, "max Hamiltonian terms per instance, K=4, F<=6", "int")


# ----------------------------------------------------------------------------- E8 (sensitivity), if available
def e8():
    f = R / "e8_sensitivity.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    V = {"V0_base": "Base", "V1_budget": "Budget", "V2_multistart": "Multi", "V3_penalty2x": "Pen"}
    med = d.groupby(["F", "enc", "variant"]).amp.median()
    holds = 0
    for F in sorted(d.F.unique()):
        for v, vt in V.items():
            a = {e: med[(F, e, v)] for e in ENC}
            for e, et in ENC.items():
                put(f"EeightAmp{et}F{WORD[int(F)]}{vt}", a[e], "e8_sensitivity.csv",
                    f"median amplification, {e}, F={F}, p=3, variant {v}", "amp")
            holds += a["binary"] > a["onehot_xy"] > a["onehot_penalty"] and a["onehot_penalty"] < 1
    n = d[["F"]].drop_duplicates().shape[0] * len(V)
    put("EeightRankHolds", holds, "e8_sensitivity.csv", "(F, variant) cells where binary > XY > penalty and penalty < 1", "int")
    put("EeightCells", n, "e8_sensitivity.csv", "(F, variant) cells in E8", "int")
    er = min(med[(F, "binary", v)] / med[(F, "onehot_penalty", v)] for F in d.F.unique() for v in V)
    put("EeightEncEffectMin", er, "e8_sensitivity.csv",
        "smallest median-amplification ratio binary / one-hot+penalty over E8 variants and F", "{:.0f}")
    base = d[d.variant == "V0_base"].set_index(["topo", "rho", "ftype", "F", "i", "enc"]).p_opt
    for v, vt in list(V.items())[1:]:
        r = d[d.variant == v].set_index(base.index.names).p_opt / base
        for e, et in ENC.items():
            x = r.xs(e, level="enc").replace([np.inf], np.nan).dropna()
            put(f"EeightGain{et}{vt}", x.median(), "e8_sensitivity.csv",
                f"median per-instance P(opt) ratio {v} / V0, {e}, F=3,4", "{:.2f}")


# ----------------------------------------------------------------------------- E5 (hardware), if available
def e5():
    p = R / "e5_hardware.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    size = {"polska_0.7_srlg_1": "Small", "nobel-germany_0.7_srlg_5": "Mid", "polska_0.9_srlg_0": "Large"}
    srcs = (("ideal", "Ideal"), ("sim ibm_kingston", "Sim"), ("HW ibm_kingston", "Ibm"), ("HW AQT IBEX Q1", "Aqt"))
    for src, tag in srcs:
        g = d[d.source == src]
        for _, r in g.iterrows():
            t = f"{size[r.circuit.rsplit('_p', 1)[0]]}P{WORD[int(r.p)]}"
            put(f"Efive{tag}Amp{t}", r.amp, "e5_hardware.csv", f"amp, {src}, {r.circuit}", "{:.1f}")
            put(f"Efive{tag}Popt{t}", r.p_opt, "e5_hardware.csv", f"P(opt), {src}, {r.circuit}", "{:.3f}")
            if src == "sim ibm_kingston":
                put(f"EfiveTwoq{t}", r.twoq, "e5_hardware.csv", f"2q gates on ibm_kingston, {r.circuit}", "int")
                put(f"EfiveEsp{t}", r.esp, "e5_hardware.csv", f"ESP on ibm_kingston, {r.circuit}", "{:.2f}")
            if src.startswith("HW"):
                put(f"Efive{tag}AmpLo{t}", r.ci_lo / r.uniform, "e5_hardware.csv", f"95% CI low of amp, {src}, {r.circuit}", "amp")
                put(f"Efive{tag}AmpHi{t}", r.ci_hi / r.uniform, "e5_hardware.csv", f"95% CI high of amp, {src}, {r.circuit}", "amp")
                put(f"Efive{tag}Sig{t}", "$^{*}$" if r.p_vs_uniform < 0.01 else "", "e5_hardware.csv",
                    f"significance mark (one-sided binomial p<0.01 vs uniform), {src}, {r.circuit}")
                if src == "HW AQT IBEX Q1" and pd.notna(r.twoq):
                    put(f"EfiveAqtTwoq{t}", r.twoq, "e5_hardware.csv", f"2q (cx) gates, all-to-all, {r.circuit}", "int")
        if src.startswith("HW") and len(g):
            put(f"Efive{tag}SigCount", int((g.p_vs_uniform < 0.01).sum()), "e5_hardware.csv",
                f"circuits beating uniform at p<0.01, {src}", "int")
            put(f"Efive{tag}NCircuits", len(g), "e5_hardware.csv", f"circuits run, {src}", "int")
            put(f"Efive{tag}MaxP", g[g.p_vs_uniform < 0.01].p_vs_uniform.max(), "e5_hardware.csv",
                f"largest p-value among significant circuits, {src}", "sci")
    hw = d[d.source == "HW ibm_kingston"].set_index("circuit")
    sim = d[d.source == "sim ibm_kingston"].set_index("circuit")
    if len(hw):
        ratio = hw.p_opt / sim.loc[hw.index].p_opt
        put("EfiveIbmOverSimRange", rng(ratio.min(), ratio.max(), "{:.2f}"), "e5_hardware.csv",
            "ratio HW/sim P(opt) on ibm_kingston, range over circuits")


# ----------------------------------------------------------------------------- E9 (objective sensitivity), if available
def e9():
    fc, fq = R / "e9_classical.csv", R / "e9_qaoa.csv"
    if not (fc.exists() and fq.exists()):
        return
    c, q = pd.read_csv(fc), pd.read_csv(fq)
    med = q.groupby(["F", "variant", "enc"]).amp.median().unstack("enc")
    holds = ((med.binary > med.onehot_xy) & (med.onehot_xy > med.onehot_penalty) & (med.onehot_penalty < 1))
    put("EnineRankHolds", int(holds.sum()), fq.name, "(variant, F) cells where binary > XY > penalty and penalty < 1", "int")
    put("EnineCells", len(holds), fq.name, "(variant, F) cells in E9", "int")
    put("EnineInstances", c[c.variant == "base"].shape[0], fc.name, "E9 instances (F=3,4)", "int")
    d = c[c.variant.str.startswith("drop")]
    put("EnineDropStillOpt", d.base_opt_still_optimal.mean(), fc.name,
        "share of (instance, drop factor 1.5 or 3) where the base optimum stays optimal", "pct")
    o = c[c.variant == "order_rnd"]
    put("EnineOrderLost", int(o.lost_candidates.sum()), fc.name,
        "instances where random pre-routing leaves a decision flow without K-1 candidates", "int")
    k = ["topo", "rho", "ftype", "F", "i"]
    j = o[~o.lost_candidates].set_index(k).join(c[c.variant == "base"].set_index(k), rsuffix="_b", how="inner")
    put("EnineOrderCoupled", j.coupled.astype(bool).mean(), fc.name,
        "share of remaining random-order instances that stay coupled", "pct")
    put("EnineOrderChanged", ((j.opt_restored - j.opt_restored_b).abs() > 1e-9).mean(), fc.name,
        "share of remaining random-order instances whose optimal restored demand changes", "pct")
    a = med.loc[(slice(None), ["drop1p5", "drop3", "order_rnd"]), :]
    for e, et in ENC.items():
        put(f"EnineAmp{et}Range", rng(a[e].min(), a[e].max(), "{:.2f}" if e == "onehot_penalty" else "{:.1f}"),
            fq.name, f"median amplification range over E9 variants and F, {e}")


# ----------------------------------------------------------------------------- E10 (K=8 ranking check), if available
def e10():
    fc, fq = R / "e10_classical.csv", R / "e10_qaoa.csv"
    if not (fc.exists() and fq.exists()):
        return
    q, c = pd.read_csv(fq), pd.read_csv(fc)
    k = ["topo", "rho", "ftype", "F", "i"]
    m = q.merge(c[k + ["uniform_p_opt"]], on=k)
    m["amp"] = m.p_opt / m.uniform_p_opt
    r = m[(m.method == "qaoa") & (m.stage == "refined") & (m.p == 3)]
    assert r.groupby("enc").size().eq(c.shape[0]).all()
    put("EtenInstances", c.shape[0], fc.name, "E10 instances (K=8, F=3)", "int")
    med = r.groupby("enc").amp.median()
    for e, et in ENC.items():
        put(f"EtenAmp{et}", med[e], fq.name, f"E10 median amplification, refined p=3, {e}", "amp")
    holds = med.binary > med.onehot_xy > med.onehot_penalty and med.onehot_penalty < 1
    put("EtenRankHolds", "holds" if holds else "does not hold", fq.name, "E10 pre-stated ranking at p=3", "{}")
    w = r.pivot_table(index=k, columns="enc", values="amp")
    put("EtenBinBeatsXy", int((w.binary > w.onehot_xy).sum()), fq.name, "E10 instances where binary > XY (p=3)", "int")
    put("EtenXyBeatsPen", int((w.onehot_xy > w.onehot_penalty).sum()), fq.name, "E10 instances where XY > penalty (p=3)", "int")


def main():
    for f in (e1, e2, p2, e3, e4, e6, e7, e8, e9, e10, build, e5):
        f()
    df = pd.DataFrame(rows)
    df.to_csv(R / "frozen_numbers.csv", index=False)
    lines = ["% AUTO-GENERATED by experiments/make_numbers.py -- do not edit by hand.",
             f"% {len(df)} macros. Source CSVs and definitions: results/frozen_numbers.csv", ""]
    lines += [f"\\newcommand{{\\{r.macro}}}{{{r.text}}}  % {r.definition}" for r in df.itertuples()]
    out = ROOT / "paper" / "numbers.tex"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(df)} macros to {out}")


if __name__ == "__main__":
    main()
