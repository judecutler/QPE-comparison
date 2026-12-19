"""Make every report figure from results/*.json -> figures/*.png (and .pdf).

python scripts/plots.py            # all figures whose inputs exist
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).parent))
from summarize import table  # noqa: E402

from qpe import circuits, theory  # noqa: E402
from qpe.experiments import FIGURES, RESULTS, phases_for  # noqa: E402

# Fixed categorical order (method identity never changes colour between figures).
# Paper palette: iterative QPE violet, standard QPE orange (validated with the dataviz
# skill's palette checker: CVD dE 32, normal dE 37; orange is low-contrast on white, so
# every series also has its own marker and a legend). Neutrals for everything else.
COLOR = {"qpe": "#f47230", "ipe": "#6a4ce2", "hqpe2": "#00b894", "hqpe3": "#f2a600"}
PAPER = ("qpe", "ipe")          # methods shown in report figures
MARKER = {"qpe": "o", "ipe": "s", "hqpe2": "^", "hqpe3": "D"}
NAME = {"qpe": "standard QPE", "ipe": "iterative QPE", "hqpe2": "Hybrid, m=2",
        "hqpe3": "Hybrid, m=3"}
INK, INK2, GRID = "#191919", "#666666", "#ececec"
THEORY = "#d4cdee"              # pale violet-grey for theory bars / reference lines
DIVERGING = LinearSegmentedColormap.from_list("bluegrayred", ["#1757ac", "#efefef", "#c62f30"])

plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.titlepad": 4,
    "axes.edgecolor": "#b0b0b0", "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 1.6, "lines.markersize": 4.5, "figure.dpi": 200,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "font.family": "DejaVu Sans",
})


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{ext}")
    plt.close(fig)
    print("figure ->", FIGURES / f"{name}.png")


def have(name):
    return (RESULTS / f"{name}.json").exists()


def line(ax, df, method, x, y, **kw):
    d = df[df.method == method].sort_values(x)
    if len(d):
        ax.plot(d[x], d[y], color=COLOR[method], marker=MARKER[method], label=NAME[method], **kw)


# ---------------------------------------------------------------------------------
def fig_circuits():
    for m, t in (("qpe", 3), ("ipe", 3), ("hqpe2", 4)):
        qc = circuits.build(m, phases_for(t)["exact"], t)
        fig = qc.draw("mpl", fold=-1, style="bw")
        save(fig, f"circuit_{m}_t{t}")


def fig_noiseless():
    import json
    from qpe import analysis
    recs = json.loads((RESULTS / "noiseless.json").read_text())
    t = 4
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 1.75), sharey=True)
    for ax, pname in zip(axes, ("exact", "third", "halfbin")):
        phi = phases_for(t)[pname]
        x = np.arange(2**t)
        ax.bar(x, theory.ideal_distribution(phi, t), color=THEORY, width=0.8,
               label="theory (Eq. 1)")
        for k, m in enumerate(PAPER):
            rec = [r for r in recs if r["method"] == m and r["t"] == t and r["phase_name"] == pname][0]
            p = analysis.counts_to_dist(rec["counts"], t)
            ax.plot(x + (k - 0.5) * 0.3, p, ls="none", marker=MARKER[m], color=COLOR[m], ms=3,
                    label=NAME[m])
        ax.set_title({"exact": f"exact phase (φ = {phi:.4f})", "third": "φ = 1/3",
                      "halfbin": f"half-bin phase (φ = {phi:.4f})"}[pname], color=INK)
        ax.set_xlabel("outcome x")
        ax.set_xticks([0, 4, 8, 12, 15])
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("probability")
    axes[0].legend(loc="upper left")
    save(fig, "noiseless_t4")


def fig_resources():
    import pandas as pd
    import json
    d = pd.DataFrame(json.loads((RESULTS / "resources.json").read_text()))
    d = d[(d.backend == "fake_torino") & (d.power_mode == "native")]
    g = d.groupby(["method", "t"])[["n_qubits", "two_qubit_gates", "est_duration_us"]].mean().reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 1.7))
    for ax, (col, lab) in zip(axes, [("n_qubits", "qubits"),
                                     ("two_qubit_gates", "two-qubit gates"),
                                     ("est_duration_us", "time per shot (µs)")]):
        for m in PAPER:
            line(ax, g, m, "t", col)
        ax.set_xlabel("bits t")
        ax.set_title(lab, color=INK)
        ax.set_xticks(range(2, 7))
        ax.set_ylim(bottom=0)
    axes[0].legend(loc="upper left")
    save(fig, "resources_torino")


def fig_noisy():
    backs = [b for b in ("fake_torino", "fake_fez", "fake_marrakesh") if have(f"noisy_{b}")]
    if not backs:
        return
    fig, axes = plt.subplots(1, len(backs), figsize=(4.4, 1.75), sharey=True, squeeze=False)
    for col, b in enumerate(backs):
        ax = axes[0, col]
        df = table(f"noisy_{b}")
        df = df[(df.power_mode == "native") & (df.phase_name == "exact")]
        for m in PAPER:
            d0 = df[(df.target == f"noisy:{b}") & (df.method == m)].sort_values("t")
            ax.plot(d0.t, d0.p_success, color=COLOR[m], ls="--", lw=1, alpha=0.45)
            line(ax, df[df.target == f"noisy:{b}:idle"], m, "t", "p_success")
        ax.set_title(b.replace("fake_", "ibm_") + " model", color=INK)
        ax.set_ylim(0.5, 1.01)
        ax.set_xticks(range(2, 7))
        ax.set_xlabel("bits t")
    axes[0, 0].set_ylabel("P(correct)")
    from matplotlib.lines import Line2D
    h, l = axes[0, 0].get_legend_handles_labels()
    h.append(Line2D([], [], color=INK2, ls="--", lw=1, alpha=0.6))
    l.append("no idle noise")
    axes[0, -1].legend(h, l, loc="lower left")
    save(fig, "noisy_success")


def fig_ablation(backend="fake_torino"):
    if not have(f"ablation_{backend}"):
        return
    df = table(f"ablation_{backend}")
    df = df[(df.phase_name == "exact") & (df.t == 6)]
    order = ["readout_only", "gate_only", "idle_only", "full"]
    labels = ["readout", "gates", "idle", "all"]
    fig, ax = plt.subplots(figsize=(2.1, 1.75))
    w = 0.36
    for k, m in enumerate(PAPER):
        vals = [1 - df[(df.ablation == a) & (df.method == m)].p_success.mean() for a in order]
        ax.bar(np.arange(len(order)) + (k - 0.5) * w, vals, width=w - 0.04, color=COLOR[m],
               label=NAME[m])
    ax.set_xticks(range(len(order)), labels)
    ax.set_title("error budget, t = 6", color=INK)
    ax.set_ylabel("P(wrong)")
    ax.grid(axis="x", visible=False)
    save(fig, f"ablation_{backend}")


def fig_crossover(backend="fake_torino"):
    if not have(f"crossover_{backend}"):
        return
    df = table(f"crossover_{backend}")
    piv = df.pivot_table(index="gate_scale", columns=["readout_scale", "method"], values="p_success")
    g = sorted(df.gate_scale.unique())
    r = sorted(df.readout_scale.unique())
    diff = np.array([[piv.loc[gi, (ri, "ipe")] - piv.loc[gi, (ri, "qpe")] for ri in r] for gi in g])
    fig, ax = plt.subplots(figsize=(4, 3.2))
    lim = np.abs(diff).max()
    im = ax.imshow(diff, origin="lower", cmap=DIVERGING.reversed(), vmin=-lim, vmax=lim)
    ax.set_xticks(range(len(r)), [f"{x:g}×" for x in r])
    ax.set_yticks(range(len(g)), [f"{x:g}×" for x in g])
    ax.set_xlabel("readout error (× device value)")
    ax.set_ylabel("gate error (× device value)")
    ax.grid(False)
    for i in range(len(g)):
        for j in range(len(r)):
            ax.text(j, i, f"{diff[i, j]:+.2f}", ha="center", va="center", fontsize=6, color=INK)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("P(correct): iterative − standard")
    ax.set_title("t = 5, exact phase, idle noise on", color=INK, fontsize=8)
    save(fig, f"crossover_{backend}")


def fig_readout_theory():
    """Analytic: readout error hurts IPE more because it is fed forward."""
    eps = np.linspace(0, 0.1, 41)
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.7))
    for t, ls in ((3, ":"), (6, "-")):
        phi = phases_for(t)["exact"]
        k0 = theory.nearest_index(phi, t)
        q = [theory.qpe_readout_model(phi, t, e)[k0] for e in eps]
        i = [theory.ipe_readout_model(phi, t, e)[k0] for e in eps]
        c = [theory.ipe_readout_model(phi, t, e, reset_mode="cond_x")[k0] for e in eps]
        axes[0].plot(eps, q, color=COLOR["qpe"], ls=ls, label=f"standard, t={t}")
        axes[0].plot(eps, i, color=COLOR["ipe"], ls=ls, label=f"iterative, t={t}")
        axes[0].plot(eps, c, color="#6a4ce2", ls=ls, lw=1.2, label=f"iterative + flip-reset, t={t}")
    axes[0].set_xlabel("readout error per measurement ε")
    axes[0].set_ylabel("P(correct)")
    axes[0].legend(fontsize=6)
    # error-distance distribution at eps = 0.05, t = 6
    t, e = 6, 0.05
    phi = phases_for(t)["exact"]
    x = np.arange(2**t)
    err = theory.circular_error(x, phi, t) * 2**t
    for m, p, off in (("qpe", theory.qpe_readout_model(phi, t, e), -0.2),
                      ("ipe", theory.ipe_readout_model(phi, t, e), 0.2)):
        bins = np.arange(0, 33)
        h = np.array([p[np.isclose(err, b)].sum() for b in bins])
        nz = h > 0
        axes[1].bar(bins[nz] + off, h[nz], width=0.38, color=COLOR[m], label=NAME[m])
    axes[1].set_yscale("log")
    axes[1].set_xlabel("error |x − x_true| (grid steps, circular)")
    axes[1].set_ylabel("probability")
    axes[1].set_title("t = 6, ε = 0.05", color=INK, fontsize=8)
    axes[1].legend(fontsize=7)
    save(fig, "readout_theory")


def fig_latency(backend="fake_torino"):
    if not have(f"latency_{backend}"):
        return
    df = table(f"latency_{backend}")
    fig, ax = plt.subplots(figsize=(4, 2.6))
    for m in ("ipe", "hqpe2", "qpe"):
        d = df[(df.method == m) & (df.t == 6)].sort_values("ff_latency_s")
        ax.plot(d.ff_latency_s * 1e6, d.p_success, color=COLOR[m], marker=MARKER[m], label=NAME[m])
    ax.set_xlabel("assumed feed-forward latency (µs)")
    ax.set_ylabel("P(correct), t = 6")
    ax.legend(fontsize=7)
    save(fig, f"latency_{backend}")


def fig_error_distance(backend="fake_torino"):
    if not have(f"noisy_{backend}"):
        return
    df = table(f"noisy_{backend}")
    df = df[(df.power_mode == "native") & (df.target == f"noisy:{backend}:idle")]
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.6))
    for ax, col, lab in ((axes[0], "mean_error", "mean |φ̃ − φ|"),
                         (axes[1], "mean_error_if_wrong", "mean |φ̃ − φ| when wrong")):
        for m in ("qpe", "ipe", "hqpe2"):
            d = df[df.method == m].groupby("t")[col].mean().reset_index()
            ax.plot(d.t, d[col], color=COLOR[m], marker=MARKER[m], label=NAME[m])
        ax.set_xlabel("bits of precision t")
        ax.set_title(lab + " (avg over 3 phases)", color=INK, fontsize=8)
    t = np.arange(2, 7)
    axes[0].plot(t, [np.mean([theory.ideal_distribution(phases_for(k)[p], k) @
                               theory.circular_error(np.arange(2**k), phases_for(k)[p], k)
                               for p in ("exact", "third", "halfbin")]) for k in t],
                 color=INK2, ls="--", lw=1, label="noiseless theory")
    axes[0].legend(fontsize=7)
    save(fig, f"error_distance_{backend}")


def fig_inject(backend="fake_torino", t=6):
    """Deliberate flip of one measured bit: theory bars, device-noise simulation dots."""
    if not have(f"inject_{backend}"):
        return
    import json
    from qpe import analysis
    recs = json.loads((RESULTS / f"inject_{backend}.json").read_text())
    cases = [("qpe", "none", None, "standard\nno flip"), ("qpe", "late", t - 1, "standard\nflip bit 1"),
             ("qpe", "early", t - 1, "standard\nflip bit 1\nbefore QFT use"),
             ("ipe", "none", None, "iterative\nno flip"), ("ipe", "late", t - 1, "iterative\nflip bit 1"),
             ("qpe", "late", t - 2, "standard\nflip bit 2"), ("ipe", "late", t - 2, "iterative\nflip bit 2")]

    def case_of(r):
        kw = r["kwargs"]
        if "inject_early" in kw:
            return "early", kw["inject_early"][0]
        if "inject" in kw:
            return "late", kw["inject"][0]
        return "none", None

    fig, axes = plt.subplots(1, 2, figsize=(9, 2.9), sharey=True)
    for ax, pname in zip(axes, ("halfbin", "exact")):
        phi = phases_for(t)[pname]
        for k, (m, case, j, lab) in enumerate(cases):
            vals = {}
            for r in recs:
                if r["method"] == m and r["t"] == t and r["phase_name"] == pname and \
                        case_of(r) == (case, j):
                    p = analysis.counts_to_dist(r["counts"], t)
                    vals[r["target"]] = theory.within_one_bin(p, phi, t)
            col = COLOR["qpe"] if m == "qpe" and case != "early" else COLOR["ipe"] if m == "ipe" else "#84b9f3"
            ax.bar(k, vals.get("ideal", np.nan), color=col, width=0.7)
            ax.plot(k, vals.get(f"noisy:{backend}:idle", np.nan), "o", color=INK, ms=5,
                    label="device-noise simulation" if k == 0 else None)
        ax.set_xticks(range(len(cases)), [c[3] for c in cases], fontsize=6.5)
        ax.set_title(f"φ = {phi:.4f} ({pname}), t = {t}", color=INK, fontsize=8)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("P(|error| < 1 grid step)")
    axes[0].legend(fontsize=7, loc="upper center")
    fig.text(0.5, -0.12, "bars: noiseless theory.  bit 1 = first bit measured by IPE "
             "(least significant bit of the estimate)", ha="center", fontsize=7, color=INK2)
    save(fig, f"inject_{backend}")


def fig_decoders(name="decode_eval_decode_fake_torino"):
    """Extension figure: (a) infinite-shot bias vs readout error, (b) decoder accuracy."""
    import json
    from qpe import decoders as D
    t = 5
    eps_grid = [0.0, 0.01, 0.02, 0.035, 0.05, 0.075]
    phis = np.linspace(0.013, 0.987, 25)
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.9))
    styles = {"fit_ideal": ("noise-unaware fit", "#9c9c9c", "--"),
              "fit_tensored": ("standard cleanup + fit", "#6a4ce2", "-"),
              "fit_readout": ("feed-forward-aware fit (ours)", INK, "-")}
    for method, marker in (("ipe", "s"), ("qpe", "o")):
        model = theory.ipe_readout_model if method == "ipe" else theory.qpe_readout_model
        for d, (lab, col, ls) in styles.items():
            worst = []
            for e in eps_grid:
                ro = D.Readout.uniform(t, e, 2 * e)
                errs = [theory.circular_error(
                    D.decode(model(ph, t, list(ro.p01), list(ro.p10)) * 1e6, t, d, method, ro) * 2**t,
                    ph, t) * 2**t for ph in phis]
                worst.append(max(errs))
            axes[0].plot(eps_grid, worst, color=col, ls=ls if method == "ipe" else ":",
                         marker=marker, ms=4, lw=1.6,
                         label=f"{'iterative' if method == 'ipe' else 'standard'}: {lab}")
    axes[0].set_xlabel("readout error ε  (p(0|1) = 2ε)")
    axes[0].set_ylabel("worst bias (grid steps)")
    axes[0].set_title(f"(a) unlimited shots, t = {t}, 25 phases", color=INK, fontsize=8)
    axes[0].legend(fontsize=5.5)
    if (RESULTS / f"{name}.json").exists():
        import pandas as pd
        df = pd.DataFrame(json.loads((RESULTS / f"{name}.json").read_text()))
        df = df[df.phase_name.str.startswith("generic") & (df.t == 6)]
        decs = ["mode", "tensored", "fit_ideal", "fit_tensored", "fit_readout"]
        labs = ["top bar", "cleanup +\ntop bar", "fit\n(ideal)", "cleanup\n+ fit", "ours"]
        for k, v in enumerate(("qpe", "ipe", "ipe_vote3")):
            vals = [df[(df.variant == v) & (df.decoder == d)].mean_abs_err.mean() * 64 for d in decs]
            col = {"qpe": COLOR["qpe"], "ipe": COLOR["ipe"], "ipe_vote3": "#f2a600"}[v]
            name_v = {"qpe": "standard", "ipe": "iterative", "ipe_vote3": "iterative, 3 votes"}[v]
            axes[1].bar(np.arange(5) + (k - 1) * 0.27, vals, width=0.25, color=col, label=name_v)
        axes[1].set_yscale("log")
        axes[1].set_xticks(range(5), labs, fontsize=7)
        axes[1].set_ylabel("mean |error| (grid steps)")
        axes[1].set_title("(b) device-noise simulation, t = 6, 200 shots/estimate",
                          color=INK, fontsize=8)
        axes[1].legend(fontsize=7)
        axes[1].grid(axis="x", visible=False)
    save(fig, "decoders")


def latest_hw_results(prefer_real: bool = True) -> str | None:
    """Name (no .json) of the newest hardware results file; real runs beat dry runs."""
    import json
    cands = []
    for p in RESULTS.glob("hw_*_results.json"):
        man = p.with_name(p.name.replace("_results.json", "_manifest.json"))
        dry = json.loads(man.read_text()).get("dry_run", True) if man.exists() else True
        cands.append((not dry if prefer_real else True, p.stat().st_mtime, p.stem))
    return max(cands)[2] if cands else None


def fig_hardware(name: str | None = None):
    """Tier A: hardware vs. digital twin (with/without idle noise) vs. simulation vs. theory.

    Panels 1-3: P(correct) vs t for each test phase. Panel 4: mean error when wrong,
    averaged over the three phases. Error bars on hardware: binomial standard error.
    """
    import json
    from qpe import analysis
    name = name or latest_hw_results()
    if name is None:
        return
    base = name.replace("_results", "")
    man = json.loads((RESULTS / f"{base}_manifest.json").read_text())
    backend, dry = man["backend"], man.get("dry_run", False)

    def metrics_of(fname):
        if not have(fname):
            return None
        out = {}
        for r in json.loads((RESULTS / f"{fname}.json").read_text()):
            if r.get("kind", "qpe") != "qpe" or r["method"] not in ("qpe", "ipe"):
                continue
            kw = r.get("kwargs") or {}
            if kw.get("power_mode", "native") != "native" or kw.get("inject") or \
                    kw.get("inject_early") or kw.get("repeat", 1) > 1 or kw.get("reset_mode"):
                continue
            p = analysis.counts_to_dist(r["counts"], r["t"])
            out[(r["method"], r["t"], r["phase_name"])] = (analysis.metrics(p, r["phi"], r["t"]),
                                                           sum(r["counts"].values()))
        return out

    hw = metrics_of(name)
    sources = [  # (label, data, linestyle, marker filled?)
        ("twin + idle", metrics_of(f"{base}_twin_idle"), "--"),
        ("twin", metrics_of(f"{base}_twin"), ":"),
    ]
    fake = backend if backend.startswith("fake_") else backend.replace("ibm_", "fake_")
    sim = None
    if have(f"noisy_{fake}"):
        sim = {}
        for r in json.loads((RESULTS / f"noisy_{fake}.json").read_text()):
            if r["target"] == f"noisy:{fake}:idle" and r["method"] in ("qpe", "ipe") and \
                    (r.get("kwargs") or {}).get("power_mode", "native") == "native":
                p = analysis.counts_to_dist(r["counts"], r["t"])
                sim[(r["method"], r["t"], r["phase_name"])] = (analysis.metrics(p, r["phi"], r["t"]),
                                                               r["shots"])
    phases = ("exact", "third", "halfbin")
    ts = sorted({k[1] for k in hw})
    fig, axes = plt.subplots(1, 4, figsize=(6.8, 1.85))
    for ax, pname in zip(axes[:3], phases):
        ax.plot(ts, [hw and theory.success_probability(theory.ideal_distribution(phases_for(t)[pname], t),
                                                         phases_for(t)[pname], t) for t in ts],
                color="#9a9a9a", lw=0.9, ls="-", label="noiseless theory")
        for m in ("qpe", "ipe"):
            for lab, data, ls in sources:
                if data:
                    ax.plot(ts, [data[(m, t, pname)][0].p_success for t in ts], color=COLOR[m],
                            ls=ls, lw=0.9, alpha=0.7)
            if sim:
                ax.plot(ts, [sim[(m, t, pname)][0].p_success for t in ts if (m, t, pname) in sim],
                        color=COLOR[m], ls="none", marker="x", ms=3.5, mew=0.8, alpha=0.8)
            ps = np.array([hw[(m, t, pname)][0].p_success for t in ts])
            ns = np.array([hw[(m, t, pname)][1] for t in ts])
            ax.errorbar(ts, ps, yerr=np.sqrt(ps * (1 - ps) / ns), color=COLOR[m], marker=MARKER[m],
                        lw=1.6, ms=3.5, capsize=1.5, elinewidth=0.8, label=NAME[m])
        ax.set_title({"exact": "exact phase", "third": "φ = 1/3", "halfbin": "half-bin phase"}[pname],
                     color=INK)
        ax.set_xticks(ts)
        ax.set_xlabel("bits t")
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("P(correct)")
    ax = axes[3]
    for m in ("qpe", "ipe"):
        for lab, data, ls in [("hardware", hw, "-")] + sources:
            if data:
                ax.plot(ts, [np.mean([data[(m, t, p)][0].mean_error_if_wrong * 2**t for p in phases])
                             for t in ts], color=COLOR[m], ls=ls, lw=1.6 if ls == "-" else 0.9, ms=3.5,
                        marker=MARKER[m] if ls == "-" else None)
    ax.set_title("error when wrong", color=INK)
    ax.set_ylabel("grid steps")
    ax.set_xlabel("bits t")
    ax.set_xticks(ts)
    from matplotlib.lines import Line2D
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [Line2D([], [], color=INK2, ls="--", lw=0.9), Line2D([], [], color=INK2, ls=":", lw=0.9)]
    labels += ["twin + idle", "twin, no idle"]
    if sim:
        handles.append(Line2D([], [], color=INK2, ls="none", marker="x"))
        labels.append("stored-model sim")
    fig.legend(handles, labels, loc="lower center", ncol=len(labels),
               bbox_to_anchor=(0.5, -0.24), handlelength=1.8, columnspacing=1.2)
    title = f"{backend}, {man['stamp']}, {man['shots']} shots"
    if dry:
        title = "DRY RUN on fake device (not hardware): " + title
    if dry:
        fig.suptitle(title, color="#c62f30", fontsize=8, y=1.06)
    fig.subplots_adjust(wspace=0.38)
    save(fig, f"hardware_{backend}" + ("_dryrun" if dry else ""))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "hardware":  # plots.py hardware [hw_..._results]
        fig_hardware(sys.argv[2] if len(sys.argv) > 2 else None)
        sys.exit()
    fig_hardware()
    fig_circuits()
    fig_readout_theory()
    if have("noiseless"):
        fig_noiseless()
    if have("resources"):
        fig_resources()
    fig_noisy()
    fig_ablation()
    fig_crossover()
    fig_latency()
    fig_error_distance()
    fig_inject()
    fig_decoders()
