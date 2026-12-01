#!/usr/bin/env python3
"""
Generate publication-grade bilingual (EN / HU) 3-panel summary figures for
Claim C38 (November 2026 Quantum Foundations & Causality Audit vs. Tau Core).

Reads verified Stage-A Round-2 data directly from:
  ../data/nov2026_readout_causality_k4_sicpovm_audit.json

Outputs (relative to repository root, zero hardcoded user-home paths):
  ../figures/fig_c38_nov2026_k4_sicpovm_d4_causality_dephasing_en.{png,pdf}
  ../figures/fig_c38_nov2026_k4_sicpovm_d4_causality_dephasing_hu.{png,pdf}
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def make_figure(data: dict, lang: str, out_dir: Path) -> None:
    is_hu = (lang == "hu")
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.35), dpi=220)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.15, wspace=0.27)

    # -------------------------------------------------------------------------
    # Panel A: Pillar 1 — K4 Tetrahedral SIC-POVM & Trine singular-value witness
    # -------------------------------------------------------------------------
    ax = axes[0]
    p_grid = np.linspace(0.0, 0.55, 200)
    s2_trine = 0.5 * (1.0 - p_grid)
    s3_k4 = (1.0 / 3.0) * (1.0 - p_grid)

    p1 = data["pillar1_k4_sicpovm_2611_33559"]
    s2_crit = p1["trine_exact"]["s2_crit_bound"]
    s3_crit = p1["k4_tetrahedral_sicpovm_exact"]["s3_crit_bound"]

    ax.plot(p_grid * 100, s2_trine, color="#1f77b4", lw=2.1,
            label="Trine $s_2(\\tilde{C}) = (1-p)/2$")
    ax.plot(p_grid * 100, s3_k4, color="#d62728", lw=2.3,
            label="$K_4$ SIC-POVM $s_3(\\tilde{C}) = (1-p)/3$")
    ax.axhline(s2_crit, color="#1f77b4", ls="--", lw=1.2, alpha=0.85)
    ax.axhline(s3_crit, color="#d62728", ls="--", lw=1.2, alpha=0.85)
    ax.axvline(25.0, color="#1f77b4", ls=":", lw=1.2, alpha=0.75)
    ax.axvline(100.0 / 3.0, color="#d62728", ls=":", lw=1.2, alpha=0.75)

    # Shaded certified non-projective zone for K4 (p < 33.33%)
    mask_k4 = p_grid <= (1.0 / 3.0)
    ax.fill_between(p_grid[mask_k4] * 100, s3_crit, s3_k4[mask_k4],
                    color="#d62728", alpha=0.14)

    ax.scatter([25.0, 100.0 / 3.0], [s2_crit, s3_crit],
               color=["#1f77b4", "#d62728"], s=36, zorder=5)
    ax.annotate("25%", xy=(25.0, s2_crit), xytext=(28.5, s2_crit + 0.045),
                fontsize=8.2, color="#1f77b4", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=0.9))
    ax.annotate("33,3%" if is_hu else "33.3%",
                xy=(100.0 / 3.0, s3_crit), xytext=(37.5, s3_crit + 0.045),
                fontsize=8.2, color="#d62728", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.9))

    ax.set_xlim(0, 52)
    ax.set_ylim(0.10, 0.54)
    ax.set_xlabel("Fehérzaj-hányad $p$ (%)" if is_hu else "White-noise fraction $p$ (%)")
    ax.set_ylabel("Rang-érzékeny tanú $s_k(\\tilde{C})$" if is_hu else "Rank-sensitive witness $s_k(\\tilde{C})$")
    ax.set_title("(a) $K_4$ SIC-POVM tanú ($d=2$)" if is_hu else "(a) $K_4$ SIC-POVM Witness ($d=2$)",
                 fontweight="bold")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)
    ax.grid(True, alpha=0.22)

    # -------------------------------------------------------------------------
    # Panel B: Pillar 2 — 3D FCC (D4 spatial slice) group-velocity scaling
    # -------------------------------------------------------------------------
    ax = axes[1]
    p2 = data["pillar2_d4_causality_2611_27650"]["d3_fcc_d4_spatial_slice_bound"]
    R_vals = np.array([6, 10, 14], dtype=float)
    vg_35 = np.array(p2["vg_max_alpha_3p5_R6_R10_R14"], dtype=float)
    vg_45 = np.array(p2["vg_max_alpha_4p5_R6_R10_R14"], dtype=float)
    vg_nn = float(p2["vg_max_nn_limit_normalized"])

    ax.plot(R_vals, vg_35 / vg_35[0], "o-", color="#d62728", lw=2.2, ms=6,
            label=("$\\alpha = 3{,}5 < 4$ (divergens, NO-GO)" if is_hu else "$\\alpha = 3.5 < 4$ (divergent, NO-GO)"))
    ax.plot(R_vals, vg_45 / vg_45[0], "s-", color="#2ca02c", lw=2.2, ms=6,
            label=("$\\alpha = 4{,}5 > 4$ (konvergens)" if is_hu else "$\\alpha = 4.5 > 4$ (convergent)"))
    ax.axhline(1.0, color="#555555", ls="--", lw=1.1,
               label=("$D_4$ legközelebbi szomszéd ($v_g\\approx 8{,}0$)" if is_hu else "$D_4$ nearest-neighbor ($v_g\\approx 8.0$)"))

    ax.annotate(f"{vg_35[-1]/vg_35[0]:.2f}x".replace(".", "," if is_hu else "."),
                xy=(14, vg_35[-1] / vg_35[0]), xytext=(12.85, vg_35[-1] / vg_35[0] + 0.06),
                fontsize=8.5, color="#d62728", fontweight="bold")
    ax.annotate(f"{vg_45[-1]/vg_45[0]:.2f}x".replace(".", "," if is_hu else "."),
                xy=(14, vg_45[-1] / vg_45[0]), xytext=(12.85, vg_45[-1] / vg_45[0] - 0.11),
                fontsize=8.5, color="#2ca02c", fontweight="bold")

    ax.set_xticks([6, 10, 14])
    ax.set_xlim(5.2, 15.0)
    ax.set_ylim(0.75, 1.82)
    ax.set_xlabel("Rács-sugár $R_{\\max}$ ($k_{\\min}=\\pi/R_{\\max}$)" if is_hu
                  else "Lattice cutoff $R_{\\max}$ ($k_{\\min}=\\pi/R_{\\max}$)")
    ax.set_ylabel("Relatív csoportsebesség $v_g(R)/v_g(6)$" if is_hu
                  else "Relative group velocity $v_g(R)/v_g(6)$")
    ax.set_title("(b) $D_4$/FCC fénykúp-stabilitás ($\\alpha>4$)" if is_hu
                 else "(b) $D_4$/FCC Light-Cone Stability ($\\alpha>4$)", fontweight="bold")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax.grid(True, alpha=0.22)

    # -------------------------------------------------------------------------
    # Panel C: Pillar 3 — Isolated K4 (NO-GO) vs. Unaltered H_K4 + Chaotic Bath
    # -------------------------------------------------------------------------
    ax = axes[2]
    p3 = data["pillar3_gu_doukas_2611_33888_32578"]
    k4_t100 = p3["gu_isolated_k4_nogo"]["T100"]
    bath_t100 = p3["gu_k4_coupled_chaotic_bath_apples_to_apples"]["T100"]

    labels = (
        ["Spektrális\n$M_P(100)$", "Lokális memória\n$h_P(100)$", "3-idejű\ninterferencia"]
        if is_hu else
        ["Spectral\n$M_P(100)$", "Local memory\n$h_P(100)$", "3-time\ninterference"]
    )
    vals_k4 = [k4_t100["M_P_T"], k4_t100["h_P_T"], k4_t100["three_time_norm_interference"]]
    vals_bath = [bath_t100["M_P_T"], bath_t100["h_P_T"], bath_t100["three_time_norm_interference"]]

    x = np.arange(len(labels))
    w = 0.35
    b1 = ax.bar(x - w / 2, vals_k4, width=w, color="#d62728", alpha=0.85,
                label="Izolált $K_4$ (NO-GO)" if is_hu else "Isolated $K_4$ (NO-GO)")
    b2 = ax.bar(x + w / 2, vals_bath, width=w, color="#2ca02c", alpha=0.88,
                label="$H_{K_4} + H_B + H_{\\mathrm{int}}$" )

    ax.set_yscale("log")
    ax.set_ylim(5e-4, 1.3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Nagyságrend (log skála)" if is_hu else "Magnitude (log scale)")
    ax.set_title("(c) Spektrális dekoherencia ($T=100$)" if is_hu
                 else "(c) Spectral Dephasing ($T=100$)", fontweight="bold")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax.grid(True, axis="y", alpha=0.22)

    ratios = [vals_k4[i] / vals_bath[i] for i in range(3)]
    for i, r in enumerate(ratios):
        r_str = f"{r:.1f}x".replace(".", "," if is_hu else ".")
        ax.text(x[i] + w / 2, vals_bath[i] * 1.35, f"-{r_str}",
                ha="center", va="bottom", fontsize=7.8, color="#1b6e1b", fontweight="bold")

    suptitle = (
        "C38: K4 SIC-POVM tanúsítás, D4 fénykúp-stabilitás és lokális spektrális dekoherencia"
        if is_hu else
        "C38: K4 SIC-POVM Certification, D4 Light-Cone Stability, and Local Spectral Dephasing"
    )
    fig.suptitle(suptitle, fontsize=11.5, fontweight="bold", y=0.965)

    for ext in ("png", "pdf"):
        out_path = out_dir / f"fig_c38_nov2026_k4_sicpovm_d4_causality_dephasing_{lang}.{ext}"
        fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    data_path = repo_root / "data" / "nov2026_readout_causality_k4_sicpovm_audit.json"
    data = json.loads(data_path.read_text(encoding="utf-8"))
    out_dir = repo_root / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    for lang in ("en", "hu"):
        make_figure(data, lang, out_dir)
    print("C38_FIGURES_GENERATED_OK")


if __name__ == "__main__":
    main()
