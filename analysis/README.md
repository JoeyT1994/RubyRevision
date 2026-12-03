# Analysis & figures for the PRL resubmission (LU20886)

All scripts read the TensorNetworkQuantumSimulator.jl output in
`/mnt/home/jtindall/ceph/Data/RubyLattice/` and write figures to
`../FiniteT_Ruby_Lattice/resub/Figures/`. Run with `module load python texlive`.

| script | produces |
|---|---|
| `ruby_data.py` | loaders, thermodynamics (C, s from e(beta); loop-corrected e, s from log Z), Ref. [7] energies, dimer entropies |
| `style.py` | shared matplotlib style / palette (validated categorical; sequential `mako` ramp for bond dimension D) |
| `features.py` | crossover-feature extraction (C peaks, chi maxima) on a log-T grid |
| `fig1_fig2.py` | `Fig1_right.pdf` (entropy + RDM + energy-scale ladder), `Fig2_h0.pdf` (C, singlet/triplet decay, free energy vs crystal -> T*) |
| `fig3_crossover.py` | `Fig3_crossover.pdf` |
| `fig4_half.py` | `Fig4_half.pdf` (1/2 liquid, energy comparison with Ref. [7], h=2.025 anomaly) |
| `figs_sm.py` | `S1_accuracy.pdf`, `S2_sixsite.pdf`, `S3_corrlength.pdf`, `S4_onethird.pdf` |
| `ed_cluster.py` | 24-spin ED (results in `ed24_results.txt`, `ed24.npz`) |

`Fig1_h0.pdf` is composed by `Figures/Fig1_build.tex` (pdflatex) from the old sketch panels
(`sketch_src.pdf`, with TikZ overlays for the corrected formula / bond-dimension symbol) and `Fig1_right.pdf`.

Notes
- Six-site (`ThermalStateResultsSymmetryBreaking`) files: `bp_es` excludes the Zeeman term and
  `bp_szs` = sum of 18 <Z> / 6; `figs_sm.py` corrects both before comparing.
- The `diagonal_xis`/`horizontal_xis` arrays hard-coded in `Plot_Antonio.py` do not match the
  `CorrLength.npz` files (0.42 vs 1.5 at h=0) and were not used.

## v2 (current figures, in the style of Plot_Antonio.py)
`v2/jstyle.py` (style), `v2/fig12.py` (Fig1C_entropy, Fig2_new), `v2/fig3.py` (Fig3_heatmaps_v2), `v2/fig4.py` (Fig4_v2),
`v2/figs_sm.py` (S_accuracy, S_gaps, S_linecuts, S_ctmrg, S_sixsite_xi, S_onethird). Fig. 1 is composed by
`resub/Figures/Fig1_build_v2.tex` (original Fig1_new.pdf + new panel C + formula/D overlays).
`v2/edit_main.py`, `v2/trim_main.py`, `v2/edit_sm.py`, `v2/edit_resp.py` record the surgical text edits applied to the *_PRLv1 sources.
The v1 scripts in this folder produced the discarded first-pass figures.
