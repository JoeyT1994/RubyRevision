# Ruby lattice: finite-temperature simplex liquids

Resubmission of PRL LU20886, "Finite-temperature formation of magnetic plateaus and simplex liquid states on the
frustrated ruby lattice" (Mello, Stoudenmire, Tindall).

| Folder | Contents |
|---|---|
| `manuscript/` | The revised paper (git submodule, linked to Overleaf): `annotated_main_nosupp.tex` and `annotated_supplemental.tex` (changes in blue), their clean copies, `response.tex`, `Figures/`. |
| `old_manuscript/` | The paper as first submitted to PRL (and the earlier Nature Physics version), its figures, the original plotting script `Plot_Antonio.py`, and the referee reports. |
| `code/simulation/` | Julia code for the tensor network runs (TensorNetworkQuantumSimulator.jl) and the Slurm scripts. |
| `code/figures/` | One Python script per figure of the revised paper. |
| `code/ed/` | Exact diagonalization of the 24-spin cluster. |
| `data/` | Measured results (energies, magnetizations, loop corrections) as small `.npz` files. |
| `notes/` | Working log. |

## Getting the repository

```bash
git clone --recurse-submodules git@github.com:JoeyT1994/RubyRevision.git
```

## Figures

Run from `code/figures/` (Python with numpy, scipy, matplotlib, seaborn, and LaTeX for the labels). Each script reads from
`data/` and writes its PDF into `manuscript/Figures/`.

| Script | Figure |
|---|---|
| `fig1.py` | Fig. 1 (lattice, method, entropy and heat capacity at h = 0) |
| `fig2.py` | Fig. 2 (phase diagram, magnetization, susceptibility) |
| `fig3.py` | Fig. 3 (activation energies, carrier spin, entropy versus field) |
| `figs_sm.py` | Supplement: accuracy, gaps, line cuts, CTMRG comparison, six-site cell, 1/3 plateau |
| `fig_sm_depletion.py`, `fig_sm_pin12.py`, `fig_sm_sixsite.py` | Supplement: magnetization depletion, pinning tests |
| `carrier_spin.py`, `carrier_spin_lc.py` | Carrier spin table of the supplement |
| `monomer_dimer.py`, `worm/` | Dimer and monomer counting checks |

`ruby_data.py` holds the data loaders and the thermodynamics (entropy by integrating the energy, loop corrections);
`astyle.py` and `gstyle.py` hold the plot style.

## Simulations

- `code/simulation/speed/fresh_fast.jl`: current driver for cooling from infinite temperature (GPU, second order Trotter
  step, belief propagation, loop correction, Float64 readout). Job scripts sit next to it (`scan256.sbatch`, `h0c.sbatch`, ...).
- `code/simulation/fresh.jl`, `resume196.jl`: the earlier driver used for the D = 128 field scans and the D = 196 run.
- `code/simulation/six_site_pinned.jl`, `pin12.jl`: pinning-field tests.
- `code/simulation/gs_ctmrg/`, `gs_rvb/`, `tnqs_ictmrg/`: ground state (T = 0) calculations.
- `code/simulation/ed_ruby.jl`: exact diagonalization of the 30-spin cluster.

The runs write to ceph (`/mnt/home/jtindall/ceph/Data/Ruby/Resubmission`; original runs in `.../Data/RubyLattice`).
`data/sync_from_ceph.sh` copies the result files from there into `data/`. Saved tensor network states and checkpoints
(about 900 GB) stay on ceph.

Superseded scripts are kept in the `archive/` subfolders.
