# RubyRevision

Resubmission of PRL LU20886, "Finite-temperature formation of magnetic plateaus and simplex liquid states on the frustrated ruby lattice" (Mello, Stoudenmire, Tindall).

- `FiniteT_Ruby_Lattice/resub/`: revised manuscript (`main_nosupp.tex`, `annotated_main_nosupp.tex` with changes in blue), supplemental material, response letter, figures.
  Build: `module load texlive; pdflatex; bibtex; pdflatex; pdflatex`, then `pdfunite` main + SM.
- `analysis/v3/`: figure scripts (Plot_Antonio style, `astyle.py`) and analysis.
- `analysis/julia/`: finite-temperature iTNS runs (TensorNetworkQuantumSimulator), Slurm scripts.
- `analysis/ruby_data.py`: data loading and thermodynamics (entropy, loop corrections).

Data (npz/jld2) are not tracked; they live on ceph under `Data/Ruby/Resubmission` and `Data/RubyLattice`.
