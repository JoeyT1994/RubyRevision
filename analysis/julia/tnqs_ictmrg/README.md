# ICTMRGCache (infinite CTMRG) for TensorNetworkQuantumSimulator.jl

Kept here for the Ruby revision only; not pushed to the TNQS.jl repository.

- Base: TensorNetworkQuantumSimulator.jl main at 8602af4.
- Working copy: local branch `ictmrg-ruby` in the worktree `~/.julia/dev/TNQS-main`.
- `patches/`: the branch as `git format-patch` output. To recreate it on a fresh clone:
  `git checkout -b ictmrg-ruby 8602af4 && git am patches/*.patch`
- `src/ictmrg.jl`, `test/test_ictmrg.jl`: copies of the new files for reading.

Used by `analysis/julia/gs_ctmrg/` (T = 0 iPEPS check of Ref. 7, and BP vs iCTMRG on the thermal states).
