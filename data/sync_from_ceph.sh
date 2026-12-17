#!/bin/bash
# Copy the measured results (small .npz files: energies, magnetizations, loop corrections) from ceph into this folder.
# Saved tensor network states and checkpoints (.jld2, ~900 GB) stay on ceph and are not part of the repository.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
rsync -am --include='*/' --include='*.npz' --exclude='*' /mnt/home/jtindall/ceph/Data/RubyLattice/ "$here/original/"
rsync -am --exclude='gs_ctmrg/thermal/' --include='*/' --include='*.npz' --exclude='*' /mnt/home/jtindall/ceph/Data/Ruby/Resubmission/ "$here/resubmission/"
