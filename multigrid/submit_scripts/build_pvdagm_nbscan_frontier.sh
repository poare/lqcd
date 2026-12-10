#!/bin/bash
# Build Example_pvdagm_multigrid once per coarse dimension for the n_b scan
# (run_pvdagm_mg_nbscan_frontier.job): Example_pvdagm_multigrid_nb<N>.
# NBASIS is a compile-time template parameter, so each n_b is its own binary.
# PVDAGM_NBSCAN compiles out the half-basis solve (the scan runs --paired-only).
# DEFS is automake's -D variable; check the Makefile's own value first:
#   grep "^DEFS" /ccs/home/poare/GridPoare/build-rocm72/examples/Makefile
# It must be -DHAVE_CONFIG_H, which this script keeps.
#   bash build_pvdagm_nbscan_frontier.sh            (NBLIST="10 20" to build a subset)
source /ccs/home/poare/GridPoare/systems/Frontier/sourceme-rocm7.2.sh
SRC=/ccs/home/poare/GridPoare/examples/Example_pvdagm_multigrid.cc
EX=/ccs/home/poare/GridPoare/build-rocm72/examples
for N in ${NBLIST:-5 10 15 20 25 30 40 50 60}; do
  echo "=== NBASIS $N ==="
  touch $SRC
  make -C $EX Example_pvdagm_multigrid DEFS="-DHAVE_CONFIG_H -DNBASIS=$N -DPVDAGM_NBSCAN" || exit 1
  cp $EX/Example_pvdagm_multigrid $EX/Example_pvdagm_multigrid_nb$N
done
echo "=== restoring the default NBASIS 60 build ==="
touch $SRC
make -C $EX Example_pvdagm_multigrid
