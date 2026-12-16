# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.4] - 2026-12-16

### Fixed

- A pass over the trips no longer keeps node potentials for every OD group.
  The explicit-Z pass (`batch_solve_and_accumulate`, the estimator's default
  path) solves every group cold, but it allocated an `n_groups x V` cache of
  potentials, returned a copy to Python and took it back on the next pass:
  three such arrays at the peak, about 0.3 MB per OD group on a 12,876-node
  network, which nothing read. On trip data with hundreds of thousands of
  distinct origin-destination pairs that ran to tens of GB. Each worker now
  keeps one row for the group it is solving. On the Copenhagen network with
  10,000 trips in 9,992 OD pairs the estimate and standard errors are those of
  0.1.3 to rounding, and peak resident memory falls from 1.58 GiB to 0.91 GiB.

### Changed

- `micropurc._native.batch_solve_and_accumulate` no longer takes `lam_warm`
  and `od_keys_prev` and no longer returns `lam_cache`: it returns
  `(H, g, u_or_None, group_keys, stats, aset_hashes)`. The estimator keeps the
  last pass's group keys as `_last_group_keys`.

## [0.1.3] - 2026-11-26

### Changed

- A pass over the trips factorises each OD group's Schur system once, sparsely,
  and a trip costs only its route. `G = A A'` is the grounded Laplacian of the
  group's active subnetwork; it is now factorised once per group with a sparse
  LL' (Eigen's `SimplicialLLT`, approximate-minimum-degree ordering) instead of
  densely for every trip. The projected design `R = P Z` and `H_i = Z' P Z` are
  formed once per group, and a trip's `g_i = R' w_y` and
  `u_i = g_i - R' (scale * x_hat)` read only the links it traverses. On the
  30,772-link Copenhagen network, a pass over 13,200 trips in 132 OD pairs takes
  0.64 s instead of 20 s with BLAS and 290 s without it (the Windows wheel's
  path), and a fit of 1,008,000 trips in 4,032 OD pairs takes 71 s on 14 cores,
  nearly all of it the per-pair forward QPs. The Schur step no longer uses
  BLAS, so every platform runs it at the same speed. Results agree with 0.1.2 to
  about 1e-12 relative.

### Added

- `micropurc._native.group_schur_contributions`: the Schur contributions of
  several trips on one active set, factorised once; the test suite holds it
  against `schur_contribution` trip by trip.

## [0.1.2] - 2026-08-10

### Changed

- `import micropurc` no longer imports `piqp`; the dependency loads when a
  `PIQPFlowSolver` is constructed, so a piqp extension that cannot load (for
  example against an outdated MSVC runtime) no longer prevents importing the
  package.
- `PIQPFlowSolver.solve` now runs through the PIQP C++ library vendored in
  `extern/piqp` and compiled into the native extension, which every other
  solve path already used. The problem, the settings taken from
  `SolverConfig`, and the `FlowResult` contract are unchanged; the single and
  batch entry points now produce identical flows at the default configuration.
- The `piqp` Python package is no longer a runtime dependency. It moved to the
  `dev` optional-dependency group, where the test suite uses it as an
  independent equivalence oracle for the compiled-in solver
  (`tests/test_forward_solver_native.py`, marker `oracle`).

### Added

- `micropurc._native.NativeSparseSolver`: a persistent single-right-hand-side
  forward QP solver, set up once per network and updated per solve, returning
  flows, equality duals, and PIQP's status, iteration count, residuals, and
  duality gap.

## [0.1.1] - 2026-08-10

### Fixed

- Windows wheels no longer crash with a silent access violation on import in
  environments whose `msvcp140.dll` is older than 14.40 (conda ships one):
  the extension links the MSVC runtime statically and loads no
  `msvcp140.dll` at all; source builds that keep the dynamic runtime compile
  with the pre-14.40 mutex-layout compatibility define.
- The end-to-end documentation example is self-contained after
  `pip install micropurc` (grid network, no data files) and every
  documentation code block is executed by the test suite.

## [0.1.0] - 2026-08-09

### Added

- First public release.
- Trip-level PURC estimator: a nested fixed-point solver with a non-monotone
  line search.
- Forward route-choice solver built on [PIQP](https://github.com/PREDICT-EPFL/piqp),
  behind a `ForwardSolver` protocol for additional backends.
- Simulation tooling: a data-generating process and route samplers for
  producing synthetic trip datasets at known parameters.
- Lazy design evaluation in C++ for memory-efficient handling of large
  networks and specifications.
- Sandwich and cluster-robust covariance estimators.
- Structured run reporting with frozen configuration, diagnostics, and
  reproducibility metadata.
