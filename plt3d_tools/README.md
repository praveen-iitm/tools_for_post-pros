# plt3d_pipeline

Cluster-runnable post-processing pipeline for Rayleigh–Bénard convection
(RBC) DNS output written as Plot3D binaries. Refactored out of four
one-off notebooks into a shared library (`plt_3d_tools/`) and nine
standalone, argparse-driven scripts (`scripts/`) meant to be submitted as
cluster jobs.

```
plt3d_pipeline/
├── README.md
├── plt_3d_tools/              shared library — import this, don't run it
│   ├── __init__.py
│   ├── io.py                   read_grid, read_solution, list_solution_files, sort_key
│   ├── gradients.py             GradientOps: grad_x/y/z/r bound to one grid + one ref point
│   ├── plotting.py              plot_slice, plot_slice_2d (interactive use only)
│   └── parallel.py              run_parallel_accumulation (chunked, RAM-bounded, parallel)
└── scripts/                   run these on the cluster
    ├── 01_compute_mean.py               time-mean u, v, w, T                          } run first
    ├── 02_compute_fluctuations_tke.py   turbulent kinetic energy (TKE)                }
    ├── 03_two_point_correlation.py      two-point (z-lag) correlations R_ij           } each needs 01
    ├── 04_budget_terms.py               TKE- and temperature-variance-budget terms    } needs 01 + 03
    ├── 05_energy_spectrum.py            turbulence energy spectrum along periodic z   } needs 01
    ├── 06_plot_spectrum.py              plot script 05's output, save as PNG          } needs 05
    ├── 07_write_tecplot_terms.py        export 04's budget terms to Tecplot .dat      } needs 04
    ├── 08_plot_xy_slices.py             plot x-y slices (mean/TKE + instantaneous), PNGs } needs 01 (+02 for TKE)
    └── 09_spectrum_monitors.py          1D spectra along periodic z at several points   } needs 01
```

Every script accepts `--solution-dir <folder>` and processes **every**
matching snapshot file in that folder itself — you never pass individual
filenames. Point it at the directory, set `--workers`, submit.

Scripts 02, 03, 05, 08 and 09 each only depend on 01's mean fields and
can be run in any order (or in parallel) once 01 has finished; 04
additionally needs 03's correlation output for the same reference point;
06 is a plotting step that only reads 05's `.npy` output (no snapshot
files, no workers); 07 is a format-conversion step that only reads 04's
`.npy` output (also no snapshot files, no workers); 08 is a plotting
step that reads 01's mean fields plus one snapshot file (just one, not
the whole `--solution-dir` loop every other snapshot-reading script
does), and optionally 02's `TKE_t`/`TKE_tz` output too if requested; 09
is 05's `--mode point` generalized to several locations in one pass (and
its output can be plotted directly with 06, unmodified). See "Running
the full pipeline" below for the dependency chain.

---

## 1. Input data format

Two kinds of Fortran unformatted-binary Plot3D files, both little-endian
with standard 4-byte Fortran record markers around each record:

- **Grid file** (`grid.xyz`, one per case): record 1 is `(nx, ny, nz)` as
  `int32`; record 2 is `x, y, z` each of length `nx*ny*nz` (`float32`),
  stacked and Fortran-ordered.
- **Snapshot / solution files** (`grid<block_num>.<time_num>.f`, one per
  saved timestep, e.g. `grid10731.19751636.f`): record 1 is
  `(nx, ny, nz, nvar)` as `int32`; record 2 is `nvar` variables of length
  `nx*ny*nz` each (`float32`), stacked and Fortran-ordered.

  Variable order in every snapshot (last axis index after reshaping):

  | index | 0 | 1 | 2 | 3 | 4 | 5      | 6      | 7      | 8      |
  |-------|---|---|---|---|---|--------|--------|--------|--------|
  | name  | u | v | w | p | e (≈T) | u_mean | v_mean | w_mean | e_mean |

  The pipeline only ever uses indices `0,1,2` (u,v,w) and `4` (e, treated
  as temperature `T` throughout — the original notebooks did the same).

Snapshot filenames are sorted by `(grid_num, time_num)` parsed out of the
filename (see `sort_key` below), **not** by string/alphabetical order, so
processing order matches simulation time order regardless of zero-padding.

---

## 2. `plt_3d_tools/` — shared library

### `plt_3d_tools/io.py`

| Name | Signature | Returns | Notes |
|---|---|---|---|
| `read_grid` | `read_grid(filename)` | `x, y, z, nx, ny, nz` | `x,y,z` are `ndarray` shape `(nx,ny,nz)`, `x[i,j,k]` matches Fortran `x(i,j,k)`. Prints the grid size once read. |
| `read_solution` | `read_solution(filename)` | `sol, nx, ny, nz, nvar, var_names` | `sol` is `ndarray` shape `(nx,ny,nz,nvar)`, `float32`. `var_names` is the list of variable names present (see table above), sliced to the actual `nvar` found in the file. |
| `sort_key` | `sort_key(fname)` | `(grid_num, time_num)` tuple of `int` | Parses a `grid<block>.<time>.f` filename. Used as the `key=` for sorting. |
| `list_solution_files` | `list_solution_files(directory, pattern='grid*.f')` | sorted `list[str]` | Globs `directory` for `pattern` and sorts by `sort_key`. This is what every script calls to turn `--solution-dir` into a file list — if you rename your snapshots you only need to change this one function (and `sort_key`). |

`VAR_NAMES` is also exported (`['u','v','w','p','e','u_mean','v_mean','w_mean','e_mean']`) if you need it directly.

Every read is a single sequential pass through the file (two `open`/`read`
calls for a solution file, four for a grid file) — no seeking, no partial
reads, so it's about as RAM/IO-light as reading the whole array can be.

### `plt_3d_tools/gradients.py`

`class GradientOps(x, y, z, ref_idx, ep=1e-12)`

Bundles the grid- and reference-point-dependent gradient machinery that
the original notebooks built as closures over module-level globals, so it
can be constructed explicitly and passed safely to worker processes.

Constructor arguments:
- `x, y, z` — the full grid coordinate arrays from `read_grid`.
- `ref_idx` — `(x_idx, y_idx, z_idx)` tuple, the fixed reference point all
  two-point quantities are measured relative to.
- `ep` — small regularizer (default `1e-12`) added to `r` before dividing,
  to avoid a `0/0` at the reference point itself.

On construction it precomputes and stores:
- `x1d, y1d, z1d` — the 1D coordinate lines along each axis (`x[:,1,1]`
  etc.), used as the non-uniform spacing for `np.gradient`.
- `r_x, r_y, r_z, r` — the vector/scalar distance from every grid point to
  the reference point.
- `co_eff` — the `1 / (4π(r+ep)²)` weighting used throughout the
  budget-term calculations in script 04.

Methods:

| Method | What it computes |
|---|---|
| `grad_x(var)` / `grad_y(var)` / `grad_z(var)` | Second-order-accurate 1D gradient of a 3D field along that axis (`np.gradient(..., edge_order=2)`), respecting the actual (non-uniform) grid spacing. |
| `grad_r(var)` | Radial derivative towards the reference point: `(r̂ · ∇)var`, built from the three axis gradients above. Intermediate gradients are deleted as soon as they're combined, to avoid holding 4 extra full-size arrays per call. |

### `plt_3d_tools/plotting.py`

Interactive-only — none of the cluster scripts call these; they're kept
so you can still `import` them to sanity-check `.npy` outputs from a
notebook or a Python shell on your workstation.

| Function | Signature | Purpose |
|---|---|---|
| `plot_slice` | `plot_slice(x, y, z, var, slice_id)` | pcolormesh of `var[:,:,slice_id]` (an x–y slice at a fixed z-index), titled with the actual z-coordinate. |
| `plot_slice_2d` | `plot_slice_2d(x, y, var)` | pcolormesh of an already-2D field (e.g. a z-averaged quantity) over the x–y grid at `z`-index 0. |

Both just open a matplotlib window (`plt.show()`) — fine for a laptop
session, not meant for headless cluster nodes.

### `plt_3d_tools/parallel.py`

`run_parallel_accumulation(files, init_fn, process_fn, n_workers=None, extra=())`

The core parallelism/RAM primitive every script is built on. Rather than
sending one result back to the main process per *file* (N inter-process
transfers of full-grid arrays for N files), it:

1. Splits `files` into `n_workers` contiguous chunks (`_chunk`).
2. Runs one worker process per chunk (`multiprocessing.Pool`). Each
   worker calls `state = init_fn(*extra)` once, then loops over its own
   files calling `process_fn(fn, state, *extra)` for each one — reading,
   using, and discarding one snapshot at a time, mutating `state` in
   place, exactly like the original serial notebooks did.
3. Only the final per-*worker* accumulator (one message per worker, not
   per file) is sent back to the main process.
4. The main process element-wise sums the `n_workers` partial-result
   dicts together and returns the total.

Peak RAM ≈ `n_workers × (one snapshot in memory + that worker's
accumulator arrays)` — independent of how many thousands of snapshot
files exist in the run.

Parameters:
- `files` — ordered list of snapshot paths (order only affects progress
  printing; the math is order-independent since it's a sum).
- `init_fn(*extra) -> dict[str, np.ndarray]` — called once **per worker**
  to build that worker's fresh, zeroed accumulator dict.
- `process_fn(filename, state, *extra) -> None` — called once **per
  file**; must mutate `state` in place and must not keep references to
  that file's raw arrays afterwards.
- `n_workers` — defaults to `os.cpu_count() - 1` (minimum 1).
- `extra` — read-only extra arguments (mean fields, grid, indices, …)
  forwarded to both `init_fn` and `process_fn`. Pickled once per worker
  at pool start, not once per file.

If `n_workers` resolves to 1 (or there's only one chunk), it runs
in-process with no `Pool` at all, so single-core debugging needs no
special-casing.

`init_fn` and `process_fn` must have **matching signatures** — both are
called as `fn(*extra)` / `fn(file, state, *extra)`, so every script's
private `_init`/`_process` pair takes the identical extra-argument list
in the identical order, even where one of them doesn't use every
argument (see e.g. script 01/03's `_init`, which ignores some of the
`extra` tuple).

---

## 3. `scripts/` — the pipeline stages

Run `python scripts/0N_*.py --help` at any time for the authoritative
flag list; this section explains what each one does and why.

### `scripts/01_compute_mean.py` — time-mean fields

Computes `mean_u`, `mean_v`, `mean_w`, `mean_T`: the plain time-average of
each field over every snapshot in `--solution-dir`.

| Flag | Required | Meaning |
|---|---|---|
| `--solution-dir` | yes | Folder containing `grid*.f` snapshots. |
| `--output-dir` | yes | Where `mean_*.npy` (and optionally `sum_*.npy`) are written. Created if missing. |
| `--tag` | no | Suffix appended to output filenames, e.g. `--tag 731-931` → `mean_u_731-931.npy`. Default: no suffix. |
| `--workers` | no | Worker processes. Default `cpu_count() - 1`. |
| `--save-sum` | no (flag) | Also save the raw (unnormalized) sums as `sum_*.npy`, matching the original notebook's behaviour. |

**Outputs** (in `--output-dir`): `mean_u<tag>.npy`, `mean_v<tag>.npy`,
`mean_w<tag>.npy`, `mean_T<tag>.npy` — each `float32`, shape `(nx,ny,nz)`.
With `--save-sum`, also `sum_u<tag>.npy` etc. (`float64`).

Accumulation is `float64` (cheap here — only 4 full-size arrays) to keep
a sum over thousands of snapshots numerically accurate; results are cast
to `float32` on save.

### `scripts/02_compute_fluctuations_tke.py` — turbulent kinetic energy

Computes time-averaged TKE against **two** different reference means:

- `TKE_t` — fluctuation relative to the full 3D time-mean (`mean_u/v/w`
  from script 01, spatially varying).
- `TKE_tz` — fluctuation relative to the **z-averaged** time-mean
  (`mean_u/v/w` averaged over the z/homogeneous direction, then
  broadcast back to the full 3D shape) — i.e. treats z as a statistically
  homogeneous direction.

| Flag | Required | Meaning |
|---|---|---|
| `--solution-dir` | yes | Folder containing `grid*.f` snapshots. |
| `--mean-dir` | yes | Directory with `mean_u/v/w_*.npy` from script 01. |
| `--mean-tag` | no | Must match the `--tag` script 01 was run with. |
| `--output-dir` | yes | Where `TKE_t.npy` / `TKE_tz.npy` are written. |
| `--workers` | no | Default `cpu_count() - 1`. |

**Outputs** (in `--output-dir`): `TKE_t.npy`, `TKE_tz.npy` — each
`float32`, shape `(nx,ny,nz)`, defined as `⟨u′²+v′²+w′²⟩` averaged over
all snapshots, with `u′ = u − ⟨u⟩` using the corresponding (3D or
z-averaged) mean.

### `scripts/03_two_point_correlation.py` — two-point (z-lag) correlations

Computes the 16 two-point correlations `R_ij(x,y,z) = ⟨i′(x_idx,y_idx,z₀)
· j′(x,y,z₀+z)⟩` for `i,j ∈ {u,v,w,T}`, at a fixed reference point
`(x_idx, y_idx)`, averaged over the z-lag `z₀` and over all snapshots.

This is an **FFT-based circular cross-correlation** rather than the naive
roll-and-accumulate loop:

```
R[x,y,z] = Σ_z0  a[x_idx,y_idx,z0] · b[x,y,(z0+z) mod Nz]
         = irfft( conj(rfft(a_line)) · rfft(b, axis=z) )
```

— mathematically identical to a per-`z0` `np.roll`-and-accumulate loop,
but `O(Nx·Ny·Nz·log Nz)` per field pair per snapshot instead of
`O(Nx·Ny·Nz²)`. Each snapshot's own forward FFT is computed **once** per
field and reused across all 4 reference signals (4 forward FFTs + 16
cheap inverse FFTs per snapshot, instead of 16+16). Accumulators are
`float32`.

| Flag | Required | Meaning |
|---|---|---|
| `--solution-dir` | yes | Folder containing `grid*.f` snapshots. |
| `--mean-dir` | yes | Directory with `mean_u/v/w/T_*.npy` from script 01. |
| `--mean-tag` | no | Must match script 01's `--tag`. |
| `--output-dir` | yes | **Parent** directory — results are written to `<output-dir>/post_proc_3-tp_<x_idx>_<y_idx>/`. |
| `--x-idx` | yes | Reference point x-grid-index. |
| `--y-idx` | yes | Reference point y-grid-index. |
| `--workers` | no | Default `cpu_count() - 1`. |

**Outputs** (in `<output-dir>/post_proc_3-tp_<x>_<y>/`): 16 files
`R_uu.npy, R_uv.npy, R_uw.npy, R_uT.npy, R_vu.npy, ..., R_TT.npy` — each
`float32`, shape `(nx,ny,nz)`.

### `scripts/04_budget_terms.py` — TKE- and temperature-variance-budget terms

Computes the two-point TKE-budget terms (`E_*`, saved under `e_terms/`)
and temperature-variance-budget terms (`H_*`, saved under `h_terms/`) at
a fixed reference point `(x_idx, y_idx, z_idx)`.

The `H_*` terms budget the two-point heat-flux correlation
`<u_i'(r) T'(r+x)>` for one fixed velocity component `i` — which
component is `--flux-dir` (default `w`, the vertical heat flux, matching
the original notebook). Pass `--flux-dir v` to budget the heat flux in
`y` instead (or `u` for `x`); all three components' correlations are
already loaded from script 03's output regardless of which is chosen, so
nothing upstream needs recomputing to switch directions. A non-default
`--flux-dir` writes to its own `..._flux<dir>` output folder (e.g.
`post-proc-4_terms_calc_25_222_64_fluxv`) so runs for different
directions don't collide; the `e_terms/`/`h_terms/` subfolder names
themselves are unchanged, so script 07 still works unmodified on any of
them.

| Flag | Required | Meaning |
|---|---|---|
| `--solution-dir` | yes | Folder containing `grid*.f` snapshots (needed for `E_inter_f`/`H_inter_f`, which require one more streaming pass). |
| `--grid-file` | yes | Path to `grid.xyz`. |
| `--mean-dir` | yes | Directory with `mean_u/v/w/T_*.npy` from script 01. |
| `--mean-tag` | no | Must match script 01's `--tag`. |
| `--corr-dir` | yes | Directory with the 16 `R_*.npy` files from script 03 (i.e. its `post_proc_3-tp_<x>_<y>/` output folder). |
| `--output-dir` | yes | **Parent** directory — results go to `<output-dir>/post-proc-4_terms_calc_<x_idx>_<y_idx>_<z_idx>[_flux<dir>]/`. |
| `--x-idx` | yes | Reference point x-grid-index. Must match the `R_*.npy` files' reference point. |
| `--y-idx` | yes | Reference point y-grid-index. Must match the `R_*.npy` files' reference point. |
| `--z-idx` | no | Reference point z-grid-index. Default `nz // 2`. |
| `--flux-dir` | no | Which velocity component's correlation with T the `H_*` terms are budgeted for: `u`, `v`, or `w`. Default `w`. |
| `--workers` | no | Default `cpu_count() - 1`. Only used for the `E_inter_f`/`H_inter_f` streaming pass. |

**Outputs**:
```
<output-dir>/post-proc-4_terms_calc_<x>_<y>_<z>[_flux<dir>]/
├── e_terms/
│   ├── E_prod_h.npy     Homogeneous production
│   ├── E_prod_I.npy     Inhomogeneous production
│   ├── E_inter_m.npy    Interscale transport, mean velocity
│   └── E_inter_f.npy    Interscale transport, fluctuating velocity
└── h_terms/
    ├── H_prod_h.npy     Homogeneous production
    ├── H_prod_I.npy     Inhomogeneous production
    ├── H_inter_m.npy    Interscale transport, mean velocity
    └── H_inter_f.npy    Interscale transport, fluctuating velocity
```
All `ndarray`, shape `(nx,ny,nz)` (`co_eff`-weighted, same normalization
as the original notebook). The buoyancy source terms (`E_buoy`, `H_buoy`)
that the original notebook computed from `R_wT`/`R_Tw`/`R_TT` are not
computed by this script. The `_flux<dir>` suffix is omitted for the
default `--flux-dir w`, so existing `w`-direction runs/output paths are
unaffected by this option's addition.

Three implementation notes specific to this script:

1. **Merged streaming pass.** The original notebook read every snapshot
   *twice* — once for `E_inter_f`'s accumulators (`xg,yg,zg`, needing
   u/v/w fluctuations) and again for `H_inter_f`'s (needing u/v/w/T
   fluctuations). Since the second read is a strict superset of the
   first, this script computes all six accumulators in **one** combined
   pass, halving the I/O for this stage.
2. **Bug fix vs. the original notebook.** The original `H_inter_f` loop
   assigned its accumulators with `=` instead of `+=` on every
   iteration — so only the *last* snapshot's contribution survived the
   final division by `n_snaps`, unlike the structurally identical
   `E_inter_f` loop (which correctly used `+=`). This script accumulates
   both consistently. If you need the original (buggy) behaviour
   reproduced exactly, say so and it can be added back as an option.
3. **`--flux-dir` doesn't touch `E_*`.** The TKE-budget terms (`E_*`)
   don't involve a heat-flux direction at all, so they're bit-identical
   across every `--flux-dir` choice — only `H_*` changes.

### `scripts/05_energy_spectrum.py` — turbulence energy spectrum along periodic z

Computes the power spectral density of u, v, w (and/or T) along the
periodic z direction — appropriate for a bounded-x,y/periodic-z (tall
cavity) case. Fluctuations are taken about the **z-averaged** time-mean
(`mean_tz`, same convention as `TKE_tz` in script 02): since z is
physically homogeneous, the true mean can't depend on z, so the
z-average of the 3D time-mean is a better-converged estimate of it than
the raw 3D `mean_t`. Use `--use-3d-mean` to subtract the z-dependent
`mean_t` instead — useful as a diagnostic for whether the mean has
actually converged to z-independence.

Each snapshot's fluctuation field is FFT'd along z (`np.fft.rfft`,
axis=2) and folded into a one-sided, variance-conserving PSD (Parseval:
summing all output `P(k)` values recovers the time-mean z-variance).
Wavenumbers are physical (rad/length), from the grid's z-spacing —
assumed uniform, since an FFT-based periodic spectrum requires it
(the script checks and warns if it isn't).

| Flag | Required | Meaning |
|---|---|---|
| `--solution-dir` | yes | Folder containing `grid*.f` snapshots. |
| `--grid-file` | yes | Path to `grid.xyz` — used for the z-spacing / physical wavenumbers. |
| `--mean-dir` | yes | Directory with `mean_<field>_*.npy` from script 01. |
| `--mean-tag` | no | Must match script 01's `--tag`. |
| `--output-dir` | yes | **Parent** directory — results go to `<output-dir>/post_proc_5-spectrum/` (plane-avg) or `<output-dir>/post_proc_5-spectrum_<x>_<y>/` (point). |
| `--fields` | no | One or more of `u v w T`. Default `u v w`. |
| `--mode` | no | `plane-avg` (default) averages P(k) over every (x,y) grid point — one spectrum for the whole cavity. `point` gives the local spectrum at a single column. |
| `--x-idx` / `--y-idx` | if `--mode point` | Reference column indices. |
| `--use-3d-mean` | no (flag) | Subtract the raw `mean_t` instead of `mean_tz`. |
| `--workers` | no | Default `cpu_count() - 1`. |

**Outputs**: `k.npy` (physical wavenumbers, length `Nz//2+1`), one
`P_<field>.npy` per requested field, and — if `u`, `v`, `w` were all
requested — `E_total.npy = 0.5*(P_uu + P_vv + P_ww)`, the combined
turbulent kinetic energy spectrum. All `float32`. `k[0]`/`P_*[0]` is the
k=0 (mean/DC) bin — skip it on a log-log plot:

```python
import numpy as np
import matplotlib.pyplot as plt

k = np.load(".../k.npy")
E = np.load(".../E_total.npy")
plt.loglog(k[1:], E[1:])
```

Only depends on script 01's mean fields, so it can be run any time after
01 finishes (independently of, and in parallel with, scripts 02–04).

### `scripts/06_plot_spectrum.py` — plot script 05's output as a PNG

Reads `k.npy` and `E_total.npy` (or builds `E = ½(P_u+P_v+P_w)` if only
the `P_` files exist) from one of script 05's output directories and draws
the kinetic-energy spectrum E(k) alone on a log-log plot, saved as a PNG.
The temperature spectrum `P_T(k)` is written as a **separate** PNG next to
it (`<name>_T.png`). The u, v, w power spectra are not plotted unless you
ask for them with `--fields`. Headless — sets the `Agg` matplotlib backend
itself, so it runs on a login node or inside a job with no display; it
doesn't read any `grid*.f` snapshots and has no `--workers` flag.

The k=0 (mean/DC) bin is dropped automatically before plotting, since
it can't be shown on a log axis and isn't part of the fluctuation
spectrum.

If `--slope` is given, the script locates where the plotted spectrum
actually behaves like that power law rather than anchoring anywhere
fixed. It fits a windowed least-squares line (in log-log space) at every
position along the curve (E(k) for the energy plot, `P_T` for the temperature plot), restricts the search to **before the curve's steepest point**
(a real inertial range can only occur before the dissipation-range
roll-off — the curve flattening back out into the noise floor at high k
sweeps back through the same slope value on the way out, which is an
estimation artifact, not physics, and is deliberately excluded), prefers
windows with a good power-law fit (R² ≥ 0.9) among the remaining
candidates, and draws the dashed reference line through whichever of
those has a fitted slope closest to `--slope`, labeled with where it
landed, e.g. `k^-1.67  (near k≈9.7)`.

`k.npy` is physical (rad / length unit) by default. Pass `--normalize-k`
to plot the dimensionless `k·(L/2)` some turbulence papers use instead
(`L` being the periodic direction's domain length) — recovered directly
from `k.npy`'s own bin spacing (`L = 2π / (k[1]-k[0])`), no grid file
needed. This only rescales the x-axis for display: the `P(k)`/`E(k)`
values are untouched, and since the `--slope` search works in log-log
space, a constant rescaling of `k` doesn't change which window it
matches — only the reported `k≈...` anchor (and the x-axis itself)
changes accordingly.

| Flag | Required | Meaning |
|---|---|---|
| `--spectrum-dir` | yes | A script-05 output directory, e.g. `.../post_proc_5-spectrum` or `.../post_proc_5-spectrum_<x>_<y>`. |
| `--output` | no | PNG path for the E(k) plot. Default: `<spectrum-dir>/spectrum.png`. The temperature spectrum is saved as `<name>_T.png` beside it (`spectrum_T.png`). |
| `--fields` | no | Optional extra `P_<field>.npy` curves (e.g. `u w`) overlaid on the E(k) plot. Default: none, E(k) only. |
| `--no-T` | no (flag) | Skip the separate temperature-spectrum PNG. |
| `--slope` | no | Overlay a dashed reference line of this log-log slope (e.g. `-1.6667` for Kolmogorov `-5/3`), positioned as described above. |
| `--normalize-k` | no (flag) | Plot the dimensionless `k·(L/2)` instead of the physical `k`, as described above. |
| `--title` | no | Plot title. Default: derived from `--spectrum-dir`'s folder name. |
| `--dpi` | no | Default `150`. |

**Output**: `spectrum.png` (E(k), plus any `--fields` overlays, plus the
`k^<slope>  (near k≈…)` guide if `--slope` was given) and `spectrum_T.png`
(P_T(k), with the same guide line if `--slope` was given).

```bash
python scripts/06_plot_spectrum.py \
    --spectrum-dir /path/to/post_proc_5-spectrum \
    --slope -1.6667
```

### `scripts/07_write_tecplot_terms.py` — export script 04's budget terms to Tecplot

Writes `04_budget_terms.py`'s `e_terms/`/`h_terms/` `.npy` output out as
Tecplot ASCII (POINT-format) `.dat` files, for visualization in
Tecplot/ParaView. Adapted from the Tecplot-export portion of a different
case's post-proc-7 notebook — scoped down to just that one job; the
notebook's inline two-point-correlation recomputation and its "live"
single-snapshot FFT sanity check aren't part of this pipeline's script 07
(03's `R_*.npy` already covers the correlations, and there's currently
nothing to export those to Tecplot too if that's ever needed).

Which variables end up in the `.dat` files is driven entirely by which
`E_*.npy`/`H_*.npy` files are actually present in `--terms-dir` — this
repo's `04_budget_terms.py` currently writes `prod_h`, `prod_I`,
`inter_m`, `inter_f` only (no dissipation or buoyancy terms, see script
04's entry above), unlike the other case's more complete calc script. A
`*_prod_tot`/`*_inter_tot` column is added automatically whenever both
halves of that combination are present, so this script also works
unmodified if a future version of 04 (or a hand-added `E_diss.npy` etc.)
adds more terms.

Coordinates written out are the **separation vector** `(r_x, r_y, r_z)`
from the budget terms' reference point, not absolute grid coordinates —
matching both the original notebook and the two-point framework the
budget terms themselves are defined in. `GradientOps` (from
`plt_3d_tools/gradients.py`) is reused to build `r_x`/`r_y`/`r_z`/`co_eff`,
so they're guaranteed identical to what script 04 itself used, rather
than being recomputed by hand.

By default, `(x_idx, y_idx, z_idx)` are parsed straight out of
`--terms-dir`'s folder name (`post-proc-4_terms_calc_<x>_<y>_<z>`,
optionally followed by script 04's `_flux<dir>` suffix, which is parsed
past if present), so you don't have to retype the same three numbers and
risk a mismatch with the actual data; `--x-idx`/`--y-idx`/`--z-idx`
override this if the folder's been renamed to something else entirely.

| Flag | Required | Meaning |
|---|---|---|
| `--terms-dir` | yes | Script 04's output directory, e.g. `.../post-proc-4_terms_calc_<x>_<y>_<z>`. |
| `--grid-file` | yes | Path to `grid.xyz`. |
| `--output-dir` | yes | **Parent** directory — results go to `<output-dir>/post-proc-7_tecplot_<x>_<y>_<z>/`. |
| `--x-idx` / `--y-idx` / `--z-idx` | no | Override the reference point parsed from `--terms-dir`'s name. Required if that name doesn't match the `_<x>_<y>_<z>` pattern. |

**Outputs** (in `<output-dir>/post-proc-7_tecplot_<x>_<y>_<z>/`):
`E_solution.dat` (from `e_terms/`) and `H_solution.dat` (from
`h_terms/`) — each a structured Tecplot ASCII file, `ZONE I=nx, J=ny,
K=nz, F=POINT`, one line per grid point in i-fastest/j/k order, columns
`X Y Z` (the separation vector) followed by whichever budget-term
columns were found. Either file is skipped with a warning (not an
error) if its source directory is missing or empty — e.g. you'll still
get `E_solution.dat` if `h_terms/` doesn't exist for some reason.

No `--solution-dir` and no `--workers`: this script only reads `.npy`
files and the grid, so there's no snapshot loop and no parallelism to
configure.

```bash
python scripts/07_write_tecplot_terms.py \
    --terms-dir  /path/to/post-proc-4_terms_calc_25_222_64 \
    --grid-file  /path/to/Case/output/grid.xyz \
    --output-dir /path/to
```

### `scripts/08_plot_xy_slices.py` — plot x-y slices (mean + instantaneous)

Plots x-y contour slices at a fixed z-index (default: the midplane,
`nz // 2`) of script 01's time-mean fields and of one instantaneous
snapshot, field-by-field, saved as PNGs. Headless — sets the `Agg`
matplotlib backend itself, same as script 06.

For each requested field it writes **two** separate PNGs rather than one
combined figure, so each can be viewed, cropped, or shared on its own:
`mean_<field>_z<z_idx>.png` and `instant_<field>_z<z_idx>_<snapshot
tag>.png`. The matching pair share a filename stem for easy pairing.
Figures are drawn portrait (`4.5" × 7"`), since an RBC tall-cavity x-y
cross-section is much taller than it is wide, and the colorbar axis is
built from the plotting axis itself (`mpl_toolkits.axes_grid1`'s
`make_axes_locatable`) so it always matches the domain's height exactly
regardless of aspect ratio, rather than the default matplotlib colorbar
sizing. Output is tight-cropped (`bbox_inches='tight'`) to avoid wasted
white margins around a narrow domain.

By default each plot's color scale is independent — an instantaneous RBC
velocity field typically has a much wider range than its own time-mean
(which is smoothed by averaging over every snapshot), so sharing one
scale often washes the mean field's structure out to a nearly uniform
color. Pass `--shared-scale` to force both plots for a field onto one
common `(vmin, vmax)` instead, when a direct like-for-like comparison is
what you actually want.

`--fields` can also include `TKE_t`/`TKE_tz` (script 02's output). These
are already time-averaged quantities, not per-snapshot fields, so there's
no instantaneous counterpart to pair them with — each gets just one PNG,
`tke_t_z<z_idx>.png` / `tke_tz_z<z_idx>.png`, loaded from `--tke-dir`
(script 02's `--output-dir`) instead of `--mean-dir`. If `TKE_t`/`TKE_tz`
are the *only* fields requested, `--solution-dir` isn't needed at all —
no snapshot is read.

| Flag | Required | Meaning |
|---|---|---|
| `--grid-file` | yes | Path to `grid.xyz`. |
| `--mean-dir` | yes | Directory with `mean_<field>_*.npy` from script 01. |
| `--mean-tag` | no | Must match script 01's `--tag`. |
| `--solution-dir` | if `u`/`v`/`w`/`T` requested | Folder containing `grid*.f` snapshots — only **one** is read (for the instantaneous slice), not the whole folder. |
| `--tke-dir` | if `TKE_t`/`TKE_tz` requested | Directory with `TKE_t.npy`/`TKE_tz.npy` from `02_compute_fluctuations_tke.py`. |
| `--output-dir` | yes | **Parent** directory — results go to `<output-dir>/post-proc-8_xy_slices_z<z_idx>/`. |
| `--fields` | no | One or more of `u v w T TKE_t TKE_tz`. Default: `u v w T`. |
| `--z-idx` | no | z-index to slice at. Default: `nz // 2`. |
| `--snapshot-index` | no | Which snapshot to use for the instantaneous slice, as an index into the sorted `--solution-dir` file list. Default `0` (the earliest snapshot found). |
| `--snapshot-file` | no | Use this specific snapshot file instead of `--snapshot-index`. |
| `--shared-scale` | no (flag) | Tie each `u`/`v`/`w`/`T` field's mean/instantaneous plot to one common color scale instead of scaling them independently. Doesn't apply to `TKE_t`/`TKE_tz` (single plot, nothing to share a scale with). |
| `--cmap` | no | Matplotlib colormap name. Default `jet` (matches `plt_3d_tools.plotting`'s quick-look plots). |
| `--dpi` | no | Default `150`. |

**Outputs** (in `<output-dir>/post-proc-8_xy_slices_z<z_idx>/`): for each
requested `u`/`v`/`w`/`T` field present, `mean_<field>_z<z_idx>.png` and
`instant_<field>_z<z_idx>_<snapshot tag>.png`; for each requested
`TKE_t`/`TKE_tz` present, one `tke_t_z<z_idx>.png` / `tke_tz_z<z_idx>.png`.
A field is skipped with a warning (not an error) if its source `.npy`
file is missing, its shape doesn't match the grid, or (for `u`/`v`/`w`/`T`)
the snapshot doesn't have that many variables.

No `--workers`: at most one snapshot file is ever read, so there's no
parallelism to configure.

```bash
python scripts/08_plot_xy_slices.py \
    --grid-file    /path/to/Case/output/grid.xyz \
    --mean-dir     /path/to/post_proc_1-mean \
    --mean-tag 731-931 \
    --solution-dir /path/to/Case/output \
    --tke-dir      /path/to/post_proc_2-fluc \
    --output-dir   /path/to \
    --fields u v w T TKE_t TKE_tz
```

### `scripts/09_spectrum_monitors.py` — 1D spectra at several monitoring points

Computes the same local (point) energy spectrum as script 05's
`--mode point` — along the periodic `z` direction, variance-conserving
PSD — but for a **list** of `(x_idx, y_idx)` monitoring locations in one
run, instead of one location per invocation. This is the local-spectrum
analogue of the monitoring-point approach in Trias, Soria, Oliva &
Pérez-Segarra's cavity study (several fixed `(x2, x3)` locations, each
with its own `E(k1)`), adapted to this case's periodic-`z`
convention.

The reason this is a separate script rather than just looping script 05
over locations yourself: script 05's point mode still FFTs the *entire*
`(x, y)` plane for every snapshot and discards every column except the
one requested, and calling it once per location re-reads (and
re-transforms the whole plane for) every snapshot again per location.
This script reads each snapshot **once**, slices out just the requested
columns *before* FFT-ing (a length-`Nz` 1D transform per field per
location, not a whole-plane one), and accumulates every location's
spectrum in that same pass — so the cost doesn't multiply with the
number of monitor points the way repeated script-05 calls would.

Fluctuations are taken about `mean_tz` by default (same convention as
script 05); pass `--use-3d-mean` for the raw `mean_t` instead.

| Flag | Required | Meaning |
|---|---|---|
| `--solution-dir` | yes | Folder containing `grid*.f` snapshots. |
| `--grid-file` | yes | Path to `grid.xyz` — used for the z-spacing / physical wavenumbers. |
| `--mean-dir` | yes | Directory with `mean_<field>_*.npy` from script 01. |
| `--mean-tag` | no | Must match script 01's `--tag`. |
| `--output-dir` | yes | **Parent** directory — results go to `<output-dir>/post-proc-9_spectrum_monitors/loc_<x>_<y>/` (one subfolder per location). |
| `--locations` | yes | One or more monitor points as `x_idx,y_idx` (no spaces), e.g. `--locations 25,222 60,222 60,100`. |
| `--fields` | no | One or more of `u v w T`. Default `u v w`. |
| `--use-3d-mean` | no (flag) | Subtract the raw `mean_t` instead of `mean_tz`. |
| `--workers` | no | Default `cpu_count() - 1`. |

**Outputs**: for each location, `<output-dir>/post-proc-9_spectrum_monitors/loc_<x>_<y>/`
containing `k.npy`, one `P_<field>.npy` per requested field, and (if
`u`, `v`, `w` were all requested) `E_total.npy` — **identical filenames
and format to script 05's point-mode output**, so `06_plot_spectrum.py`
can plot any one location's result directly with no changes, just by
pointing `--spectrum-dir` at that `loc_<x>_<y>/` subfolder:

```bash
python scripts/09_spectrum_monitors.py \
    --solution-dir /path/to/Case/output \
    --grid-file    /path/to/Case/output/grid.xyz \
    --mean-dir     /path/to/post_proc_1-mean \
    --mean-tag 731-931 \
    --output-dir   /path/to \
    --locations 25,222 60,222 60,100 \
    --fields u v w T \
    --workers 16

python scripts/06_plot_spectrum.py \
    --spectrum-dir /path/to/post-proc-9_spectrum_monitors/loc_25_222 \
    --slope -1.6667
```

---

## 4. Running the full pipeline

```bash
cd plt3d_pipeline

# 1. Time-mean u, v, w, T
python scripts/01_compute_mean.py \
    --solution-dir /path/to/Case/output \
    --output-dir   /path/to/post_proc_1-mean \
    --tag 731-931 \
    --workers 16

# 2. TKE (vs. full 3D mean, and vs. z-averaged mean)
python scripts/02_compute_fluctuations_tke.py \
    --solution-dir /path/to/Case/output \
    --mean-dir     /path/to/post_proc_1-mean \
    --mean-tag 731-931 \
    --output-dir   /path/to/post_proc_2-fluc \
    --workers 16

# 3. Two-point (z-lag) correlations R_ij at a reference point
python scripts/03_two_point_correlation.py \
    --solution-dir /path/to/Case/output \
    --mean-dir     /path/to/post_proc_1-mean \
    --mean-tag 731-931 \
    --output-dir   /path/to \
    --x-idx 25 --y-idx 222 \
    --workers 16

# 4. TKE-budget / temperature-variance-budget terms
python scripts/04_budget_terms.py \
    --solution-dir /path/to/Case/output \
    --grid-file    /path/to/Case/output/grid.xyz \
    --mean-dir     /path/to/post_proc_1-mean \
    --mean-tag 731-931 \
    --corr-dir     /path/to/post_proc_3-tp_25_222 \
    --output-dir   /path/to \
    --x-idx 25 --y-idx 222 \
    --workers 16

# 5. (optional) Turbulence energy spectrum along periodic z — only needs
#    01's mean fields, so this can run right after step 1, in parallel
#    with steps 2-4 rather than after them:
python scripts/05_energy_spectrum.py \
    --solution-dir /path/to/Case/output \
    --grid-file    /path/to/Case/output/grid.xyz \
    --mean-dir     /path/to/post_proc_1-mean \
    --mean-tag 731-931 \
    --output-dir   /path/to \
    --fields u v w \
    --workers 16

# 6. (optional) Plot step 5's spectrum as a PNG -- just reads 05's .npy
#    output, no snapshots, no --workers:
python scripts/06_plot_spectrum.py \
    --spectrum-dir /path/to/post_proc_5-spectrum \
    --slope -1.6667

# 7. (optional) Export step 4's budget terms to Tecplot .dat -- just
#    reads 04's .npy output, no snapshots, no --workers:
python scripts/07_write_tecplot_terms.py \
    --terms-dir  /path/to/post-proc-4_terms_calc_25_222_64 \
    --grid-file  /path/to/Case/output/grid.xyz \
    --output-dir /path/to

# 8. (optional) Plot x-y slices of step 1's mean fields and one
#    instantaneous snapshot as PNGs -- only needs step 1, so (like step
#    5) this can run right after step 1 finishes, no --workers. Add
#    --tke-dir <step 2's --output-dir> and TKE_t/TKE_tz to --fields to
#    also plot step 2's TKE fields (if step 2 was run):
python scripts/08_plot_xy_slices.py \
    --grid-file    /path/to/Case/output/grid.xyz \
    --mean-dir     /path/to/post_proc_1-mean \
    --mean-tag 731-931 \
    --solution-dir /path/to/Case/output \
    --output-dir   /path/to \
    --fields u v w T

# 9. (optional) 1D energy spectra along periodic z at several monitoring
#    (x,y) locations in one run -- only needs step 1, so (like steps 5
#    and 8) this can run right after step 1 finishes:
python scripts/09_spectrum_monitors.py \
    --solution-dir /path/to/Case/output \
    --grid-file    /path/to/Case/output/grid.xyz \
    --mean-dir     /path/to/post_proc_1-mean \
    --mean-tag 731-931 \
    --output-dir   /path/to \
    --locations 25,222 60,222 60,100 \
    --fields u v w T \
    --workers 16
```

Each stage only depends on the `.npy` outputs of earlier stages (never on
another stage's script or in-memory state), so you can submit them as
separate, dependent Slurm/PBS jobs (`--dependency=afterok:<jobid>` or
equivalent) instead of one long interactive run. Steps 2, 3, 5, 8 and 9
each depend only on step 1 and are independent of each other; step 4
depends on step 1 and on step 3's output for the same reference point;
step 6 depends only on step 5 (or, equally, on step 9 — its output has
the same filenames/format); step 7 depends only on step 4 (and the same
reference point step 4 used); step 8 depends only on step 1 (optionally
also on step 2's output, if `--fields` includes `TKE_t`/`TKE_tz`); step 9
depends only on step 1.

### Choosing `--x-idx` / `--y-idx` / `--z-idx`

Scripts 03 and 04 are both computed *relative to one fixed grid point*.
`--x-idx`/`--y-idx` in script 04 **must match** the ones script 03 was
run with (that's what selects which `post_proc_3-tp_<x>_<y>/` folder to
read `R_*.npy` from via `--corr-dir`); `--z-idx` is script-04-only and
defaults to the mid-plane (`nz // 2`) if not given.

### Choosing `--workers`

Set it to match your job's `--cpus-per-task` (Slurm) or equivalent —
`run_parallel_accumulation` will spin up exactly that many worker
processes, no more. Leaving it unset uses `os.cpu_count() - 1`, which on
a shared/oversubscribed node may not match what the scheduler actually
gave you, so it's worth setting explicitly in cluster jobs.

---

## 5. Requirements

```
numpy
```

`matplotlib` is needed only for `06_plot_spectrum.py`,
`08_plot_xy_slices.py`, and for interactive use of
`plt_3d_tools.plotting` — none of the other scripts (01–05, 07) import it
(`h5py`, which the original notebook imported but never used, is not a
dependency here either).

No non-standard-library dependency is used for the parallelism —
`multiprocessing` (standard library) only.

---

## 6. Extending / troubleshooting

- **Different snapshot naming scheme?** Only `sort_key` and
  `list_solution_files` in `plt_3d_tools/io.py` need to change; every
  script calls through those, not `glob` directly.
- **Want a different reduction (e.g. max instead of sum)?** Write a new
  `init_fn`/`process_fn` pair and pass them to
  `run_parallel_accumulation` — `init_fn` just needs to return a dict of
  arrays, `process_fn` just needs to mutate that dict given one file.
  `parallel.py` itself has no domain-specific logic.
- **Progress looks interleaved/out of order in the log?** Expected —
  each worker prints its own progress against its own chunk
  independently (`[worker N] i/total  filename`), so lines from
  different workers interleave. The final numeric result is unaffected
  since it's a plain sum.
- **`AssertionError: Marker mismatch (...)`** from `read_grid` /
  `read_solution` means the Fortran record markers didn't match the
  expected byte count — almost always a corrupted/truncated file or a
  file written in a different (e.g. big-endian, double-precision)
  format than the `<i4`/`<f4` this reader assumes.
- **Re-running a stage with different `--x-idx`/`--y-idx`/`--z-idx`**
  doesn't require re-running script 01 or 02 — only scripts 03, 04 and
  05 (in `--mode point`) depend on a reference point, and each run
  writes to its own `..._<x>_<y>[_<z>]/` subfolder, so multiple
  reference points can coexist under the same `--output-dir`. Script
  05's default `--mode plane-avg` has no reference point at all. Script
  07 doesn't take a reference point as input at all — it reads it back
  out of whichever `post-proc-4_terms_calc_<x>_<y>_<z>/` directory you
  point `--terms-dir` at (overridable with `--x-idx`/`--y-idx`/`--z-idx`
  if that folder's been renamed).
