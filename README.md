# Matrix Inversion in Rust

A static benchmark explorer for dense square `f64` matrix inverses. The comparison measures elapsed time, retired CPU instructions, and numerical accuracy for general, symmetric positive-definite, ill-conditioned, tridiagonal, and block-diagonal inputs in [faer](https://docs.rs/faer/0.24.4/faer/), [nalgebra](https://docs.rs/nalgebra/0.35.0/nalgebra/linalg/), [russell_lab](https://docs.rs/russell_lab/6.2.1/russell_lab/), and [ndarray-linalg with OpenBLAS](https://docs.rs/ndarray-linalg/0.18.1/ndarray_linalg/). All four run pivoted LU on the same 16 × 16, 64 × 64, 256 × 256, and 1,024 × 1,024 inputs. QR and Cholesky are compared in faer and nalgebra through 256 × 256. SVD also includes russell_lab through 256 × 256.

[Open the benchmark explorer](https://cmccomb.com/matrix-inversion-rust/)

## Open or rebuild the explorer

Build the single-file site from the included run with Python 3.11 or later.

```sh
python3 scripts/build_site.py
```

Open `dist/index.html` directly or serve it from a static host. The site includes its data and requires no frontend dependencies. To choose a different path, use `--output path/to/index.html`. The GitHub Pages workflow builds and deploys the checked-in benchmark snapshot.

Retired-instruction counts require Apple CPU Counters from full Xcode. On macOS, regenerate them before building the site with:

```sh
python3 scripts/run_operation_counts.py
```

The operation-count workflow repeats this measurement on an Apple-silicon GitHub runner and uploads the exact-coverage JSON as a CI artifact.

## Rerun the benchmarks

Install Rust, OpenBLAS, and `pkg-config`. On macOS with Homebrew:

```sh
brew install openblas pkgconf
export PKG_CONFIG_PATH="$(brew --prefix openblas)/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
```

On Debian or Ubuntu, the corresponding packages are `libopenblas-dev` and `pkg-config`. Then run:

```sh
python3 scripts/build_site.py --measure
```

This runs the locked release build, replaces `data/run.json` with the local run, and rebuilds the site. The saved environment records the CPU, operating system, compiler, crate versions, thread count, the loaded OpenBLAS configuration, and SHA-256 over `Cargo.toml`, `Cargo.lock`, and `src/main.rs` in that order. The included measurements were collected on an Apple M3 using rustc 1.100.0 and OpenBLAS 0.3.34.

## What is being compared

- LU uses partial pivoting. QR uses unpivoted Householder factorization. Both form an explicit inverse.
- Cholesky runs on the dense positive-definite and symmetric tridiagonal families.
- SVD forms a pseudoinverse with a cutoff of `n × f64::EPSILON × σmax` in faer and nalgebra and `1e-15 × σmax` in Russell. All fixture singular values exceed both cutoffs.
- Russell uses the default Rust `algebra_linear` backend. Its public LU API also returns the determinant.
- ndarray-linalg calls `inv()` on a column-major array through the `openblas-system` feature. The runner sets and checks OpenBLAS’s thread count before measuring.
- General, dense positive-definite, tridiagonal, and block-diagonal families have a target 2-norm condition number of 100. The ill-conditioned general family has a target of 10 billion. Each family and size uses three seeded fixtures.
- Tridiagonal fixtures use a signed symmetric Toeplitz construction with a known eigendecomposition. Block-diagonal fixtures use independent nonsymmetric 8 × 8 spectral blocks. The seed changes signs or block factors while preserving singular values.
- Structured fixtures still enter the same dense storage and dense inversion APIs as the unstructured families. These results isolate the effect of structured values; they do not measure specialized banded, block, or sparse solvers.
- The runner records 30 shuffled batches per method and library through 256 × 256. The 1,024 × 1,024 stress tier records 10 shuffled LU batches for all four libraries, keeping the larger comparison practical while retaining matched measurements.
- Timings cover one full inverse from existing crate-native storage and include required copies, allocations, and teardown. Each sample records batch elapsed nanoseconds and iteration count. Retired instructions are measured in separately signposted batches with Apple CPU Counters and exported alongside the counter interval evidence.
- The instruction view also reports method-level leading-order dense FLOP estimates. Those formulas explain asymptotic work; they are not measured hardware events and do not vary by library.
- Accuracy checks run outside timing. The two-sided residual is relative to the Frobenius norm of the identity. Reference error uses the inverse from the generating spectral factors, the tridiagonal eigendecomposition, or the generated blocks. Input rounding makes that reference an approximation to the exact inverse of the stored matrix.

Each pool includes only identical family, size, and method combinations measured by every library in the comparison. One baseline is selected for the entire visible page using its geometric-mean performance across all matched cases, and that library remains exactly 1× in every row. This keeps the reference stable; another library can still appear below 1× where it wins an individual row. When all methods are selected, the pools grouped by size use LU, the method all four libraries share.

The numerical accuracy plots show one dot per fixture. The accuracy CSV includes both residuals and the reference error for each fixture.
