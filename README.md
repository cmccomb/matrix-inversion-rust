# Matrix Inversion in Rust

A static benchmark explorer for dense square `f64` matrix inverses. It compares LU, QR, Cholesky, and SVD in [faer](https://docs.rs/faer/0.24.4/faer/) and [nalgebra](https://docs.rs/nalgebra/0.35.0/nalgebra/linalg/), with LU and SVD from [russell_lab](https://docs.rs/russell_lab/6.2.1/russell_lab/), on the same 16 × 16, 64 × 64, and 256 × 256 inputs.

[Open the benchmark explorer](https://cmccomb.com/matrix-inversion-rust/)

## Open or rebuild the explorer

Build the single-file site from the included run with Python 3.11 or later.

```sh
python3 scripts/build_site.py
```

Open `dist/index.html` directly or serve it from a static host. The site includes its data and requires no frontend dependencies. To choose a different path, use `--output path/to/index.html`. The GitHub Pages workflow builds and deploys the checked-in benchmark snapshot.

## Rerun the benchmarks

Install Rust and run:

```sh
python3 scripts/build_site.py --measure
```

This runs the locked release build, replaces `data/run.json` with the local run, and rebuilds the site. The saved environment records the CPU, operating system, compiler, crate versions, thread count, and SHA-256 over `Cargo.toml`, `Cargo.lock`, and `src/main.rs` in that order. The included measurements were collected on an Apple M1 using rustc 1.99.0.

## What is being compared

- LU uses partial pivoting. QR uses unpivoted Householder factorization. Both form an explicit inverse.
- Cholesky runs on symmetric positive-definite matrices.
- SVD forms a pseudoinverse with a cutoff of `n × f64::EPSILON × σmax` in faer and nalgebra and `1e-15 × σmax` in Russell. All fixture singular values exceed both cutoffs.
- Russell uses the default Rust `algebra_linear` backend. Its public LU API also returns the determinant.
- The general and positive-definite families have a target 2-norm condition number of 100. The ill-conditioned general family has a target of 10 billion. Each family and size uses three seeded fixtures.
- Timings cover one full inverse from existing crate-native storage and include required copies, allocations, and teardown. Each sample records batch elapsed nanoseconds and iteration count. The chart shows their ratio, and the timing CSV includes both inputs to the ratio.
- Accuracy checks run outside timing. The two-sided residual is relative to the Frobenius norm of the identity. Reference error uses the inverse from the generating factors. Input rounding makes that reference an approximation to the exact inverse of the stored matrix.

The Pooled view takes geometric means of ratios of median times against nalgebra on matching cases. Method pools use every applicable size and selected family. Size pools use LU and SVD, the methods measured in all three libraries. Open any pooled result to see its contributing cases.

The numerical accuracy plots show one dot per fixture. The accuracy CSV includes both residuals and the reference error for each fixture.
