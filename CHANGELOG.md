# Release history

## 0.3.0

- Added symmetric tridiagonal and nonsymmetric 8 × 8 block-diagonal matrix families with analytic reference inverses.
- Added a 1,024 × 1,024 LU stress tier for all four libraries with 10 shuffled batches per case.
- Kept structured inputs on the same dense storage and inversion paths so comparisons remain matched across libraries.
- Extended the explorer filters, accuracy views, downloads, documentation, and pooled comparisons to the new families.

## 0.2.1

- Set the fastest library in each matched timing pool to 1×, and include its name in the expanded results and pooled CSV.

## 0.2.0

- Added ndarray-linalg with OpenBLAS to the single-threaded benchmark and made the four-library LU comparison the default view.
- Limited timing pools to cases measured by every library in the corresponding comparison.
- Linked the accuracy plots to the inversion method filter and recorded the loaded OpenBLAS configuration.
