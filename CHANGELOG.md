# Release history

## 0.2.1

- Set the fastest library in each matched timing pool to 1×, and include its name in the expanded results and pooled CSV.

## 0.2.0

- Added ndarray-linalg with OpenBLAS to the single-threaded benchmark and made the four-library LU comparison the default view.
- Limited timing pools to cases measured by every library in the corresponding comparison.
- Linked the accuracy plots to the inversion method filter and recorded the loaded OpenBLAS configuration.
