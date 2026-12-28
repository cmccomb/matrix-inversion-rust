mod signpost;

use faer::linalg::solvers::DenseSolveCore;
use faer::{Mat, Par, Side};
use nalgebra::DMatrix;
use ndarray::{Array2, ShapeBuilder};
use ndarray_linalg::Inverse as NdarrayInverse;
use russell_lab::{Matrix, mat_inverse, mat_pseudo_inverse};
use serde::Serialize;
use std::ffi::{CStr, c_char, c_int};
use std::hint::black_box;
use std::io;
use std::thread;
use std::time::{Duration, Instant};

const SIZES: [usize; 4] = [16, 64, 256, 1024];
const SEEDS: [u64; 3] = [101, 202, 303];
const BLOCK_SIZE: usize = 8;
const FULL_ROUNDS: usize = 30;
const STRESS_ROUNDS: usize = 10;
const STRESS_SIZE: usize = 1024;
const MIN_BATCH: Duration = Duration::from_millis(3);
const MAX_ITERATIONS: u32 = 65_536;
const OPERATION_MIN_BATCH: Duration = Duration::from_millis(250);
const OPERATION_PAUSE: Duration = Duration::from_millis(20);

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
enum Family {
    General,
    Spd,
    IllConditioned,
    Tridiagonal,
    BlockDiagonal,
}

impl Family {
    const ALL: [Self; 5] = [
        Self::General,
        Self::Spd,
        Self::IllConditioned,
        Self::Tridiagonal,
        Self::BlockDiagonal,
    ];

    fn condition(self) -> f64 {
        match self {
            Self::General | Self::Spd | Self::Tridiagonal | Self::BlockDiagonal => 1e2,
            Self::IllConditioned => 1e10,
        }
    }

    fn is_positive_definite(self) -> bool {
        matches!(self, Self::Spd | Self::Tridiagonal)
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::General => "general",
            Self::Spd => "spd",
            Self::IllConditioned => "ill_conditioned",
            Self::Tridiagonal => "tridiagonal",
            Self::BlockDiagonal => "block_diagonal",
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
enum Method {
    Lu,
    Qr,
    Cholesky,
    Svd,
}

impl Method {
    fn as_str(self) -> &'static str {
        match self {
            Self::Lu => "lu",
            Self::Qr => "qr",
            Self::Cholesky => "cholesky",
            Self::Svd => "svd",
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
enum Backend {
    Faer,
    Nalgebra,
    RussellLab,
    NdarrayLinalg,
}

enum Inverse {
    Faer(Mat<f64>),
    Nalgebra(DMatrix<f64>),
    RussellLab(Matrix),
    NdarrayLinalg(Array2<f64>),
}

impl Backend {
    const ALL: [Self; 4] = [
        Self::Faer,
        Self::Nalgebra,
        Self::RussellLab,
        Self::NdarrayLinalg,
    ];

    fn supports(self, method: Method) -> bool {
        match self {
            Self::Faer | Self::Nalgebra => true,
            Self::RussellLab => matches!(method, Method::Lu | Method::Svd),
            Self::NdarrayLinalg => matches!(method, Method::Lu),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Faer => "faer",
            Self::Nalgebra => "nalgebra",
            Self::RussellLab => "russell_lab",
            Self::NdarrayLinalg => "ndarray_linalg",
        }
    }

    fn invert(self, method: Method, fixture: &Fixture) -> Option<Inverse> {
        match self {
            Self::Faer => {
                let input = &fixture.faer;
                let inverse = match method {
                    Method::Lu => input.partial_piv_lu().inverse(),
                    Method::Qr => input.qr().inverse(),
                    Method::Cholesky => input.llt(Side::Lower).ok()?.inverse(),
                    Method::Svd => input.svd().ok()?.pseudoinverse(),
                };
                Some(Inverse::Faer(inverse))
            }
            Self::Nalgebra => {
                let input = fixture.nalgebra.clone();
                let inverse = match method {
                    Method::Lu => input.lu().try_inverse()?,
                    Method::Qr => input.qr().try_inverse()?,
                    Method::Cholesky => input.cholesky()?.inverse(),
                    Method::Svd => {
                        let svd = input.svd(true, true);
                        let cutoff =
                            f64::EPSILON * fixture.nalgebra.nrows() as f64 * svd.singular_values[0];
                        svd.pseudo_inverse(cutoff).ok()?
                    }
                };
                Some(Inverse::Nalgebra(inverse))
            }
            Self::RussellLab => {
                let input = &fixture.russell;
                let mut inverse = Matrix::new(input.nrow(), input.ncol());
                match method {
                    Method::Lu => {
                        mat_inverse(&mut inverse, input).ok()?;
                    }
                    Method::Svd => mat_pseudo_inverse(&mut inverse, &mut input.clone()).ok()?,
                    Method::Qr | Method::Cholesky => return None,
                }
                Some(Inverse::RussellLab(inverse))
            }
            Self::NdarrayLinalg => match method {
                Method::Lu => fixture.ndarray.inv().ok().map(Inverse::NdarrayLinalg),
                Method::Qr | Method::Cholesky | Method::Svd => None,
            },
        }
    }
}

struct Seeded(u64);

impl Seeded {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut bits = self.0;
        bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d049bb133111eb);
        bits ^ (bits >> 31)
    }

    fn orthogonal(&mut self, n: usize) -> DMatrix<f64> {
        DMatrix::from_fn(n, n, |_, _| {
            (self.next() >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        })
        .qr()
        .q()
    }
}

struct Fixture {
    nalgebra: DMatrix<f64>,
    faer: Mat<f64>,
    russell: Matrix,
    ndarray: Array2<f64>,
    reference: DMatrix<f64>,
}

impl Fixture {
    fn new(n: usize, family: Family, seed: u64) -> Self {
        let mut rng = Seeded(seed);
        let (nalgebra, reference) = match family {
            Family::General | Family::IllConditioned => {
                Self::dense_spectral(&mut rng, n, family.condition(), false)
            }
            Family::Spd => Self::dense_spectral(&mut rng, n, family.condition(), true),
            Family::Tridiagonal => Self::tridiagonal(&mut rng, n, family.condition()),
            Family::BlockDiagonal => Self::block_diagonal(&mut rng, n, family.condition()),
        };

        let faer = Mat::from_fn(n, n, |i, j| nalgebra[(i, j)]);
        let russell = Matrix::initialized(n, n, |i, j| nalgebra[(i, j)]);
        let ndarray = Array2::from_shape_fn((n, n).f(), |(i, j)| nalgebra[(i, j)]);
        Self {
            nalgebra,
            faer,
            russell,
            ndarray,
            reference,
        }
    }

    fn dense_spectral(
        rng: &mut Seeded,
        n: usize,
        condition: f64,
        symmetric: bool,
    ) -> (DMatrix<f64>, DMatrix<f64>) {
        let left = rng.orthogonal(n);
        let right = if symmetric {
            left.clone()
        } else {
            rng.orthogonal(n)
        };
        let spectrum: Vec<_> = (0..n)
            .map(|i| condition.powf(-(i as f64) / (n - 1) as f64))
            .collect();
        let scaled_left = DMatrix::from_fn(n, n, |i, j| left[(i, j)] * spectrum[j]);
        let scaled_right = DMatrix::from_fn(n, n, |i, j| right[(i, j)] / spectrum[j]);
        let mut matrix = scaled_left * right.transpose();
        let reference = scaled_right * left.transpose();

        if symmetric {
            for j in 0..n {
                for i in 0..j {
                    matrix[(i, j)] = matrix[(j, i)];
                }
            }
        }
        (matrix, reference)
    }

    fn tridiagonal(rng: &mut Seeded, n: usize, condition: f64) -> (DMatrix<f64>, DMatrix<f64>) {
        let angle = std::f64::consts::PI / (n + 1) as f64;
        let cosine = angle.cos();
        let smallest = 1.0 / condition;
        let diagonal = (1.0 + smallest) / 2.0;
        let off_diagonal = (1.0 - smallest) / (4.0 * cosine);
        let signs: Vec<_> = (0..n)
            .map(|_| if rng.next() & 1 == 0 { -1.0 } else { 1.0 })
            .collect();

        let mut matrix = DMatrix::zeros(n, n);
        for i in 0..n {
            matrix[(i, i)] = diagonal;
            if i + 1 < n {
                let value = off_diagonal * signs[i] * signs[i + 1];
                matrix[(i, i + 1)] = value;
                matrix[(i + 1, i)] = value;
            }
        }

        // For the unsigned Toeplitz matrix, Usmani's formula reduces to a
        // ratio of second-kind Chebyshev polynomials. Applying the random
        // diagonal sign matrix on both sides gives the signed inverse in
        // O(n^2), instead of explicitly summing the eigendecomposition in
        // O(n^3).
        let x = diagonal / (2.0 * off_diagonal);
        let mut chebyshev = vec![1.0; n + 1];
        if n > 0 {
            chebyshev[1] = 2.0 * x;
        }
        for order in 2..=n {
            chebyshev[order] = 2.0 * x * chebyshev[order - 1] - chebyshev[order - 2];
        }
        let mut reference = DMatrix::zeros(n, n);
        for j in 0..n {
            for i in 0..=j {
                let parity = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
                let value = signs[i] * signs[j] * parity * chebyshev[i] * chebyshev[n - j - 1]
                    / (off_diagonal * chebyshev[n]);
                reference[(i, j)] = value;
                reference[(j, i)] = value;
            }
        }
        (matrix, reference)
    }

    fn block_diagonal(rng: &mut Seeded, n: usize, condition: f64) -> (DMatrix<f64>, DMatrix<f64>) {
        assert_eq!(n % BLOCK_SIZE, 0, "matrix size must fit whole blocks");
        let mut matrix = DMatrix::zeros(n, n);
        let mut reference = DMatrix::zeros(n, n);
        for start in (0..n).step_by(BLOCK_SIZE) {
            let (block, inverse) = Self::dense_spectral(rng, BLOCK_SIZE, condition, false);
            for j in 0..BLOCK_SIZE {
                for i in 0..BLOCK_SIZE {
                    matrix[(start + i, start + j)] = block[(i, j)];
                    reference[(start + i, start + j)] = inverse[(i, j)];
                }
            }
        }
        (matrix, reference)
    }

    fn quality(&self, inverse: Inverse, seed: u64) -> Quality {
        let n = self.nalgebra.nrows();
        let inverse = match inverse {
            Inverse::Faer(matrix) => DMatrix::from_fn(n, n, |i, j| matrix[(i, j)]),
            Inverse::Nalgebra(matrix) => matrix,
            Inverse::RussellLab(matrix) => DMatrix::from_column_slice(n, n, matrix.as_data()),
            Inverse::NdarrayLinalg(matrix) => DMatrix::from_fn(n, n, |i, j| matrix[(i, j)]),
        };
        let identity = DMatrix::identity(n, n);
        let left = (&self.nalgebra * &inverse - &identity).norm() / (n as f64).sqrt();
        let right = (&inverse * &self.nalgebra - identity).norm() / (n as f64).sqrt();
        let reference_error = (&inverse - &self.reference).norm() / self.reference.norm();
        assert!(
            [left, right, reference_error]
                .into_iter()
                .all(f64::is_finite)
        );
        Quality {
            seed,
            left_residual: left,
            right_residual: right,
            reference_error,
        }
    }
}

#[derive(Serialize)]
struct Quality {
    seed: u64,
    left_residual: f64,
    right_residual: f64,
    reference_error: f64,
}

#[derive(Serialize)]
struct Sample {
    round: usize,
    order: usize,
    seed: u64,
    iterations: u32,
    elapsed_ns: u128,
}

#[derive(Serialize)]
struct Series {
    method: Method,
    backend: Backend,
    samples: Vec<Sample>,
    quality: Vec<Quality>,
}

impl Series {
    fn inverse(&self, fixture: &Fixture) -> Inverse {
        self.backend
            .invert(self.method, fixture)
            .unwrap_or_else(|| {
                panic!(
                    "{:?} {:?} failed on a full-rank fixture",
                    self.backend, self.method
                )
            })
    }

    fn run_batch(&self, fixture: &Fixture, iterations: u32) {
        for _ in 0..iterations {
            drop(black_box(self.inverse(black_box(fixture))));
        }
    }

    fn time_batch(&self, fixture: &Fixture, iterations: u32) -> Duration {
        let start = Instant::now();
        self.run_batch(fixture, iterations);
        start.elapsed()
    }

    fn calibrate(&self, fixture: &Fixture) -> u32 {
        let mut iterations = 1;
        while self.time_batch(fixture, iterations) < MIN_BATCH && iterations < MAX_ITERATIONS {
            iterations *= 2;
        }
        iterations
    }

    fn calibrate_operations(&self, fixture: &Fixture) -> u32 {
        let mut iterations = 1;
        while self.time_batch(fixture, iterations) < OPERATION_MIN_BATCH
            && iterations < MAX_ITERATIONS
        {
            iterations *= 2;
        }
        iterations
    }
}

#[derive(Serialize)]
struct Case {
    family: Family,
    n: usize,
    condition: f64,
    series: Vec<Series>,
}

fn benchmark(family: Family, n: usize) -> Case {
    let fixtures = SEEDS.map(|seed| Fixture::new(n, family, seed));
    let stress = n >= STRESS_SIZE;
    let rounds = if stress { STRESS_ROUNDS } else { FULL_ROUNDS };
    let methods = methods_for(family, n);
    let mut series: Vec<_> = methods
        .into_iter()
        .flat_map(|method| {
            Backend::ALL
                .into_iter()
                .filter(move |backend| backend.supports(method))
                .map(move |backend| Series {
                    method,
                    backend,
                    samples: Vec::with_capacity(rounds),
                    quality: Vec::new(),
                })
        })
        .collect();

    let iterations: Vec<_> = series
        .iter()
        .map(|series| fixtures.each_ref().map(|fixture| series.calibrate(fixture)))
        .collect();

    let mut order: Vec<_> = (0..series.len()).collect();
    let mut rng = Seeded(9001 + n as u64);
    for round in 0..rounds {
        let fixture_index = round % fixtures.len();
        let fixture = &fixtures[fixture_index];
        for i in (1..order.len()).rev() {
            let j = (rng.next() % (i + 1) as u64) as usize;
            order.swap(i, j);
        }
        for (position, &index) in order.iter().enumerate() {
            let count = iterations[index][fixture_index];
            let elapsed = series[index].time_batch(fixture, count);
            series[index].samples.push(Sample {
                round: round + 1,
                order: position + 1,
                seed: SEEDS[fixture_index],
                iterations: count,
                elapsed_ns: elapsed.as_nanos(),
            });
        }
    }

    for series in &mut series {
        series.quality = fixtures
            .iter()
            .zip(SEEDS)
            .map(|(fixture, seed)| fixture.quality(series.inverse(fixture), seed))
            .collect();
    }

    Case {
        family,
        n,
        condition: family.condition(),
        series,
    }
}

fn methods_for(family: Family, n: usize) -> Vec<Method> {
    if n >= STRESS_SIZE {
        return vec![Method::Lu];
    }
    let mut methods = vec![Method::Lu, Method::Qr, Method::Svd];
    if family.is_positive_definite() {
        methods.insert(2, Method::Cholesky);
    }
    methods
}

fn operation_counts(family_filter: Option<&str>, size_filter: Option<usize>) {
    for family in Family::ALL {
        if family_filter.is_some_and(|filter| filter != family.as_str()) {
            continue;
        }
        for n in SIZES {
            if size_filter.is_some_and(|filter| filter != n) {
                continue;
            }
            let fixture = Fixture::new(n, family, SEEDS[0]);
            for method in methods_for(family, n) {
                for backend in Backend::ALL
                    .into_iter()
                    .filter(|backend| backend.supports(method))
                {
                    let series = Series {
                        method,
                        backend,
                        samples: Vec::new(),
                        quality: Vec::new(),
                    };
                    eprintln!("Counting {family:?} {n} × {n} {method:?} {backend:?}");
                    let iterations = series.calibrate_operations(&fixture);
                    let label = format!(
                        "{}|{}|{}|{}",
                        family.as_str(),
                        n,
                        method.as_str(),
                        backend.as_str()
                    );
                    thread::sleep(OPERATION_PAUSE);
                    signpost::interval(&label, iterations.into(), || {
                        series.run_batch(&fixture, iterations)
                    });
                    thread::sleep(OPERATION_PAUSE);
                }
            }
        }
    }
}

unsafe extern "C" {
    fn openblas_set_num_threads(threads: c_int);
    fn openblas_get_num_threads() -> c_int;
    fn openblas_get_config() -> *const c_char;
}

#[derive(Serialize)]
struct OpenBlas {
    config: String,
    threads: c_int,
}

impl OpenBlas {
    fn single_thread() -> Self {
        // OpenBLAS exposes this process-wide setting and a library-owned
        // NUL-terminated configuration string. Read them before any timing.
        unsafe {
            openblas_set_num_threads(1);
            let threads = openblas_get_num_threads();
            assert_eq!(threads, 1, "OpenBLAS must use one thread");
            let config = openblas_get_config();
            assert!(
                !config.is_null(),
                "OpenBLAS did not report its configuration"
            );
            let config = CStr::from_ptr(config).to_string_lossy().into_owned();
            Self { config, threads }
        }
    }
}

#[derive(Serialize)]
struct Run {
    openblas: OpenBlas,
    cases: Vec<Case>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    faer::set_global_parallelism(Par::Seq);
    russell_lab::set_num_threads(1);
    let openblas = OpenBlas::single_thread();
    let arguments: Vec<_> = std::env::args().collect();
    if arguments.get(1).map(String::as_str) == Some("--operation-counts") {
        let family = arguments.get(2).map(String::as_str);
        let size = arguments.get(3).map(|value| value.parse()).transpose()?;
        operation_counts(family, size);
        return Ok(());
    }
    let mut cases = Vec::new();
    for family in Family::ALL {
        for n in SIZES {
            eprintln!("Benchmarking {family:?} {n} × {n}");
            cases.push(benchmark(family, n));
        }
    }
    serde_json::to_writer(io::stdout().lock(), &Run { openblas, cases })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn condition_number(matrix: &DMatrix<f64>) -> f64 {
        let values = matrix.clone().svd(false, false).singular_values;
        values.max() / values.min()
    }

    fn reference_residual(fixture: &Fixture) -> f64 {
        let identity = DMatrix::identity(fixture.nalgebra.nrows(), fixture.nalgebra.ncols());
        (&fixture.nalgebra * &fixture.reference - identity).norm()
            / (fixture.nalgebra.nrows() as f64).sqrt()
    }

    #[test]
    fn tridiagonal_fixture_has_the_requested_structure() {
        let fixture = Fixture::new(16, Family::Tridiagonal, 101);
        for j in 0_usize..16 {
            for i in 0_usize..16 {
                if i.abs_diff(j) > 1 {
                    assert_eq!(fixture.nalgebra[(i, j)], 0.0);
                }
                assert_eq!(fixture.nalgebra[(i, j)], fixture.nalgebra[(j, i)]);
            }
        }
        assert!(fixture.nalgebra.clone().cholesky().is_some());
        assert!((condition_number(&fixture.nalgebra) / 100.0 - 1.0).abs() < 1e-10);
        assert!(reference_residual(&fixture) < 1e-11);
    }

    #[test]
    fn block_diagonal_fixture_has_independent_eight_by_eight_blocks() {
        let fixture = Fixture::new(64, Family::BlockDiagonal, 202);
        for j in 0..64 {
            for i in 0..64 {
                if i / BLOCK_SIZE != j / BLOCK_SIZE {
                    assert_eq!(fixture.nalgebra[(i, j)], 0.0);
                }
            }
        }
        assert!((condition_number(&fixture.nalgebra) / 100.0 - 1.0).abs() < 1e-10);
        assert!(reference_residual(&fixture) < 1e-11);
    }

    #[test]
    fn structured_seeds_change_the_fixture_without_changing_its_spectrum() {
        for family in [Family::Tridiagonal, Family::BlockDiagonal] {
            let first = Fixture::new(16, family, 101);
            let second = Fixture::new(16, family, 202);
            assert_ne!(first.nalgebra, second.nalgebra);
            assert!((condition_number(&first.nalgebra) / family.condition() - 1.0).abs() < 1e-10);
            assert!((condition_number(&second.nalgebra) / family.condition() - 1.0).abs() < 1e-10);
        }
    }
}
