use faer::linalg::solvers::DenseSolveCore;
use faer::{Mat, Par, Side};
use nalgebra::DMatrix;
use russell_lab::{Matrix, mat_inverse, mat_pseudo_inverse};
use serde::Serialize;
use std::hint::black_box;
use std::io;
use std::time::{Duration, Instant};

const SIZES: [usize; 3] = [16, 64, 256];
const SEEDS: [u64; 3] = [101, 202, 303];
const ROUNDS: usize = 30;
const MIN_BATCH: Duration = Duration::from_millis(3);
const MAX_ITERATIONS: u32 = 65_536;

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
enum Family {
    General,
    Spd,
    IllConditioned,
}

impl Family {
    const ALL: [Self; 3] = [Self::General, Self::Spd, Self::IllConditioned];

    fn condition(self) -> f64 {
        match self {
            Self::General | Self::Spd => 1e2,
            Self::IllConditioned => 1e10,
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

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
enum Backend {
    Faer,
    Nalgebra,
    RussellLab,
}

enum Inverse {
    Faer(Mat<f64>),
    Nalgebra(DMatrix<f64>),
    RussellLab(Matrix),
}

impl Backend {
    const ALL: [Self; 3] = [Self::Faer, Self::Nalgebra, Self::RussellLab];

    fn supports(self, method: Method) -> bool {
        match self {
            Self::Faer | Self::Nalgebra => true,
            Self::RussellLab => matches!(method, Method::Lu | Method::Svd),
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
    reference: DMatrix<f64>,
}

impl Fixture {
    fn new(n: usize, family: Family, seed: u64) -> Self {
        let mut rng = Seeded(seed);
        let left = rng.orthogonal(n);
        let right = match family {
            Family::Spd => left.clone(),
            _ => rng.orthogonal(n),
        };
        let spectrum: Vec<_> = (0..n)
            .map(|i| family.condition().powf(-(i as f64) / (n - 1) as f64))
            .collect();
        let scaled_left = DMatrix::from_fn(n, n, |i, j| left[(i, j)] * spectrum[j]);
        let scaled_right = DMatrix::from_fn(n, n, |i, j| right[(i, j)] / spectrum[j]);
        let mut nalgebra = scaled_left * right.transpose();
        let reference = scaled_right * left.transpose();

        if matches!(family, Family::Spd) {
            for j in 0..n {
                for i in 0..j {
                    nalgebra[(i, j)] = nalgebra[(j, i)];
                }
            }
        }

        let faer = Mat::from_fn(n, n, |i, j| nalgebra[(i, j)]);
        let russell = Matrix::initialized(n, n, |i, j| nalgebra[(i, j)]);
        Self {
            nalgebra,
            faer,
            russell,
            reference,
        }
    }

    fn quality(&self, inverse: Inverse, seed: u64) -> Quality {
        let n = self.nalgebra.nrows();
        let inverse = match inverse {
            Inverse::Faer(matrix) => DMatrix::from_fn(n, n, |i, j| matrix[(i, j)]),
            Inverse::Nalgebra(matrix) => matrix,
            Inverse::RussellLab(matrix) => DMatrix::from_column_slice(n, n, matrix.as_data()),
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

    fn time_batch(&self, fixture: &Fixture, iterations: u32) -> Duration {
        let start = Instant::now();
        for _ in 0..iterations {
            drop(black_box(self.inverse(black_box(fixture))));
        }
        start.elapsed()
    }

    fn calibrate(&self, fixture: &Fixture) -> u32 {
        let mut iterations = 1;
        while self.time_batch(fixture, iterations) < MIN_BATCH && iterations < MAX_ITERATIONS {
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
    let mut methods = vec![Method::Lu, Method::Qr, Method::Svd];
    if matches!(family, Family::Spd) {
        methods.insert(2, Method::Cholesky);
    }
    let mut series: Vec<_> = methods
        .into_iter()
        .flat_map(|method| {
            Backend::ALL
                .into_iter()
                .filter(move |backend| backend.supports(method))
                .map(move |backend| Series {
                    method,
                    backend,
                    samples: Vec::with_capacity(ROUNDS),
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
    for round in 0..ROUNDS {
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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    faer::set_global_parallelism(Par::Seq);
    russell_lab::set_num_threads(1);
    let mut cases = Vec::new();
    for family in Family::ALL {
        for n in SIZES {
            eprintln!("Benchmarking {family:?} {n} × {n}");
            cases.push(benchmark(family, n));
        }
    }
    serde_json::to_writer(io::stdout().lock(), &cases)?;
    Ok(())
}
