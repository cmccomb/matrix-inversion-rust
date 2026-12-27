"use strict";

const byId = (id) => document.getElementById(id);
const { environment, cases } = JSON.parse(byId("benchmark-data").textContent);
const filters = byId("filters");
const accuracyFilters = byId("accuracy-filters");
const methods = { lu: "LU", qr: "QR", cholesky: "Cholesky", svd: "SVD" };
const familyLabels = {
  general: "General",
  spd: "Positive definite",
  ill_conditioned: "Ill-conditioned",
  all: "All families",
};
const familyDescriptions = {
  general: "Dense, nonsymmetric · κ₂ ≈ 10²",
  spd: "Symmetric positive definite · κ₂ ≈ 10²",
  ill_conditioned: "Dense, nonsymmetric · κ₂ ≈ 10¹⁰",
};
const baseline = "nalgebra";
const sharedMethods = new Set(["lu", "svd"]);
const metricNames = { residual: "Inverse residual", reference: "Relative reference error" };
let lastFamily = "spd";

function element(tag, className, label) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (label !== undefined) node.textContent = label;
  return node;
}

function time(ns, tick = false) {
  let divisor = 1;
  let unit = "ns";
  if (ns >= 1e6) {
    divisor = 1e6;
    unit = "ms";
  } else if (ns >= 1e3) {
    divisor = 1e3;
    unit = "µs";
  }
  const value = ns / divisor;
  return `${tick ? value : Number(value.toPrecision(3))} ${unit}`;
}

const ratioText = (ratio) => `${Number(ratio.toPrecision(3))}×`;
const errorText = (value) => value.toExponential(2).replace("e-", "e−");
const errorTick = (value) => value.toExponential(0).replace("e-", "e−");
const sizeLabel = (n) => `${n} × ${n}`;
const perInverse = (sample) => sample.elapsed_ns / sample.iterations;
const residual = (quality) => Math.max(quality.left_residual, quality.right_residual);
const measuredCases = cases.map((item) => ({ ...item, series: item.series.map(summarize) }));

function summarize(series) {
  const sorted = series.samples.map(perInverse).sort((a, b) => a - b);
  const quantile = (p) => {
    const index = p * (sorted.length - 1);
    const lower = Math.floor(index);
    return sorted[lower] + (index - lower) * (sorted[Math.ceil(index)] - sorted[lower]);
  };
  const q1 = quantile(.25);
  const q3 = quantile(.75);
  const iqr = q3 - q1;
  const inside = sorted.filter((value) => value >= q1 - 1.5 * iqr && value <= q3 + 1.5 * iqr);
  const low = inside[0];
  const high = inside.at(-1);
  return {
    ...series, q1, q3, low, high,
    value: quantile(.5),
    min: sorted[0],
    max: sorted.at(-1),
    outliers: sorted.filter((value) => value < low || value > high),
  };
}

function sampleAxis(values) {
  const positive = values.filter((value) => value > 0);
  const floor = positive.length ? Math.min(...positive) : 1e-16;
  const lower = Math.log10(values.includes(0) ? floor / 10 : floor);
  const upper = Math.log10(Math.max(floor, ...positive));
  const padding = Math.max(.12, (upper - lower) * .075);
  const start = lower - padding;
  const end = upper + padding;
  const position = (value) =>
    value === 0 ? 0 : (Math.log10(value) - start) / (end - start) * 100;
  const ticks = [];
  for (let decade = Math.floor(start); decade <= Math.ceil(end); decade += 1) {
    for (const factor of [1, 2, 5]) {
      const value = factor * 10 ** decade;
      const pct = position(value);
      if (pct >= 3 && pct <= 97 && (!ticks.length || pct - position(ticks.at(-1)) >= 12)) {
        ticks.push(value);
      }
    }
  }
  return { position, ticks };
}

function ratioAxis(groups) {
  const furthest = Math.max(...groups.flatMap((group) =>
    group.rows.map(({ value }) => Math.max(value, 1 / value))));
  const bound = [2, 4, 10, 25, 50, 100].find((value) => value >= furthest)
    ?? 10 ** Math.ceil(Math.log10(furthest));
  return {
    position: (value) => 50 + 43 * Math.log(value) / Math.log(bound),
    ticks: [1 / bound, 1, bound],
    baseline: 1,
  };
}

function mark(className, start, end) {
  const node = element("span", className);
  node.style.left = `${start}%`;
  if (end !== undefined) node.style.width = `${end - start}%`;
  return node;
}

function drawAxis(id, axis, format) {
  byId(id).replaceChildren(...axis.ticks.map((tick, i) => {
    const style = i % 2 && axis.baseline === undefined ? "tick-label minor" : "tick-label";
    const label = mark(style, axis.position(tick));
    label.textContent = format(tick);
    return label;
  }));
}

function plotMarks(row, position, type) {
  if (type === "pooled") return [mark("pooled-point", position(row.value))];
  if (type === "accuracy") {
    return row.fixtures.map((item) => {
      const dot = mark("accuracy-point", position(item.value));
      dot.title = `${familyLabels[item.family]}, ${sizeLabel(item.n)}, seed ${item.seed} · ${errorText(item.value)}`;
      return dot;
    });
  }
  return [
    mark("whisker", position(row.low), position(row.high)),
    mark("box", position(row.q1), position(row.q3)),
    mark("median", position(row.value)),
    ...row.outliers.map((outlier) => mark("outlier", position(outlier))),
  ];
}

function detailTable(columns, records) {
  const panel = element("div", "result-detail");
  const table = element("table");
  const header = table.createTHead().insertRow();
  for (const label of columns) {
    const cell = element("th", "", label);
    cell.scope = "col";
    header.append(cell);
  }
  const body = table.createTBody();
  for (const { backend, values } of records) {
    const record = body.insertRow();
    const name = element("th", backend, backend);
    name.scope = "row";
    record.append(name, ...values.map((label) => element("td", "", label)));
  }
  panel.append(table);
  return panel;
}

function resultRow(label, rows, axis, type, format, details) {
  const result = element("details", "result");
  const summary = element("summary", "chart-row");
  const plot = element("span", "plot");
  plot.setAttribute("aria-hidden", "true");
  for (const tick of axis.ticks) {
    plot.append(mark(tick === axis.baseline ? "gridline baseline" : "gridline", axis.position(tick)));
  }
  const values = element("span", "medians");
  const quantity = { timings: "median", pooled: "ratio to nalgebra", accuracy: "highest error" }[type];
  rows.forEach((row, index) => {
    const trace = element("span", `trace ${row.backend}`);
    trace.style.setProperty("--trace-offset", `${(index - (rows.length - 1) / 2) * 18}px`);
    trace.append(...plotMarks(row, axis.position, type));
    plot.append(trace);
    const value = element("span", row.backend);
    value.append(element("span", "sr-only", `${row.backend} ${quantity} `), format(row.value));
    values.append(value);
  });
  summary.append(element("span", "method-name", label), plot, values);
  result.append(summary, details);
  return result;
}

function timingRow(method, rows, axis) {
  const details = detailTable(["Library", "Median", "Middle 50%", "Full range", "Samples"], rows.map(
    (row) => ({
      backend: row.backend,
      values: [time(row.value), `${time(row.q1)} – ${time(row.q3)}`,
        `${time(row.min)} – ${time(row.max)}`, row.samples.length],
    }),
  ));
  return resultRow(methods[method], rows, axis, "timings", time, details);
}

function comparableRatios(items) {
  return items.flatMap((item) => {
    const reference = new Map(item.series.filter((row) => row.backend === baseline)
      .map((row) => [row.method, row.value]));
    return item.series.filter((row) => reference.has(row.method)).map((row) => ({
      family: item.family, n: item.n, method: row.method, backend: row.backend,
      ratio: row.value / reference.get(row.method),
    }));
  });
}

function makePools(items, groupBy) {
  const comparisons = comparableRatios(items);
  const groups = new Map();
  for (const row of comparisons) {
    if (groupBy === "size" && !sharedMethods.has(row.method)) continue;
    const key = groupBy === "size" ? row.n : row.method;
    if (!groups.has(key)) groups.set(key, new Map());
    const backends = groups.get(key);
    if (!backends.has(row.backend)) backends.set(row.backend, []);
    backends.get(row.backend).push(row);
  }
  const keys = groupBy === "size" ? Array.from(groups.keys()) : Object.keys(methods);
  return keys.filter((key) => groups.has(key)).map((key) => ({
    key,
    label: groupBy === "size" ? sizeLabel(key) : methods[key],
    rows: Array.from(groups.get(key), ([backend, constituents]) => ({
      backend, constituents,
      value: Math.exp(constituents.reduce((sum, item) => sum + Math.log(item.ratio), 0) / constituents.length),
    })),
  }));
}

function pooledRow(group, axis) {
  const details = detailTable(["Library", "Family", "Size", "Method", "Ratio to nalgebra"],
    group.rows.flatMap(({ backend, constituents }) => constituents.map((item) => ({
      backend, values: [familyLabels[item.family], sizeLabel(item.n), methods[item.method], ratioText(item.ratio)],
    }))));
  return resultRow(group.label, group.rows, axis, "pooled", ratioText, details);
}

function accuracyGroups(items) {
  const metric = accuracyFilters.elements.metric.value;
  const groups = new Map();
  for (const item of items) {
    for (const { method, backend, quality } of item.series) {
      if (!groups.has(method)) groups.set(method, new Map());
      const backends = groups.get(method);
      if (!backends.has(backend)) backends.set(backend, []);
      backends.get(backend).push(...quality.map((fixture) => ({
        family: item.family, n: item.n, seed: fixture.seed,
        residual: residual(fixture), reference: fixture.reference_error,
      })));
    }
  }
  return Object.keys(methods).filter((method) => groups.has(method)).map((method) => ({
    method,
    rows: Array.from(groups.get(method), ([backend, fixtures]) => ({
      backend,
      fixtures: fixtures.map((item) => ({ ...item, value: item[metric] })),
      value: Math.max(...fixtures.map((item) => item[metric])),
    })),
  }));
}

function renderAccuracy(items, family, size) {
  const groups = accuracyGroups(items);
  const metric = accuracyFilters.elements.metric.value;
  const axis = sampleAxis(groups.flatMap((group) => group.rows
    .flatMap((row) => row.fixtures.map((item) => item.value))));
  drawAxis("accuracy-axis", axis, errorTick);
  const chart = byId("accuracy-chart");
  chart.setAttribute("aria-label", `${metricNames[metric]} by inversion method`);
  chart.replaceChildren(...groups.map(({ method, rows }) => {
    const details = detailTable(["Library", "Family", "Size", "Seed", metricNames[metric]],
      rows.flatMap(({ backend, fixtures }) => fixtures.map((item) => ({
        backend, values: [familyLabels[item.family], sizeLabel(item.n), item.seed, errorText(item.value)],
      }))));
    return resultRow(methods[method], rows, axis, "accuracy", errorText, details);
  }));

  const body = byId("accuracy-rows");
  body.replaceChildren();
  for (const { method, rows } of groups) {
    for (const { backend, fixtures } of rows) {
      const row = body.insertRow();
      const name = element("th", "", methods[method]);
      name.scope = "row";
      row.append(name, element("td", backend, backend),
        element("td", "", errorText(Math.max(...fixtures.map((item) => item.residual)))),
        element("td", "", errorText(Math.max(...fixtures.map((item) => item.reference)))));
    }
  }
  const dimensions = size === "pooled" ? "all three sizes" : sizeLabel(Number(size));
  byId("accuracy-description").textContent = `${familyLabels[family]}, ${dimensions}.`;
}

function selection() {
  const family = filters.elements.family.value;
  const size = filters.elements.size.value;
  const items = measuredCases.filter((item) => (family === "all" || item.family === family)
    && (size === "pooled" || item.n === Number(size)));
  return { family, size, items };
}

function render() {
  const pooled = filters.elements.size.value === "pooled";
  byId("all-families").hidden = !pooled;
  byId("pool-controls").hidden = !pooled;
  if (!pooled && filters.elements.family.value === "all") filters.elements.family.value = lastFamily;
  if (filters.elements.family.value !== "all") lastFamily = filters.elements.family.value;

  const { family, size, items } = selection();
  const chart = byId("chart");
  const groupBy = filters.elements.group.value;
  byId("row-heading").textContent = pooled && groupBy === "size" ? "Matrix size" : "Method";
  byId("value-heading").textContent = pooled ? "Ratio to nalgebra" : "Median per inverse";
  byId("timings-download").firstChild.nodeValue = pooled ? "Download pooled CSV " : "Download timings CSV ";
  if (pooled) {
    const groups = makePools(items, groupBy);
    const axis = ratioAxis(groups);
    drawAxis("plot-axis", axis, ratioText);
    byId("timing-description").textContent = "Compare geometric means of matched median timing ratios.";
    byId("case-description").textContent = groupBy === "size"
      ? `${familyLabels[family]} · LU and SVD, measured in all three libraries`
      : `${familyLabels[family]} · 16 × 16, 64 × 64, and 256 × 256`;
    byId("chart-note").textContent = "Log scale. Below 1× is faster than nalgebra. Expand a row to see its contributing cases.";
    chart.setAttribute("aria-label", "Pooled timing ratios versus nalgebra");
    chart.replaceChildren(...groups.map((group) => pooledRow(group, axis)));
  } else {
    const [selected] = items;
    const axis = sampleAxis(selected.series.flatMap(({ min, max }) => [min, max]));
    drawAxis("plot-axis", axis, (value) => time(value, true));
    byId("timing-description").textContent = "Factor the matrix and return its full inverse.";
    byId("case-description").textContent = family === "spd" ? familyDescriptions[family]
      : `${familyDescriptions[family]} · Cholesky requires positive definiteness.`;
    byId("chart-note").textContent = "Log scale. Boxes show the middle 50% of timing samples. Expand a row for timing ranges.";
    chart.setAttribute("aria-label", "Timing distributions by inversion method");
    chart.replaceChildren(...Object.keys(methods).flatMap((method) => {
      const rows = selected.series.filter((item) => item.method === method);
      return rows.length ? [timingRow(method, rows, axis)] : [];
    }));
  }
  renderAccuracy(items, family, size);
}

function csvRows(kind) {
  if (kind === "pooled") {
    const rows = [["family_filter", "group_by", "group", "library", "baseline", "case_count", "geometric_mean_ratio"]];
    for (const family of Object.keys(familyLabels)) {
      const items = measuredCases.filter((item) => family === "all" || family === item.family);
      for (const mode of ["method", "size"]) {
        for (const { key, rows: pools } of makePools(items, mode)) {
          for (const pool of pools) rows.push([family, mode, key, pool.backend, baseline,
            pool.constituents.length, pool.value]);
        }
      }
    }
    return rows;
  }
  const common = ["matrix_family", "dimension", "target_condition", "method", "library", "seed"];
  const rows = [kind === "timings"
    ? [...common, "round", "order", "iterations", "batch_nanoseconds", "nanoseconds_per_inverse"]
    : [...common, "left_residual", "right_residual", "relative_reference_error"]];
  for (const item of cases) {
    for (const series of item.series) {
      const prefix = [item.family, item.n, item.condition, series.method, series.backend];
      if (kind === "timings") {
        for (const sample of series.samples) rows.push([...prefix, sample.seed, sample.round,
          sample.order, sample.iterations, sample.elapsed_ns, perInverse(sample)]);
      } else {
        for (const quality of series.quality) rows.push([...prefix, quality.seed,
          quality.left_residual, quality.right_residual, quality.reference_error]);
      }
    }
  }
  return rows;
}

function download(kind) {
  const csv = csvRows(kind).map((row) => row.join(",")).join("\r\n") + "\r\n";
  const uri = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
  const anchor = element("a");
  anchor.href = uri;
  anchor.download = `matrix-inversion-${kind}.csv`;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(uri), 1000);
}

const date = environment.date_utc.slice(0, 10);
byId("run-line").textContent = `${environment.cpu} · Single thread · ${date}`;
for (const [key, value] of [
  ["Run date (UTC)", environment.date_utc],
  ["Machine", `${environment.cpu}, ${environment.architecture}`],
  ["Operating system", environment.os],
  ["Compiler", environment.compiler],
  ["Build and threads", `${environment.profile}, ${environment.threads} thread`],
  ["Libraries", Object.entries(environment.dependencies).map(([name, version]) => `${name} ${version}`).join(", ")],
  ["Source SHA-256", environment.benchmark_sha256],
]) {
  byId("environment").append(element("dt", "", key), element("dd", "", value));
}

const params = new URLSearchParams(location.search);
const groups = [filters.elements.family, filters.elements.size, filters.elements.group, accuracyFilters.elements.metric];

function syncUrl() {
  if (location.protocol === "file:") return;
  const url = new URL(location.href);
  for (const group of groups) url.searchParams.set(group[0].name, group.value);
  history.replaceState(null, "", url);
}

for (const group of groups) {
  const value = params.get(group[0].name);
  if (Array.from(group).some((choice) => choice.value === value)) group.value = value;
}
filters.addEventListener("change", () => {
  render();
  syncUrl();
});
accuracyFilters.addEventListener("change", () => {
  const { family, size, items } = selection();
  renderAccuracy(items, family, size);
  syncUrl();
});
byId("timings-download").addEventListener("click", () => {
  download(filters.elements.size.value === "pooled" ? "pooled" : "timings");
});
byId("quality-download").addEventListener("click", () => download("accuracy"));
render();
byId("explorer").hidden = false;
byId("accuracy").hidden = false;
byId("timings-download").hidden = false;
