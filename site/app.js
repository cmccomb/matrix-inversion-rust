"use strict";

const byId = (id) => document.getElementById(id);
const { environment, operation_environment: operationEnvironment, cases } = JSON.parse(byId("benchmark-data").textContent);
const filters = byId("filters");
const accuracyFilters = byId("accuracy-filters");
const methods = { lu: "LU", qr: "QR", cholesky: "Cholesky", svd: "SVD" };
const libraries = {
  faer: "faer",
  nalgebra: "nalgebra",
  russell_lab: "russell_lab",
  ndarray_linalg: "ndarray-linalg",
};
const familyLabels = {
  general: "General",
  spd: "Positive definite",
  ill_conditioned: "Ill-conditioned",
  tridiagonal: "Tridiagonal",
  block_diagonal: "Block diagonal",
  all: "All families",
};
const familyDescriptions = {
  general: "Dense, nonsymmetric · κ₂ ≈ 10²",
  spd: "Symmetric positive definite · κ₂ ≈ 10²",
  ill_conditioned: "Dense, nonsymmetric · κ₂ ≈ 10¹⁰",
  tridiagonal: "Symmetric tridiagonal · κ₂ ≈ 10² · dense APIs",
  block_diagonal: "Independent 8 × 8 blocks · κ₂ ≈ 10² · dense APIs",
};
const metricNames = { residual: "Inverse residual", reference: "Relative reference error" };
const choleskyFamilies = new Set(["spd", "tridiagonal"]);
let lastFamily = "general";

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

function count(value, tick = false) {
  const units = [[1e12, "T"], [1e9, "B"], [1e6, "M"], [1e3, "K"]];
  const [divisor, unit] = units.find(([threshold]) => value >= threshold) ?? [1, ""];
  const scaled = value / divisor;
  return `${tick ? Number(scaled.toPrecision(2)) : Number(scaled.toPrecision(3))} ${unit} instructions`;
}

function flops(value) {
  const units = [[1e12, "TFLOPs"], [1e9, "GFLOPs"], [1e6, "MFLOPs"], [1e3, "KFLOPs"]];
  const [divisor, unit] = units.find(([threshold]) => value >= threshold) ?? [1, "FLOPs"];
  return `${Number((value / divisor).toPrecision(3))} ${unit}`;
}

const ratioText = (ratio) => `${Number(ratio.toPrecision(3))}×`;
const errorText = (value) => value.toExponential(2).replace("e-", "e−");
const errorTick = (value) => value.toExponential(0).replace("e-", "e−");
const sizeLabel = (n) => `${n.toLocaleString("en-US")} × ${n.toLocaleString("en-US")}`;
const perInverse = (sample) => sample.elapsed_ns / sample.iterations;
const residual = (quality) => Math.max(quality.left_residual, quality.right_residual);
const measuredCases = cases.map((item) => ({ ...item, series: item.series.map(summarize) }));
const availableSizes = [...new Set(cases.map((item) => item.n))].sort((a, b) => a - b);
const allSizeDescription = new Intl.ListFormat("en-US").format(availableSizes.map(sizeLabel));
const stressSize = 1024;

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

function forPerformanceMetric(items, metric) {
  if (metric === "time") return items;
  return items.map((item) => ({
    ...item,
    series: item.series.map((row) => {
      const value = row.operations.instructions_per_inverse;
      return {
        ...row,
        value,
        q1: value,
        q3: value,
        low: value,
        high: value,
        min: value,
        max: value,
        outliers: [],
      };
    }),
  }));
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
  const values = groups.flatMap((group) => group.rows.map(({ value }) => value));
  const furthest = Math.max(...values, ...values.map((value) => 1 / value));
  const bound = [1.25, 1.5, 2, 3, 5, 10, 20, 50, 100].find((value) => value >= furthest)
    ?? 10 ** Math.ceil(Math.log10(furthest));
  return {
    position: (value) => 5 + 90 * (Math.log(value) + Math.log(bound)) / (2 * Math.log(bound)),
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

function drawLegend(id, rows, visible) {
  const legend = byId(id);
  const backends = new Set(rows.map((row) => row.backend));
  legend.hidden = !visible;
  legend.replaceChildren(...Object.entries(libraries).filter(([key]) => backends.has(key))
    .map(([key, label]) => {
      const item = element("span", key);
      item.append(element("i"), label);
      return item;
    }));
}

function plotMarks(row, position, type) {
  if (type === "pooled" || type === "operations") return [mark("pooled-point", position(row.value))];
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
    const name = element("th", backend, libraries[backend]);
    name.scope = "row";
    record.append(name, ...values.map((label) => element("td", "", label)));
  }
  panel.append(table);
  return panel;
}

function resultRow(label, rows, axis, type, format, details, library = false) {
  const result = element("details", "result");
  const summary = element("summary", "chart-row");
  const plot = element("span", "plot");
  plot.style.setProperty("--row-count", rows.length);
  plot.setAttribute("aria-hidden", "true");
  for (const tick of axis.ticks) {
    plot.append(mark(tick === axis.baseline ? "gridline baseline" : "gridline", axis.position(tick)));
  }
  const values = element("span", "medians");
  const quantity = {
    timings: "median",
    operations: "retired instructions per inverse",
    pooled: "value relative to the page baseline",
    accuracy: "highest error",
  }[type];
  rows.forEach((row, index) => {
    const trace = element("span", `trace ${row.backend}`);
    trace.style.setProperty("--trace-offset", `${(index - (rows.length - 1) / 2) * 18}px`);
    trace.append(...plotMarks(row, axis.position, type));
    plot.append(trace);
    const value = element("span", row.backend);
    const prefix = library ? "" : `${libraries[row.backend]} `;
    value.append(element("span", "sr-only", `${prefix}${quantity} `), format(row.value));
    values.append(value);
  });
  const name = element("span", "method-name");
  const title = element("span", library ? rows[0].backend : "", label);
  if (library && rows[0].backend === "ndarray_linalg") title.append(element("small", "", "OpenBLAS"));
  name.append(title);
  summary.append(name, plot, values);
  result.append(summary, details);
  return result;
}

function timingRow(label, rows, axis, library = false) {
  const details = detailTable(["Library", "Median", "Middle 50%", "Full range", "Samples"], rows.map(
    (row) => ({
      backend: row.backend,
      values: [time(row.value), `${time(row.q1)} – ${time(row.q3)}`,
        `${time(row.min)} – ${time(row.max)}`, row.samples.length],
    }),
  ));
  return resultRow(label, rows, axis, "timings", time, details, library);
}

function operationRow(label, rows, axis, library = false) {
  const details = detailTable(
    ["Library", "Instructions / inverse", "Counted batch", "Iterations", "Dense FLOP estimate"],
    rows.map((row) => ({
      backend: row.backend,
      values: [count(row.value), count(row.operations.retired_instructions),
        row.operations.iterations.toLocaleString("en-US"),
        `${flops(row.operations.estimated_flops)} · ${row.operations.flop_model}`],
    })),
  );
  return resultRow(label, rows, axis, "operations", count, details, library);
}

function makePools(items, groupBy) {
  const groups = new Map();
  for (const { family, n, series } of items) {
    for (const method of Object.keys(methods)) {
      const times = new Map(series.filter((row) => row.method === method)
        .map((row) => [row.backend, row.value]));
      if (!times.size) continue;
      const key = groupBy === "size" ? n : method;
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push({ family, n, method, times });
    }
  }
  const keys = groupBy === "size" ? Array.from(groups.keys()) : Object.keys(methods);
  const raw = keys.filter((key) => groups.has(key)).flatMap((key) => {
    const candidates = groups.get(key);
    const backends = Object.keys(libraries).filter((backend) =>
      candidates.some((item) => item.times.has(backend)));
    const matches = candidates.filter((item) => backends.every((backend) => item.times.has(backend)));
    if (!matches.length) return [];
    return [{
      key,
      label: groupBy === "size" ? sizeLabel(key) : methods[key],
      methods: [...new Set(matches.map((item) => item.method))],
      backends,
      matches,
    }];
  });
  if (!raw.length) return { groups: [], baseline: null };
  const candidates = Object.keys(libraries).filter((backend) =>
    raw.every((group) => group.backends.includes(backend)));
  const scores = candidates.map((backend) => {
    const ratios = raw.flatMap((group) => group.matches.map(({ times }) =>
      times.get(backend) / Math.min(...group.backends.map((item) => times.get(item)))));
    return { backend, value: Math.exp(ratios.reduce((sum, value) => sum + Math.log(value), 0) / ratios.length) };
  });
  const baseline = scores.reduce((best, row) => row.value < best.value ? row : best).backend;
  return {
    baseline,
    groups: raw.map((group) => ({
      key: group.key,
      label: group.label,
      methods: group.methods,
      baseline,
      rows: group.backends.map((backend) => {
        const ratios = group.matches.map(({ times }) => times.get(backend) / times.get(baseline));
        return {
        backend,
          value: Math.exp(ratios.reduce((sum, value) => sum + Math.log(value), 0) / ratios.length),
          constituents: group.matches.map(({ times, ...item }) => ({
            ...item,
            value: times.get(backend),
            baselineValue: times.get(baseline),
            ratio: times.get(backend) / times.get(baseline),
          })),
        };
      }),
    })),
  };
}

function pooledRow(group, axis, metric, library = false) {
  const metricLabel = metric === "time" ? "Median time" : "Instructions / inverse";
  const format = metric === "time" ? time : count;
  const details = detailTable(
    ["Library", "Family", "Size", "Method", metricLabel, `Ratio to ${libraries[group.baseline]}`],
    group.rows.flatMap(({ backend, constituents }) => constituents.map((item) => ({
      backend,
      values: [familyLabels[item.family], sizeLabel(item.n), methods[item.method],
        format(item.value), ratioText(item.ratio)],
    }))),
  );
  return resultRow(group.label, group.rows, axis, "pooled", ratioText, details, library);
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

function renderAccuracy(items, family, size, method) {
  const groups = accuracyGroups(items);
  const metric = accuracyFilters.elements.metric.value;
  const axis = sampleAxis(groups.flatMap((group) => group.rows
    .flatMap((row) => row.fixtures.map((item) => item.value))));
  drawAxis("accuracy-axis", axis, errorTick);
  const chart = byId("accuracy-chart");
  const byLibrary = method !== "all";
  byId("accuracy-row-heading").textContent = byLibrary ? "Library" : "Method";
  drawLegend("accuracy-legend", groups.flatMap((group) => group.rows), !byLibrary);
  chart.setAttribute("aria-label", `${metricNames[metric]} by ${byLibrary ? "library" : "inversion method"}`);
  function accuracyRow(label, rows) {
    const details = detailTable(["Library", "Family", "Size", "Seed", metricNames[metric]],
      rows.flatMap(({ backend, fixtures }) => fixtures.map((item) => ({
        backend, values: [familyLabels[item.family], sizeLabel(item.n), item.seed, errorText(item.value)],
      }))));
    return resultRow(label, rows, axis, "accuracy", errorText, details, byLibrary);
  }
  chart.replaceChildren(...groups.flatMap((group) => byLibrary
    ? group.rows.map((row) => accuracyRow(libraries[row.backend], [row]))
    : [accuracyRow(methods[group.method], group.rows)]));

  const body = byId("accuracy-rows");
  body.replaceChildren();
  for (const { method, rows } of groups) {
    for (const { backend, fixtures } of rows) {
      const row = body.insertRow();
      const name = element("th", "", methods[method]);
      name.scope = "row";
      row.append(name, element("td", backend, libraries[backend]),
        element("td", "", errorText(Math.max(...fixtures.map((item) => item.residual)))),
        element("td", "", errorText(Math.max(...fixtures.map((item) => item.reference)))));
    }
  }
  const dimensions = size === "pooled" ? `all ${availableSizes.length} sizes` : sizeLabel(Number(size));
  const prefix = byLibrary ? `${methods[method]} · ` : "";
  byId("accuracy-description").textContent = `${prefix}${familyLabels[family]}, ${dimensions}.`;
}

function forMethod(items, method) {
  if (method === "all") return items;
  return items.map((item) => ({ ...item, series: item.series.filter((row) => row.method === method) }))
    .filter((item) => item.series.length);
}

function selection() {
  const family = filters.elements.family.value;
  const size = filters.elements.size.value;
  const method = filters.elements.method.value;
  const eligible = measuredCases.filter((item) => (family === "all" || item.family === family)
    && (size === "pooled" || item.n === Number(size)));
  return { family, size, method, items: forMethod(eligible, method) };
}

function render() {
  const pooled = filters.elements.size.value === "pooled";
  const stress = !pooled && Number(filters.elements.size.value) >= stressSize;
  for (const control of filters.elements.method) {
    control.disabled = stress && control.value !== "lu";
  }
  if (stress && filters.elements.method.value !== "lu") {
    filters.elements.method.value = "lu";
  }
  const cholesky = filters.elements.method.value === "cholesky";
  byId("all-families").hidden = !pooled;
  byId("pool-controls").hidden = !pooled;
  if (!pooled && filters.elements.family.value === "all") filters.elements.family.value = lastFamily;
  for (const control of filters.elements.family) {
    control.disabled = cholesky && !choleskyFamilies.has(control.value);
  }
  if (cholesky && !choleskyFamilies.has(filters.elements.family.value)) {
    filters.elements.family.value = "spd";
  }
  if (filters.elements.family.value !== "all") lastFamily = filters.elements.family.value;

  const { family, size, method, items } = selection();
  const metric = filters.elements.performance_metric.value;
  const performanceItems = forPerformanceMetric(items, metric);
  const metricLabel = metric === "time" ? "time" : "retired instructions";
  const chart = byId("chart");
  const groupBy = filters.elements.group.value;
  const byLibrary = method !== "all" && (!pooled || groupBy === "method");
  byId("timing-heading").textContent = metric === "time"
    ? (method === "all" ? "Benchmark times"
      : `${methods[method]} ${method === "svd" ? "pseudoinverse" : "inversion"} benchmarks`)
    : (method === "all" ? "Retired CPU instructions"
      : `${methods[method]} ${method === "svd" ? "pseudoinverse" : "inversion"} instructions`);
  byId("row-heading").textContent = pooled && groupBy === "size" ? "Matrix size" : byLibrary ? "Library" : "Method";
  byId("timings-download").firstChild.nodeValue = pooled ? "Download pooled CSV "
    : metric === "time" ? "Download timings CSV " : "Download operations CSV ";
  if (pooled) {
    const pooledResult = makePools(performanceItems, groupBy);
    const { groups, baseline } = pooledResult;
    byId("value-heading").textContent = `Relative to ${libraries[baseline]}`;
    drawLegend("timing-legend", groups.flatMap((group) => group.rows), !byLibrary);
    const axis = ratioAxis(groups);
    drawAxis("plot-axis", axis, ratioText);
    byId("timing-description").textContent = `Compare matched ${metricLabel} against one page-wide baseline.`;
    const matchedMethods = [...new Set(groups.flatMap((group) => group.methods))].map((key) => methods[key]);
    byId("case-description").textContent = groupBy === "size"
      ? `${familyLabels[family]} · Matched ${matchedMethods.join(", ")} cases`
      : `${familyLabels[family]} · ${allSizeDescription}`;
    byId("chart-note").textContent = `Log scale. ${libraries[baseline]} has the lowest geometric-mean ratio on this page and stays at 1× in every row. A value below 1× beats it in that individual row.`;
    chart.setAttribute("aria-label", `Pooled ${metricLabel} ratios relative to ${libraries[baseline]}`);
    chart.replaceChildren(...groups.flatMap((group) => byLibrary
      ? group.rows.map((row) => pooledRow(
        { ...group, label: libraries[row.backend], rows: [row] }, axis, metric, true,
      ))
      : [pooledRow(group, axis, metric)]));
  } else {
    const [selected] = performanceItems;
    byId("value-heading").textContent = metric === "time" ? "Median per inverse" : "Instructions per inverse";
    drawLegend("timing-legend", selected.series, !byLibrary);
    const axis = sampleAxis(selected.series.flatMap(({ min, max }) => [min, max]));
    drawAxis("plot-axis", axis, metric === "time" ? (value) => time(value, true) : (value) => count(value, true));
    byId("timing-description").textContent = metric === "time"
      ? (method === "lu"
        ? `Four libraries computing the full inverse with partial pivoting.${stress ? " Stress tier: 10 batches." : ""}`
        : method === "svd" ? "Factor the matrix and return its pseudoinverse."
          : "Factor the matrix and return its full inverse.")
      : "Native retired CPU instructions per inverse, measured over a signposted batch.";
    byId("case-description").textContent = method === "all" && !choleskyFamilies.has(family)
      ? `${familyDescriptions[family]} · Cholesky requires positive definiteness.` : familyDescriptions[family];
    byId("chart-note").textContent = metric === "time"
      ? "Log scale. Boxes show the middle 50% of timing samples. Expand a row for timing ranges."
      : "Log scale. Points show measured retired instructions; expanded rows include the counted batch and the method-level dense FLOP estimate.";
    chart.setAttribute("aria-label", `${metric === "time" ? "Timing distributions" : "Retired instructions"} by ${byLibrary ? "library" : "inversion method"}`);
    const row = metric === "time" ? timingRow : operationRow;
    chart.replaceChildren(...(byLibrary
      ? selected.series.map((item) => row(libraries[item.backend], [item], axis, true))
      : Object.keys(methods).flatMap((key) => {
        const rows = selected.series.filter((item) => item.method === key);
        return rows.length ? [row(methods[key], rows, axis)] : [];
      })));
  }
  renderAccuracy(items, family, size, method);
}

function csvRows(kind) {
  if (kind === "pooled") {
    const metric = filters.elements.performance_metric.value;
    const rows = [["performance_metric", "family_filter", "method_filter", "group_by", "group", "library",
      "page_baseline", "case_count", "geometric_mean_ratio", "matched_methods"]];
    for (const family of Object.keys(familyLabels)) {
      const items = measuredCases.filter((item) => family === "all" || family === item.family);
      for (const mode of ["method", "size"]) {
        const methodFilters = mode === "method" ? ["all"] : ["all", ...Object.keys(methods)];
        for (const method of methodFilters) {
          const result = makePools(forPerformanceMetric(forMethod(items, method), metric), mode);
          for (const group of result.groups) {
            for (const pool of group.rows) rows.push([metric, family, method, mode, group.key, pool.backend,
              result.baseline, pool.constituents.length, pool.value, group.methods.join("|")]);
          }
        }
      }
    }
    return rows;
  }
  const common = ["matrix_family", "dimension", "target_condition", "method", "library", "seed"];
  const rows = [kind === "timings"
    ? [...common, "round", "order", "iterations", "batch_nanoseconds", "nanoseconds_per_inverse"]
    : kind === "operations"
      ? [...common.slice(0, -1), "iterations", "counted_batch_instructions", "instructions_per_inverse",
        "duration_nanoseconds", "counter_samples", "estimated_flops", "flop_model"]
      : [...common, "left_residual", "right_residual", "relative_reference_error"]];
  for (const item of cases) {
    for (const series of item.series) {
      const prefix = [item.family, item.n, item.condition, series.method, series.backend];
      if (kind === "timings") {
        for (const sample of series.samples) rows.push([...prefix, sample.seed, sample.round,
          sample.order, sample.iterations, sample.elapsed_ns, perInverse(sample)]);
      } else if (kind === "operations") {
        const operation = series.operations;
        rows.push([...prefix, operation.iterations, operation.retired_instructions,
          operation.instructions_per_inverse, operation.duration_ns, operation.counter_samples,
          operation.estimated_flops, operation.flop_model]);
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
  ["Explorer version", document.querySelector('meta[name="explorer-version"]').content],
  ["Machine", `${environment.cpu}, ${environment.architecture}`],
  ["Operating system", environment.os],
  ["Compiler", environment.compiler],
  ["Build and threads", `${environment.profile}, ${environment.threads} thread`],
  ["Libraries", Object.entries(environment.dependencies).map(([name, version]) => `${name} ${version}`).join(", ")],
  ["OpenBLAS", `${environment.openblas.config} · ${environment.openblas.threads} thread`],
  ["Source SHA-256", environment.benchmark_sha256],
]) {
  byId("environment").append(element("dt", "", key), element("dd", "", value));
}
for (const [key, value] of [
  ["Instruction-count date (UTC)", operationEnvironment.date_utc],
  ["Instruction-count machine", `${operationEnvironment.cpu}, ${operationEnvironment.architecture}`],
  ["Instruction-count system", `${operationEnvironment.os} · ${operationEnvironment.xctrace}`],
  ["Counter", `${operationEnvironment.counter}, sampled every ${operationEnvironment.sampling_interval_ns.toLocaleString("en-US")} ns`],
  ["Instruction-count compiler", operationEnvironment.compiler],
  ["Instruction-count source", `${operationEnvironment.source_commit} · tracked files ${operationEnvironment.tracked_files}`],
]) {
  byId("environment").append(element("dt", "", key), element("dd", "", value));
}

const params = new URLSearchParams(location.search);
const groups = [filters.elements.method, filters.elements.family, filters.elements.size,
  filters.elements.group, filters.elements.performance_metric, accuracyFilters.elements.metric];
if (params.get("size") === "pooled" && !params.has("method")) filters.elements.method.value = "all";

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
  const { family, size, items, method } = selection();
  renderAccuracy(items, family, size, method);
  syncUrl();
});
byId("timings-download").addEventListener("click", () => {
  download(filters.elements.size.value === "pooled" ? "pooled" :
    filters.elements.performance_metric.value === "time" ? "timings" : "operations");
});
byId("quality-download").addEventListener("click", () => download("accuracy"));
render();
byId("explorer").hidden = false;
byId("accuracy").hidden = false;
byId("timings-download").hidden = false;
