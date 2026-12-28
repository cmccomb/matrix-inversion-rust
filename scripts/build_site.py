#!/usr/bin/env python3
"""Measure a new run or render the saved one into a self-contained page."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import tomllib

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "run.json"
OPERATIONS = ROOT / "data" / "operations.json"

FLOP_MODELS = {
    "lu": (8 / 3, "(8/3)n^3"),
    "qr": (11 / 3, "(11/3)n^3"),
    "cholesky": (7 / 3, "(7/3)n^3"),
    "svd": (14, "14n^3"),
}


def cpu_name():
    if platform.system() == "Darwin":
        return subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            title, _, value = line.partition(":")
            if title.strip() == "model name":
                return value.strip()
    return platform.processor() or platform.machine()


def measure():
    stdout = subprocess.check_output(
        ["cargo", "run", "--release", "--locked"], cwd=ROOT, text=True
    )
    measurements = json.loads(stdout)
    lock = (ROOT / "Cargo.lock").read_text()
    dependencies = {
        pkg["name"]: pkg["version"]
        for pkg in tomllib.loads(lock)["package"]
        if pkg["name"] in (
            "faer", "nalgebra", "russell_lab", "algebra_linear", "ndarray", "ndarray-linalg"
        )
    }
    compiler = subprocess.check_output(["rustc", "--version"], cwd=ROOT, text=True)
    source_files = ("Cargo.toml", "Cargo.lock", "src/main.rs")
    digest = hashlib.sha256()
    for filename in source_files:
        digest.update((ROOT / filename).read_bytes())
    os_name = f"{platform.system()} {platform.release()}"
    if platform.system() == "Darwin":
        os_name = f"macOS {platform.mac_ver()[0]}"
    run = {
        "environment": {
            "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "cpu": cpu_name(),
            "architecture": platform.machine(),
            "os": os_name,
            "compiler": compiler.strip(),
            "profile": "Cargo release",
            "threads": 1,
            "dependencies": dependencies,
            "openblas": measurements["openblas"],
            "benchmark_sha256": digest.hexdigest(),
        },
        "cases": measurements["cases"],
    }
    DATA.parent.mkdir(exist_ok=True)
    DATA.write_text(json.dumps(run, separators=(",", ":"), allow_nan=False) + "\n")


def with_operations(run):
    operations = json.loads(OPERATIONS.read_text())
    measured = {
        (item["family"], item["n"], item["method"], item["backend"]): item
        for item in operations["measurements"]
    }
    expected = {
        (case["family"], case["n"], series["method"], series["backend"])
        for case in run["cases"]
        for series in case["series"]
    }
    if set(measured) != expected:
        raise ValueError("Retired-instruction coverage does not match the timing snapshot")
    for case in run["cases"]:
        for series in case["series"]:
            key = (case["family"], case["n"], series["method"], series["backend"])
            operation = measured[key]
            coefficient, formula = FLOP_MODELS[series["method"]]
            series["operations"] = {
                "instructions_per_inverse": operation["instructions_per_inverse"],
                "retired_instructions": operation["retired_instructions"],
                "iterations": operation["iterations"],
                "duration_ns": operation["duration_ns"],
                "counter_samples": operation["counter_samples"],
                "estimated_flops": coefficient * case["n"] ** 3,
                "flop_model": formula,
            }
    run["operation_environment"] = {
        **operations["environment"],
        "counter": operations["counter"],
        "sampling_interval_ns": operations["sampling_interval_ns"],
    }
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "dist" / "index.html")
    args = parser.parse_args()
    if args.measure:
        measure()
    site = ROOT / "site"
    html = (site / "index.html").read_text()
    package = tomllib.loads((ROOT / "Cargo.toml").read_text())["package"]
    html = html.replace("/* VERSION */", package["version"])
    code = (site / "app.js").read_text()
    data = json.dumps(
        with_operations(json.loads(DATA.read_text())),
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).replace("<", "\\u003c")
    html = html.replace("/* STYLES */", (site / "style.css").read_text())
    html = html.replace("/* RESULTS */", data)
    html = html.replace("/* EXPLORER */", code)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html)
    print(args.output)


if __name__ == "__main__":
    main()
