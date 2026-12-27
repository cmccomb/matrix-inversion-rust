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
    data = DATA.read_text().replace("<", "\\u003c").strip()
    html = html.replace("/* STYLES */", (site / "style.css").read_text())
    html = html.replace("/* RESULTS */", data)
    html = html.replace("/* EXPLORER */", code)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html)
    print(args.output)


if __name__ == "__main__":
    main()
