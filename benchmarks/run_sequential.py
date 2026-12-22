"""Install benchmark dependencies and run the ten benchmark scripts in order."""
from __future__ import annotations
import importlib.util
import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
WORKLOADS = (
    (
        "fno-burgers-torch",
        "FNO Burgers / Torch",
        "benchmarks/fno_burgers.py",
        ["--backend", "torch", "--steps", "3500"],
    ),
    (
        "useno-jax",
        "USENO optimization / JAX",
        "benchmarks/useno_jax.py",
        ["--steps", "3500"],
    ),
    (
        "deep-ritz-poisson",
        "Deep Ritz Poisson / Torch",
        "benchmarks/deep_ritz_poisson.py",
        ["--steps", "3500"],
    ),
    (
        "hamiltonian-oscillator",
        "Hamiltonian oscillator / Torch",
        "benchmarks/hamiltonian_oscillator.py",
        ["--steps", "3500"],
    ),
    ("gnn-diffusion", "GNN graph diffusion / Torch",
     "benchmarks/gnn_diffusion.py", ["--steps", "200"]),
    ("deeponet-antiderivative", "DeepONet antiderivative / Torch",
     "benchmarks/deeponet_operator.py", ["--steps", "3500"]),
    ("integro-pinn", "Volterra IDE PINN / Torch",
     "benchmarks/integro_pinn.py", ["--steps", "3500"]),
    ("ide-classical", "Classical IDE solvers / NumPy",
     "benchmarks/ide_classical.py", ["--steps", "800"]),
    ("knn-graph-build", "kNN graph build / NumPy",
     "benchmarks/knn_graph_build.py", ["--steps", "20"]),
    ("experiment-periodogram", "Periodogram of uneven samples / NumPy",
     "benchmarks/experiment_periodogram.py", ["--steps", "20"]),
    ("uq-bootstrap", "Bootstrap line fit / NumPy",
     "benchmarks/uq_bootstrap_line.py", ["--steps", "2000"]),
    ("domains-ising", "2-D Ising Monte Carlo / NumPy",
     "benchmarks/domains_ising.py", ["--steps", "5000"]),
    ("domains-star-optics", "Polytrope and thin film / NumPy",
     "benchmarks/domains_star_optics.py", ["--steps", "3"]),
    ("experiment-peaks", "Experiment peak fitting / NumPy",
     "benchmarks/experiment_peak_fit.py", ["--steps", "5"]),
    ("uq-decay", "Uncertainty of a decay fit / NumPy",
     "benchmarks/uq_decay_fit.py", ["--steps", "4000"]),
    ("units-pipe", "Units and dimensionless numbers / NumPy",
     "benchmarks/units_pipe_flow.py", ["--steps", "200"]),
    ("domains-quantum-orbit", "Quantum spins and Kepler orbit / NumPy",
     "benchmarks/domains_quantum_orbit.py", ["--steps", "20000"]),
    ("gravitational-waves", "Gravitational waves tensor PINN / Torch",
     "benchmarks/gravitational_waves.py", ["--steps", "3500"]),
    ("poisson-2d", "Poisson 2-D PINN / Torch",
     "benchmarks/poisson_2d.py", ["--steps", "3500"]),
    ("maxwell-cavity", "Maxwell TM cavity PINN / Torch",
     "benchmarks/maxwell_cavity.py", ["--steps", "3500"]),
    ("maxwell-conducting", "Maxwell conducting PINN / Torch",
     "benchmarks/maxwell_conducting.py", ["--steps", "3500"]),
    ("maxwell-electrostatic", "Maxwell electrostatic PINN / Torch",
     "benchmarks/maxwell_electrostatic.py", ["--steps", "3500"]),
)


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _environment() -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
    ).stdout.strip()
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "git_commit": commit or None,
    }


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary_path, path)


def _install_dependencies(result_dir: Path) -> int:
    commands = []
    if importlib.util.find_spec("torch") is None:
        commands.append([
            sys.executable, "-m", "pip", "install", "torch",
            "--index-url", "https://download.pytorch.org/whl/cpu",
        ])
    commands.append([sys.executable, "-m", "pip", "install", "-e", ".[jax]"])
    log_path = result_dir / "install.log"
    with log_path.open("w", encoding="utf-8") as log_file:
        for command in commands:
            log_file.write(f"$ {' '.join(command)}\n")
            log_file.flush()
            completed = subprocess.run(
                command,
                cwd=ROOT,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                check=False,
            )
            if completed.returncode != 0:
                return completed.returncode
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmark-results"),
        help="directory under which a timestamped report and logs are created",
    )
    args = parser.parse_args()
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    run_dir = output_dir / datetime.now().strftime("run-%Y%m%d-%H%M%S-%f")
    run_dir.mkdir(parents=True, exist_ok=False)

    report_path = run_dir / "report.json"
    report: dict[str, Any] = {
        "status": "installing",
        "started_at": _timestamp(),
        "environment": _environment(),
        "dependency_install": {"status": "running", "log": "install.log"},
        "workloads": [
            {"id": workload_id, "name": name, "status": "pending"}
            for workload_id, name, _, _ in WORKLOADS
        ],
    }
    _write_json(report_path, report)
    print(f"Results directory: {run_dir}", flush=True)

    try:
        install_code = _install_dependencies(run_dir)
    except KeyboardInterrupt:
        report["status"] = "interrupted_during_dependency_install"
        report["dependency_install"].update({"status": "interrupted"})
        report["updated_at"] = _timestamp()
        _write_json(report_path, report)
        print(f"Interrupted; progress is recorded in {report_path}")
        return 130
    if install_code != 0:
        report["status"] = "dependency_install_failed"
        report["dependency_install"].update(
            {"status": "failed", "return_code": install_code}
        )
        report["updated_at"] = _timestamp()
        _write_json(report_path, report)
        print(
            f"Dependency installation failed (exit {install_code}); "
            f"see {run_dir / 'install.log'}"
        )
        return 1

    report["dependency_install"].update({"status": "passed"})
    report["status"] = "running"
    report["updated_at"] = _timestamp()
    _write_json(report_path, report)

    runner = Path(__file__).resolve().with_name("run_workload.py")
    try:
        for index, (workload_id, name, script, workload_args) in enumerate(WORKLOADS):
            workload_record = report["workloads"][index]
            workload_record.update({"status": "running", "started_at": _timestamp()})
            report["updated_at"] = _timestamp()
            _write_json(report_path, report)
            command = [
                sys.executable,
                str(runner),
                "--id",
                workload_id,
                "--name",
                name,
                "--result-dir",
                str(run_dir),
                "--timeout-seconds",
                str(5 * 60 * 60),
                "--",
                sys.executable,
                str(ROOT / script),
                *workload_args,
            ]
            completed = subprocess.run(command, cwd=ROOT, check=False)
            result_path = run_dir / f"{workload_id}.json"
            if result_path.exists():
                workload_record.update(
                    json.loads(result_path.read_text(encoding="utf-8"))
                )
            elif completed.returncode != 0:
                workload_record.update(
                    {"status": "failed", "return_code": completed.returncode}
                )
            workload_record["finished_at"] = _timestamp()
            report["updated_at"] = _timestamp()
            _write_json(report_path, report)
            if completed.returncode == 130:
                report["status"] = "interrupted"
                report["updated_at"] = _timestamp()
                _write_json(report_path, report)
                print(f"Interrupted; progress is recorded in {report_path}")
                return 130
    except KeyboardInterrupt:
        report["status"] = "interrupted"
        report["updated_at"] = _timestamp()
        _write_json(report_path, report)
        print(f"Interrupted; progress is recorded in {report_path}")
        return 130

    statuses = [item["status"] for item in report["workloads"]]
    report["status"] = (
        "completed"
        if all(status in {"passed", "failed", "timed_out"} for status in statuses)
        else "completed_with_incomplete_work"
    )
    report["finished_at"] = _timestamp()
    _write_json(report_path, report)
    print(f"All {len(WORKLOADS)} workloads were attempted; see {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())