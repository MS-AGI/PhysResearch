"""Run test_pde_everything.py in batches sized to the machine.

Frameworks keep compiled graphs in memory for the life of a process, so each batch
gets a fresh pytest process. Override the batch size with PHYSRESEARCH_PDE_BATCH.
"""
import os
import subprocess
import sys

TESTS = "tests/test_pde_everything.py"


HEAVY = ("[efe-", "[einstein_field-", "[dirac-", "[dirac_equation-", "[maxwell-")


def total_gib():
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3


def main(job):
    size = int(os.environ.get("PHYSRESEARCH_PDE_BATCH") or (40 if total_gib() >= 12 else 12))
    listing = subprocess.run([sys.executable, "-m", "pytest", TESTS, "--collect-only", "-q"],
                             capture_output=True, text=True)
    ids = [line for line in listing.stdout.splitlines() if line.startswith(TESTS + "::")]
    if listing.returncode or not ids:
        sys.exit(f"collection failed:\n{listing.stdout}\n{listing.stderr}")
    print(f"{len(ids)} tests, {total_gib():.1f} GiB RAM, {size} per process", flush=True)

    env = dict(os.environ, PHYSRESEARCH_HARD_GEOMETRY_INLINE="1")
    failed = False
    light = [i for i in ids if not any(h in i for h in HEAVY)]
    batches = [light[s:s + size] for s in range(0, len(light), size)]
    batches += [[i] for i in ids if any(h in i for h in HEAVY)]  # one process each
    for number, batch in enumerate(batches):
        report = f"report-{job}-{number:02d}.xml"
        code = subprocess.run(
            [sys.executable, "-m", "pytest", *batch, "-n", "auto", "-ra", "--tb=short", "-v", "--durations=10",
             "--cov=physresearch", "--cov-config=.github/coveragerc", "--cov-report=", "--cov-append",
             f"--junitxml={report}"], env=env).returncode
        failed |= code != 0
        if not os.path.exists(report):  # the process was killed: keep that visible in the combined report
            with open(report, "w") as f:
                f.write(f'<testsuite tests="1" errors="1"><testcase classname="{TESTS}" name="batch_{number:02d}">'
                        f'<error message="pytest exited with {code} before writing a report"/></testcase></testsuite>')
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main(sys.argv[1])