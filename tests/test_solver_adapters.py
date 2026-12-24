"""Tests for solver dispatch, normalization, comparison, and real optional adapters."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from physresearch.backends import get_backend
from physresearch.geometry import box
from physresearch.solvers import solver
from physresearch.solvers.solver import Solver, register_equation_solver, register_solver


@pytest.fixture(
    params=("torch", "jax", "tensorflow", "paddle"),
    ids=("torch", "jax", "tensorflow", "paddle"),
)
def backend(request):
    if importlib.util.find_spec(request.param) is None:
        pytest.skip(f"{request.param} framework is not installed")
    return get_backend(request.param)


def _run_optional_solver_subprocess(
    name, code, *, timeout=180, skip_marker=None, skip_on_failure=False,
):
    """Run native optional solver smoke tests outside pytest's process."""
    child_env = os.environ.copy()
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    child_env["PYTHONPATH"] = os.pathsep.join(
        part for part in (src_dir, child_env.get("PYTHONPATH", "")) if part
    )
    for key in tuple(child_env):
        if key.startswith(("PMI_", "PMIX_", "OMPI_")):
            child_env.pop(key)
    try:
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True,
            timeout=timeout, env=child_env,
        )
    except subprocess.TimeoutExpired as exc:
        pytest.fail(f"{name} adapter smoke test timed out after {timeout}s: {exc}")
    if result.returncode == 0 and skip_marker and skip_marker in result.stdout:
        pytest.skip(result.stdout.strip())
    details = "\n".join(
        part[-4000:] for part in (result.stdout, result.stderr) if part
    )
    if result.returncode != 0 and skip_on_failure:
        pytest.skip(f"{name} native runtime is unusable before the adapter test:\n{details}")
    assert result.returncode == 0, details


def test_registered_solver_dispatch_and_equation_alias():
    name = "pytest_solver_dispatch"
    equation = "pytest equation dispatch"
    calls = []

    def callback(**kwargs):
        calls.append(kwargs)
        return {"ok": True}

    register_solver(name, callback, aliases=(name + "_alias",))
    register_equation_solver(equation, name)
    try:
        assert Solver.solve(method=name + "_alias", value=3) == {"ok": True}
        assert Solver.solve(equation=equation, value=4) == {"ok": True}
        assert calls == [{"value": 3}, {"value": 4}]
        with pytest.raises(ValueError, match="already registered"):
            register_solver(name, callback)
        with pytest.raises(ValueError, match="already registered"):
            register_equation_solver(equation, name)
    finally:
        for key in (name, name + "_alias"):
            solver._SOLVER_BACKENDS.pop(key, None)
        solver._EQUATION_SOLVERS.pop(solver._solver_key(equation), None)


def test_dispatch_validates_unknown_and_geometry_methods():
    with pytest.raises(ValueError, match="No classical solver is registered"):
        Solver.solve(equation="not registered")
    with pytest.raises(ValueError, match="requires a Geometry"):
        Solver.solve(method="autosolve")
    with pytest.raises(ValueError, match="Unknown solver method"):
        Solver.solve(method="not-a-method")


def test_cross_validation_compares_real_backend_predictions(backend):
    points = np.array([[0.0], [1.0], [2.0]])
    result = Solver.cross_validate(
        lambda x: x[:, :1] * 2.0,
        backend,
        spatial_dims=1,
        method=lambda **kwargs: {"coordinates": points, "values": {"u": np.array([0.0, 2.0, 4.0])}},
        variables=["u"],
    )
    assert result["u_l2_abs"] == pytest.approx(0.0)
    assert result["u_l2_rel"] == pytest.approx(0.0)
    assert result["u_n_compared"] == 3


def test_normalize_dedalus_axis_tuple_and_masked_geometry_result():
    normalized = solver._normalize_solver_result(([np.array([0, 1]), np.array([2, 3])], {"u": np.arange(4)}))
    assert normalized["coordinates"].shape == (4, 2)
    points = np.array([[0.0], [1.0], [2.0]])
    masked = solver._normalize_solver_result((points, np.array([True, False, True]), np.array([5.0, 0.0, 7.0])))
    np.testing.assert_array_equal(masked["coordinates"], [[0.0], [2.0]])
    np.testing.assert_array_equal(masked["values"]["u"], [5.0, 7.0])


def test_fipy_adapter_solves_a_real_diffusion_problem():
    pytest.importorskip("fipy")
    from fipy import DiffusionTerm
    scipy_solvers = pytest.importorskip(
        "fipy.solvers.scipy", reason="FiPy's optional SciPy solver is unavailable",
    )
    LinearLUSolver = scipy_solvers.LinearLUSolver

    result = Solver.solve(
        method="fipy",
        bounds=[(0.0, 1.0)],
        grid_points=12,
        variables=["u"],
        initial_values={"u": 0.0},
        boundary_conditions={"u": {"left": 0.0, "right": 1.0}},
        equation_builder=lambda fipy, mesh, fields: DiffusionTerm(var=fields["u"]) == 0,
        # Avoid FiPy's environment-selected PETSc default; this small test
        # should use FiPy's bundled SciPy direct solver when available.
        solver=LinearLUSolver(),
    )
    assert result["coordinates"].shape == (12, 1)
    assert result["values"]["u"].shape == (12,)
    assert np.all(np.isfinite(result["values"]["u"]))
    assert result["values"]["u"][0] < result["values"]["u"][-1]


def test_dedalus_adapter_runs_a_real_stationary_ivp():
    pytest.importorskip("dedalus.public")
    grid, fields = Solver.solve(
        method="dedalus",
        domain_type="Chebyshev",
        bounds=(0.0, 1.0),
        grid_points=8,
        variables=["u"],
        equations=["dt(u) = 0"],
        bcs=[],
        ics={"u": lambda x: np.sin(np.pi * x)},
        stop_time=0.0,
    )
    assert np.asarray(grid).size == 8
    assert np.asarray(fields["u"]).shape[-1] == 8
    assert np.isfinite(fields["u"]).all()


def test_classic_fenics_adapter_solves_a_real_variational_problem():
    dolfin = pytest.importorskip("dolfin")
    mesh = dolfin.UnitIntervalMesh(4)
    space = dolfin.FunctionSpace(mesh, "CG", 1)
    solution = dolfin.Function(space)
    test = dolfin.TestFunction(space)
    residual_form = (
        dolfin.inner(dolfin.grad(solution), dolfin.grad(test)) * dolfin.dx
        + solution * test * dolfin.dx
        - test * dolfin.dx
    )
    solved = Solver.solve(method="fenics", residual_form=residual_form, solution=solution)
    assert solved is solution
    assert np.isfinite(solution.vector().get_local()).all()


def test_fenicsx_linear_and_nonlinear_adapters_use_real_dolfinx():
    for module in ("dolfinx", "mpi4py", "ufl"):
        if importlib.util.find_spec(module) is None:
            pytest.skip(f"{module} is not installed")

    # DOLFINx/PETSc/MPI include native libraries that can abort the pytest
    # process (without a Python traceback) when their MPI launcher differs
    # from the parent environment. Keep this optional smoke test isolated so
    # such failures become an ordinary assertion with child stderr attached.
    preflight = textwrap.dedent("""
        from mpi4py import MPI
        from dolfinx import mesh

        mesh.create_unit_interval(MPI.COMM_WORLD, 4)
    """)
    _run_optional_solver_subprocess(
        "DOLFINx/PETSc", preflight, timeout=60, skip_on_failure=True,
    )

    code = textwrap.dedent("""
        import numpy as np
        import sys
        # Importing PhysResearch must not initialize optional Dedalus/MPI stacks;
        # those are only needed for an explicit Dedalus solve.
        from physresearch.solvers.solver import Solver
        assert "dedalus.public" not in sys.modules
        from mpi4py import MPI
        from dolfinx import fem, mesh as dmesh
        import ufl
        print("FENICSX_IMPORTS_PASSED", flush=True)

        # Use the same communicator that DOLFINx/PETSc initialize by default.
        domain = dmesh.create_unit_interval(MPI.COMM_WORLD, 4)
        print("FENICSX_MESH_PASSED", flush=True)
        space = fem.functionspace(domain, ("Lagrange", 1))
        print("FENICSX_FUNCTIONSPACE_PASSED", flush=True)
        trial = ufl.TrialFunction(space)
        test = ufl.TestFunction(space)
        dx = ufl.dx(domain=domain)
        bilinear = ufl.inner(ufl.grad(trial), ufl.grad(test)) * dx + trial * test * dx
        linear = fem.Constant(domain, 1.0) * test * dx
        print("FENICSX_LINEAR_SOLVE_BEGIN", flush=True)
        linear_solution = Solver.solve(
            method="fenicsx_linear",
            bilinear_form=bilinear,
            linear_form=linear,
            petsc_options_prefix="physresearch_test_linear_",
        )
        assert np.isfinite(linear_solution.x.array).all()
        print("FENICSX_LINEAR_SOLVE_PASSED", flush=True)

        solution = fem.Function(space)
        solution.x.array[:] = 0.25
        residual_form = (
            ufl.inner(ufl.grad(solution), ufl.grad(test)) * dx
            + solution * test * dx
            - test * dx
        )
        print("FENICSX_NONLINEAR_SOLVE_BEGIN", flush=True)
        nonlinear_solution = Solver.solve(
            method="fenicsx",
            residual_form=residual_form,
            solution=solution,
            petsc_options_prefix="physresearch_test_nonlinear_",
        )
        assert np.isfinite(nonlinear_solution.x.array).all()
        print("FENICSX_NONLINEAR_SOLVE_PASSED", flush=True)
    """)
    _run_optional_solver_subprocess("FEniCSx", code, timeout=300)


def test_meep_adapter_builds_and_runs_a_real_simulation():
    if importlib.util.find_spec("meep") is None:
        pytest.skip("meep is not installed")
    code = textwrap.dedent("""
        import meep as mp
        from physresearch.solvers.solver import Solver

        result = Solver.solve(
            method="meep",
            simulation_builder=lambda meep: meep.Simulation(
                cell_size=meep.Vector3(1, 1, 0), resolution=10,
            ),
            run_kwargs={"until": 0},
        )
        assert isinstance(result, mp.Simulation)
    """)
    _run_optional_solver_subprocess("Meep", code)


def test_cupy_geometry_solver_uses_an_available_cuda_device():
    if importlib.util.find_spec("cupy") is None:
        pytest.skip("cupy is not installed")
    skip_marker = "PHYSRESEARCH_SKIP_CUPY_TEST:"
    code = textwrap.dedent(f"""
        import numpy as np
        import cupy as cp
        from physresearch.geometry import box
        from physresearch.solvers.solver import Solver

        try:
            if cp.cuda.runtime.getDeviceCount() < 1:
                print("{skip_marker} no CUDA device is available")
                raise SystemExit(0)
        except cp.cuda.runtime.CUDARuntimeError as exc:
            print("{skip_marker} CUDA is unavailable: " + str(exc))
            raise SystemExit(0)

        points, mask, values = Solver.solve(
            geometry=box([(0.0, 1.0)]),
            pde="poisson",
            grid_points=8,
            bc_value=lambda x: np.zeros(len(x)),
            source=lambda x: np.ones(len(x)),
            array_module="cupy",
        )
        assert points.shape == (8, 1)
        assert mask.any()
        assert np.isfinite(values[mask]).all()
    """)
    _run_optional_solver_subprocess(
        "CuPy", code, timeout=180, skip_marker=skip_marker,
    )


def test_embedded_geometry_solver_uses_geometry_path_without_optional_stack():
    geometry = box([(0.0, 1.0)])
    points, mask, values = Solver.solve(
        geometry=geometry,
        pde="poisson",
        grid_points=12,
        bc_value=lambda x: np.zeros(len(x)),
        source=lambda x: np.ones(len(x)),
    )
    assert points.shape == (12, 1)
    assert mask.dtype == bool
    assert mask.any()
    assert np.isfinite(values[mask]).all()
