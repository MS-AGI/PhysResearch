import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy import special

from physresearch.simulator import (
    animate_morph,
    inspect_equation,
    morph,
    parse_assignments,
    rotate_nd,
    simulate,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _curve(equation, domain):
    result = simulate(equation, domain=domain, n=31)
    return result.data[result.variables[0]], result.data["y"]


def test_hypergeometric_and_confluent_functions_are_vectorized():
    x, gauss = _curve("y = hyp2f1(1, 1, 2, x)", (0.0, 0.8))
    np.testing.assert_allclose(gauss, special.hyp2f1(1, 1, 2, x))

    x, confluent = _curve("y = confluent_hypergeometric(1, 2, x)", (-2.0, 2.0))
    np.testing.assert_allclose(confluent, special.hyp1f1(1, 2, x))


@pytest.mark.parametrize(
    ("equation", "domain", "expected"),
    [
        (
            "y = jacobi(3, 0.25, 0.5, x)",
            (-0.8, 0.8),
            lambda x: special.eval_jacobi(3, 0.25, 0.5, x),
        ),
        (
            "y = genlaguerre(3, 0.5, x)",
            (0.0, 5.0),
            lambda x: special.eval_genlaguerre(3, 0.5, x),
        ),
        (
            "y = legendre(4, x)",
            (-1.0, 1.0),
            lambda x: special.eval_legendre(4, x),
        ),
        (
            "y = hermite(3, x)",
            (-2.0, 2.0),
            lambda x: special.eval_hermite(3, x),
        ),
        (
            "y = hermitenorm(3, x)",
            (-2.0, 2.0),
            lambda x: special.eval_hermitenorm(3, x),
        ),
        (
            r"y = \operatorname{Ai}(x)",
            (-5.0, 5.0),
            lambda x: special.airy(x)[0],
        ),
        (
            "y = besselj(0, x)",
            (0.0, 8.0),
            lambda x: special.jv(0, x),
        ),
    ],
)
def test_classical_special_functions(equation, domain, expected):
    x, y = _curve(equation, domain)
    np.testing.assert_allclose(y, expected(x))


def test_inverse_trig_hyperbolic_functions_and_function_powers():
    x, y = _curve(r"y = \sin^{2}(x) + \asin(x) + \asinh(x)", (0.1, 0.8))
    expected = np.sin(x) ** 2 + np.arcsin(x) + np.arcsinh(x)
    np.testing.assert_allclose(y, expected)

    x, y = _curve("y = acosh(x) + atanh(1/x)", (1.1, 2.0))
    np.testing.assert_allclose(y, np.arccosh(x) + np.arctanh(1.0 / x))


def test_complex_special_function_requires_an_explicit_real_view():
    with pytest.raises(ValueError, match="evaluates to complex values"):
        simulate("y = hankel1(0, x)", domain=(0.1, 5.0), n=15)

    x, y = _curve("y = real(hankel1(0, x))", (0.1, 5.0))
    np.testing.assert_allclose(y, special.hankel1(0, x).real)


def test_special_function_arity_is_checked_before_evaluation():
    with pytest.raises(ValueError, match="hyp2f1 takes 4 argument"):
        simulate("y = hyp2f1(1, 2, x)", domain=(0.1, 0.8))


def test_hermite_degree_must_be_an_integer():
    with pytest.raises(ValueError, match="Hermite degree must be a finite integer"):
        simulate("y = hermite(2.5, x)", domain=(-1.0, 1.0))


def test_nth_root_and_odd_root_of_negative():
    result = simulate(r"y = \sqrt[3]{x}", domain=(-8, 8), n=17)
    np.testing.assert_allclose(result.data["y"], np.cbrt(result.data["x"]))

    result = simulate(r"y = \sqrt[5]{x^2+1}", domain=(0, 2), n=9)
    np.testing.assert_allclose(result.data["y"], (result.data["x"] ** 2 + 1) ** 0.2)

    result = simulate(r"y = \sqrt[4]{x}", domain=(0, 1), n=5)
    np.testing.assert_allclose(result.data["y"], np.sqrt(np.sqrt(result.data["x"])))


@pytest.mark.parametrize(
    ("equation", "expected"),
    [
        (r"y = \frac{d}{dx}(x^3)", lambda x: 3 * x**2),
        (r"y = \frac{d}{dx}\sin(x)", np.cos),
        (r"y = \frac{d^2}{dx^2}(x^4)", lambda x: 12 * x**2),
        ("y = d/dx(exp(2x))", lambda x: 2 * np.exp(2 * x)),
    ],
)
def test_derivative_operator(equation, expected):
    result = simulate(equation, domain=(-1, 1), n=21)
    np.testing.assert_allclose(result.data["y"], expected(result.data["x"]), rtol=1e-4, atol=1e-5)


def test_partial_operator_and_mixed():
    result = simulate(r"z = \frac{\partial}{\partial x}(x^2 y)", domain=(-1, 1), n=9)
    x, y = np.meshgrid(result.data["x"], result.data["y"])
    np.testing.assert_allclose(result.data["z"], 2 * x * y, atol=1e-4)

    result = simulate(r"z = \frac{\partial^2}{\partial x \partial y}(x^2 y^2)", domain=(-1, 1), n=9)
    x, y = np.meshgrid(result.data["x"], result.data["y"])
    np.testing.assert_allclose(result.data["z"], 4 * x * y, atol=1e-3)


def test_unsupported_partial_gives_clear_error():
    with pytest.raises(ValueError, match="operators acting on an expression"):
        simulate(r"z = \frac{\partial u}{\partial x}")


def test_ode_uses_x_when_t_absent():
    result = simulate(r"y'' + y = \cos(x)", initial={"y": [1, 0]}, domain=(0, 3), n=50)
    assert result.meta["indep"] == "x"
    assert np.all(np.isfinite(result.data["y"]))


def test_implicit_multiplication():
    result = simulate("z = 4xy", domain=(-1, 1), n=5)
    x, y = np.meshgrid(result.data["x"], result.data["y"])
    np.testing.assert_allclose(result.data["z"], 4 * x * y)
    assert result.meta["split_symbols"] == {"xy": "x*y"}
    assert simulate("4xy = 1", n=60).kind == "implicit"
    assert simulate("area = x^2", n=5).variables == ("x",)
    assert simulate("y = amp x", params={"amp": 2}, n=5).data["y"][-1] == pytest.approx(20.0)


def test_initial_values_through_params_text_and_dict():
    direct = simulate("y'' + y = 0", params={"y": [1, 0]}, domain=(0, 6), n=100)
    text = simulate("y'' + y = 0", params="y=[1, 0]", domain=(0, 6), n=100)
    initial_text = simulate("y'' + y = 0", params="y(0)=1, y'(0)=0", domain=(0, 6), n=100)
    np.testing.assert_allclose(direct.data["y"], text.data["y"])
    np.testing.assert_allclose(direct.data["y"], initial_text.data["y"])
    np.testing.assert_allclose(direct.data["y"], np.cos(direct.data["t"]), atol=1e-6)

    recurrence = simulate("x_{n+1} = r x_n (1-x_n)", params="r=3.7, x=0.2", n=10)
    assert recurrence.data["x"][0] == 0.2


def test_parse_assignments():
    assignments = parse_assignments("k=0.5, y=[1, 0]; z=pi")
    assert assignments == {"k": 0.5, "y": [1.0, 0.0], "z": pytest.approx(np.pi)}
    with pytest.raises(ValueError):
        parse_assignments("k 0.5")


def test_auto_params_and_inspect():
    result = simulate("y = p x^2 + q", domain=(-1, 1), n=5, auto_params=True)
    assert result.kind == "function"
    assert {item["name"] for item in result.meta["auto_params"]} == {"p", "q"}
    with pytest.raises(ValueError):
        simulate("y = p x^2 + q", domain=(-1, 1), n=5)

    info = inspect_equation("y'' + k y' + y = 0")
    assert info["kind"] == "ode" and [item["name"] for item in info["parameters"]] == ["k"]
    assert info["initial"]["y"]["labels"] == ["y", "y'"]
    assert inspect_equation("z = x*y")["supports_view"] is True
    assert inspect_equation("x^2 + y^2 = 1")["sample_points"] == "per axis"
    assert inspect_equation(r"y = \frac{")["error"]


def test_zlim_masks_singularities_without_touching_data():
    equation = "z = 1/(x^2 + y^2 - 1)"
    result = simulate(equation, view="surface", domain=(-2, 2), n=61)
    raw = result.data["z"].copy()
    _, axes = result.plot()
    assert axes.get_zlim()[1] < 0.5 * np.nanmax(np.abs(raw))
    np.testing.assert_array_equal(result.data["z"], raw)

    unbounded = simulate(equation, view="surface", domain=(-2, 2), n=61, zlim=None)
    _, unbounded_axes = unbounded.plot()
    assert unbounded_axes.get_zlim()[1] >= axes.get_zlim()[1]
    fixed = simulate(equation, view="surface", domain=(-2, 2), n=61, zlim=(-3, 3))
    _, fixed_axes = fixed.plot()
    assert fixed_axes.get_zlim() == (-3.0, 3.0)


def test_implicit_keeps_requested_domain_and_equal_aspect():
    result = simulate("x^2 + y^2 = 4", domain=(-6, 6), n=200)
    _, axes = result.plot()
    assert axes.get_xlim() == (-6.0, 6.0) and axes.get_ylim() == (-6.0, 6.0)
    assert axes.get_aspect() == 1.0
    assert result.meta["aspect"] == "equal"

    result = simulate("y^2 = x", domain=(-1, 4), n=100)
    assert result.variables == ("x", "y")


def test_complex_surface_keeps_phase_and_branch_cut():
    result = simulate(r"w = \sqrt{z}", domain=(-2, 2), n=101)
    assert result.kind == "complex"
    values = result.data["w"]
    assert np.iscomplexobj(values)
    assert result.data["arg"].min() < -1.0 and result.data["arg"].max() > 1.0
    result.plot()

    simulate("w = z^2 + i", view="heatmap", n=50).plot()
    result = simulate("w = hyp2f1(0.5, 1.5, 1.0, z^2)", n=60)
    result.plot()
    assert result.data["abs"].shape == (60, 60)
    with pytest.raises(ValueError):
        simulate("w = z", component="nope")


def test_rotate_nd_preserves_norm():
    points = [np.array([1.0]), np.array([0.5]), np.array([-0.2]), np.array([0.3])]
    rotated = rotate_nd(points, {"xw": 0.7, "zw": 1.1, "xy": 0.2})
    assert sum(float(component[0]) ** 2 for component in rotated) == pytest.approx(
        sum(float(component[0]) ** 2 for component in points)
    )
    with pytest.raises(ValueError):
        rotate_nd(points, {"ab": 1})


def test_4d_curve_and_clifford_torus():
    result = simulate("(cos(t), sin(t), cos(2t), sin(3t))", n=200, rotate={"xw": 0.4})
    assert result.kind == "parametric" and result.meta["nd"] == 4
    assert result.data["px"].shape == (200,)
    result.plot()
    orthographic = simulate(
        "(cos(t), sin(t), cos(2t), sin(3t))",
        n=200,
        rotate={"xw": 0.4},
        projection="orthographic",
    )
    assert not np.allclose(result.data["px"], orthographic.data["px"])

    torus = simulate(
        "(cos(u)/sqrt(2), sin(u)/sqrt(2), cos(v)/sqrt(2), sin(v)/sqrt(2))",
        n=40,
        projection="stereographic",
        rotate={"zw": 0.3},
    )
    assert torus.kind == "parametric_surface" and torus.data["px"].shape == (40, 40)
    torus.plot()
    with pytest.raises(ValueError):
        simulate("(cos(t), sin(t), t, t)", projection="nope")


def test_3d_parametric_surface():
    result = simulate("(cos(u), sin(u), v)", domain={"u": (0, 6.3), "v": (0, 1)}, n=30)
    assert result.kind == "parametric_surface"
    result.plot()


def _triangle_area(triangles):
    return 0.5 * np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
        axis=1,
    ).sum()


def test_sphere_isosurface_area_and_orientation():
    result = simulate("x^2 + y^2 + z^2 = 1", domain=(-1.5, 1.5), n=40)
    assert result.kind == "implicit3d"
    triangles = result.data["triangles"]
    assert _triangle_area(triangles) == pytest.approx(4 * np.pi, rel=0.03)
    centers = triangles.mean(1)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    assert np.mean(np.einsum("ij,ij->i", normals, centers) > 0) > 0.99
    result.plot()


def test_gyroid_and_expression_without_equals():
    result = simulate(
        "sin(x)cos(y) + sin(y)cos(z) + sin(z)cos(x) = 0",
        domain=(0, 6.3),
        n=30,
    )
    assert result.kind == "implicit3d" and len(result.data["triangles"]) > 500
    assert simulate("x^2 + y^2 + z^2 - 1", domain=(-1.5, 1.5), n=20).kind == "implicit3d"


def test_5d_hyperslices_and_colour_by_w():
    equation = "x^2 + y^2 + z^2 + w^2 + t^2 = 4"
    result = simulate(equation, domain=(-2.5, 2.5), n=30, slice={"w": [-1.0, 0.0, 1.0], "t": 0.5})
    assert [value for value, _ in result.data["surfaces"]] == [-1.0, 0.0, 1.0]
    radii = [np.sqrt(4 - 0.25 - value**2) for value, _ in result.data["surfaces"]]
    for (value, triangles), radius in zip(result.data["surfaces"], radii):
        assert np.linalg.norm(triangles.reshape(-1, 3), axis=1).mean() == pytest.approx(radius, rel=0.05)
    result.plot()
    with pytest.raises(ValueError, match="slice"):
        simulate(equation, n=10)


def test_2d_rotation_field_streamlines_are_circles():
    result = simulate("(-y, x)", n=9)
    assert result.kind == "vector_field"
    radii = [np.linalg.norm(line, axis=1) for line in result.data["lines"]]
    assert all(radius.std() < 0.02 * radius.mean() + 1e-3 for radius in radii)
    result.plot()


def test_3d_field_and_seeds():
    result = simulate("F = (-y, x, 0.2)", n=4, seeds=[[1, 0, 0], [0, 1, 0]])
    assert result.meta["is3d"] and len(result.data["lines"]) == 2
    result.plot()
    with pytest.raises(ValueError):
        simulate("(-y, x)", seeds=[[1, 0, 0]])
    assert simulate("(cos(t), sin(t))", n=50).kind == "parametric"


def test_hyperchaotic_four_state_system_colours_fourth():
    equations = ["x' = y - x", "y' = 3x - x z - y + w", "z' = x y - z", "w' = -x - 0.5 w"]
    result = simulate(
        equations,
        initial={"x": 1, "y": 1, "z": 1, "w": 0},
        domain=(0, 5),
        n=300,
    )
    assert result.meta["phase_axes"] == ["x", "y", "z"] and result.meta["phase_color"] == "w"
    result.plot()

    result = simulate(
        equations,
        initial={"x": 1, "y": 1, "z": 1, "w": 0},
        domain=(0, 5),
        n=100,
        phase=("w", "x"),
        color="t",
    )
    result.plot()
    with pytest.raises(ValueError):
        simulate(equations, initial={"x": 1, "y": 1, "z": 1, "w": 0}, phase=("x", "q"))
    with pytest.raises(ValueError):
        simulate("y' = -y", initial={"y": 1}, color="y")
    with pytest.raises(ValueError):
        simulate("y = x", phase=("x", "y"))


def test_map_phase_colour():
    result = simulate(
        ["x_{n+1} = 1 - 1.4 x_n^2 + y_n", "y_{n+1} = 0.3 x_n"],
        initial={"x": 0.1, "y": 0.1},
        n=200,
        phase=("x", "y"),
        color="n",
    )
    result.plot()


def test_heat_equation_matches_analytic_gaussian():
    result = simulate(
        r"u_t = D u_{xx}",
        params={"D": 0.5},
        u0="exp(-x^2)",
        domain={"x": (-12, 12), "t": (0, 1)},
        n=240,
        frames=5,
    )
    assert result.kind == "pde"
    x, values = result.data["x"], result.data["u"]
    factor = 1 + 4 * 0.5 * 1.0
    np.testing.assert_allclose(values[-1], np.exp(-x**2 / factor) / np.sqrt(factor), atol=2e-3)
    result.plot()
    result.animate()


@pytest.mark.parametrize(
    "equation",
    [
        r"\frac{\partial u}{\partial t} = 0.5 \frac{\partial^2 u}{\partial x^2}",
        r"\partial_t u = 0.5 \partial_{xx} u",
        r"u_t = 0.5 \nabla^2 u",
        r"u_t - 0.5 u_{xx} = 0",
    ],
)
def test_pde_notations_agree(equation):
    result = simulate(equation, u0="exp(-x^2)", domain={"x": (-8, 8), "t": (0, 0.5)}, n=120, frames=3)
    x = result.data["x"]
    factor = 1 + 4 * 0.5 * 0.5
    np.testing.assert_allclose(result.data["u"][-1], np.exp(-x**2 / factor) / np.sqrt(factor), atol=3e-3)


def test_wave_equation_second_order_and_dirichlet():
    result = simulate(
        r"u_{tt} = 4 u_{xx}",
        u0="sin(pi x)",
        bc="dirichlet",
        domain={"x": (0, 1), "t": (0, 0.25)},
        n=201,
        frames=6,
    )
    x, t = result.data["x"], result.data["t"]
    np.testing.assert_allclose(
        result.data["u"][-1],
        np.sin(np.pi * x) * np.cos(2 * np.pi * t[-1]),
        atol=5e-3,
    )


def test_2d_pde_and_errors():
    result = simulate(
        r"u_t = 0.1 (u_{xx} + u_{yy})",
        u0="exp(-(x^2+y^2))",
        domain={"x": (-4, 4), "y": (-4, 4), "t": (0, 0.5)},
        n=32,
        frames=3,
    )
    assert result.data["u"].shape == (3, 32, 32)
    assert result.data["u"][-1].max() < result.data["u"][0].max()
    result.plot()
    result.animate()
    with pytest.raises(ValueError, match="initial profile"):
        simulate("u_t = u_{xx}")
    with pytest.raises(ValueError, match="bc"):
        simulate("u_t = u_{xx}", u0="x", bc="nope")
    with pytest.raises(ValueError, match="Unknown symbol"):
        simulate("u_t = kappa2 u_{xx}", u0="x", n=16, frames=2)
    with pytest.raises(ValueError):
        simulate("y = x").animate()

    result = simulate(
        "u_t = 0.01 u_{xx} + u (1 - u)",
        u0="exp(-x^2)",
        domain={"x": (-5, 5), "t": (0, 2)},
        n=100,
        frames=3,
    )
    assert -1e-3 < result.data["u"].min() and result.data["u"].max() < 1.001


def test_morph_endpoints_function_and_implicit():
    first, second = "y = sin(x)", "y = x^2/10"
    options = dict(domain=(-3, 3), n=50)
    np.testing.assert_allclose(morph(first, second, 0.0, **options).data["y"], simulate(first, **options).data["y"])
    np.testing.assert_allclose(morph(first, second, 1.0, **options).data["y"], simulate(second, **options).data["y"])
    middle = morph(first, second, 0.5, **options)
    np.testing.assert_allclose(
        middle.data["y"],
        0.5 * (simulate(first, **options).data["y"] + simulate(second, **options).data["y"]),
    )

    options = dict(domain=(-4, 4), n=200)
    circle = morph("x^2 + y^2 = 4", "y = x^2/4", 0.0, **options)
    assert circle.kind == "implicit"
    points = np.concatenate(circle.data["lines"])
    np.testing.assert_allclose(np.hypot(points[:, 0], points[:, 1]), 2.0, atol=0.03)
    parabola = morph("x^2 + y^2 = 4", "y = x^2/4", 1.0, **options)
    points = np.concatenate(parabola.data["lines"])
    np.testing.assert_allclose(points[:, 1], points[:, 0] ** 2 / 4, atol=0.05)
    morph("x^2 + y^2 = 4", "y = x^2/4", 0.5, **options).plot()


def test_morph_polar_surface_complex_and_errors():
    assert morph(r"r = 1", r"r = 1 + \cos\theta", 0.5, n=100).kind == "polar"
    assert morph("z = x*y", "z = x^2 - y^2", 0.3, domain=(-1, 1), n=20).kind == "surface"
    result = morph("w = z", "w = z^2", 0.5, n=40)
    values = result.data["x"][None, :] + 1j * result.data["y"][:, None]
    np.testing.assert_allclose(result.data["w"], 0.5 * values + 0.5 * values**2)
    with pytest.raises(ValueError, match="Cannot morph"):
        morph("y = x", "z = x*y")
    with pytest.raises(ValueError):
        morph("y = x", "y = x^2", 1.5)


def test_animate_morph_runs_without_display():
    animation = animate_morph("x^2 + y^2 = 4", "y = x^2/4", frames=4, domain=(-4, 4), n=80)
    animation._func(1)
    animation3d = animate_morph("z = x*y", "z = x^2 - y^2", frames=3, domain=(-1, 1), n=15)
    animation3d._func(1)


def test_overlay_and_sweep_still_work():
    from physresearch.simulator import Simulator

    Simulator().sweep(r"y = \sin(kx)", "k", [1, 2]).plot()
    Simulator().add("x^2 + y^2 = 1").add("y = x").plot()


