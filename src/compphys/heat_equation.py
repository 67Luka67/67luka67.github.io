"""
1D Heat equation solver (explicit FTCS).

PDE: u_t = alpha * u_xx

Dirichlet boundary conditions are used:
u[0] = left_bc, u[-1] = right_bc for all times.

Stability (explicit scheme):
r = alpha * dt / dx^2  must satisfy r <= 0.5 (for 1D FTCS)
"""

from __future__ import annotations
import numpy as np


def stability_ratio(alpha: float, dx: float, dt: float) -> float:
    if dx <= 0 or dt <= 0:
        raise ValueError("dx and dt must be positive.")
    if alpha < 0:
        raise ValueError("alpha must be non-negative.")
    return alpha * dt / (dx * dx)


def step_ftcs(
    u: np.ndarray,
    alpha: float,
    dx: float,
    dt: float,
    left_bc: float | None = None,
    right_bc: float | None = None,
) -> np.ndarray:
    """
    Perform one explicit FTCS step.

    Parameters
    ----------
    u : array (shape: [nx])
        Current solution values on a uniform grid.
    alpha : float
        Thermal diffusivity.
    dx : float
        Grid spacing.
    dt : float
        Time step.
    left_bc, right_bc : float | None
        Dirichlet boundary values. If None, keep u[0]/u[-1] as they are.

    Returns
    -------
    u_new : array
        Next time-step solution.
    """
    u = np.asarray(u, dtype=float)
    if u.ndim != 1 or u.size < 3:
        raise ValueError("u must be a 1D array with at least 3 points.")

    r = stability_ratio(alpha, dx, dt)
    if r > 0.5 + 1e-15:
        raise ValueError(f"Unstable explicit scheme: r={r:.6g} > 0.5. Reduce dt or increase dx.")

    u_new = u.copy()

    # Update interior points
    u_new[1:-1] = u[1:-1] + r * (u[2:] - 2.0 * u[1:-1] + u[:-2])

    # Apply/keep boundaries
    if left_bc is not None:
        u_new[0] = float(left_bc)
    else:
        u_new[0] = u[0]

    if right_bc is not None:
        u_new[-1] = float(right_bc)
    else:
        u_new[-1] = u[-1]

    return u_new


def solve_ftcs(
    u0: np.ndarray,
    alpha: float,
    dx: float,
    dt: float,
    nsteps: int,
    left_bc: float | None = None,
    right_bc: float | None = None,
) -> np.ndarray:
    """
    Solve for nsteps time steps. Returns the final u.

    This keeps things test-friendly (pure numerics, no plotting).
    """
    if nsteps < 0:
        raise ValueError("nsteps must be >= 0")

    u = np.asarray(u0, dtype=float)
    for _ in range(nsteps):
        u = step_ftcs(u, alpha=alpha, dx=dx, dt=dt, left_bc=left_bc, right_bc=right_bc)
    return u


def sine_mode_analytic(x: np.ndarray, alpha: float, L: float, t: float) -> np.ndarray:
    """
    Analytic solution for u(x,0)=sin(pi x / L) with u(0,t)=u(L,t)=0:
    u(x,t) = sin(pi x/L) * exp(-alpha*(pi/L)^2 * t)
    """
    x = np.asarray(x, dtype=float)
    return np.sin(np.pi * x / L) * np.exp(-alpha * (np.pi / L) ** 2 * t**

cat > tests/test_heat_equation.py <<'EOF'
import numpy as np
import pytest

from compphys.heat_equation import solve_ftcs, step_ftcs, stability_ratio, sine_mode_analytic


def test_stability_ratio():
    r = stability_ratio(alpha=1.0, dx=0.1, dt=0.005)
    assert np.isclose(r, 0.5)


def test_constant_solution_stays_constant():
    # If u is constant and boundaries are that same constant, solution stays constant.
    nx = 51
    u0 = np.ones(nx) * 3.14
    alpha = 1.0
    dx = 1.0 / (nx - 1)
    dt = 0.4 * dx * dx / alpha  # stable

    uT = solve_ftcs(u0, alpha=alpha, dx=dx, dt=dt, nsteps=50, left_bc=3.14, right_bc=3.14)
    assert np.allclose(uT, u0, atol=1e-12)


def test_dirichlet_boundaries_remain_fixed():
    nx = 51
    u0 = np.zeros(nx)
    u0[10] = 1.0  # a bump

    alpha = 1.0
    dx = 1.0 / (nx - 1)
    dt = 0.45 * dx * dx / alpha  # stable

    left_bc = 0.0
    right_bc = 0.0

    u = u0
    for _ in range(20):
        u = step_ftcs(u, alpha=alpha, dx=dx, dt=dt, left_bc=left_bc, right_bc=right_bc)
        assert u[0] == pytest.approx(left_bc)
        assert u[-1] == pytest.approx(right_bc)


def test_sine_mode_decays_like_analytic_solution():
    # Compare numerical solution for initial sin(pi x / L)
    # to analytic decay of the same mode.
    nx = 201
    L = 1.0
    x = np.linspace(0.0, L, nx)

    alpha = 0.7
    dx = x[1] - x[0]
    dt = 0.4 * dx * dx / alpha  # stable (r=0.4)

    u0 = np.sin(np.pi * x / L)
    t = 0.2
    nsteps = int(round(t / dt))
    t_eff = nsteps * dt  # actual simulated time

    u_num = solve_ftcs(u0, alpha=alpha, dx=dx, dt=dt, nsteps=nsteps, left_bc=0.0, right_bc=0.0)
    u_ref = sine_mode_analytic(x, alpha=alpha, L=L, t=t_eff)

    # Compare relative error on interior (avoid boundaries)
    interior = slice(1, -1)
    err = np.linalg.norm(u_num[interior] - u_ref[interior]) / np.linalg.norm(u_ref[interior])
    assert err < 0.02  # 2% relative error tolerance


def test_raises_on_unstable_dt():
    nx = 51
    u0 = np.zeros(nx)
    alpha = 1.0
    dx = 1.0 / (nx - 1)
    dt = 0.6 * dx * dx / alpha  # unstable (r=0.6)

    with pytest.raises(ValueError):
        solve_ftcs(u0, alpha=alpha, dx=dx, dt=dt, nsteps=1, left_bc=0.0, right_bc=0.0)
