"""Quantum mechanics beyond the one-body Schrodinger PDE.

* spin and many-body operators, standard Hamiltonians, exact diagonalisation
* density matrices, partial trace, entropies, fidelity
* open systems: Lindblad master equation and its steady state
* quantum circuits (state-vector simulator) and Hamiltonian simulation
* matrix product states and two-site DMRG for nearest-neighbour chains
* variational Monte Carlo with a restricted-Boltzmann-machine wave function
  and stochastic reconfiguration

Everything is NumPy/SciPy, so it works with no tensor backend installed.
Conventions: spin-1/2 basis ordering is ``|s_0 s_1 ... s_{n-1}>`` with site 0 the
most significant tensor factor; ``0 = up`` (sigma_z = +1) in circuits.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sps
import scipy.sparse.linalg as spla

# ----------------------------------------------------------------------------- operators
def spin_operators(s: float = 0.5) -> Dict[str, np.ndarray]:
    """Spin-``s`` matrices ``Sx, Sy, Sz, S+, S-, I`` (hbar = 1), dense."""
    d = int(round(2 * s + 1))
    if abs(2 * s - round(2 * s)) > 1e-12 or d < 2:
        raise ValueError("s must be a positive integer or half-integer")
    m = s - np.arange(d)                      # s, s-1, ..., -s
    Sz = np.diag(m).astype(complex)
    Sp = np.zeros((d, d), complex)
    for k in range(1, d):
        Sp[k - 1, k] = np.sqrt(s * (s + 1) - m[k] * (m[k] + 1))
    Sm = Sp.conj().T
    return {"Sx": 0.5 * (Sp + Sm), "Sy": -0.5j * (Sp - Sm), "Sz": Sz, "S+": Sp, "S-": Sm, "I": np.eye(d, dtype=complex)}


def pauli() -> Dict[str, np.ndarray]:
    return {"I": np.eye(2, dtype=complex), "X": np.array([[0, 1], [1, 0]], complex),
            "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.array([[1, 0], [0, -1]], complex)}


def op_at(op: np.ndarray, site: int, n: int, dim: Optional[int] = None) -> sps.csr_matrix:
    """Embed a single-site operator at ``site`` in an ``n``-site chain (sparse)."""
    d = dim or op.shape[0]
    left = sps.identity(d ** site, format="csr")
    right = sps.identity(d ** (n - site - 1), format="csr")
    return sps.kron(sps.kron(left, sps.csr_matrix(op), format="csr"), right, format="csr")


def _bonds(n: int, periodic: bool) -> List[Tuple[int, int]]:
    b = [(i, i + 1) for i in range(n - 1)]
    if periodic and n > 2:
        b.append((n - 1, 0))
    return b


def heisenberg_chain(n: int, J: float = 1.0, h: float = 0.0, periodic: bool = False) -> sps.csr_matrix:
    """``H = J sum S_i . S_{i+1} - h sum S^z_i`` for spin-1/2 (sparse, 2^n)."""
    return xxz_chain(n, J, J, h, periodic)


def xxz_chain(n: int, Jxy: float = 1.0, Jz: float = 1.0, h: float = 0.0, periodic: bool = False
              ) -> sps.csr_matrix:
    """``H = sum Jxy (Sx Sx + Sy Sy) + Jz Sz Sz - h Sz`` for spin-1/2."""
    S = spin_operators(0.5)
    H = sps.csr_matrix((2 ** n, 2 ** n), dtype=complex)
    for i, j in _bonds(n, periodic):
        H = H + Jxy * (op_at(S["Sx"], i, n) @ op_at(S["Sx"], j, n) + op_at(S["Sy"], i, n) @ op_at(S["Sy"], j, n)) \
              + Jz * op_at(S["Sz"], i, n) @ op_at(S["Sz"], j, n)
    if h:
        for i in range(n):
            H = H - h * op_at(S["Sz"], i, n)
    return H.real.tocsr() if np.allclose(H.imag.data, 0) else H.tocsr()


def tfim_chain(n: int, J: float = 1.0, g: float = 1.0, periodic: bool = False) -> sps.csr_matrix:
    """Transverse-field Ising chain ``H = -J sum Z_i Z_{i+1} - g sum X_i`` (Pauli matrices)."""
    P = pauli()
    H = sps.csr_matrix((2 ** n, 2 ** n), dtype=float)
    for i, j in _bonds(n, periodic):
        H = H - J * (op_at(P["Z"], i, n) @ op_at(P["Z"], j, n)).real
    for i in range(n):
        H = H - g * op_at(P["X"], i, n).real
    return H.tocsr()


def hubbard_dimer_free(t: float = 1.0, U: float = 4.0) -> np.ndarray:
    """Two-site Hubbard model at half filling, Sz = 0 sector (4 states), dense.

    Basis ``|up,down>, |down,up>, |updown,0>, |0,updown>``. Ground energy
    ``U/2 - sqrt((U/2)^2 + 4 t^2)`` is the standard analytic check.
    """
    return np.array([[0, 0, -t, -t], [0, 0, t, t], [-t, t, U, 0], [-t, t, 0, U]], float)


def exact_diagonalization(H: Union[np.ndarray, sps.spmatrix], k: int = 6, which: str = "SA",
                          dense_below: int = 600) -> Tuple[np.ndarray, np.ndarray]:
    """Lowest ``k`` eigenpairs (sorted). Dense below ``dense_below`` states, Lanczos above."""
    dim = H.shape[0]
    if dim <= dense_below or k >= dim - 1:
        w, v = sla.eigh(H.toarray() if sps.issparse(H) else np.asarray(H))
        return w[:k], v[:, :k]
    w, v = spla.eigsh(H, k=k, which=which)
    o = np.argsort(w)
    return w[o], v[:, o]


# ------------------------------------------------------------------- density matrices
def expectation(op: Any, state: np.ndarray) -> complex:
    """``<psi|O|psi>`` for a vector, or ``Tr(rho O)`` for a matrix."""
    st = np.asarray(state)
    if st.ndim == 1:
        return complex(np.vdot(st, op @ st))
    return complex(np.trace(st @ (op.toarray() if sps.issparse(op) else op)))


def density_matrix(state: np.ndarray) -> np.ndarray:
    v = np.asarray(state, complex).ravel()
    v = v / np.linalg.norm(v)
    return np.outer(v, v.conj())


def partial_trace(rho: np.ndarray, dims: Sequence[int], keep: Sequence[int]) -> np.ndarray:
    """Reduced density matrix over the subsystems in ``keep`` (others traced out)."""
    dims = list(dims)
    n = len(dims)
    rho = np.asarray(rho, complex)
    if rho.ndim == 1:
        rho = density_matrix(rho)
    keep = sorted(keep)
    t = rho.reshape(dims + dims)
    cur = n
    for ax in sorted(set(range(n)) - set(keep), reverse=True):
        t = np.trace(t, axis1=ax, axis2=ax + cur)
        cur -= 1
    dk = int(np.prod([dims[i] for i in keep])) if keep else 1
    return t.reshape(dk, dk)


def von_neumann_entropy(rho: np.ndarray, base: float = np.e) -> float:
    w = np.clip(np.linalg.eigvalsh((rho + rho.conj().T) / 2), 0, None)
    w = w[w > 1e-14]
    return float(-np.sum(w * np.log(w)) / np.log(base))


def purity(rho: np.ndarray) -> float:
    return float(np.real(np.trace(rho @ rho)))


def fidelity(a: np.ndarray, b: np.ndarray) -> float:
    """Uhlmann fidelity ``F = (Tr sqrt(sqrt(a) b sqrt(a)))^2`` (vectors are promoted to projectors)."""
    a = density_matrix(a) if np.ndim(a) == 1 else a
    b = density_matrix(b) if np.ndim(b) == 1 else b
    sa = sla.sqrtm(a)
    return float(np.real(np.trace(sla.sqrtm(sa @ b @ sa))) ** 2)


def trace_distance(a: np.ndarray, b: np.ndarray) -> float:
    w = np.linalg.eigvalsh((a - b + (a - b).conj().T) / 2)
    return float(0.5 * np.abs(w).sum())


def entanglement_entropy(state: np.ndarray, dims: Sequence[int], cut: int, base: float = np.e) -> float:
    """Von Neumann entropy of the first ``cut`` subsystems of a pure state (Schmidt decomposition)."""
    dl = int(np.prod(dims[:cut]))
    s = np.linalg.svd(np.asarray(state, complex).reshape(dl, -1), compute_uv=False)
    p = s ** 2 / np.sum(s ** 2)
    p = p[p > 1e-14]
    return float(-np.sum(p * np.log(p)) / np.log(base))


def thermal_state(H: np.ndarray, beta: float) -> np.ndarray:
    """Gibbs state ``exp(-beta H)/Z`` (dense)."""
    Hd = H.toarray() if sps.issparse(H) else np.asarray(H)
    w, v = np.linalg.eigh(Hd)
    p = np.exp(-beta * (w - w.min()))
    p /= p.sum()
    return (v * p) @ v.conj().T


# ----------------------------------------------------------------------- Lindblad
class LindbladSolver:
    """Master equation ``d rho/dt = -i[H, rho] + sum_k g_k (C_k rho C_k^+ - 1/2 {C_k^+ C_k, rho})``.

    The Liouvillian is built once as a sparse superoperator acting on the
    column-stacked density matrix, so evolution is a single ``expm_multiply``.
    """

    def __init__(self, H: Any, jump_ops: Sequence[Any] = (), rates: Optional[Sequence[float]] = None) -> None:
        H = sps.csr_matrix(H)
        self.dim = H.shape[0]
        d = self.dim
        I = sps.identity(d, format="csr", dtype=complex)
        L = -1j * (sps.kron(I, H) - sps.kron(H.T, I))
        rates = list(rates) if rates is not None else [1.0] * len(jump_ops)
        if len(rates) != len(jump_ops):
            raise ValueError("one rate per jump operator")
        self.jump_ops = [sps.csr_matrix(c) for c in jump_ops]
        for c, g in zip(self.jump_ops, rates):
            cdc = (c.getH() @ c).tocsr()
            L = L + g * (sps.kron(c.conj(), c) - 0.5 * sps.kron(I, cdc) - 0.5 * sps.kron(cdc.T, I))
        self.liouvillian = L.tocsc()
        self.H = H

    def _vec(self, rho: np.ndarray) -> np.ndarray:
        return np.asarray(rho, complex).reshape(-1, order="F")

    def _mat(self, v: np.ndarray) -> np.ndarray:
        return v.reshape(self.dim, self.dim, order="F")

    def evolve(self, rho0: np.ndarray, times: Sequence[float]) -> List[np.ndarray]:
        """Density matrices at the given (increasing) times."""
        rho0 = density_matrix(rho0) if np.ndim(rho0) == 1 else np.asarray(rho0, complex)
        t = np.asarray(times, float)
        v = spla.expm_multiply(self.liouvillian, self._vec(rho0), start=t[0], stop=t[-1], num=len(t), endpoint=True) \
            if len(t) > 1 and np.allclose(np.diff(t), t[1] - t[0]) else \
            np.array([spla.expm_multiply(self.liouvillian * ti, self._vec(rho0)) for ti in t])
        return [self._mat(x) for x in v]

    def steady_state(self) -> np.ndarray:
        """Stationary density matrix: null vector of the Liouvillian with unit trace."""
        d = self.dim
        L = self.liouvillian.tolil()
        tr = np.zeros(d * d, complex)
        tr[[i * d + i for i in range(d)]] = 1.0          # Tr rho in column-stacked form
        L[0, :] = tr
        b = np.zeros(d * d, complex)
        b[0] = 1.0
        x = spla.spsolve(L.tocsc(), b)
        rho = self._mat(x)
        rho = (rho + rho.conj().T) / 2
        return rho / np.trace(rho).real


# ---------------------------------------------------------------- circuits, evolution
_I2 = np.eye(2, dtype=complex)
_GATES: Dict[str, np.ndarray] = {
    "I": _I2, "X": np.array([[0, 1], [1, 0]], complex), "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.array([[1, 0], [0, -1]], complex), "H": np.array([[1, 1], [1, -1]], complex) / np.sqrt(2),
    "S": np.diag([1, 1j]).astype(complex), "T": np.diag([1, np.exp(1j * np.pi / 4)]).astype(complex),
}


def _rot(axis: str, theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    P = _GATES[axis]
    return c * _I2 - 1j * s * P


class QuantumCircuit:
    """State-vector simulator. Qubit 0 is the most significant bit of the basis index."""

    def __init__(self, n: int, state: Optional[np.ndarray] = None, seed: Optional[int] = None) -> None:
        if n < 1 or n > 26:
            raise ValueError("n must be between 1 and 26")
        self.n = n
        if state is None:
            self.state = np.zeros(2 ** n, complex)
            self.state[0] = 1.0
        else:
            self.state = np.asarray(state, complex).copy()
            self.state /= np.linalg.norm(self.state)
        self.rng = np.random.default_rng(seed)
        self.ops: List[Tuple[str, Tuple[int, ...], Any]] = []

    # --- low level
    def _apply(self, U: np.ndarray, qubits: Sequence[int]) -> "QuantumCircuit":
        k = len(qubits)
        psi = self.state.reshape([2] * self.n)
        psi = np.moveaxis(psi, list(qubits), list(range(k)))
        shp = psi.shape
        psi = (U @ psi.reshape(2 ** k, -1)).reshape(shp)
        self.state = np.moveaxis(psi, list(range(k)), list(qubits)).reshape(-1)
        return self

    def gate(self, name_or_matrix: Union[str, np.ndarray], *qubits: int) -> "QuantumCircuit":
        U = _GATES[name_or_matrix] if isinstance(name_or_matrix, str) else np.asarray(name_or_matrix, complex)
        self.ops.append((name_or_matrix if isinstance(name_or_matrix, str) else "U", qubits, None))
        return self._apply(U, qubits)

    # --- named gates
    def x(self, q): return self.gate("X", q)
    def y(self, q): return self.gate("Y", q)
    def z(self, q): return self.gate("Z", q)
    def h(self, q): return self.gate("H", q)
    def s(self, q): return self.gate("S", q)
    def t(self, q): return self.gate("T", q)
    def rx(self, q, theta): self.ops.append(("RX", (q,), theta)); return self._apply(_rot("X", theta), [q])
    def ry(self, q, theta): self.ops.append(("RY", (q,), theta)); return self._apply(_rot("Y", theta), [q])
    def rz(self, q, theta): self.ops.append(("RZ", (q,), theta)); return self._apply(_rot("Z", theta), [q])

    def cx(self, c, t):
        U = np.eye(4, dtype=complex); U[2:, 2:] = _GATES["X"]
        self.ops.append(("CX", (c, t), None)); return self._apply(U, [c, t])

    def cz(self, c, t):
        self.ops.append(("CZ", (c, t), None)); return self._apply(np.diag([1, 1, 1, -1]).astype(complex), [c, t])

    def swap(self, a, b):
        U = np.eye(4, dtype=complex)[[0, 2, 1, 3]]
        self.ops.append(("SWAP", (a, b), None)); return self._apply(U, [a, b])

    def ccx(self, c1, c2, t):
        U = np.eye(8, dtype=complex); U[6:, 6:] = _GATES["X"]
        self.ops.append(("CCX", (c1, c2, t), None)); return self._apply(U, [c1, c2, t])

    def phase(self, q, phi):
        self.ops.append(("P", (q,), phi)); return self._apply(np.diag([1, np.exp(1j * phi)]).astype(complex), [q])

    def qft(self, qubits: Optional[Sequence[int]] = None) -> "QuantumCircuit":
        qs = list(range(self.n)) if qubits is None else list(qubits)
        for i, q in enumerate(qs):
            self.h(q)
            for j in range(i + 1, len(qs)):
                self.gate(np.diag([1, 1, 1, np.exp(2j * np.pi / 2 ** (j - i + 1))]).astype(complex), qs[j], q)
        for i in range(len(qs) // 2):
            self.swap(qs[i], qs[len(qs) - 1 - i])
        return self

    # --- measurement
    def probabilities(self, qubits: Optional[Sequence[int]] = None) -> np.ndarray:
        p = np.abs(self.state) ** 2
        if qubits is None:
            return p
        t = p.reshape([2] * self.n)
        other = tuple(i for i in range(self.n) if i not in qubits)
        t = t.sum(axis=other)
        order = np.argsort(np.argsort(list(qubits)))
        return np.transpose(t, order).reshape(-1) if len(qubits) > 1 else t.reshape(-1)

    def sample(self, shots: int = 1024, qubits: Optional[Sequence[int]] = None) -> Dict[str, int]:
        qs = list(range(self.n)) if qubits is None else list(qubits)
        p = self.probabilities(qs)
        draws = self.rng.choice(len(p), size=shots, p=p / p.sum())
        out: Dict[str, int] = {}
        for d in draws:
            key = format(int(d), f"0{len(qs)}b")
            out[key] = out.get(key, 0) + 1
        return out

    def expectation(self, pauli_string: str, coefficient: float = 1.0) -> float:
        """``<psi| P |psi>`` for a Pauli string like ``"XIZ"`` (one letter per qubit)."""
        if len(pauli_string) != self.n:
            raise ValueError("one Pauli letter per qubit")
        tmp = QuantumCircuit(self.n, self.state)
        for q, ch in enumerate(pauli_string.upper()):
            if ch != "I":
                tmp._apply(_GATES[ch], [q])
        return float(coefficient * np.vdot(self.state, tmp.state).real)

    def unitary(self) -> np.ndarray:
        """Full unitary of the recorded circuit (small ``n`` only)."""
        if self.n > 10:
            raise ValueError("unitary() is limited to 10 qubits")
        U = np.eye(2 ** self.n, dtype=complex)
        for j in range(2 ** self.n):
            e = QuantumCircuit(self.n, U[:, j])
            for name, qs, par in self.ops:
                e._apply(self._matrix(name, par), qs)
            U[:, j] = e.state
        return U

    @staticmethod
    def _matrix(name: str, par: Any) -> np.ndarray:
        if name in _GATES:
            return _GATES[name]
        if name in ("RX", "RY", "RZ"):
            return _rot(name[1], par)
        if name == "CX":
            U = np.eye(4, dtype=complex); U[2:, 2:] = _GATES["X"]; return U
        if name == "CZ":
            return np.diag([1, 1, 1, -1]).astype(complex)
        if name == "SWAP":
            return np.eye(4, dtype=complex)[[0, 2, 1, 3]]
        if name == "CCX":
            U = np.eye(8, dtype=complex); U[6:, 6:] = _GATES["X"]; return U
        if name == "P":
            return np.diag([1, np.exp(1j * par)]).astype(complex)
        raise ValueError(f"cannot rebuild gate {name!r} (custom matrices are not recorded)")


def evolve_state(H: Any, psi0: np.ndarray, times: Sequence[float]) -> np.ndarray:
    """Exact ``exp(-i H t) psi0`` at each time (rows), via sparse ``expm_multiply``."""
    Hs = sps.csr_matrix(H) if not sps.issparse(H) else H.tocsr()
    t = np.asarray(times, float)
    out = [spla.expm_multiply(-1j * Hs * ti, np.asarray(psi0, complex)) for ti in t]
    return np.array(out)


def trotter_step_evolve(terms: Sequence[Any], psi0: np.ndarray, t: float, steps: int, order: int = 2
                        ) -> np.ndarray:
    """Product-formula (Trotter-Suzuki) evolution under ``H = sum terms``.

    ``terms`` are Hermitian (sparse or dense) matrices. ``order`` is 1 or 2.
    The error falls as ``steps^-order``; compare with :func:`evolve_state`.
    """
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2")
    dt = t / steps
    ts = [sps.csr_matrix(x) for x in terms]
    psi = np.asarray(psi0, complex).copy()
    for _ in range(steps):
        if order == 1:
            for A in ts:
                psi = spla.expm_multiply(-1j * dt * A, psi)
        else:
            for A in ts[:-1]:
                psi = spla.expm_multiply(-0.5j * dt * A, psi)
            psi = spla.expm_multiply(-1j * dt * ts[-1], psi)
            for A in reversed(ts[:-1]):
                psi = spla.expm_multiply(-0.5j * dt * A, psi)
    return psi


# ------------------------------------------------------------------------- MPS / DMRG
def mpo_nearest_neighbour(L: int, onsite: Sequence[Tuple[float, np.ndarray]],
                          bonds: Sequence[Tuple[float, np.ndarray, np.ndarray]], d: int = 2) -> List[np.ndarray]:
    """Matrix product operator for ``H = sum_i sum onsite c O_i + sum_i sum bonds c A_i B_{i+1}``.

    Tensors are ``W[wl, wr, s_out, s_in]``. ``onsite`` is a list of ``(coef, op)``,
    ``bonds`` a list of ``(coef, op_left, op_right)``.
    """
    nb = len(bonds)
    D = nb + 2
    W = np.zeros((D, D, d, d), complex)
    I = np.eye(d)
    W[0, 0] = I
    W[D - 1, D - 1] = I
    W[0, D - 1] = sum((c * np.asarray(o) for c, o in onsite), np.zeros((d, d), complex))
    for k, (c, A, B) in enumerate(bonds):
        W[0, 1 + k] = A
        W[1 + k, D - 1] = c * np.asarray(B)
    mpo = [W.copy() for _ in range(L)]
    mpo[0] = W[0:1]
    mpo[-1] = W[:, D - 1:D]
    return mpo


class MPS:
    """Open-boundary matrix product state with tensors ``A[i]`` of shape (chi_l, d, chi_r)."""

    def __init__(self, tensors: List[np.ndarray]) -> None:
        self.A = tensors

    @classmethod
    def random(cls, L: int, d: int = 2, chi: int = 8, seed: int = 0) -> "MPS":
        rng = np.random.default_rng(seed)
        dims = [1] + [min(chi, d ** min(i, L - i)) for i in range(1, L)] + [1]
        A = [rng.normal(size=(dims[i], d, dims[i + 1])) + 0j for i in range(L)]
        return cls(A)

    def to_vector(self) -> np.ndarray:
        psi = self.A[0]
        for T in self.A[1:]:
            psi = np.tensordot(psi, T, axes=(-1, 0))
        return psi.reshape(-1)

    @property
    def bond_dims(self) -> List[int]:
        return [T.shape[2] for T in self.A[:-1]]

    def norm(self) -> float:
        env = np.ones((1, 1), complex)
        for T in self.A:
            env = np.einsum("ab,asc,bsd->cd", env, T.conj(), T)
        return float(np.sqrt(abs(env[0, 0])))

    def expectation_mpo(self, mpo: Sequence[np.ndarray]) -> complex:
        env = np.ones((1, 1, 1), complex)
        for T, W in zip(self.A, mpo):
            env = np.einsum("wab,asc,wvst,btd->vcd", env, T.conj(), W, T)
        return complex(env[0, 0, 0] / self.norm() ** 2)

    def entanglement_entropy(self, bond: int) -> float:
        """Entropy across ``bond`` (between site ``bond-1`` and ``bond``), for a normalised state."""
        psi = self.to_vector()
        d = self.A[0].shape[1]
        return entanglement_entropy(psi / np.linalg.norm(psi), [d] * len(self.A), bond)


def dmrg(mpo: Sequence[np.ndarray], d: int = 2, chi: int = 32, sweeps: int = 8, tol: float = 1e-10,
         seed: int = 0, truncation: float = 1e-12) -> Tuple[float, MPS, Dict[str, Any]]:
    """Two-site DMRG ground state of a Hermitian MPO.

    Returns ``(energy, mps, info)``. ``info`` holds the energy after each sweep
    and the largest discarded weight. Converges when the energy changes by less
    than ``tol`` between sweeps.
    """
    L = len(mpo)
    if L < 2:
        raise ValueError("need at least two sites")
    rng = np.random.default_rng(seed)
    # right-canonical random start with bond dimension 'chi' capped by Hilbert-space size
    dims = [1] + [min(chi, d ** min(i, L - i)) for i in range(1, L)] + [1]
    A = [rng.normal(size=(dims[i], d, dims[i + 1])) + 0j for i in range(L)]
    for i in range(L - 1, 0, -1):
        a = A[i].reshape(A[i].shape[0], -1)
        q, r = np.linalg.qr(a.conj().T)
        A[i] = q.conj().T.reshape(-1, d, A[i].shape[2])
        A[i - 1] = np.tensordot(A[i - 1], r.conj().T, axes=(2, 0))
    # environments
    Lenv: List[Optional[np.ndarray]] = [None] * (L + 1)
    Renv: List[Optional[np.ndarray]] = [None] * (L + 1)
    Lenv[0] = np.ones((1, 1, 1), complex)
    Renv[L] = np.ones((1, 1, 1), complex)

    def upd_left(env, T, W):
        return np.einsum("wab,asc,wvst,btd->vcd", env, T.conj(), W, T)

    def upd_right(env, T, W):
        return np.einsum("vcd,asc,wvst,btd->wab", env, T.conj(), W, T)

    for i in range(L - 1, 0, -1):
        Renv[i] = upd_right(Renv[i + 1], A[i], mpo[i])

    history: List[float] = []
    max_trunc = 0.0
    energy = 0.0
    steps = [(i, "R") for i in range(L - 2)] + [(L - 2, "L")] + [(i, "L") for i in range(L - 3, 0, -1)]
    if L > 2:
        steps.append((0, "R"))
    for sweep in range(sweeps):
        for i, direction in steps:
            Lv, Rv, W1, W2 = Lenv[i], Renv[i + 2], mpo[i], mpo[i + 1]
            shp = (A[i].shape[0], d, d, A[i + 1].shape[2])
            n = int(np.prod(shp))

            def apply(v, Lv=Lv, Rv=Rv, W1=W1, W2=W2, shp=shp):
                x = np.tensordot(Lv, v.reshape(shp), axes=(2, 0))          # w e s t b
                x = np.tensordot(x, W1, axes=([0, 2], [0, 3]))              # e t b v p
                x = np.tensordot(x, W2, axes=([3, 1], [0, 3]))              # e b p u q
                x = np.tensordot(x, Rv, axes=([3, 1], [0, 2]))              # e p q f
                return x.reshape(-1)

            if n <= 64:
                M = np.column_stack([apply(e) for e in np.eye(n, dtype=complex)])
                w, v = np.linalg.eigh((M + M.conj().T) / 2)
                energy, vec = float(w[0]), v[:, 0]
            else:
                th0 = np.einsum("asb,btc->astc", A[i], A[i + 1]).reshape(-1)
                op = spla.LinearOperator((n, n), matvec=apply, dtype=complex)
                w, v = spla.eigsh(op, k=1, which="SA", v0=th0, tol=1e-12)
                energy, vec = float(w[0]), v[:, 0]
            mat = vec.reshape(shp[0] * d, d * shp[3])
            U, S, Vh = np.linalg.svd(mat, full_matrices=False)
            keep = int(min(chi, max(1, np.sum(S > truncation * S[0]))))
            max_trunc = max(max_trunc, float(np.sum(S[keep:] ** 2) / np.sum(S ** 2)))
            S = S[:keep] / np.linalg.norm(S[:keep])
            U, Vh = U[:, :keep], Vh[:keep]
            if direction == "R":
                A[i] = U.reshape(shp[0], d, keep)
                A[i + 1] = (np.diag(S) @ Vh).reshape(keep, d, shp[3])
                Lenv[i + 1] = upd_left(Lenv[i], A[i], mpo[i])
            else:
                A[i] = (U @ np.diag(S)).reshape(shp[0], d, keep)
                A[i + 1] = Vh.reshape(keep, d, shp[3])
                Renv[i + 1] = upd_right(Renv[i + 2], A[i + 1], mpo[i + 1])
        history.append(energy)
        if sweep > 0 and abs(history[-1] - history[-2]) < tol:
            break
    mps = MPS(A)
    return energy, mps, {"energies": history, "max_truncation": max_trunc, "sweeps": len(history)}


# --------------------------------------------------------- variational Monte Carlo (RBM)
def _bits(idx: np.ndarray, n: int) -> np.ndarray:
    """Integer basis states -> spins +/-1; site 0 is the most significant bit and ``0 = up``."""
    shifts = np.arange(n - 1, -1, -1)
    return 1.0 - 2.0 * ((idx[:, None] >> shifts) & 1)


@dataclass
class RBMState:
    """Restricted Boltzmann machine wave function (real parameters) on ``n`` spins-1/2.

    ``psi(s) = exp(a . s) prod_j 2 cosh(b_j + sum_i W_ji s_i)``, ``s_i = +/-1``.
    Real parameters represent positive (stoquastic) ground states, such as
    the transverse-field Ising model or the ferromagnetic Heisenberg model.
    """

    n: int
    alpha: int = 2
    seed: int = 0
    a: np.ndarray = field(init=False)
    b: np.ndarray = field(init=False)
    W: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        m = self.alpha * self.n
        self.a = np.zeros(self.n)
        self.b = np.zeros(m)
        self.W = 0.01 * rng.normal(size=(m, self.n))

    @property
    def n_params(self) -> int:
        return self.n + self.W.shape[0] + self.W.size

    def get_params(self) -> np.ndarray:
        return np.concatenate([self.a, self.b, self.W.ravel()])

    def set_params(self, p: np.ndarray) -> None:
        n, m = self.n, self.W.shape[0]
        self.a, self.b, self.W = p[:n].copy(), p[n:n + m].copy(), p[n + m:].reshape(m, n).copy()

    def log_psi(self, s: np.ndarray) -> np.ndarray:
        theta = s @ self.W.T + self.b
        return s @ self.a + np.sum(np.logaddexp(theta, -theta), axis=1)

    def log_derivatives(self, s: np.ndarray) -> np.ndarray:
        theta = s @ self.W.T + self.b
        th = np.tanh(theta)
        return np.concatenate([s, th, (th[:, :, None] * s[:, None, :]).reshape(len(s), -1)], axis=1)


def vmc_ground_state(H: sps.spmatrix, n: int, *, alpha: int = 2, iterations: int = 300, samples: int = 1000,
                     chains: int = 32, lr: float = 0.05, diag_shift: float = 1e-3, seed: int = 0,
                     burn: int = 50, verbose: bool = False) -> Tuple[float, RBMState, List[float]]:
    """Ground state of a sparse spin-1/2 Hamiltonian by variational Monte Carlo.

    Samples ``|psi(s)|^2`` with single-spin-flip Metropolis, evaluates local
    energies from the sparse Hamiltonian's connectivity, and updates the RBM
    parameters by stochastic reconfiguration (natural gradient). ``H`` must be
    real symmetric and act on ``n`` spins (``2^n`` states, so ``n <~ 20``).

    Returns ``(energy_estimate, state, energy_history)``. The energy estimate
    is the mean of the last tenth of the iterations.
    """
    rng = np.random.default_rng(seed)
    H = sps.csr_matrix(H)
    if H.shape[0] != 2 ** n:
        raise ValueError("H must act on n spins-1/2")
    psi = RBMState(n, alpha, seed)
    idx = rng.integers(0, 2 ** n, size=chains)
    s = _bits(idx, n)
    history: List[float] = []
    per_chain = int(np.ceil(samples / chains))
    sweeps_between = max(1, n // 2)

    def metropolis(steps: int) -> None:
        nonlocal s
        lp = psi.log_psi(s)
        for _ in range(steps):
            site = rng.integers(0, n, size=chains)
            s2 = s.copy()
            s2[np.arange(chains), site] *= -1
            lp2 = psi.log_psi(s2)
            acc = np.log(rng.random(chains) + 1e-300) < 2 * (lp2 - lp)
            s = np.where(acc[:, None], s2, s)
            lp = np.where(acc, lp2, lp)

    metropolis(burn * sweeps_between)
    for it in range(iterations):
        batch = []
        for _ in range(per_chain):
            metropolis(sweeps_between)
            batch.append(s.copy())
        S = np.concatenate(batch, axis=0)                              # (N, n)
        idx = np.round(((1.0 - S) / 2.0) @ (2.0 ** np.arange(n - 1, -1, -1))).astype(np.int64)
        # local energy: E_loc(s) = sum_s' H[s, s'] psi(s')/psi(s)
        starts, ends = H.indptr[idx], H.indptr[idx + 1]
        counts = ends - starts
        rows = np.repeat(np.arange(len(idx)), counts)
        flat = np.concatenate([np.arange(a, b) for a, b in zip(starts, ends)])
        cols = H.indices[flat]
        vals = H.data[flat]
        uniq, inv = np.unique(cols, return_inverse=True)
        lp_u = psi.log_psi(_bits(uniq, n))
        lp_s = psi.log_psi(S)
        ratio = np.exp(lp_u[inv] - lp_s[rows])
        Eloc = np.bincount(rows, weights=vals * ratio, minlength=len(idx))
        E = float(np.mean(Eloc))
        history.append(E)
        O = psi.log_derivatives(S)
        Om = O.mean(axis=0)
        dO = O - Om
        F = dO.T @ (Eloc - E) / len(S)
        Smat = dO.T @ dO / len(S) + diag_shift * np.eye(O.shape[1])
        step = np.linalg.solve(Smat, F)
        psi.set_params(psi.get_params() - lr * step)
        if verbose and it % 20 == 0:
            print(f"iter {it:4d}  E = {E:.6f}")
    tail = max(1, iterations // 10)
    return float(np.mean(history[-tail:])), psi, history


__all__ = [
    "spin_operators", "pauli", "op_at", "heisenberg_chain", "tfim_chain", "xxz_chain", "hubbard_dimer_free",
    "exact_diagonalization", "expectation", "density_matrix", "partial_trace", "von_neumann_entropy",
    "purity", "fidelity", "trace_distance", "entanglement_entropy", "thermal_state",
    "LindbladSolver", "QuantumCircuit", "evolve_state", "trotter_step_evolve",
    "MPS", "mpo_nearest_neighbour", "dmrg", "RBMState", "vmc_ground_state",
]