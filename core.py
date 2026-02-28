"""
Core functions for modular commutator computation.

Shared by all scripts in this package. Contains:
  - Hamiltonian construction (Ising with optional DM interaction)
  - Ground state extraction via exact diagonalization
  - Partial trace, modular Hamiltonian, operator embedding
  - Partition utilities
  - Pauli decomposition (fast tensor contraction)

Author: Gray Karleski (computational assistance by Claude)
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
import itertools

# ============================================================
# Hamiltonian Construction
# ============================================================

def build_H(N, h, bc='pbc'):
    """Build the transverse-field Ising chain Hamiltonian.

    H = -sum_j sigma^z_j sigma^z_{j+1} - h sum_j sigma^x_j

    Parameters:
        N: number of sites
        h: transverse field strength
        bc: boundary condition ('pbc', 'apbc', or 'obc')

    Returns:
        CSR sparse matrix of dimension 2^N x 2^N
    """
    dim = 2**N
    rows, cols, vals = [], [], []
    for state in range(dim):
        diag = 0.0
        for j in range(N-1):
            s_j = 1 - 2*((state >> (N-1-j)) & 1)
            s_jp1 = 1 - 2*((state >> (N-2-j)) & 1)
            diag -= s_j * s_jp1
        if bc in ('pbc', 'apbc'):
            s_last = 1 - 2*(state & 1)
            s_first = 1 - 2*((state >> (N-1)) & 1)
            diag += s_last*s_first if bc == 'apbc' else -s_last*s_first
        rows.append(state); cols.append(state); vals.append(diag)
        for j in range(N):
            flipped = state ^ (1 << (N-1-j))
            rows.append(state); cols.append(flipped); vals.append(-h)
    return csr_matrix((vals, (rows, cols)), shape=(dim, dim))


def build_H_DM(N, h, D, bc='pbc'):
    """Build Ising chain with Dzyaloshinskii-Moriya interaction.

    H = -sum sigma^z_j sigma^z_{j+1} - h sum sigma^x_j
        + D sum (sigma^x_j sigma^y_{j+1} - sigma^y_j sigma^x_{j+1})

    The DM term breaks time-reversal symmetry.
    """
    dim = 2**N
    rows, cols, vals = [], [], []
    for state in range(dim):
        diag = 0.0
        for j in range(N-1):
            s_j = 1 - 2*((state >> (N-1-j)) & 1)
            s_jp1 = 1 - 2*((state >> (N-2-j)) & 1)
            diag -= s_j * s_jp1
        if bc == 'pbc':
            s_last = 1 - 2*(state & 1)
            s_first = 1 - 2*((state >> (N-1)) & 1)
            diag -= s_last*s_first
        rows.append(state); cols.append(state); vals.append(diag)
        for j in range(N):
            flipped = state ^ (1 << (N-1-j))
            rows.append(state); cols.append(flipped); vals.append(-h)
        if abs(D) > 1e-15:
            bonds = list(range(N-1))
            if bc == 'pbc': bonds.append(N-1)
            for j in bonds:
                jp1 = (j+1) % N
                bit_j = (state >> (N-1-j)) & 1
                bit_jp1 = (state >> (N-1-jp1)) & 1
                if bit_j != bit_jp1:
                    flipped = state ^ (1 << (N-1-j)) ^ (1 << (N-1-jp1))
                    sign_jp1 = 1 - 2*bit_jp1
                    sign_j = 1 - 2*bit_j
                    coeff = D * 1j * (sign_jp1 - sign_j)
                    if abs(coeff) > 1e-15:
                        rows.append(state); cols.append(flipped); vals.append(coeff)
    return csr_matrix((vals, (rows, cols)), shape=(dim, dim))


# ============================================================
# Ground State
# ============================================================

def ground_state(H, k=4, force_real=False):
    """Extract the ground state via sparse eigendecomposition.

    Returns: (eigenvalues, eigenvectors, ground_state_vector)
    """
    ev, evec = eigsh(H, k=k, which='SA')
    idx = np.argsort(ev)
    ev, evec = ev[idx], evec[:, idx]
    psi = evec[:, 0].copy()
    phase = np.exp(-1j*np.angle(psi[np.argmax(np.abs(psi))]))
    psi = psi * phase
    if force_real or np.max(np.abs(psi.imag)) < 1e-10:
        psi = psi.real.copy()
    return ev, evec, psi


def ground_state_simple(H):
    """Simplified ground state extraction returning only the vector."""
    ev, evec = eigsh(H, k=2, which='SA')
    idx = np.argsort(ev)
    psi = evec[:, idx[0]].copy()
    phase = np.exp(-1j*np.angle(psi[np.argmax(np.abs(psi))]))
    psi = psi * phase
    if np.max(np.abs(psi.imag)) < 1e-10:
        psi = psi.real.copy()
    return psi


# ============================================================
# Partial Trace and Modular Hamiltonian
# ============================================================

def ptrace(psi, N, keep):
    """Partial trace: compute rho_keep = Tr_{complement}(|psi><psi|).

    Parameters:
        psi: state vector of length 2^N
        N: total number of qubits
        keep: list of qubit indices to keep

    Returns:
        Reduced density matrix of dimension 2^|keep| x 2^|keep|
    """
    d_keep = 2**len(keep)
    trace = sorted(set(range(N)) - set(keep))
    t = psi.reshape([2]*N)
    t = np.transpose(t, list(keep) + trace)
    m = t.reshape(d_keep, -1)
    return m @ m.conj().T


def modham(rho, cut=1e-12):
    """Compute modular Hamiltonian K = -log(rho).

    Parameters:
        rho: density matrix
        cut: eigenvalue cutoff (eigenvalues below this are set to 0 in K)

    Returns:
        K: modular Hamiltonian matrix
        ev: eigenvalues of rho (for entropy computation)
    """
    ev, U = np.linalg.eigh(rho)
    mask = ev > cut
    lev = np.zeros_like(ev)
    lev[mask] = -np.log(ev[mask])
    return U @ np.diag(lev) @ U.conj().T, ev


def entropy(ev, cut=1e-15):
    """Von Neumann entropy from eigenvalues."""
    m = ev > cut
    return float(-np.sum(ev[m]*np.log(ev[m])))


# ============================================================
# Embedding
# ============================================================

def embed(K, N, sites):
    """Embed a subsystem operator into the full N-qubit Hilbert space.

    K acts on the qubits in 'sites'; identity on the complement.

    Parameters:
        K: operator on 2^|sites| dimensional space
        N: total number of qubits
        sites: list of qubit indices K acts on

    Returns:
        Full 2^N x 2^N operator
    """
    comp = sorted(set(range(N)) - set(sites))
    dim = 2**N
    Kp = np.kron(K, np.eye(2**len(comp)))
    perm = list(sites) + comp
    inv = [0]*N
    for i, p in enumerate(perm): inv[p] = i
    T = Kp.reshape([2]*N + [2]*N)
    fp = [inv[i] for i in range(N)] + [N + inv[i] for i in range(N)]
    return np.transpose(T, fp).reshape(dim, dim)


# ============================================================
# Partition Utilities
# ============================================================

def partition(N):
    """Default tripartition A, B, C of N sites into nearly equal parts."""
    if N % 3 == 0:
        s = N // 3
        return list(range(s)), list(range(s, 2*s)), list(range(2*s, N))
    base, rem = N // 3, N % 3
    sz = [base]*3
    for i in range(rem):
        sz[i] += 1
    a = 0
    A = list(range(a, a+sz[0])); a += sz[0]
    B = list(range(a, a+sz[1])); a += sz[1]
    C = list(range(a, a+sz[2]))
    return A, B, C


# ============================================================
# Modular Commutator Computation
# ============================================================

def compute_modular_commutator(psi, N, A, B, C):
    """Compute the full modular commutator analysis for a state.

    Returns dict with J, commutator norms, entropies, etc.
    """
    AB, BC = sorted(A+B), sorted(B+C)
    dim = 2**N

    rho_AB = ptrace(psi, N, AB)
    rho_BC = ptrace(psi, N, BC)
    rho_A = ptrace(psi, N, A)
    rho_B = ptrace(psi, N, B)
    rho_C = ptrace(psi, N, C)
    rho_half = ptrace(psi, N, list(range(N//2)))

    eAB = np.linalg.eigvalsh(rho_AB)
    eBC = np.linalg.eigvalsh(rho_BC)
    eA = np.linalg.eigvalsh(rho_A)
    eB = np.linalg.eigvalsh(rho_B)
    eC = np.linalg.eigvalsh(rho_C)
    ehalf = np.linalg.eigvalsh(rho_half)

    S = {k: entropy(v) for k, v in
         zip(['AB', 'BC', 'A', 'B', 'C', 'half'],
             [eAB, eBC, eA, eB, eC, ehalf])}

    K_AB, _ = modham(rho_AB)
    K_BC, _ = modham(rho_BC)
    K_AB_f = embed(K_AB, N, AB)
    K_BC_f = embed(K_BC, N, BC)
    comm = K_AB_f @ K_BC_f - K_BC_f @ K_AB_f

    J = float((1j * (psi.conj() @ comm @ psi)).real)
    cf = float(np.linalg.norm(comm, 'fro'))
    co = float(np.linalg.norm(comm, 2))
    prod = float(np.real(psi.conj() @ K_AB_f @ K_BC_f @ psi))
    ekab = float(np.real(psi.conj() @ K_AB_f @ psi))
    ekbc = float(np.real(psi.conj() @ K_BC_f @ psi))

    return {
        'J': J,
        'S_A': S['A'], 'S_B': S['B'], 'S_C': S['C'],
        'S_AB': S['AB'], 'S_BC': S['BC'], 'S_half': S['half'],
        'I_ACB': S['AB'] + S['BC'] - S['B'],
        'comm_fro': cf, 'comm_op': co,
        'K_AB_norm': float(np.max(np.abs(np.linalg.eigvalsh(K_AB)))),
        'K_BC_norm': float(np.max(np.abs(np.linalg.eigvalsh(K_BC)))),
        'KAKBC_prod': prod, 'KAKBC_conn': prod - ekab*ekbc,
        'partition': {'A': A, 'B': B, 'C': C},
    }


# ============================================================
# Pauli Decomposition
# ============================================================

I2 = np.eye(2, dtype=complex)
sx = np.array([[0, 1], [1, 0]], dtype=complex)
sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
sz = np.array([[1, 0], [0, -1]], dtype=complex)
paulis = [I2, sx, sy, sz]
pauli_labels = ['I', 'X', 'Y', 'Z']


def pauli_decompose_fast(M, N):
    """Fast Pauli decomposition using iterative tensor contraction.

    For an N-qubit operator M, decomposes M = sum_P c_P P where P ranges
    over all 4^N Pauli strings. Uses O(N * 4^N) operations.

    Parameters:
        M: operator matrix (2^N x 2^N, complex)
        N: number of qubits

    Returns:
        coeffs: array of shape (4,)*N with Pauli coefficients
    """
    dim = 2**N
    T = M.reshape([2]*N + [2]*N)
    pauli_T = [p.T for p in paulis]
    current = T.copy()

    for site in range(N):
        n_remaining = N - site
        row_axis = site
        col_axis = site + n_remaining
        axes_order = list(range(current.ndim))
        axes_order.remove(col_axis)
        axes_order.remove(row_axis)
        axes_order.extend([row_axis, col_axis])
        current = np.transpose(current, axes_order)
        base_shape = current.shape[:-2]
        current_flat = current.reshape(-1, 2, 2)
        new_shape = base_shape + (4,)
        result = np.zeros(new_shape, dtype=complex)
        for a in range(4):
            result_flat = np.sum(
                current_flat * pauli_T[a].reshape(1, 2, 2), axis=(1, 2))
            result[..., a] = result_flat.reshape(base_shape)
        ndim = result.ndim
        axes_order2 = list(range(site)) + [ndim-1] + list(range(site, ndim-1))
        current = np.transpose(result, axes_order2)

    coeffs = current / dim
    return coeffs


def body_weights_from_coeffs(coeffs, N):
    """Compute body weights (k-local fractions) from Pauli coefficients.

    Returns:
        body_w: array of length N+1 with sum |c_P|^2 for each body count k
    """
    body_w = np.zeros(N+1)
    it = np.nditer(coeffs, flags=['multi_index'])
    while not it.finished:
        idx = it.multi_index
        body = sum(1 for a in idx if a != 0)
        body_w[body] += abs(complex(it[0]))**2
        it.iternext()
    return body_w


def pauli_decompose_naive(M, N):
    """Naive Pauli decomposition (for N <= 6). Returns body weights."""
    dim = 2**N
    body_w = np.zeros(N+1)
    for indices in itertools.product(range(4), repeat=N):
        P = paulis[indices[0]]
        for i in range(1, N):
            P = np.kron(P, paulis[indices[i]])
        c = np.trace(M @ P) / dim
        body = sum(1 for i in indices if i != 0)
        body_w[body] += abs(c)**2
    return body_w
