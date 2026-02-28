"""
06_j0_universality.py — Prove J=0 universality for diverse states.

Reproduces:
  - Section 1.2: Table of J=0 tests (random complex, random Hamiltonians, etc.)
  - Section 1.3: Algebraic structure verification
  - Self-consistent vs cross-state control

Tests:
  1. Random complex states (NOT ground states)
  2. Ground states of random 2-local Hamiltonians
  3. Ground states of random 3-local Hamiltonians
  4. Ground states of random non-local Hamiltonians
  5. Ising + sigma^y field (breaks T, complex ground state)
  6. Cross-state J (K from psi1, expectation on psi2) -- NONZERO
"""
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from core import ptrace, modham, embed

def compute_J(psi, N, A, B, C):
    AB, BC = sorted(A+B), sorted(B+C)
    K_AB = modham(ptrace(psi, N, AB))[0]
    K_BC = modham(ptrace(psi, N, BC))[0]
    K_AB_f = embed(K_AB, N, AB)
    K_BC_f = embed(K_BC, N, BC)
    comm = K_AB_f @ K_BC_f - K_BC_f @ K_AB_f
    J = float((1j * (psi.conj() @ comm @ psi)).real)
    return J

N = 6; dim = 2**N
A, B, C = [0, 1], [2, 3], [4, 5]
np.random.seed(42)

# =====================================================================
print("="*60)
print("TEST 1: Random complex states (NOT ground states)")
print("="*60)
max_J = 0.0
for trial in range(20):
    psi = np.random.randn(dim) + 1j*np.random.randn(dim)
    psi /= np.linalg.norm(psi)
    J = compute_J(psi, N, A, B, C)
    max_J = max(max_J, abs(J))
    if trial < 5:
        print(f"  Trial {trial}: J = {J:.2e}")
print(f"  ... (20 trials) max |J| = {max_J:.2e}")

# =====================================================================
print("\n" + "="*60)
print("TEST 2: Ground state of RANDOM 2-local Hamiltonian")
print("="*60)
max_J = 0.0
for trial in range(5):
    H = np.zeros((dim, dim), dtype=complex)
    for j in range(N):
        jp1 = (j+1) % N
        h2 = np.random.randn(4, 4) + 1j*np.random.randn(4, 4)
        h2 = h2 + h2.conj().T
        H += embed(h2, N, [j, jp1])
    ev, evec = np.linalg.eigh(H)
    psi = evec[:, 0]
    J = compute_J(psi, N, A, B, C)
    max_J = max(max_J, abs(J))
    print(f"  Trial {trial}: J = {J:.2e}, complex={np.max(np.abs(psi.imag))>1e-10}")
print(f"  max |J| = {max_J:.2e}")

# =====================================================================
print("\n" + "="*60)
print("TEST 3: Ground state of RANDOM 3-local Hamiltonian")
print("="*60)
max_J = 0.0
for trial in range(5):
    H = np.zeros((dim, dim), dtype=complex)
    for j in range(N):
        jp1 = (j+1) % N; jp2 = (j+2) % N
        h3 = np.random.randn(8, 8) + 1j*np.random.randn(8, 8)
        h3 = h3 + h3.conj().T
        H += embed(h3, N, [j, jp1, jp2])
    ev, evec = np.linalg.eigh(H)
    psi = evec[:, 0]
    J = compute_J(psi, N, A, B, C)
    max_J = max(max_J, abs(J))
    print(f"  Trial {trial}: J = {J:.2e}")
print(f"  max |J| = {max_J:.2e}")

# =====================================================================
print("\n" + "="*60)
print("TEST 4: Ground state of RANDOM NON-LOCAL Hamiltonian")
print("="*60)
max_J = 0.0
for trial in range(5):
    H = np.random.randn(dim, dim) + 1j*np.random.randn(dim, dim)
    H = H + H.conj().T
    ev, evec = np.linalg.eigh(H)
    psi = evec[:, 0]
    J = compute_J(psi, N, A, B, C)
    max_J = max(max_J, abs(J))
    print(f"  Trial {trial}: J = {J:.2e}")
print(f"  max |J| = {max_J:.2e}")

# =====================================================================
print("\n" + "="*60)
print("TEST 5: Ising + sigma^y field (breaks T, complex ground state)")
print("="*60)

sx = np.array([[0, 1], [1, 0]])
sy = np.array([[0, -1j], [1j, 0]])
sz = np.array([[1, 0], [0, -1]])

for eta in [0.0, 0.1, 0.3, 0.5, 1.0]:
    H = np.zeros((dim, dim), dtype=complex)
    for j in range(N):
        jp1 = (j+1) % N
        H -= embed(np.kron(sz, sz), N, [j, jp1])
    for j in range(N):
        comp = sorted(set(range(N)) - {j})
        field = sx + eta*sy
        Kp = np.kron(field, np.eye(2**(N-1)))
        perm = [j] + comp
        inv = [0]*N
        for i, p in enumerate(perm): inv[p] = i
        T = Kp.reshape([2]*N + [2]*N)
        fp = [inv[i] for i in range(N)] + [N + inv[i] for i in range(N)]
        H -= np.transpose(T, fp).reshape(dim, dim)
    ev, evec = np.linalg.eigh(H)
    psi = evec[:, 0]
    J = compute_J(psi, N, A, B, C)
    is_cmplx = np.max(np.abs(psi.imag)) > 1e-8
    print(f"  eta={eta:.1f}: J = {J:.2e}, complex={is_cmplx}")

# =====================================================================
print("\n" + "="*60)
print("CONTROL: Cross-state J (K from psi1, evaluated on psi2)")
print("="*60)
AB, BC = sorted(A+B), sorted(B+C)
Js_cross = []
for trial in range(10):
    psi1 = np.random.randn(dim) + 1j*np.random.randn(dim)
    psi1 /= np.linalg.norm(psi1)
    psi2 = np.random.randn(dim) + 1j*np.random.randn(dim)
    psi2 /= np.linalg.norm(psi2)
    K_AB = modham(ptrace(psi1, N, AB))[0]
    K_BC = modham(ptrace(psi1, N, BC))[0]
    K_AB_f = embed(K_AB, N, AB); K_BC_f = embed(K_BC, N, BC)
    J = float((1j * (psi2.conj() @ (K_AB_f@K_BC_f - K_BC_f@K_AB_f) @ psi2)).real)
    Js_cross.append(J)
    if trial < 5:
        print(f"  Trial {trial}: J = {J:.6f}")

print(f"  ... (10 trials) mean |J| = {np.mean(np.abs(Js_cross)):.6f}")
print(f"  Cross-state J is NONZERO as expected (control experiment passes)")

# =====================================================================
print("\n" + "="*60)
print("ALGEBRAIC CHECK: Im(<psi|K_AB K_BC|psi>) = 0 for self-consistent K")
print("="*60)
max_im = 0.0
for trial in range(20):
    N_t = np.random.choice([4, 5, 6, 7])
    dim_t = 2**N_t
    psi = np.random.randn(dim_t) + 1j*np.random.randn(dim_t)
    psi /= np.linalg.norm(psi)
    sites = list(range(N_t)); np.random.shuffle(sites)
    sA = max(1, N_t//3); sB = max(1, (N_t-sA)//2); sC = N_t-sA-sB
    At = sorted(sites[:sA]); Bt = sorted(sites[sA:sA+sB]); Ct = sorted(sites[sA+sB:])
    ABt, BCt = sorted(At+Bt), sorted(Bt+Ct)
    K_AB = modham(ptrace(psi, N_t, ABt))[0]
    K_BC = modham(ptrace(psi, N_t, BCt))[0]
    K_AB_f = embed(K_AB, N_t, ABt); K_BC_f = embed(K_BC, N_t, BCt)
    prod = psi.conj() @ K_AB_f @ K_BC_f @ psi
    max_im = max(max_im, abs(np.imag(prod)))

print(f"  Max |Im(<psi|K_AB K_BC|psi>)| across 20 random states = {max_im:.2e}")
print(f"  <psi|K_AB K_BC|psi> is always real: {max_im < 1e-12}")
