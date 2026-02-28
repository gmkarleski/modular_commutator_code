"""
07_highprec_j0.py — High-precision validation of J=0 conjecture using mpmath.

Reproduces:
  - Section 1.2: J=0 verified to 40-digit precision for random complex states
  - Tests pathological states (GHZ with complex phase, W-like)

Requires: mpmath (pip install mpmath)

N=4 (16-dim) for tractability at 40 decimal digits.
"""
import mpmath
mpmath.mp.dps = 40

import random, time

def mp_ptrace(psi, N, keep):
    nk = len(keep); nc = N - nk
    comp = sorted(set(range(N)) - set(keep))
    dim_k = 2**nk; dim_c = 2**nc
    rho = mpmath.zeros(dim_k, dim_k)
    for idx_k1 in range(dim_k):
        for idx_k2 in range(dim_k):
            val = mpmath.mpc(0)
            for idx_c in range(dim_c):
                k1_bits = [(idx_k1 >> (nk-1-i)) & 1 for i in range(nk)]
                k2_bits = [(idx_k2 >> (nk-1-i)) & 1 for i in range(nk)]
                c_bits = [(idx_c >> (nc-1-i)) & 1 for i in range(nc)]
                full_ket = [0]*N; full_bra = [0]*N
                for i, s in enumerate(keep):
                    full_ket[s] = k1_bits[i]; full_bra[s] = k2_bits[i]
                for i, s in enumerate(comp):
                    full_ket[s] = c_bits[i]; full_bra[s] = c_bits[i]
                ket_idx = sum(full_ket[j] << (N-1-j) for j in range(N))
                bra_idx = sum(full_bra[j] << (N-1-j) for j in range(N))
                val += psi[ket_idx] * mpmath.conj(psi[bra_idx])
            rho[idx_k1, idx_k2] = val
    return rho

def mp_modham(rho, dim, cut=mpmath.mpf('1e-35')):
    E, V = mpmath.eighe(rho)
    K = mpmath.zeros(dim, dim)
    for i in range(dim):
        logev = -mpmath.log(E[i]) if E[i] > cut else mpmath.mpf(0)
        for r in range(dim):
            for c in range(dim):
                K[r, c] += logev * V[r, i] * mpmath.conj(V[c, i])
    return K

def mp_embed(K, N, sites):
    comp = sorted(set(range(N)) - set(sites))
    nk = len(sites); dim = 2**N; dim_k = 2**nk
    K_full = mpmath.zeros(dim, dim)
    for fi in range(dim):
        for fj in range(dim):
            k_bits_i = [(fi >> (N-1-s)) & 1 for s in sites]
            k_bits_j = [(fj >> (N-1-s)) & 1 for s in sites]
            c_bits_i = [(fi >> (N-1-s)) & 1 for s in comp]
            c_bits_j = [(fj >> (N-1-s)) & 1 for s in comp]
            if c_bits_i != c_bits_j: continue
            idx_i = sum(k_bits_i[q] << (nk-1-q) for q in range(nk))
            idx_j = sum(k_bits_j[q] << (nk-1-q) for q in range(nk))
            K_full[fi, fj] = K[idx_i, idx_j]
    return K_full

random.seed(42)
N = 4; dim = 2**N
A, B, C_part = [0], [1, 2], [3]
AB, BC = sorted(A + B), sorted(B + C_part)

print(f"J=0 conjecture test: random complex states, N={N}, {mpmath.mp.dps} digits")
print("=" * 70)

max_imJ = mpmath.mpf(0)
for trial in range(10):
    t0 = time.time()
    psi = []
    for i in range(dim):
        re = mpmath.mpf(random.gauss(0, 1))
        im = mpmath.mpf(random.gauss(0, 1))
        psi.append(mpmath.mpc(re, im))
    norm = mpmath.sqrt(sum(abs(p)**2 for p in psi))
    psi = [p/norm for p in psi]

    rho_AB = mp_ptrace(psi, N, AB)
    rho_BC = mp_ptrace(psi, N, BC)
    K_AB = mp_modham(rho_AB, 2**len(AB))
    K_BC = mp_modham(rho_BC, 2**len(BC))
    K_AB_full = mp_embed(K_AB, N, AB)
    K_BC_full = mp_embed(K_BC, N, BC)

    KBC_psi = [mpmath.mpc(0)] * dim
    for i in range(dim):
        for j in range(dim):
            KBC_psi[i] += K_BC_full[i, j] * psi[j]

    KABKBC_psi = [mpmath.mpc(0)] * dim
    for i in range(dim):
        for j in range(dim):
            KABKBC_psi[i] += K_AB_full[i, j] * KBC_psi[j]

    val = sum(mpmath.conj(psi[i]) * KABKBC_psi[i] for i in range(dim))
    J = 2 * mpmath.im(val)

    elapsed = time.time() - t0
    im_part = abs(mpmath.im(val))
    if im_part > max_imJ: max_imJ = im_part

    print(f"  Trial {trial}: Im(<K_AB K_BC>) = {mpmath.nstr(mpmath.im(val), 8)}, "
          f"|J| = {float(abs(J)):.2e}, time={elapsed:.1f}s")

print(f"\nMax |Im(<K_AB K_BC>)| across all trials: {float(max_imJ):.2e}")
print(f"This is {'CONSISTENT' if max_imJ < mpmath.mpf('1e-30') else 'INCONSISTENT'} with J=0 conjecture")

# Pathological states
print("\n\nPathological state tests:")

# GHZ-like with complex phase
psi_ghz = [mpmath.mpc(0)] * dim
psi_ghz[0] = mpmath.mpc(1, 0) / mpmath.sqrt(2)
psi_ghz[dim-1] = mpmath.mpc(0, 1) / mpmath.sqrt(2)

rho_AB = mp_ptrace(psi_ghz, N, AB)
rho_BC = mp_ptrace(psi_ghz, N, BC)
K_AB = mp_modham(rho_AB, 2**len(AB))
K_BC = mp_modham(rho_BC, 2**len(BC))
K_AB_full = mp_embed(K_AB, N, AB)
K_BC_full = mp_embed(K_BC, N, BC)

KBC_psi = [sum(K_BC_full[i,j]*psi_ghz[j] for j in range(dim)) for i in range(dim)]
KABKBC_psi = [sum(K_AB_full[i,j]*KBC_psi[j] for j in range(dim)) for i in range(dim)]
val = sum(mpmath.conj(psi_ghz[i]) * KABKBC_psi[i] for i in range(dim))
J = 2 * mpmath.im(val)
print(f"  GHZ with i: Im = {mpmath.nstr(mpmath.im(val), 8)}, |J| = {float(abs(J)):.2e}")

# W-like with complex coefficients
psi_w = [mpmath.mpc(0)] * dim
psi_w[0b1000] = mpmath.mpc(1, 1) / mpmath.sqrt(6)
psi_w[0b0100] = mpmath.mpc(1, -1) / mpmath.sqrt(6)
psi_w[0b0010] = mpmath.mpc(-1, 1) / mpmath.sqrt(6)
norm_w = mpmath.sqrt(sum(abs(p)**2 for p in psi_w))
psi_w = [p/norm_w for p in psi_w]

rho_AB = mp_ptrace(psi_w, N, AB)
rho_BC = mp_ptrace(psi_w, N, BC)
K_AB = mp_modham(rho_AB, 2**len(AB))
K_BC = mp_modham(rho_BC, 2**len(BC))
K_AB_full = mp_embed(K_AB, N, AB)
K_BC_full = mp_embed(K_BC, N, BC)

KBC_psi = [sum(K_BC_full[i,j]*psi_w[j] for j in range(dim)) for i in range(dim)]
KABKBC_psi = [sum(K_AB_full[i,j]*KBC_psi[j] for j in range(dim)) for i in range(dim)]
val = sum(mpmath.conj(psi_w[i]) * KABKBC_psi[i] for i in range(dim))
J = 2 * mpmath.im(val)
print(f"  W-like complex: Im = {mpmath.nstr(mpmath.im(val), 8)}, |J| = {float(abs(J)):.2e}")
