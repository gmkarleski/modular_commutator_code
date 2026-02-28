"""
05_chiral_dm.py — DM Ising chain: J=0 for chiral systems + spectral analysis.

Reproduces:
  - Section 1.5: J=0 for DM Ising chain across D values
  - Section 1.5: Float64 chiral odd moments (later shown to be noise)
  - Section 4.2: Cross-state J is nonzero (control experiment)

Output: chiral_results.json, chiral_analysis.json
"""
import numpy as np
from scipy.sparse.linalg import eigsh
import json, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from core import (build_H_DM, ptrace, modham, entropy, partition, embed)

def ground_state_dm(H, k=4):
    ev, evec = eigsh(H, k=k, which='SA')
    idx = np.argsort(ev)
    psi = evec[:, idx[0]].copy()
    phase = np.exp(-1j*np.angle(psi[np.argmax(np.abs(psi))]))
    psi = psi * phase
    return ev[idx], psi

def compute_J_dm(N, h, D):
    H = build_H_DM(N, h, D)
    ev, psi = ground_state_dm(H)
    A, B, C = partition(N)
    AB, BC = sorted(A+B), sorted(B+C)
    rho_AB = ptrace(psi, N, AB); rho_BC = ptrace(psi, N, BC)
    ehalf = np.linalg.eigvalsh(ptrace(psi, N, list(range(N//2))))
    K_AB = modham(rho_AB)[0]; K_BC = modham(rho_BC)[0]
    K_AB_f = embed(K_AB, N, AB); K_BC_f = embed(K_BC, N, BC)
    comm = K_AB_f @ K_BC_f - K_BC_f @ K_AB_f
    J = float((1j * (psi.conj() @ comm @ psi)).real)
    is_complex = np.max(np.abs(psi.imag)) > 1e-8
    S_half = entropy(ehalf)
    return {'J': J, 'S_half': S_half, 'gap': float(ev[1]-ev[0]),
            'is_complex': is_complex, 'E0': float(ev[0])}

# =====================================================================
print("="*60)
print("CHIRAL ISING: J vs D at h=1")
print("="*60)

D_vals = [0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0]
results = {}

for N in [8, 10]:
    key = f'N{N}'
    results[key] = []
    print(f"\nN={N}:")
    print(f"{'D':>6} {'J':>12} {'c- = -3J/pi':>14} {'S_half':>8} {'gap':>8} {'complex':>8}")
    for D in D_vals:
        r = compute_J_dm(N, 1.0, D)
        c_minus = -3*r['J']/np.pi
        results[key].append({**r, 'D': D, 'c_minus': c_minus})
        print(f"{D:6.2f} {r['J']:12.6f} {c_minus:14.6f} {r['S_half']:8.4f} "
              f"{r['gap']:8.4f} {r['is_complex']!s:>8}")

# =====================================================================
print("\n" + "="*60)
print("CHIRAL ISING: J vs h at D=0.3")
print("="*60)

h_vals = [0.4, 0.6, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.5, 2.0]
for N in [8, 10]:
    key = f'N{N}_hscan'
    results[key] = []
    print(f"\nN={N}, D=0.3:")
    for h in h_vals:
        r = compute_J_dm(N, h, 0.3)
        c_minus = -3*r['J']/np.pi
        results[key].append({**r, 'h': h, 'c_minus': c_minus})
        print(f"  h={h:.2f}: J={r['J']:.8f}")

outdir = os.path.dirname(__file__)
with open(os.path.join(outdir, 'chiral_results.json'), 'w') as f:
    json.dump(results, f, indent=2, default=str)
print("\nSaved to chiral_results.json")

# =====================================================================
print("\n" + "="*60)
print("FLOAT64 CHIRAL MOMENTS (N=8)")
print("="*60)
print("NOTE: These are numerical artifacts at float64 precision.")
print("See 08_highprec_chiral.py for 50-digit validation.")

chiral_data = {}
for label, D in [('ising_h1', 0.0), ('dm_h1_d05', 0.5)]:
    N = 8
    if N == 8:
        A, B, C = [0,1,2], [3,4], [5,6,7]
    H = build_H_DM(N, 1.0, D).toarray()
    eall, vall = np.linalg.eigh(H)
    psi = vall[:, 0]
    AB, BC = sorted(A+B), sorted(B+C)
    K_AB = modham(ptrace(psi, N, AB))[0]
    K_BC = modham(ptrace(psi, N, BC))[0]
    K_AB_f = embed(K_AB, N, AB); K_BC_f = embed(K_BC, N, BC)
    comm = K_AB_f @ K_BC_f - K_BC_f @ K_AB_f
    eigs = np.imag(np.linalg.eigvals(comm))
    chiral_data[label] = {'eigs_imag': eigs.tolist(), 'D': D}
    print(f"\nD={D}:")
    for k in [3, 5, 7]:
        mk = np.sum((1j * eigs)**k)
        print(f"  Im(Tr(C^{k})) = {np.imag(mk):.6e} (float64 -- likely noise)")

with open(os.path.join(outdir, 'chiral_analysis.json'), 'w') as f:
    json.dump(chiral_data, f, indent=2)
print("\nSaved to chiral_analysis.json")
