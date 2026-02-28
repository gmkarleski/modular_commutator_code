"""
02_norm_analysis.py — Frobenius norm normalization and cost of innerness.

Reproduces:
  - Section 3.1: Normalized Frobenius norm vs h (minimum at h=1)
  - Section 5: Cost of innerness, ||K_AB|| = -log(lambda_min)

Output: part1_results.json
"""
import numpy as np
from scipy.sparse.linalg import eigsh
import json, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from core import build_H, ptrace, modham, partition, embed

def ground_state_real(H):
    ev, evec = eigsh(H, k=2, which='SA')
    idx = np.argsort(ev)
    return ev[idx], evec[:, idx[0]].real.copy()

print("="*60)
print("PART 1a: Normalized Frobenius norm vs h")
print("="*60)

h_vals = [0.4, 0.6, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.6, 2.0]
norm_data = {}

for N in [8, 10]:
    norm_data[N] = []
    for h in h_vals:
        ev, psi = ground_state_real(build_H(N, h))
        A, B, C = partition(N)
        AB, BC = sorted(A+B), sorted(B+C)
        K_AB = modham(ptrace(psi, N, AB))[0]
        K_BC = modham(ptrace(psi, N, BC))[0]
        K_AB_f = embed(K_AB, N, AB)
        K_BC_f = embed(K_BC, N, BC)
        comm = K_AB_f @ K_BC_f - K_BC_f @ K_AB_f
        fro = np.linalg.norm(comm, 'fro')
        nfro = fro / (2**(N/2))
        norm_data[N].append({'h': h, 'raw_fro': float(fro), 'norm_fro': float(nfro)})
        print(f"  N={N}, h={h:.2f}: ||[K,K']||_F = {fro:.2f}, /2^(N/2) = {nfro:.4f}")
    min_e = min(norm_data[N], key=lambda x: x['norm_fro'])
    print(f"  -> Minimum at h={min_e['h']:.2f} ({min_e['norm_fro']:.4f})")

print("\n" + "="*60)
print("PART 1b: Cost of innerness diagnosis")
print("="*60)

cost_data = []
for N in [6, 8, 10, 12]:
    ev, psi = ground_state_real(build_H(N, 1.0))
    A, B, C = partition(N)
    AB = sorted(A+B)
    rho_AB = ptrace(psi, N, AB)
    K_AB = modham(rho_AB)[0]
    K_norm = float(np.max(np.abs(np.linalg.eigvalsh(K_AB))))
    eig_rho = np.linalg.eigvalsh(rho_AB)
    min_eig = float(np.min(eig_rho[eig_rho > 1e-12]))
    cost_data.append({
        'N': N, 'AB_size': len(AB), 'C_size': len(C),
        'ratio_AB_N': len(AB)/N, 'K_AB_norm': K_norm,
        'min_eig_rhoAB': min_eig, 'neg_log_min_eig': -np.log(min_eig),
        'rank_rhoAB': int(np.sum(eig_rho > 1e-12)),
        'max_rank': 2**len(C),
    })
    print(f"  N={N}: |AB|={len(AB)}, |C|={len(C)}, ratio={len(AB)/N:.3f}")
    print(f"    ||K_AB||={K_norm:.4f}, min(eig)={min_eig:.2e}, -log(min)={-np.log(min_eig):.4f}")
    print(f"    rank(rho_AB)={int(np.sum(eig_rho > 1e-12))}, max_rank={2**len(C)}")

print("\n  Verification: ||K_AB|| = -log(lambda_min(rho_AB))?")
for d in cost_data:
    match = abs(d['K_AB_norm'] - d['neg_log_min_eig']) < 0.001
    print(f"    N={d['N']}: ||K||={d['K_AB_norm']:.4f}, -log(lam_min)={d['neg_log_min_eig']:.4f}, match={match}")

outdir = os.path.dirname(__file__)
with open(os.path.join(outdir, 'part1_results.json'), 'w') as f:
    json.dump({'norm_data': {str(k): v for k, v in norm_data.items()}, 'cost_data': cost_data}, f, indent=2)
print("\nSaved to part1_results.json")
