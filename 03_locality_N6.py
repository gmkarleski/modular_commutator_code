"""
03_locality_N6.py — Pauli locality decomposition for N=6 across the transition.

Reproduces:
  - Section 3.3: N=6 locality table (4,096 Pauli strings)

Uses naive O(4^N) decomposition (fast enough for N=6).

Output: locality_hdep.json
"""
import numpy as np
from scipy.sparse.linalg import eigsh
import itertools, json, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from core import build_H, ptrace, modham, embed, paulis

def gs(H):
    ev, evec = eigsh(H, k=2, which='SA')
    idx = np.argsort(ev)
    return evec[:, idx[0]].real.copy()

N = 6
A, B, C = [0, 1], [2, 3], [4, 5]
AB, BC = sorted(A+B), sorted(B+C)
dim = 2**N

h_vals = [0.2, 0.5, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5, 2.0]
results = []

print(f"N={N} Pauli locality decomposition (naive, 4096 strings)")
print(f"Partition: A={A}, B={B}, C={C}")
print("=" * 60)

for h in h_vals:
    psi = gs(build_H(N, h))
    K_AB = modham(ptrace(psi, N, AB))[0]
    K_BC = modham(ptrace(psi, N, BC))[0]
    comm = embed(K_AB, N, AB) @ embed(K_BC, N, BC) - embed(K_BC, N, BC) @ embed(K_AB, N, AB)
    comm = comm.astype(complex)

    body_w = np.zeros(N+1)
    for indices in itertools.product(range(4), repeat=N):
        P = paulis[indices[0]]
        for i in range(1, N):
            P = np.kron(P, paulis[indices[i]])
        c = np.trace(comm @ P) / dim
        body = sum(1 for i in indices if i != 0)
        body_w[body] += abs(c)**2

    total = sum(body_w)
    fracs = {b: float(body_w[b]/total) if total > 0 else 0 for b in range(N+1)}
    results.append({
        'h': h, 'fracs': fracs, 'total': float(total),
        'fro': float(np.linalg.norm(comm, 'fro'))
    })
    nonzero = [(b, fracs[b]) for b in range(N+1) if fracs[b] > 0.005]
    print(f"h={h:.1f}: " + " ".join(f"{b}b:{f:.1%}" for b, f in nonzero))

outdir = os.path.dirname(__file__)
with open(os.path.join(outdir, 'locality_hdep.json'), 'w') as f:
    json.dump(results, f, indent=2)
print("\nSaved to locality_hdep.json")
