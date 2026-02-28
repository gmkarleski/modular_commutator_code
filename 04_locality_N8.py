"""
04_locality_N8.py — Pauli locality decomposition for N=8.

Reproduces:
  - Section 3.3: N=8 locality tables (65,536 Pauli strings)
    - Partition A3B2C3: A=[0,1,2], B=[3,4], C=[5,6,7]
    - Partition A2B4C2: A=[0,1], B=[2,3,4,5], C=[6,7]
  - Boundary fraction analysis

Uses optimized tensor contraction: O(N * 4^N) ~ 0.1s per h-value.

Output: locality_N8.json, locality_N8_v2.json
"""
import numpy as np
from scipy.sparse.linalg import eigsh
import json, time, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from core import build_H, ptrace, modham, embed, pauli_decompose_fast, body_weights_from_coeffs

def gs(H):
    ev, evec = eigsh(H, k=2, which='SA')
    idx = np.argsort(ev)
    return evec[:, idx[0]].real.copy()

N = 8
h_vals = [0.2, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0]

# ============================================================
# Part 1: A3B2C3 partition
# ============================================================
A = [0, 1, 2]; B = [3, 4]; C = [5, 6, 7]
AB, BC = sorted(A+B), sorted(B+C)

print(f"N={N} Pauli locality decomposition (tensor contraction)")
print(f"Partition: A={A}, B={B}, C={C}")
print(f"4^{N} = {4**N} Pauli strings")
print("=" * 60)

results_A3B2C3 = []
for h in h_vals:
    t0 = time.time()
    psi = gs(build_H(N, h))
    K_AB = modham(ptrace(psi, N, AB))[0]
    K_BC = modham(ptrace(psi, N, BC))[0]
    comm = (embed(K_AB, N, AB) @ embed(K_BC, N, BC) -
            embed(K_BC, N, BC) @ embed(K_AB, N, AB)).astype(complex)

    coeffs = pauli_decompose_fast(comm, N)
    body_w = body_weights_from_coeffs(coeffs, N)
    total = np.sum(body_w)
    fracs = {b: float(body_w[b]/total) if total > 0 else 0 for b in range(N+1)}
    elapsed = time.time() - t0

    results_A3B2C3.append({
        'h': h, 'N': N, 'fracs': fracs,
        'total': float(total), 'fro': float(np.linalg.norm(comm, 'fro')),
        'time': elapsed
    })
    nonzero = [(b, fracs[b]) for b in range(N+1) if fracs[b] > 0.005]
    print(f"h={h:.1f}: " + " ".join(f"{b}b:{f:.1%}" for b, f in nonzero) +
          f"  ({elapsed:.1f}s)")

outdir = os.path.dirname(__file__)
with open(os.path.join(outdir, 'locality_N8.json'), 'w') as f:
    json.dump(results_A3B2C3, f, indent=2)
print("Saved to locality_N8.json")

# ============================================================
# Part 2: Both partitions with boundary analysis
# ============================================================
print("\n" + "=" * 60)
print("Two partitions with boundary analysis")
print("=" * 60)

partitions = {
    'A3B2C3': {'A': [0,1,2], 'B': [3,4], 'C': [5,6,7]},
    'A2B4C2': {'A': [0,1], 'B': [2,3,4,5], 'C': [6,7]},
}

all_results = {}
for pname, parts in partitions.items():
    A, B, C = parts['A'], parts['B'], parts['C']
    AB, BC = sorted(A+B), sorted(B+C)
    print(f"\nPartition: {pname} -- A={A}, B={B}, C={C}")

    # Boundary sites (adjacent to partition cuts, including PBC)
    boundary_sites = set([A[-1], B[0], B[-1], C[0], C[-1], A[0]])

    results = []
    for h in h_vals:
        t0 = time.time()
        psi = gs(build_H(N, h))
        K_AB = modham(ptrace(psi, N, AB))[0]
        K_BC = modham(ptrace(psi, N, BC))[0]
        comm = (embed(K_AB, N, AB) @ embed(K_BC, N, BC) -
                embed(K_BC, N, BC) @ embed(K_AB, N, AB)).astype(complex)

        coeffs = pauli_decompose_fast(comm, N)

        body_w = np.zeros(N+1)
        boundary_w = 0.0

        it = np.nditer(coeffs, flags=['multi_index'])
        while not it.finished:
            idx = it.multi_index
            c2 = abs(complex(it[0]))**2
            body = sum(1 for a in idx if a != 0)
            body_w[body] += c2
            active_sites = set(i for i, a in enumerate(idx) if a != 0)
            if body > 0 and active_sites.issubset(boundary_sites):
                boundary_w += c2
            it.iternext()

        total = np.sum(body_w)
        fracs = {b: float(body_w[b]/total) if total > 0 else 0 for b in range(N+1)}
        bfrac = float(boundary_w / total) if total > 0 else 0

        result = {
            'h': h, 'N': N, 'partition': pname,
            'fracs': fracs, 'boundary_frac': bfrac,
            'total': float(total), 'fro': float(np.linalg.norm(comm, 'fro')),
        }
        results.append(result)

        nonzero = [(b, fracs[b]) for b in range(N+1) if fracs[b] > 0.005]
        print(f"  h={h:.1f}: " + " ".join(f"{b}b:{f:.1%}" for b, f in nonzero) +
              f"  | boundary={bfrac:.1%}")

    all_results[pname] = results

with open(os.path.join(outdir, 'locality_N8_v2.json'), 'w') as f:
    json.dump(all_results, f, indent=2)
print("\nSaved to locality_N8_v2.json")
