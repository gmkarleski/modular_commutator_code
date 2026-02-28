"""
01_ising_scan.py — Groups A, B, C: Core Ising chain computations.

Reproduces:
  - Section 2: Entanglement entropy, Calabrese-Cardy central charge
  - Section 4: PBC vs APBC, CPT sectors
  - Section 5: Cost of innerness (partial)
  - Section 6: Connes pairing
  - Section 7: Finite-size scaling

Output: all_results.json
"""
import numpy as np
import time, json, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from core import (build_H, ground_state, ptrace, modham, entropy,
                  partition, embed, compute_modular_commutator)

def compute_point(N, h, bc='pbc', part=None):
    """Compute all quantities for one (N, h, bc) point."""
    t0 = time.time()
    H = build_H(N, h, bc)
    ev, evec, psi = ground_state(H)
    A, B, C = part if part else partition(N)
    AB, BC = sorted(A+B), sorted(B+C)

    rho_AB = ptrace(psi, N, AB); rho_BC = ptrace(psi, N, BC)
    rho_A = ptrace(psi, N, A); rho_B = ptrace(psi, N, B); rho_C = ptrace(psi, N, C)
    rho_half = ptrace(psi, N, list(range(N//2)))

    eAB, eBC = np.linalg.eigvalsh(rho_AB), np.linalg.eigvalsh(rho_BC)
    eA, eB, eC = np.linalg.eigvalsh(rho_A), np.linalg.eigvalsh(rho_B), np.linalg.eigvalsh(rho_C)
    ehalf = np.linalg.eigvalsh(rho_half)

    S = {k: entropy(v) for k, v in zip(['AB','BC','A','B','C','half'], [eAB, eBC, eA, eB, eC, ehalf])}

    K_AB, _ = modham(rho_AB); K_BC, _ = modham(rho_BC)
    K_AB_f = embed(K_AB, N, AB); K_BC_f = embed(K_BC, N, BC)
    comm = K_AB_f @ K_BC_f - K_BC_f @ K_AB_f

    J = float((1j*(psi.conj()@comm@psi)).real)
    cf = float(np.linalg.norm(comm, 'fro'))
    co = float(np.linalg.norm(comm, 2))
    prod = float(psi@K_AB_f@K_BC_f@psi)
    ekab = float(psi@K_AB_f@psi); ekbc = float(psi@K_BC_f@psi)

    return {
        'N': N, 'h': h, 'bc': bc,
        'E0': float(ev[0]), 'E1': float(ev[1]), 'gap': float(ev[1]-ev[0]),
        'S_A': S['A'], 'S_B': S['B'], 'S_C': S['C'],
        'S_AB': S['AB'], 'S_BC': S['BC'], 'S_half': S['half'],
        'I_ACB': S['AB']+S['BC']-S['B'],
        'J': J,
        'comm_fro': cf, 'comm_op': co,
        'K_AB_norm': float(np.max(np.abs(np.linalg.eigvalsh(K_AB)))),
        'K_BC_norm': float(np.max(np.abs(np.linalg.eigvalsh(K_BC)))),
        'KAKBC_prod': prod, 'KAKBC_conn': prod-ekab*ekbc,
        'partition': {'A': list(A), 'B': list(B), 'C': list(C)},
        'time': time.time()-t0,
    }

# =====================================================================
print("="*80)
print("GROUP A: Ising Transition Scan (PBC)")
print("="*80)

N_vals = [8, 10]
h_vals = [0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3, 1.5, 2.0]

results_a = []
for N in N_vals:
    for h in h_vals:
        r = compute_point(N, h)
        results_a.append(r)
        print(f"N={N:>2} h={h:.2f}: S_half={r['S_half']:.4f} ||[K,K']||_F={r['comm_fro']:.2f} "
              f"||K_AB||={r['K_AB_norm']:.2f} I(A:C|B)={r['I_ACB']:.4f} gap={r['gap']:.4f}")

# Add N=12 for critical point and neighbors
for h in [0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2]:
    r = compute_point(12, h)
    results_a.append(r)
    print(f"N=12 h={h:.2f}: S_half={r['S_half']:.4f} ||[K,K']||_F={r['comm_fro']:.2f} "
          f"||K_AB||={r['K_AB_norm']:.2f}")

# Calabrese-Cardy central charge extraction
print("\n--- Calabrese-Cardy Central Charge Extraction ---")
for N in [8, 10, 12]:
    cr = [x for x in results_a if x['N']==N and abs(x['h']-1.0)<0.01][0]
    ell = N//2
    logarg = np.log((N/np.pi)*np.sin(np.pi*ell/N))
    print(f"  N={N:>2}: S_half={cr['S_half']:.6f}, log((N/pi)sin(pi*ell/N))={logarg:.6f}")

for N1, N2 in [(8,10), (10,12), (8,12)]:
    r1 = [x for x in results_a if x['N']==N1 and abs(x['h']-1.0)<0.01][0]
    r2 = [x for x in results_a if x['N']==N2 and abs(x['h']-1.0)<0.01][0]
    l1 = np.log((N1/np.pi)*np.sin(np.pi*(N1//2)/N1))
    l2 = np.log((N2/np.pi)*np.sin(np.pi*(N2//2)/N2))
    c = 3*(r2['S_half']-r1['S_half'])/(l2-l1)
    print(f"  c from N={N1}->{N2}: {c:.6f} (target: 0.500000)")

# Partition checks
print("\n--- Partition Independence (N=12, h=1) ---")
parts = [([0,1,2,3],[4,5,6,7],[8,9,10,11]),
         ([0,1,2],[3,4,5,6,7,8],[9,10,11]),
         ([0,1,2,3,4],[5,6,7,8],[9,10,11])]
for A, B, C in parts:
    r = compute_point(12, 1.0, part=(A, B, C))
    print(f"  |A|={len(A)},|B|={len(B)},|C|={len(C)}: ||[K,K']||_F={r['comm_fro']:.4f} I(A:C|B)={r['I_ACB']:.6f}")

print("\n--- Translation Invariance (N=12, h=1) ---")
for s in range(4):
    A = [(s+i)%12 for i in range(4)]
    B = [(s+4+i)%12 for i in range(4)]
    C = [(s+8+i)%12 for i in range(4)]
    r = compute_point(12, 1.0, part=(A, B, C))
    print(f"  shift={s}: ||[K,K']||_F={r['comm_fro']:.4f} I(A:C|B)={r['I_ACB']:.6f}")

# =====================================================================
print("\n" + "="*80)
print("GROUP B1: Antiperiodic BC")
print("="*80)

results_b1 = []
h_b = [0.5, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.5, 2.0]
for N in [8, 10, 12]:
    for h in h_b:
        r = compute_point(N, h, bc='apbc')
        results_b1.append(r)
        if abs(h-1.0) < 0.01:
            print(f"N={N:>2} h={h:.2f} APBC: S_half={r['S_half']:.6f} ||[K,K']||_F={r['comm_fro']:.4f}")

print("\n--- PBC vs APBC at h=1 ---")
for N in [8, 10, 12]:
    rp = [x for x in results_a if x['N']==N and abs(x['h']-1.0)<0.01][0]
    ra = [x for x in results_b1 if x['N']==N and abs(x['h']-1.0)<0.01][0]
    print(f"  N={N}: dS_half={rp['S_half']-ra['S_half']:.8f}  "
          f"d||[K,K']||_F={rp['comm_fro']-ra['comm_fro']:.4f}  "
          f"PBC_gap={rp['gap']:.6f} APBC_gap={ra['gap']:.6f}")

# Delta S scaling
print("\n--- Delta S Scaling ---")
Ns = np.array([8.0, 10.0, 12.0])
dS = []
for N_t in [8, 10, 12]:
    rp = [x for x in results_a if x['N']==N_t and abs(x['h']-1.0)<0.01][0]
    ra = [x for x in results_b1 if x['N']==N_t and abs(x['h']-1.0)<0.01][0]
    dS.append(abs(rp['S_half'] - ra['S_half']))
dS = np.array(dS)
exp_fit = np.polyfit(np.log(Ns), np.log(dS), 1)[0]
print(f"  dS(PBC-APBC) ~ N^{{{exp_fit:.3f}}}")

# =====================================================================
print("\n" + "="*80)
print("GROUP B2: CPT Sectors")
print("="*80)

def bit_reverse(x, n):
    r = 0
    for _ in range(n):
        r = (r << 1) | (x & 1); x >>= 1
    return r

results_b2 = []
for N in [8, 10]:
    H = build_H(N, 1.0).toarray()
    dim = 2**N
    eall, vall = np.linalg.eigh(H)
    R = np.zeros((dim, dim))
    for i in range(dim): R[bit_reverse(i, N), i] = 1.0
    Xall = np.zeros((dim, dim))
    for i in range(dim): Xall[(dim-1)-i, i] = 1.0
    P_CPT = Xall @ R
    assert np.max(np.abs(P_CPT@P_CPT - np.eye(dim))) < 1e-10
    assert np.max(np.abs(H@P_CPT - P_CPT@H)) < 1e-10

    even_states, odd_states = [], []
    for i in range(dim):
        v = vall[:, i]; cv = v@P_CPT@v
        if cv > 0.5: even_states.append((eall[i], v))
        elif cv < -0.5: odd_states.append((eall[i], v))

    Ee, pe = even_states[0]; Eo, po = odd_states[0]
    print(f"\nN={N}: E_even={Ee:.6f} E_odd={Eo:.6f} dE={Eo-Ee:.6e}")

    A, B, C = partition(N)
    AB, BC = sorted(A+B), sorted(B+C)

    for label, psi_s in [('even', pe), ('odd', po)]:
        rho_AB = ptrace(psi_s, N, AB); rho_BC = ptrace(psi_s, N, BC)
        rho_B = ptrace(psi_s, N, B)
        rho_h = ptrace(psi_s, N, list(range(N//2)))
        sAB = entropy(np.linalg.eigvalsh(rho_AB))
        sBC = entropy(np.linalg.eigvalsh(rho_BC))
        sB = entropy(np.linalg.eigvalsh(rho_B))
        sh = entropy(np.linalg.eigvalsh(rho_h))
        K_AB, _ = modham(rho_AB); K_BC, _ = modham(rho_BC)
        KABf = embed(K_AB, N, AB); KBCf = embed(K_BC, N, BC)
        comm_op = KABf@KBCf - KBCf@KABf
        cf = np.linalg.norm(comm_op, 'fro')
        entry = {'N': N, 'sector': label, 'S_half': sh,
                 'S_AB': sAB, 'S_BC': sBC, 'S_B': sB,
                 'I_ACB': sAB+sBC-sB, 'comm_fro': float(cf)}
        results_b2.append(entry)
        print(f"  {label:>4}: S_half={sh:.6f} ||[K,K']||_F={cf:.4f} I(A:C|B)={sAB+sBC-sB:.6f}")

# =====================================================================
print("\n" + "="*80)
print("GROUP C: Cyclic Homology (N=8, h=1)")
print("="*80)

N = 8
H_c = build_H(N, 1.0)
ev_c, evec_c, psi_c = ground_state(H_c)
A, B, C = partition(N)
AB, BC = sorted(A+B), sorted(B+C)
dim = 2**N

rho_AB = ptrace(psi_c, N, AB); rho_BC = ptrace(psi_c, N, BC)
K_AB, _ = modham(rho_AB); K_BC, _ = modham(rho_BC)
K_AB_f = embed(K_AB, N, AB); K_BC_f = embed(K_BC, N, BC)
comm = K_AB_f @ K_BC_f - K_BC_f @ K_AB_f

# C1: Spectrum
print("\n--- C1: Spectrum of i*[K_AB, K_BC] ---")
ic = 1j*comm; ic = (ic+ic.conj().T)/2
ec = np.sort(np.linalg.eigvalsh(ic))
nz = np.sum(np.abs(ec) > 1e-10)
print(f"  Dim={dim}, Nonzero eigenvalues: {nz}/{dim}")
print(f"  Range: [{ec[0]:.4f}, {ec[-1]:.4f}]")

# C3: Connes pairing
print("\n--- C3: Connes Pairing ---")
P = np.outer(psi_c, psi_c.conj())
cKABP = K_AB_f@P - P@K_AB_f
cKBCP = K_BC_f@P - P@K_BC_f
connes2 = np.trace(P@cKABP@cKBCP)
prod = psi_c@K_AB_f@K_BC_f@psi_c
ekab = psi_c@K_AB_f@psi_c; ekbc = psi_c@K_BC_f@psi_c
print(f"  Tr(P[K_AB,P][K_BC,P]) = {connes2.real:.8e}")
print(f"  <K_AB K_BC>_c = {prod-ekab*ekbc:.8f}")
print(f"  Match: {abs(connes2.real - (prod-ekab*ekbc)) < 0.01}")

# Cyclicity check
print("\n  Cyclicity check:")
np.random.seed(42)
errs = []
for _ in range(20):
    a0 = np.random.randn(dim, dim); a0 = (a0+a0.T)/2
    a1 = np.random.randn(dim, dim); a1 = (a1+a1.T)/2
    p01 = np.trace(a0@(K_AB_f@a1-a1@K_AB_f)@P)
    p10 = np.trace(a1@(K_AB_f@a0-a0@K_AB_f)@P)
    errs.append(abs(p01+p10)/max(abs(p01), abs(p10), 1e-15))
print(f"  |phi(a0,a1)+phi(a1,a0)|/|phi|: mean={np.mean(errs):.2e} max={np.max(errs):.2e}")
print(f"  -> {'CYCLIC' if np.max(errs)<1e-8 else 'NOT CYCLIC'}")

# =====================================================================
# Save all
def ser(o):
    if isinstance(o, dict): return {k: ser(v) for k, v in o.items()}
    if isinstance(o, list): return [ser(x) for x in o]
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, (np.float64, np.float32)): return float(o)
    if isinstance(o, (np.int64, np.int32)): return int(o)
    return o

outdir = os.path.dirname(__file__)
data = {
    'group_a': results_a,
    'group_b1': results_b1,
    'group_b2': results_b2,
    'comm_spectrum_N8': ec.tolist()
}
with open(os.path.join(outdir, 'all_results.json'), 'w') as f:
    json.dump(ser(data), f, indent=2)

print("\n" + "="*80)
print("ALL GROUPS COMPLETE. Results saved to all_results.json")
print("="*80)
