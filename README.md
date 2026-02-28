# Modular Commutator of the Transverse-Field Ising Chain

**Author:** Gray Karleski (computational assistance by Claude)

Reproducibility code for "Modular Commutator of the Transverse-Field Ising Chain: Comprehensive Numerical Study."

## Overview

This code computes the modular commutator $J(A,B,C) = i\langle\psi|[K_{AB}, K_{BC}]|\psi\rangle$ for the transverse-field Ising chain via exact diagonalization, where $K = -\log(\rho)$ is the modular Hamiltonian. The key finding is that $J = 0$ universally for all pure states in finite-dimensional Hilbert spaces (proved for real states, conjectured and verified to 40+ digit precision for complex states).

## Requirements

```
pip install numpy scipy matplotlib mpmath
```

## Scripts (run in order)

| Script | Description | Runtime | Output |
|--------|-------------|---------|--------|
| `01_ising_scan.py` | Core Ising chain: entropy, central charge, PBC/APBC, CPT, Connes pairing | ~2 min | `all_results.json` |
| `02_norm_analysis.py` | Normalized Frobenius norm, cost of innerness, $\|K_{AB}\| = -\log\lambda_{\min}$ | ~30s | `part1_results.json` |
| `03_locality_N6.py` | Pauli decomposition at N=6 (4,096 strings) vs transverse field h | ~30s | `locality_hdep.json` |
| `04_locality_N8.py` | Pauli decomposition at N=8 (65,536 strings), two partition geometries | ~1 min | `locality_N8.json`, `locality_N8_v2.json` |
| `05_chiral_dm.py` | DM Ising chain: J=0 for chiral systems, float64 spectral moments | ~1 min | `chiral_results.json`, `chiral_analysis.json` |
| `06_j0_universality.py` | J=0 for random states, random Hamiltonians, cross-state control | ~10s | console |
| `07_highprec_j0.py` | 40-digit mpmath validation of J=0 for complex states (N=4) | ~5 min | console |
| `08_highprec_chiral.py` | 50-digit mpmath validation proving float64 chiral moments were noise | ~10 min | console |
| `09_generate_plots.py` | Generate all 7 publication figures | ~5s | PNG files |
| `10_verify.py` | 43 cross-checks verifying all report claims | ~1s | console |

### Quick start

```bash
# Run standard-precision computations (produces all data files)
python 01_ising_scan.py
python 02_norm_analysis.py
python 03_locality_N6.py
python 04_locality_N8.py
python 05_chiral_dm.py
python 06_j0_universality.py

# Run high-precision validations (requires mpmath, slower)
python 07_highprec_j0.py
python 08_highprec_chiral.py

# Generate plots and verify
python 09_generate_plots.py
python 10_verify.py
```

## Key Results

1. **J = 0 universally** for all pure states in finite dimensions (Section 1).
   - Proved for real states (two-line algebraic proof).
   - Conjectured for complex states, verified to 40-digit precision across 107 states.

2. **Kim-Shi formula inapplicable on lattice**: $J = -2\pi c_-/3$ requires type III von Neumann algebras (continuum limit). Finite lattices are type I.

3. **Operator structure encodes physics** despite J=0:
   - Normalized $\|[K,K']\|_F / 2^{N/2}$ has minimum at quantum critical point h=1.
   - Pauli locality: concentrated in ordered phase, democratic at criticality.
   - 0-body and 1-body weights exactly zero (structural).

4. **No chiral lattice signature**: Float64 odd trace moments (~$10^{-7}$) were numerical artifacts. True values at 50 digits: ~$10^{-47}$.

5. **Central charge**: c = 0.497 via Calabrese-Cardy (exact: c = 1/2).

6. **$\Delta S(\text{PBC}-\text{APBC}) \sim N^{-1.00}$**, consistent with CFT.

## File Structure

```
core.py                  — Shared functions (Hamiltonian, partial trace, modular Hamiltonian, etc.)
01_ising_scan.py         — Groups A, B, C: Ising transition, BC variations, Connes pairing
02_norm_analysis.py      — Frobenius norm normalization, cost of innerness
03_locality_N6.py        — N=6 Pauli decomposition (naive, 4096 terms)
04_locality_N8.py        — N=8 Pauli decomposition (tensor contraction, 65536 terms)
05_chiral_dm.py          — DM Ising chain, chiral analysis
06_j0_universality.py    — J=0 tests for random states and Hamiltonians
07_highprec_j0.py        — mpmath 40-digit J=0 validation
08_highprec_chiral.py    — mpmath 50-digit chiral moment validation
09_generate_plots.py     — All publication figures
10_verify.py             — 43 cross-checks of report claims
```

## Mathematical Definitions

- **Transverse-field Ising chain**: $H = -\sum_j \sigma^z_j \sigma^z_{j+1} - h \sum_j \sigma^x_j$
- **DM interaction**: $+D \sum_j (\sigma^x_j \sigma^y_{j+1} - \sigma^y_j \sigma^x_{j+1})$
- **Modular Hamiltonian**: $K_{AB} = -\log(\text{Tr}_C |\psi\rangle\langle\psi|)$
- **Modular commutator**: $J(A,B,C) = i\langle\psi|[K_{AB}, K_{BC}]|\psi\rangle$
- **Calabrese-Cardy**: $S = \frac{c}{3}\log\!\left(\frac{N}{\pi}\sin\frac{\pi\ell}{N}\right) + \text{const}$

## License

MIT
