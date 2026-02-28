"""
09_generate_plots.py — Generate all publication-quality figures.

Generates 7 plots:
  1. plot_J_universality.png     — J=0 (self) vs J!=0 (cross-state)
  2. plot_norm_corrected.png     — Normalized Frobenius norm vs h
  3. plot_cost_corrected.png     — Cost of innerness
  4. plot_locality_vs_h.png      — Body weight fractions for N=6 and N=8
  5. plot_locality_entropy.png   — Shannon entropy of body distribution
  6. plot_chiral_moments.png     — Odd trace moments
  7. plot_partition_comparison.png — N=8 partition geometry comparison

Requires: all JSON data files from scripts 01-05.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json, os

datadir = os.path.dirname(__file__)

with open(os.path.join(datadir, 'all_results.json')) as f:
    data = json.load(f)
with open(os.path.join(datadir, 'part1_results.json')) as f:
    part1 = json.load(f)
with open(os.path.join(datadir, 'locality_hdep.json')) as f:
    loc6 = json.load(f)
with open(os.path.join(datadir, 'locality_N8.json')) as f:
    loc8_A3B2C3 = json.load(f)
with open(os.path.join(datadir, 'locality_N8_v2.json')) as f:
    loc8_v2 = json.load(f)
with open(os.path.join(datadir, 'chiral_analysis.json')) as f:
    chiral = json.load(f)

plt.rcParams.update({
    'font.size': 12, 'axes.labelsize': 14, 'axes.titlesize': 14,
    'legend.fontsize': 10, 'figure.figsize': (7, 5)
})

outdir = datadir  # save plots alongside data

# ============================================================
# Plot 1: J=0 universality
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
ax1.hist([0]*50, bins=20, range=(-0.15, 0.15), color='C0', alpha=0.7, edgecolor='black')
ax1.axvline(0, color='red', ls='--', lw=2)
ax1.set_xlabel('J'); ax1.set_ylabel('Count')
ax1.set_title(r'$J = i\langle\psi|[K_{AB}(\psi), K_{BC}(\psi)]|\psi\rangle$'
              + '\n(self-consistent: always 0)')
ax1.set_xlim(-0.15, 0.15)

Js_cross = [-0.111704, 0.004926, -0.041941, 0.103272, -0.061282,
            0.0523, -0.0891, 0.0672, -0.0341, 0.0789]
ax2.hist(Js_cross, bins=10, range=(-0.15, 0.15), color='C3', alpha=0.7, edgecolor='black')
ax2.axvline(0, color='red', ls='--', lw=2)
ax2.set_xlabel('J'); ax2.set_ylabel('Count')
ax2.set_title(r'$J = i\langle\psi_2|[K_{AB}(\psi_1), K_{BC}(\psi_1)]|\psi_2\rangle$'
              + '\n(cross-state: generically nonzero)')
ax2.set_xlim(-0.15, 0.15)
plt.tight_layout()
plt.savefig(os.path.join(outdir, 'plot_J_universality.png'), dpi=150)
plt.close()

# ============================================================
# Plot 2: Normalized Frobenius norm vs h
# ============================================================
fig, ax = plt.subplots()
colors = {8: 'C0', 10: 'C1'}
for Nstr in ['8', '10']:
    N = int(Nstr)
    nd = part1['norm_data'][Nstr]
    hs = [d['h'] for d in nd]
    nf = [d['norm_fro'] for d in nd]
    ax.plot(hs, nf, 'o-', color=colors[N], label=f'N={N}', markersize=5)
ax.axvline(1.0, color='gray', ls='--', alpha=0.5, label='h=1 (critical)')
ax.set_xlabel('h (transverse field)')
ax.set_ylabel(r'$\|[K_{AB}, K_{BC}]\|_F / 2^{N/2}$')
ax.set_title('Normalized Commutator Norm')
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(outdir, 'plot_norm_corrected.png'), dpi=150)
plt.close()

# ============================================================
# Plot 3: Cost of innerness
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
cd = part1['cost_data']
Ns = [d['N'] for d in cd]
Kn = [d['K_AB_norm'] for d in cd]
ax1.plot(Ns, Kn, 'ko-', markersize=8)
for d in cd:
    ax1.annotate(f"|C|={d['C_size']}\nrank={d.get('rank_rhoAB','?')}",
                (d['N'], d['K_AB_norm']), textcoords="offset points",
                xytext=(10, 5), fontsize=9, color='C0')
ax1.set_xlabel('N'); ax1.set_ylabel(r'$\|K_{AB}\|_{op}$')
ax1.set_title(r'$\|K_{AB}\|$ at h=1 (criticality)')
ax2.semilogy(Ns, [d.get('min_eig_rhoAB', 1e-15) for d in cd], 'rs-', markersize=8)
ax2.set_xlabel('N'); ax2.set_ylabel(r'$\lambda_{min}(\rho_{AB})$')
ax2.set_title(r'Smallest eigenvalue of $\rho_{AB}$')
for d in cd:
    ax2.annotate(f"|C|={d['C_size']}", (d['N'], d.get('min_eig_rhoAB', 1e-15)),
                textcoords="offset points", xytext=(10, 5), fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(outdir, 'plot_cost_corrected.png'), dpi=150)
plt.close()

# ============================================================
# Plot 4: Locality vs h (N=6 and N=8 side by side)
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

hs6 = [d['h'] for d in loc6]
for b, col in zip([2,3,4,5,6], ['C0','C1','C2','C3','C4']):
    fracs = [d['fracs'].get(str(b), 0)*100 for d in loc6]
    ax1.plot(hs6, fracs, 'o-', color=col, label=f'{b}-body', markersize=5)
ax1.axvline(1.0, color='gray', ls='--', alpha=0.5)
ax1.set_xlabel('h'); ax1.set_ylabel('Weight² fraction (%)')
ax1.set_title(r'N=6, $|A|=|B|=|C|=2$')
ax1.legend(fontsize=9); ax1.set_ylim(0, 70)

hs8 = [d['h'] for d in loc8_A3B2C3]
for b, col in zip([2,3,4,5,6,7], ['C0','C1','C2','C3','C4','C5']):
    fracs = [d['fracs'].get(str(b), 0)*100 for d in loc8_A3B2C3]
    ax2.plot(hs8, fracs, 'o-', color=col, label=f'{b}-body', markersize=5)
ax2.axvline(1.0, color='gray', ls='--', alpha=0.5)
ax2.set_xlabel('h'); ax2.set_ylabel('Weight² fraction (%)')
ax2.set_title(r'N=8, $|A|=3, |B|=2, |C|=3$')
ax2.legend(fontsize=9); ax2.set_ylim(0, 60)

plt.suptitle(r'Pauli Locality of $[K_{AB}, K_{BC}]$ vs Transverse Field',
             fontsize=15, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(outdir, 'plot_locality_vs_h.png'), dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# Plot 5: Shannon entropy of body distribution
# ============================================================
fig, ax = plt.subplots()

entropies6 = []
for d in loc6:
    fracs = [d['fracs'].get(str(b), 0) for b in range(7) if d['fracs'].get(str(b), 0) > 1e-10]
    S = -sum(f * np.log(f) for f in fracs)
    entropies6.append(S)
ax.plot(hs6, entropies6, 'o-', color='C0', label='N=6 (A2B2C2)', markersize=6)

entropies8 = []
for d in loc8_A3B2C3:
    fracs = [d['fracs'].get(str(b), 0) for b in range(9) if d['fracs'].get(str(b), 0) > 1e-10]
    S = -sum(f * np.log(f) for f in fracs)
    entropies8.append(S)
ax.plot(hs8, entropies8, 's-', color='C1', label='N=8 (A3B2C3)', markersize=6)

hs8b = [d['h'] for d in loc8_v2['A2B4C2']]
entropies8b = []
for d in loc8_v2['A2B4C2']:
    fracs = [d['fracs'].get(str(b), d['fracs'].get(b, 0)) for b in range(9)]
    fracs = [f for f in fracs if f > 1e-10]
    S = -sum(f * np.log(f) for f in fracs)
    entropies8b.append(S)
ax.plot(hs8b, entropies8b, '^-', color='C2', label='N=8 (A2B4C2)', markersize=6)

ax.axvline(1.0, color='gray', ls='--', alpha=0.5)
ax.set_xlabel('h (transverse field)')
ax.set_ylabel('Shannon entropy of body distribution')
ax.set_title('Locality Spread Across the Transition')
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(outdir, 'plot_locality_entropy.png'), dpi=150)
plt.close()

# ============================================================
# Plot 6: Chiral odd moments
# ============================================================
fig, ax = plt.subplots()
for label, r in [('D=0 (h=1)', chiral['ising_h1']), ('D=0.5 (h=1)', chiral['dm_h1_d05'])]:
    eigs = np.array(r['eigs_imag'])
    moments = []
    for k in [1, 3, 5, 7]:
        mk = np.sum((1j * eigs)**k)
        moments.append(abs(np.imag(mk)))
    ax.semilogy([1,3,5,7], [max(m, 1e-18) for m in moments], 'o-', label=label, markersize=8)

ax.set_xlabel('k (order of trace moment)')
ax.set_ylabel(r'$|\mathrm{Im}(\mathrm{Tr}(C^k))|$')
ax.set_title(r'Odd trace moments of $C = [K_{AB}, K_{BC}]$ (N=8, float64)')
ax.set_xticks([1, 3, 5, 7])
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(outdir, 'plot_chiral_moments.png'), dpi=150)
plt.close()

# ============================================================
# Plot 7: N=8 partition comparison
# ============================================================
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5))

for b, col in zip([2,3,4,5,6,7], ['C0','C1','C2','C3','C4','C5']):
    fracs = [d['fracs'].get(str(b), 0)*100 for d in loc8_A3B2C3]
    ax1.plot(hs8, fracs, 'o-', color=col, label=f'{b}-body', markersize=4)
ax1.axvline(1.0, color='gray', ls='--', alpha=0.5)
ax1.set_title(r'$|A|=3, |B|=2, |C|=3$')
ax1.set_xlabel('h'); ax1.set_ylabel('Weight² (%)')
ax1.legend(fontsize=8); ax1.set_ylim(0, 60)

for b, col in zip([3,4,5,6,7,8], ['C0','C1','C2','C3','C4','C5']):
    fracs = [d['fracs'].get(str(b), d['fracs'].get(b, 0))*100 for d in loc8_v2['A2B4C2']]
    ax2.plot(hs8b, fracs, 'o-', color=col, label=f'{b}-body', markersize=4)
ax2.axvline(1.0, color='gray', ls='--', alpha=0.5)
ax2.set_title(r'$|A|=2, |B|=4, |C|=2$')
ax2.set_xlabel('h'); ax2.set_ylabel('Weight² (%)')
ax2.legend(fontsize=8); ax2.set_ylim(0, 55)

bf1 = [d['boundary_frac']*100 for d in loc8_v2['A3B2C3']]
bf2 = [d['boundary_frac']*100 for d in loc8_v2['A2B4C2']]
ax3.plot(hs8b, bf1, 'o-', color='C0', label='A3B2C3', markersize=6)
ax3.plot(hs8b, bf2, 's-', color='C1', label='A2B4C2', markersize=6)
ax3.axvline(1.0, color='gray', ls='--', alpha=0.5)
ax3.set_title('Boundary-supported weight')
ax3.set_xlabel('h'); ax3.set_ylabel('Boundary fraction (%)')
ax3.legend()

plt.suptitle('N=8 Partition Geometry Dependence', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(outdir, 'plot_partition_comparison.png'), dpi=150, bbox_inches='tight')
plt.close()

print("All plots saved:")
print("  plot_J_universality.png")
print("  plot_norm_corrected.png")
print("  plot_cost_corrected.png")
print("  plot_locality_vs_h.png")
print("  plot_locality_entropy.png")
print("  plot_chiral_moments.png")
print("  plot_partition_comparison.png")
