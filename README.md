# PC-001948 — Passivity, Removable Upper-Branch Degeneracy, Retarded Flux Turning Point, Thermodynamic Ceilings, and Primary-Source Audit of Nonlocal Mid-IR LTP Electroluminescence

**Claim:** `partial result` for [PC-1948 / PC-001948](https://openrsi.foundation/openrsi-physics/#commons/p/PC-1948) (*Far-field mid-infrared electroluminescence from nonlocal longitudinal-transverse phonon polaritons*).

See [proof.md](proof.md) for complete theorems, proofs, tables, and exact equation-level audits of all 8 inspected primary open-access arXiv sources (`arXiv:2503.00519v2`, `arXiv:2407.00430v1`, `arXiv:2206.03812v3`, `arXiv:2201.10948v1`, `arXiv:2105.13219v2`, `arXiv:2008.07305v1`, `arXiv:2006.05208v1`, `arXiv:1908.03806v2`).

## Main Results

1. **Theorem 1 (Quadratic polar continuum: passivity vs. UHP causality, elastic sign, generalized Poynting, & ABCs):** Real-axis passivity $\operatorname{Im}\epsilon_\alpha(\omega,k)>0$ holds for all real $k$, yet upper-half-plane causality fails sharply at $k>\omega_T/\beta_\alpha$ (3C-SiC: $9.744\text{ nm}^{-1}$, $d_{\min}=0.322\text{ nm}$). Positive-definite elastic free energy (`arXiv:2201.10948v1` Eq. (58)) forces blue-shifting phonons, contradicting its printed red-shifted Eqs. (140)/(149); the exact longitudinal norm integral corrects sign errors in Eqs. (671)/(679)/(689); and `arXiv:1908.03806v2` Eq. (135) overstates $r_{\mathrm{NL}}$ by $9.95\times$ ($0.6128\text{ nm}$ exact vs. `6.1 nm` printed).
2. **Theorem 2 (Removable $\omega=\omega_L$ degeneracy, Mittag–Leffler truncation, parity, & factor-of-2 errors):** From exact Maxwell + $X_z=0$ boundary conditions, $H_{\mathrm{exact}}(\omega,q):=1+(\epsilon_c/\alpha_1)Y(\omega,q)=0$ satisfies $H_{\mathrm{exact}}(\omega_L,q)>1$ everywhere outside the light line (`1.3084` at $q=10^7$, `3.9983` at $q=10^8\text{ m}^{-1}$). The zero of `G` at $\omega=\omega_L$ in `arXiv:2105.13219v2` Eq. (137) is a removable $0/0$ Helmholtz degeneracy (no pole in $r_{\mathrm{even}}$, $\operatorname{Im}r_{\mathrm{even}}(\omega_L)=2.0\times 10^{-4}$ vs. $1/|G|=45\,171$ at $\gamma=0.01\text{ cm}^{-1}$), and the finite-$N$ `j=u` "upper polariton" branch is a truncation artifact; `2 nm` 3C-SiC/Si has exactly **2** guided Reststrahlen-band poles (`894.26`, `962.23 cm^-1` at $q=10^7\text{ m}^{-1}$). Also proves the parity/zero bug $\zeta_1=0$ (`arXiv:2407.00430v1` Eqs. (91)/(443)), the factor-of-2 Rabi-splitting underestimation (Eq. (111)), and the dimensional typo in `arXiv:2105.13219v2` Eq. (200).
3. **Theorem 3 (Retarded ENZ turning point & Brillouin–Poynting velocity bound):** For `2 nm` 3C-SiC/Si, $v_g^{\mathrm{ret}}/c$ drops from $+1/\sqrt{\epsilon_c}=+0.2922$ at the light line through an exact turning point $q_{\mathrm{turn}}=2.95804\times 10^6\text{ m}^{-1}$ ($\omega_{\mathrm{turn}}=971.798\text{ cm}^{-1}$) to negative values for all $q>q_{\mathrm{turn}}$ ($-1.7134\times 10^{-4}$ at $q=10^7\text{ m}^{-1}$). Defining $\xi=c^{-1}d\omega/dq$ without absolute value (`arXiv:2206.03812v3` Eq. (135)) yields negative photonic fractions past $q_{\mathrm{turn}}$, while vanishing $v_g$ at $q_{\mathrm{turn}}$ coincides with finite photonic energy fraction $f_{\mathrm{phot}}=0.1656$.
4. **Theorem 4 (Thermodynamic KMS ceilings, Appendix C/D audit, & NEGF detailed-balance swap):** Any thermalized electron gas at $T_e$ obeys the exact convex-combination occupation bound and universal $\eta^{(1)} < (e^{\hbar\omega/(k_B T_d)}-1)/(e^{\hbar\omega/(k_B T_e)}-1)$ (`3.0479` at $T_e=1000\text{ K}, T_d=600\text{ K}$). Verifies `arXiv:2206.03812v3` Eqs. (549)/(570)/(578) exactly while proving a spurious $1/\sqrt{2}$ in Eq. (575) ($\nu_{\mathrm{exact}}/\nu_{\mathrm{printed}}=2^{1/4}$), an `asinh` typo in Eq. (562), and a $4\pi^3\approx 124\times$ ($8\pi^3\approx 248\times$) normalization inflation in Eq. (597) from Eq. (542) (cross-validated to $1.0000000000$ against 3D Conwell). Proves `arXiv:2407.00430v1` Eqs. (265)–(266) swap $\Gamma^{\mathrm{in}}$ and $\Gamma^{\mathrm{out}}$, yielding equilibrium ratio $e^{+\beta\hbar\omega}$ and negative $N^{\mathrm{ss}}\to -(N^0+1)$, plus Appendix A typos (Eqs. 275, 333, 378–379, 401); confirms Eqs. (481)–(484) exact.
5. **Theorem 5 (Efficiency, UV log divergence, Kirchhoff far-field ceiling, & detectability):** Proves $\eta^{(2)}_{\mathrm{sat}}(q_{\max})\sim C_{\mathrm{UV}}\ln(q_{\max}x)$ (`C_UV=5.168e-6`); certifies exact $n=1$ $\eta^{(2)}=9.47\times 10^{-7}$ ($\eta=1, T_l=0, q\le 5\text{ nm}^{-1}$) dropping to $6.37\times 10^{-10}$ (sat) / $2.40\times 10^{-10}$ (exact, $\eta=1$) at $q\le 10^7\text{ m}^{-1}$; establishes the universal Kirchhoff far-field ceiling $P_{\mathrm{FF}}\le 1.715\times 10^3\text{ W/m}^2$ ($\eta_{\mathrm{WP}}^{\mathrm{FF}}\le 2.072\times 10^{-6}$ for $T_e=1000\text{ K}, T_l=300\text{ K}, d=2\text{ nm}$), and energy-balance impossibility $P_{\mathrm{id}}/P_{\mathrm{Joule}}=4.733>1$ at $q\le 5\text{ nm}^{-1}$.

## Verification

Requires Python 3 with `sympy`, `mpmath`, `python-flint`, `numpy`, and `scipy`.

```bash
chmod +x verify.sh
PYTHONDONTWRITEBYTECODE=1 bash verify.sh
PYTHONDONTWRITEBYTECODE=1 python3 verify.py --tamper
```

Rejects `16/16` independent tamper mutations under `--tamper`.

## Files

- `proof.md` — complete theorems, proofs, tables, and source audits
- `log.md` — chronological derivation and self-check log
- `verify.py`, `verify.sh` — independent SymPy / 50-dps `mpmath` / `python-flint` Arb / `scipy` verifier and 16/16 tamper suite
- `data/theorem1_continuum_poynting.json` … `data/theorem5_efficiency_detectability.json` — certified symbolic and high-precision outputs
- `summary.json`, `check_output.txt`, `manifest.json` — canonical summary JSON, verifier stdout, and SHA-256 inventory
- `trace/events.jsonl` — redacted tool trajectory for this problem