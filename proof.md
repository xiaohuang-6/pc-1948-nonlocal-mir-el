# PC-001948 — Analytical Theorems, Thermodynamic Ceilings, and Primary-Source Audit of Nonlocal Mid-Infrared LTP Electroluminescence

**Problem:** [PC-1948 / PC-001948](https://openrsi.foundation/openrsi-physics/#commons/p/PC-1948) — *Far-field mid-infrared electroluminescence from nonlocal longitudinal-transverse phonon polaritons*.
**Claim type:** `partial result` (no prior submissions exist on `PC-1948` on `OpenRSI-Foundation/physics-commons`, checked across `--state all`).
**Primary roadmap source:** `arXiv:2503.00519v2` (*Roadmap on Nonlocality in Photonic Materials and Metamaterials*, Section by S. De Liberato, `Contributions/De-Liberato/De-Liberato.tex`).
**Additional cited open-access arXiv LaTeX sources audited directly:** `arXiv:1908.03806v2`, `arXiv:2006.05208v1`, `arXiv:2008.07305v1`, `arXiv:2105.13219v2`, `arXiv:2201.10948v1`, `arXiv:2206.03812v3`, `arXiv:2407.00430v1`.

---

## 0. Scope, Conventions, and Honest Boundaries

This work delivers **five exact analytical theorems**—machine-verified with `SymPy 1.14.0`, 50–60 dps `mpmath`, `python-flint 0.9.0` (Arb), and `scipy.integrate`—that sharply quantify passivity, modal structure, energy propagation, efficiency ceilings, detectability, and internal consistency across the theoretical foundation of longitudinal-transverse polariton (LTP) mid-infrared electroluminescence.

- **What is proved unconditionally (within the stated continuum / electrodynamic / thermodynamic models):** passivity vs. upper-half-plane (UHP) causality thresholds of the quadratic polar continuum (Theorem 1); exact removable $0/0$ Helmholtz degeneracy at $\omega = \omega_L$ and absence of an upper guided pole in the exact nonlocal symmetric trilayer (Theorem 2); exact retarded ENZ turning point and Brillouin–Poynting flux-cancellation identity (Theorem 3); exact Kubo–Martin–Schwinger (KMS) convex occupation ceilings, universal $\eta^{(1)}$ bound, Conwell/Fröhlich normalization audit, and NEGF detailed-balance swap proof (Theorem 4); and exact UV logarithmic divergence, Kirchhoff far-field wall-plug ceiling, energy-balance saturation obstruction, and detectability bounds for a thermalized hot-electron 3C-SiC/Si emitter (Theorem 5).
- **What remains open:** this submission is strictly a **partial result**. It does **not** report a first experimental observation of LTP electroluminescence, does **not** solve full Brillouin-zone phonon dispersion coupled to anisotropic overlapping Reststrahlen bands, and does **not** perform a self-consistent high-bias NEGF–Maxwell–thermal-transport simulation capturing non-equilibrium carrier inversion, stimulated LTP gain, or Joule heating.
- **Conventions:** harmonic time dependence $e^{-i\omega t}$, spatial plane-wave dependence $e^{i\mathbf{k}\cdot\mathbf{r}}$, SI 2019 defining constants ($c = 299\,792\,458\;\mathrm{m\,s^{-1}}$, $\hbar = 1.054\,571\,817\times 10^{-34}\;\mathrm{J\,s}$, $e = 1.602\,176\,634\times 10^{-19}\;\mathrm{C}$, $\epsilon_0 = 8.854\,187\,8128\times 10^{-12}\;\mathrm{F\,m^{-1}}$, $k_{\mathrm{B}} = 1.380\,649\times 10^{-23}\;\mathrm{J\,K^{-1}}$, $m_e = 9.109\,383\,7015\times 10^{-31}\;\mathrm{kg}$). Wavenumber conversion: $\omega = 2\pi c \cdot 100\,\tilde{\nu}$ for $\tilde{\nu}$ in $\mathrm{cm}^{-1}$. Exact `arXiv` line references denote line numbers in each unpacked `.tex` manuscript source.

---

## 1. Theorem 1 — Quadratic Polar Continuum: Passivity, UHP Causality Obstruction, Elastic-Energy Sign, Generalized Poynting Flux, and ABCs

**Sources audited:** `arXiv:1908.03806v2` (`Manuscript.tex` lines 66–71, 95, 130–135, 189–193, 234–244, 248, 279–280), `arXiv:2006.05208v1` (`ComsolNonlocalityManuscript.tex` lines 55–64), `arXiv:2201.10948v1` (`main.tex` lines 58, 93, 114–116, 129, 140, 149, 671, 679, 689).

### Statement

Consider the isotropic quadratic nonlocal polar dielectric model ($\alpha \in \{\mathrm{L}, \mathrm{T}\}$, $\epsilon_\infty > 0$, $\omega_{\mathrm{L}} > \omega_{\mathrm{T}} > 0$, $\gamma > 0$, $\beta_\alpha > 0$, real wavevector $k \ge 0$):
$$\left[\omega_{\mathrm{T}}^2 - \omega(\omega + i\gamma) + s\left(\beta_{\mathrm{L}}^2 \nabla(\nabla\cdot) - \beta_{\mathrm{T}}^2 \nabla\times\nabla\times\right)\right]\mathbf{X} = \frac{\mu}{\rho}\mathbf{E}, \qquad \mathbf{P} = \mu\mathbf{X} + \epsilon_0(\epsilon_\infty - 1)\mathbf{E},$$
with $s = +1$ yielding red-shifting optical phonons (`arXiv:1908.03806v2` Eq. (189)) and $s = -1$ yielding blue-shifting phonons. Then:

1. **Real-axis passivity vs. UHP causality failure ($s=+1$).** The dielectric function
   $$\epsilon_\alpha(\omega, k) = \epsilon_\infty \frac{\omega_{\mathrm{L}}^2 - \omega(\omega + i\gamma) - \beta_\alpha^2 k^2}{\omega_{\mathrm{T}}^2 - \omega(\omega + i\gamma) - \beta_\alpha^2 k^2}$$
   satisfies **unconditional real-axis passivity** for every $k \in \mathbb{R}$ and $\omega > 0$:
   $$\operatorname{Im}\epsilon_\alpha(\omega, k) = \frac{\epsilon_\infty \omega \gamma (\omega_{\mathrm{L}}^2 - \omega_{\mathrm{T}}^2)}{(\omega_{\mathrm{T}}^2 - \beta_\alpha^2 k^2 - \omega^2)^2 + \omega^2\gamma^2} > 0.$$
   However, $\epsilon_\alpha(\omega, k)$ is analytic and pole-free in the open upper half-plane $\operatorname{Im}\omega > 0$ **if and only if**
   $$k \le k_{c,\alpha}^{\mathrm{pole}} := \frac{\omega_{\mathrm{T}}}{\beta_\alpha},$$
   and $\epsilon_{\mathrm{L}}(\omega, k)$ is zero-free (stable longitudinal eigenmodes) in $\operatorname{Im}\omega > 0$ **if and only if**
   $$k \le k_{c,\mathrm{L}}^{\mathrm{zero}} := \frac{\omega_{\mathrm{L}}}{\beta_{\mathrm{L}}}.$$
   For $k > \omega_0/\beta_\alpha$ ($\omega_0 \in \{\omega_{\mathrm{T}}, \omega_{\mathrm{L}}\}$), the upper root $\omega_+ = -\frac{i\gamma}{2} + i\sqrt{\beta_\alpha^2 k^2 - \omega_0^2 + \gamma^2/4}$ lies strictly on the positive imaginary axis $i\mathbb{R}_{>0}$, **independent of the size of $\gamma > 0$**.

2. **Generalized Poynting vector and Hamiltonian sign theorem.** Define the isotropic stress tensor $\tau_{ij} = \beta_{\mathrm{T}}^2(\partial_j X_i + \partial_i X_j) + (\beta_{\mathrm{L}}^2 - 2\beta_{\mathrm{T}}^2)(\nabla\cdot\mathbf{X})\delta_{ij}$. Then $\nabla\cdot\bar{\boldsymbol{\tau}} = \beta_{\mathrm{L}}^2\nabla(\nabla\cdot\mathbf{X}) - \beta_{\mathrm{T}}^2\nabla\times\nabla\times\mathbf{X}$, and the exact time-domain Poynting balance is
   $$\nabla\cdot\!\left(\mathbf{E}\times\mathbf{H} + s\rho\,\bar{\boldsymbol{\tau}}\dot{\mathbf{X}}\right) + \partial_t\!\left(U_{\mathrm{EM}} + \frac{\rho}{2}|\dot{\mathbf{X}}|^2 + \frac{\rho\omega_{\mathrm{T}}^2}{2}|\mathbf{X}|^2 - \frac{s\rho}{2}\bar{\boldsymbol{\tau}}:\nabla\mathbf{X}\right) = -\rho\gamma|\dot{\mathbf{X}}|^2.$$
   For a free propagating wave $\mathbf{X}\propto \cos(kx - \omega t)$ with $\omega^2 = \omega_{\mathrm{L}}^2 - s\beta_{\mathrm{L}}^2 k^2$, the exact mechanical energy-transport velocity is $\langle S_x^{\mathrm{mech}}\rangle / \langle U_{\mathrm{LO}}\rangle = -s\beta_{\mathrm{L}}^2 k / \omega = \mathrm{d}\omega/\mathrm{d}k = v_g$. In particular:
   - For $s = +1$ (red shift), `arXiv:1908.03806v2` Eq. (244) ($\mathbf{S} = \mathbf{E}\times\mathbf{H} + \rho\bar{\boldsymbol{\tau}}\dot{\mathbf{X}}$) has the **correct sign** and describes backward-wave mechanical flux ($\mathbf{S}_{\mathrm{mech}} \parallel -\mathbf{k}$), while the elastic potential $-\frac{\rho}{2}\bar{\boldsymbol{\tau}}:\nabla\mathbf{X}$ is **negative semidefinite** (since $\beta_{\mathrm{L}}^2 - \frac{4}{3}\beta_{\mathrm{T}}^2 > 0$ and $\beta_{\mathrm{T}}^2 > 0$), rendering the quadratic energy unbounded below for $k > k_{c,\alpha}^{\mathrm{pole}}$.
   - Conversely, the positive-definite elastic free energy $\hat{\mathcal{F}} = +\frac{1}{4}\bar{\mathcal{C}}_{ijkl}\hat{S}_{ij}\hat{S}_{kl}$ with $\lambda_1 = \rho\beta_{\mathrm{L}}^2 > 0$, $\lambda_3 = \rho\beta_{\mathrm{T}}^2 > 0$ in `arXiv:2201.10948v1` (lines 58, 114–116) necessarily produces $s = -1$ (**blue-shifting** dispersions $\omega^2 = \omega_{\mathrm{L,T}}^2 + \beta_{\mathrm{L,T}}^2 k^2$), contradicting its printed red-shifting Eqs. (140) and (149).

3. **Passivity of Pekar–Ridley and Fuchs–Kliewer ABCs.** Across a planar interface $z = \mathrm{const}$, both Pekar–Ridley ($\mathbf{X} = 0$) and Fuchs–Kliewer ($X_z = 0$, $\partial_z X_x = \partial_z X_y = 0$) satisfy $\mathbf{S}_{\mathrm{mech}}\cdot\hat{\mathbf{z}} = s\rho(\tau_{zx}\dot{X}_x + \tau_{zy}\dot{X}_y + \tau_{zz}\dot{X}_z) \equiv 0$ identically, so neither interface acts as a spurious energy source or sink.

4. **Longitudinal normalization sign errors (`arXiv:2201.10948v1`) and $10\times$ length-scale error (`arXiv:1908.03806v2`).**
   - For $\boldsymbol{\theta}_{\mathbf{k}}^{\mathrm{L}} \propto \left[i\hat{\mathbf{k}}\sin(\xi(z+d/2)),\, (\xi/|\mathbf{k}|)\cos(\xi(z+d/2))\right]^{\mathsf{T}}$ on $[-d, 0]$, the exact norm integral is
     $$\int_{-d}^{0} |\boldsymbol{\theta}_{\mathbf{k}}^{\mathrm{L}}|^2\,\mathrm{d}z = \frac{d}{2}\left[\left(\frac{\xi^2}{|\mathbf{k}|^2} + 1\right) + \left(\frac{\xi^2}{|\mathbf{k}|^2} - 1\right)\frac{\sin(\xi d)}{\xi d}\right],$$
     which reduces for $\xi_n = (2n-1)\pi/d$ to $\frac{d}{2|\mathbf{k}|^2}(\xi_n^2 + |\mathbf{k}|^2) > 0$. Printed Eq. (671)/(679) of `arXiv:2201.10948v1` writes $\xi_n^2 - |\mathbf{k}|^2$ (missing $+d$ in the unnormalized integral, turning the norm negative and quantization factor imaginary for $|\mathbf{k}| > \xi_n$), and Eq. (689) swaps the two signs in the continuous-$\xi$ formula. Additionally, line 58 omits the factor $1/4$ (restored at line 514), and lines 93 and 129 duplicate $\rho$ (yielding $\rho^2$ in $\tau_{ij}$).
   - For 3C-SiC in `arXiv:1908.03806v2` ($A = 0.03$, $\beta_{\mathrm{L}} = 15.39\times 10^5\;\mathrm{cm\,s^{-1}}$, $\gamma = 4\;\mathrm{cm}^{-1}$), the exact Kreibig-like nonlocal damping length scale is $r_{\mathrm{NL}} = A\beta_{\mathrm{L}}/(2\pi c \cdot 100\,\gamma) = 0.61277\;\mathrm{nm}$, **off by a factor of $9.955$ ($10\times$)** from printed Eq. (135) (`6.1 nm`).

### Proof Sketch & Certified Checks

(1) Rationalize $\epsilon_\alpha(\omega,k)$ by the complex conjugate of its denominator; the real parts cancel in the numerator leaving $\epsilon_\infty \omega\gamma(\omega_{\mathrm{L}}^2 - \omega_{\mathrm{T}}^2) > 0$. Solving $\omega^2 + i\gamma\omega - (\omega_0^2 - \beta_\alpha^2 k^2) = 0$ gives $\omega_\pm = -\frac{i\gamma}{2} \pm \sqrt{\omega_0^2 - \beta_\alpha^2 k^2 - \gamma^2/4}$; the upper root satisfies $\operatorname{Im}\omega_+ > 0 \iff \sqrt{\beta_\alpha^2 k^2 - \omega_0^2 + \gamma^2/4} > \gamma/2 \iff \beta_\alpha^2 k^2 > \omega_0^2$.
(2)–(4) Verified identically in SymPy (`data/theorem1_continuum_poynting.json`), including the 3D tensor identity $\nabla\cdot\bar{\boldsymbol{\tau}}$, the 1D wave energy-flux identity, the FTC derivative check for `F_cont`, and `python-flint` Arb evaluation of all constants.

| Material / Quantity | Source Ref. | Printed Value | Certified Exact (Arb) | Status |
| :--- | :--- | :--- | :--- | :--- |
| 3C-SiC $\tilde{\nu}_{\mathrm{F}}$ ($\epsilon_{\mathrm{LRA}}=-2$) | `1908.03806v2` l. 108 | $\approx 934\;\mathrm{cm}^{-1}$ | $934.4868\;\mathrm{cm}^{-1}$ | Confirmed |
| 3C-SiC $l_{\mathrm{ph}}(\omega_{\mathrm{F}})$ | `1908.03806v2` l. 101 | $\approx 12\;\mathrm{nm}$ | $11.8487\;\mathrm{nm}$ | Confirmed |
| 3C-SiC $r_{\mathrm{NL}} = A\beta_{\mathrm{L}}/\gamma$ | `1908.03806v2` l. 135 | `6.1 nm` | **$0.61277\;\mathrm{nm}$** | **$9.955\times$ error** |
| Gold $l_{\mathrm{pl}}(\omega_{\mathrm{F}})$ ($\epsilon_\infty=1$) | `1908.03806v2` l. 101 | $\approx 1\;\text{\AA}$ | $0.96630\;\text{\AA}$ | Confirmed |
| AlN $l_{\mathrm{ph}}(855\;\mathrm{cm}^{-1})$ | `1908.03806v2` l. 168 | `1.5 nm` | $1.4518\;\mathrm{nm}$ | Confirmed |
| 3C-SiC $k_{c,\mathrm{L}}^{\mathrm{pole}}$ / $d_{\min,\mathrm{L}}^{\mathrm{pole}}$ | `1908.03806v2` | unstated | $9.7438\;\mathrm{nm}^{-1}$ / $0.3224\;\mathrm{nm}$ | New exact bound |
| 3C-SiC $k_{c,\mathrm{L}}^{\mathrm{zero}}$ / $d_{\min,\mathrm{L}}^{\mathrm{zero}}$ | `1908.03806v2` | unstated | $11.9090\;\mathrm{nm}^{-1}$ / $0.2638\;\mathrm{nm}$ | New exact bound |
| 3C-SiC $k_{c,\mathrm{T}}^{\mathrm{pole}}$ / $d_{\min,\mathrm{T}}^{\mathrm{pole}}$ | `1908.03806v2` | unstated | $16.3888\;\mathrm{nm}^{-1}$ / $0.1917\;\mathrm{nm}$ | New exact bound |
| 3C-SiC $k_{c,\mathrm{L}}^{\mathrm{pole}}$ / $d_{\min,\mathrm{L}}^{\mathrm{pole}}$ | `2206.03812v3` | unstated | $9.7999\;\mathrm{nm}^{-1}$ / $0.3206\;\mathrm{nm}$ | New exact bound |
| 3C-SiC $\beta_{\mathrm{L}}^2 - \frac{4}{3}\beta_{\mathrm{T}}^2$ | `1908.03806v2` | unstated | $1.2522\times 10^8\;\mathrm{m}^2\mathrm{s}^{-2} > 0$ | Confirms negative-def. $U_{\mathrm{el}}$ |
| AlN $k_{c,\mathrm{L}}^{\mathrm{zero}}$ / $d_{\min,\mathrm{L}}^{\mathrm{zero}}$ | `1908.03806v2` | unstated | $32.7608\;\mathrm{nm}^{-1}$ / $0.0959\;\mathrm{nm}$ | New exact bound |

*Implication for `PC-1948`:* For $d = 2\;\mathrm{nm}$ 3C-SiC films, the $n=1,2$ confined LO modes ($\xi_1 = 1.571$, $\xi_2 = 4.712\;\mathrm{nm}^{-1}$) lie well inside the causal/stable regime ($k < k_{c,\mathrm{L}}^{\mathrm{pole}} = 9.800\;\mathrm{nm}^{-1}$), whereas modes with $n \ge 4$ ($\xi_4 = 10.996\;\mathrm{nm}^{-1}$) or films thinner than $0.32\;\mathrm{nm}$ violate UHP causality in the quadratic model (reinforcing the open challenge noted in `arXiv:2503.00519v2`, `De-Liberato.tex` line 24).

---

## 2. Theorem 2 — Removable $\omega = \omega_{\mathrm{L}}$ Degeneracy, Mittag–Leffler Truncation Artifact, RWA vs. Hopfield Factor-of-2, and Parity Audit

**Sources audited:** `arXiv:2105.13219v2` (`Manuscript.tex` lines 113, 119, 136–137, 151–156, 168, 185, 200, 222), `arXiv:2206.03812v3` (`Manuscript.tex` lines 107–121, 399, 411), `arXiv:2407.00430v1` (`manuscript.tex` lines 89–111, 443, 457).

### Statement

Consider a symmetric trilayer polar film ($|z| < d/2$, isotropic nonlocal response with $\beta_{\mathrm{T}}=0$) embedded in a lossless positive dielectric cladding $\epsilon_c > 0$, with $\alpha_2 = \sqrt{q^2 - \epsilon_2\omega^2/c^2}$, $\alpha_1 = \sqrt{q^2 - \epsilon_c\omega^2/c^2}$, and $\xi = \sqrt{q^2 - [\omega_{\mathrm{L}}^2 - \omega(\omega+i\gamma)]/\beta_{\mathrm{L}}^2}$ ($\operatorname{Re}\alpha_1, \operatorname{Re}\alpha_2, \operatorname{Re}\xi \ge 0$), under Maxwell BCs and the Pekar–Ridley/Fuchs–Kliewer ABC $X_z(\pm d/2) = 0$.

1. **Exact symmetric TM Fresnel reflection coefficient and removable $0/0$ degeneracy at $\omega = \omega_{\mathrm{L}}$.** Solving the exact $4\times 4$ boundary system for an even-$H_y$ / even-$E_z$ / odd-$E_x$ wave yields
   $$r_{\mathrm{even}}(\omega, q) = \frac{1 - (\epsilon_c/\alpha_1)Y(\omega, q)}{1 + (\epsilon_c/\alpha_1)Y(\omega, q)}, \qquad Y(\omega, q) = \frac{\alpha_2}{\epsilon_2}\tanh\!\left(\frac{\alpha_2 d}{2}\right) + \left(\frac{1}{\epsilon_\infty} - \frac{1}{\epsilon_2}\right)\frac{q^2}{\xi}\tanh\!\left(\frac{\xi d}{2}\right).$$
   Thus the printed dispersion function $G(\omega, q)$ in `arXiv:2105.13219v2` Eq. (137) satisfies $G(\omega, q) = \frac{\epsilon_2}{\alpha_2}\left[Y(\omega, q) + \frac{\alpha_1}{\epsilon_c}\right] = \frac{\alpha_1 \epsilon_2}{\alpha_2 \epsilon_c} H_{\mathrm{exact}}(\omega, q)$, where $H_{\mathrm{exact}}(\omega, q) := 1 + (\epsilon_c/\alpha_1) Y(\omega, q)$ is the true pole condition of $r_{\mathrm{even}}$.

   At $\omega = \omega_{\mathrm{L}}$ (lossless $\gamma = 0$), $\epsilon_2(\omega_{\mathrm{L}}) = 0$ and $\alpha_2(\omega_{\mathrm{L}}) = \xi(\omega_{\mathrm{L}}) = q$. Setting $f(z) := z^{-1}\tanh(zd/2)$ (strictly decreasing, $f'(z) < 0$ for all $z > 0$), L'Hôpital's rule gives the **exact finite limit**
   $$Y(\omega_{\mathrm{L}}, q) = \frac{q^2}{\epsilon_\infty}f(q) - \frac{\omega_{\mathrm{L}}^2}{c^2}f(q) - \frac{q\omega_{\mathrm{L}}^2}{2c^2}f'(q) + \frac{q(\omega_{\mathrm{L}}^2 - \omega_{\mathrm{T}}^2)}{2\beta_{\mathrm{L}}^2\epsilon_\infty}\big[-f'(q)\big].$$
   In the guided sub-light-line regime ($q > q_c(\omega_{\mathrm{L}}) = \sqrt{\epsilon_c}\,\omega_{\mathrm{L}}/c$, and in particular $\frac{q^2}{\epsilon_\infty} \gg \frac{\omega_{\mathrm{L}}^2}{c^2}$), $Y(\omega_{\mathrm{L}}, q) > 0$ and **$H_{\mathrm{exact}}(\omega_{\mathrm{L}}, q) > 1$ strictly**. Therefore $\omega = \omega_{\mathrm{L}}$ is a **spurious removable $0/0$ Helmholtz degeneracy** of $G = 0$, **not** a polariton pole: $r_{\mathrm{even}}(\omega, q)$, $\operatorname{Im}r_{\mathrm{even}}(\omega, q)$, and all total internal fields ($\mathbf{E}_{\mathrm{tot}}, \mathbf{X}_{\mathrm{tot}}$) are completely smooth across $\omega = \omega_{\mathrm{L}}$.

2. **Exact Mittag–Leffler factorization vs. finite-$N$ upper-branch artifact.** Expanding $\xi^{-1}\tanh(\xi d/2) = \frac{d}{2}\sum_{n=1}^\infty \frac{8\beta_{\mathrm{L}}^2/d^2}{\omega(\omega+i\gamma)-\omega_n^2}$ ($\xi_n = (2n-1)\pi/d$, $\omega_n^2 = \omega_{\mathrm{L}}^2 - \beta_{\mathrm{L}}^2(q^2+\xi_n^2)$) in the ENZ limit ($\alpha_2 d \ll 1$, $\alpha_1 \approx q$) maps $G = 0$ identically to the secular equation (`arXiv:2105.13219v2` Eq. (156))
   $$1 = \frac{\omega_{\mathrm{L}}^2 - \omega_{\mathrm{ENZ}}^2}{\omega_{\mathrm{ENZ}}^2 - \omega(\omega+i\gamma)} \sum_{n=1}^{\infty} \frac{8\beta_{\mathrm{L}}^2/d^2}{\omega_n^2 - \omega(\omega+i\gamma)}, \qquad |\Theta_{q,n}|^2 = \frac{8\beta_{\mathrm{L}}^2}{d^2}\frac{\omega_{\mathrm{L}}^2 - \omega_{\mathrm{ENZ}}^2}{\omega_{\mathrm{ENZ}}\omega_n},$$
   with RWA coupling $\Omega_{q,n} = \Theta_{q,n}/2$ ($|\Omega_{q,n}|^2 = \frac{2\beta_{\mathrm{L}}^2}{d^2}\frac{\omega_{\mathrm{L}}^2 - \omega_{\mathrm{ENZ}}^2}{\omega_{\mathrm{ENZ}}\omega_n}$, consistent with `arXiv:2206.03812v3` Eq. (5)). For any finite truncation $N$, the secular polynomial has $N+1$ interlaced positive roots (whenever $F_N(0) > 0$), whose highest root $\omega_u^{(N)}$ approaches $\omega_{\mathrm{L}}^-$ as $N\to\infty$ with nonzero apparent photonic weight $Z_{\mathrm{phot}}(\omega_{\mathrm{L}}, \infty) = \big[1 + (\omega_{\mathrm{L}}^2 - \omega_{\mathrm{ENZ}}^2)d^2/(12\beta_{\mathrm{L}}^2)\big]^{-1}$ — an **artifact of retaining the spurious $\epsilon_2(\omega) = 0$ factor** when truncating the Mittag–Leffler sum. For $d = 2\;\mathrm{nm}$ 3C-SiC/Si, the exact physical response $r_{\mathrm{even}}(\omega,q)$ possesses **exactly 2** guided Reststrahlen-band LTP poles (not 3).

3. **Polariton softening threshold, dimensional typo, parity bug, and factor-of-2 splitting error.**
   - *Softening:* The lowest root of $F_N(\omega^2) = 0$ hits $\omega = 0$ at $d_{\mathrm{inst},N}$ strictly larger than the bare LO zero $d_{n,\mathrm{bare}} = (2n-1)\pi\beta_{\mathrm{L}}/\omega_{\mathrm{L}}$ (at $q=10^7\;\mathrm{m}^{-1}$: $d_{\mathrm{inst},1} = 0.26234\;\mathrm{nm}$ vs. $0.26226\;\mathrm{nm}$; $d_{\mathrm{inst},2} = 0.78686\;\mathrm{nm}$ vs. $0.78677\;\mathrm{nm}$).
   - *`arXiv:2105.13219v2` Eq. (200):* With $\Delta\omega_n = \beta_{\mathrm{L}}^2\xi_n^2$, the exact reduced resonant Rabi frequency is $\frac{\Omega_R}{\omega_n} = \frac{\sqrt{2}}{\xi_n d(\omega_{\mathrm{L}}^2/\Delta\omega_n - 1)}$; printed Eq. (200) writes $\Delta\omega_n^2$ (dimensionally inconsistent), though the quoted numerical value for $5\;\mathrm{nm}$ 3C-SiC $n=2$ ($\xi_3 = 3\pi/d$) is confirmed ($3.6877\;\mathrm{cm}^{-1}$ exact vs. `3.7 cm^-1` printed).
   - *`arXiv:2407.00430v1` Eqs. (91), (443), (457):* Printing $\zeta_n = \frac{2(n-1)\pi}{d}$ ($n \in \mathbb{Z}^+$) yields **$\zeta_1 = 0$**, making the $n=1$ phonon profile $u(z) = \sin[\zeta_1(z - z_0 + d/2)] \equiv 0$ identically (vanishing scattering kernel and self-energy!) and giving even-$\phi$/odd-$E_z$ parity for $n \ge 2$, which decouples by symmetry from the even-$E_z$ ENZ mode. The correct coupling branch is $\xi_n = (2n-1)\pi/d$.
   - *`arXiv:2407.00430v1` Eq. (111):* Substituting the RWA coupling $|\Omega_{\mathbf{q}}|^2 = |\Theta_{\mathbf{q}}|^2/4$ (Eq. (99)) into the non-RWA Hopfield eigenvalue equation (Eq. (111), which expects $|\Theta_{\mathbf{q}}|^2$) yields resonant splitting $\omega_+ - \omega_- = \omega_0\big[\sqrt{1+\varepsilon} - \sqrt{1-\varepsilon}\big] = \omega_0(\varepsilon + \varepsilon^3/8 + \cdots)$ ($\varepsilon = \Omega/\omega_0$) instead of $2\Omega = \Theta$ — a **factor-of-2 underestimation** (ratio $1.999975$ at $\varepsilon = 0.01$).

### Certified Numerical Evidence (`data/theorem2_dispersion_ml_parity.json`)

**Removable $\omega = \omega_{\mathrm{L}}$ degeneracy vs. genuine Reststrahlen-band poles (`2 nm` 3C-SiC/Si):**

| $q$ ($\mathrm{m}^{-1}$) | $H_{\mathrm{exact}}(\omega_{\mathrm{L}}, q)$ (L'Hôpital) | $r_{\mathrm{even}}(\omega_{\mathrm{L}}, q)$ | $\operatorname{Im}r_{\mathrm{even}}(\omega_{\mathrm{L}})$ ($\gamma=0.01\;\mathrm{cm}^{-1}$) | $1/|G(\omega_{\mathrm{L}})|$ ($\gamma=0.01\;\mathrm{cm}^{-1}$) | True physical poles ($\mathrm{cm}^{-1}$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| $10^7$ | $1.30845$ | $+0.52853$ | $2.002\times 10^{-4}$ | **$45\,170.9$** | $894.2565,\; 962.2340$ |
| $3\times 10^7$ | $1.90769$ | $+0.04839$ | $2.767\times 10^{-4}$ | **$30\,370.3$** | (2 poles in Reststrahlen) |
| $10^8$ | $3.99826$ | $-0.49978$ | $2.072\times 10^{-4}$ | **$14\,458.4$** | $891.1972,\; 945.3975$ |

At $q = 10^7\;\mathrm{m}^{-1}$, $1/|G|$ exaggerates the spectral density at $\omega_{\mathrm{L}}$ by a factor of **$2.26\times 10^8$** relative to $\operatorname{Im}r_{\mathrm{even}}$.

**Finite-$N$ Mittag–Leffler roots vs. exact $G = 0$ at $q = 10^8\;\mathrm{m}^{-1}$ ($\tilde{\nu}_{\mathrm{ENZ}} = 948.185\;\mathrm{cm}^{-1}$):**

| Branch | Exact $G=0$ ($\mathrm{cm}^{-1}$) | ML $N=2$ ($\mathrm{cm}^{-1}$) | ML $N=5$ ($\mathrm{cm}^{-1}$) | ML $N=20$ ($\mathrm{cm}^{-1}$) | Physical pole of $r_{\mathrm{even}}$? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `upper` ($j=u$) | $973.0000$ (removable) | $972.3006$ | $972.6921$ | $972.9036$ | **No** (apparent $Z_{\mathrm{phot}}(\infty) = 0.2934$) |
| `middle` ($j=m$) | $945.3975$ | $943.5717$ | $944.6837$ | $945.1906$ | Yes |
| `lower` ($j=l$) | $891.1972$ | $891.0095$ | $891.1359$ | $891.1813$ | Yes |

For $d = 2\;\mathrm{nm}$ 3C-SiC/Si at $q=0$, the odd-$\phi$/even-$E_z$ bare LO frequencies are $\tilde{\nu}_1 = 964.5985\;\mathrm{cm}^{-1}$ (in Reststrahlen), $\tilde{\nu}_2 = 894.5502\;\mathrm{cm}^{-1}$ (in Reststrahlen), and $\tilde{\nu}_3 = 734.6835\;\mathrm{cm}^{-1}$ (below $\omega_{\mathrm{T}} = 796\;\mathrm{cm}^{-1}$). At $q = 10^7\;\mathrm{m}^{-1}$, $\Omega_{q,1}^{\mathrm{RWA}} = 4.4129\;\mathrm{cm}^{-1}$ ($\Theta = 8.8257\;\mathrm{cm}^{-1}$) and $\Omega_{q,2}^{\mathrm{RWA}} = 4.5824\;\mathrm{cm}^{-1}$ ($\Theta = 9.1648\;\mathrm{cm}^{-1}$).

---

## 3. Theorem 3 — Retarded ENZ Turning Point, Brillouin–Poynting Velocity Identity, and Photonic-Fraction Audit

**Sources audited:** `arXiv:2206.03812v3` (`Manuscript.tex` Eq. (135), lines 198, 322), `arXiv:2407.00430v1` (`manuscript.tex` Eqs. (85), (175)).

### Statement

Consider the lossless retarded symmetric TM mode of a polar film ($|z| < d/2$, $\epsilon(\omega) = \epsilon_\infty\frac{\omega_{\mathrm{L}}^2 - \omega^2}{\omega_{\mathrm{T}}^2 - \omega^2} < 0$) in cladding $\epsilon_c > 0$:
$$f_{\mathrm{ret}}(\omega, q) := \tanh\!\left(\frac{\alpha d}{2}\right) + \frac{\alpha_c \epsilon(\omega)}{\alpha \epsilon_c} = 0, \qquad \alpha = \sqrt{q^2 - \epsilon\omega^2/c^2}, \quad \alpha_c = \sqrt{q^2 - \epsilon_c\omega^2/c^2}.$$

1. **Exact existence of a forward-to-backward turning point.** As $q \to q_c(\omega)^+$ ($\alpha_c \to 0^+$), $\omega(q) \to cq/\sqrt{\epsilon_c}$ with $v_g = \mathrm{d}\omega/\mathrm{d}q \to +c/\sqrt{\epsilon_c} > 0$. In the quasistatic limit $q \gg q_c$, $\omega_{\mathrm{ENZ}}(q) = \sqrt{\frac{\omega_{\mathrm{L}}^2 + qx\omega_{\mathrm{T}}^2}{1+qx}}$ ($x = d\epsilon_c/(2\epsilon_\infty)$) strictly decreases with $v_g^{\mathrm{ENZ}}(q) = -\frac{x(\omega_{\mathrm{L}}^2-\omega_{\mathrm{T}}^2)}{2\omega_{\mathrm{ENZ}}(1+qx)^2} < 0$. By continuity and the Intermediate Value Theorem, there exists a turning point $q_{\mathrm{turn}} > q_c$ where $v_g(q_{\mathrm{turn}}) = 0$ and $\omega(q)$ attains a strict maximum $\omega_{\mathrm{turn}} < \omega_{\mathrm{L}}$.

2. **Exact Brillouin–Poynting velocity identity and cancellation mechanism.** Normalizing $H_y(\pm d/2) = 1$, define $I_{\mathrm{cl}} = \alpha_c^{-1}$, $I_{\mathrm{ch}} = \cosh^{-2}(\alpha d/2)\big(\frac{d}{2} + \frac{\sinh(\alpha d)}{2\alpha}\big)$, and $I_{\mathrm{sh}} = \cosh^{-2}(\alpha d/2)\big(\frac{\sinh(\alpha d)}{2\alpha} - \frac{d}{2}\big)$. Then the group velocity equals the exact energy velocity:
   $$\frac{v_g}{c} = \frac{\int_{-\infty}^{\infty}\langle S_x\rangle\,\mathrm{d}z}{c\int_{-\infty}^{\infty}\langle W_{\mathrm{tot}}\rangle\,\mathrm{d}z} = \frac{2cq}{\omega W_{\mathrm{tot}}}\left(\frac{I_{\mathrm{cl}}}{\epsilon_c} - \frac{I_{\mathrm{ch}}}{|\epsilon(\omega)|}\right),$$
   where $W_{\mathrm{tot}} = I_{\mathrm{cl}} + I_{\mathrm{ch}} + \frac{c^2}{\omega^2\epsilon_c}(\alpha_c^2 + q^2)I_{\mathrm{cl}} + \frac{c^2\partial_\omega(\omega\epsilon)}{\omega^2\epsilon^2}(\alpha^2 I_{\mathrm{sh}} + q^2 I_{\mathrm{ch}})$. The turning point $v_g = 0$ occurs precisely when forward cladding power flux equals backward negative-permittivity film power flux ($I_{\mathrm{cl}}/\epsilon_c = I_{\mathrm{ch}}/|\epsilon|$), **not** when the photonic energy fraction vanishes.

### Certified Turning Point & Dispersion Table (`2 nm` 3C-SiC/Si, `data/theorem3_retarded_poynting.json`)

- Cladding light line at $\omega_{\mathrm{L}}$: $q_c(\omega_{\mathrm{L}}) = 2.092\,046\times 10^6\;\mathrm{m}^{-1}$, $1/\sqrt{\epsilon_c} = 0.292\,228$.
- Certified turning point bracket: $q_{\mathrm{turn}} = 2.958\,041\times 10^6\;\mathrm{m}^{-1}$ ($1.4139\,q_c$), $\tilde{\nu}_{\mathrm{turn}} = 971.7981\;\mathrm{cm}^{-1}$, bracketed by $v_g/c = +3.418\times 10^{-8}$ at $q_{\mathrm{turn}} - 10^2\;\mathrm{m}^{-1}$ and $-3.417\times 10^{-8}$ at $q_{\mathrm{turn}} + 10^2\;\mathrm{m}^{-1}$.

| $q$ ($\mathrm{m}^{-1}$) | $\tilde{\nu}_{\mathrm{ret}}$ ($\mathrm{cm}^{-1}$) | $v_g^{\mathrm{Poyn}}/c$ | Rel. err vs. $-\partial_q f / (c\partial_\omega f)$ | $S_{\mathrm{clad}}/(cW)$ | $S_{\mathrm{film}}/(cW)$ | $f_{\mathrm{clad}}$ | $f_{\mathrm{phot}}^{\mathrm{true}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $2.0941\times 10^6$ | $967.7168$ | $+8.4195\times 10^{-2}$ | $4.2\times 10^{-33}$ | $+0.08637$ | $-0.00217$ | $0.2975$ | $0.4080$ |
| $2.1130\times 10^6$ | $969.3227$ | $+3.3357\times 10^{-2}$ | $1.1\times 10^{-33}$ | $+0.03524$ | $-0.00189$ | $0.1223$ | $0.2625$ |
| $2.9580\times 10^6$ | $971.7981$ | $0$ (turning pt) | — | $+0.00051$ | $-0.00051$ | $0.00245$ | **$0.1656$** |
| $1.0000\times 10^7$ | $970.0930$ | **$-1.7134\times 10^{-4}$** | $3.1\times 10^{-35}$ | $+0.00019$ | $-0.00036$ | $0.00308$ | $0.1635$ |
| $1.0000\times 10^8$ | $948.2510$ | $-1.3266\times 10^{-4}$ | $3.9\times 10^{-35}$ | $+0.00013$ | $-0.00027$ | $0.02244$ | $0.1477$ |
| $1.0000\times 10^9$ | $875.1296$ | $-1.5122\times 10^{-5}$ | $1.2\times 10^{-34}$ | $+0.00003$ | $-0.00004$ | $0.04987$ | $0.0863$ |

*Audit consequences:* `arXiv:2206.03812v3` Eq. (135) defines $\xi_{\mathbf{q},j} = \frac{1}{c}\frac{\mathrm{d}\omega}{\mathrm{d}q}$ **without absolute value**, returning **negative** photonic fractions for all $q > q_{\mathrm{turn}}$ (including $q = 10^7\;\mathrm{m}^{-1}$). Conversely, the quasistatic proxy in `arXiv:2407.00430v1` Eq. (175) misses the forward-wave regime $[q_c, q_{\mathrm{turn}}]$ where $v_g/c$ climbs $>10^3\times$ toward $1/\sqrt{\epsilon_c} = 0.2922$. At $q_{\mathrm{turn}}$, $v_g = 0$ even though $f_{\mathrm{phot}}^{\mathrm{true}} = (W_H + W_{E,\mathrm{clad}} + W_{E,\infty,\mathrm{film}})/W_{\mathrm{tot}} = 0.1656$.

---

## 4. Theorem 4 — Thermodynamic KMS Ceilings, Appendix C/D Normalization Audit, and NEGF Detailed-Balance Swap

**Sources audited:** `arXiv:2206.03812v3` (`Manuscript.tex` lines 131, 160, 206, 228, 528–598), `arXiv:2407.00430v1` (`manuscript.tex` lines 169, 265–266, 275, 333, 378–379, 401, 481–484).

### Statement

1. **Universal KMS convex-combination and $\eta^{(1)}$ ceiling (thermalized electron gas).** For any mode $(\mathbf{q}, j)$ with damping $\gamma > 0$ coupled to a lattice bath at $T_l > 0$ and a thermalized Maxwell–Boltzmann electron gas at $T_e > 0$ obeying exact KMS detailed balance $\Gamma^-/\Gamma^+ = e^{\beta_e\hbar\omega}$ ($\beta_e = (k_{\mathrm{B}}T_e)^{-1}$), define $\Gamma_{\mathrm{eff}} := \Gamma^- - \Gamma^+ = \Gamma^+/N^{\mathrm{TH}}(T_e) > 0$. Then:
   - The denominator $\gamma + \Gamma_{\mathrm{eff}} > \gamma > 0$ is unconditionally positive (no runaway/lasing instability is possible in a thermalized gas).
   - The steady-state occupation (`arXiv:2206.03812v3` Eq. (160)) is an **exact convex combination**:
     $$N^{\mathrm{ss}}(T_e, T_l) = \frac{\gamma N^{\mathrm{TH}}(T_l) + \Gamma_{\mathrm{eff}} N^{\mathrm{TH}}(T_e)}{\gamma + \Gamma_{\mathrm{eff}}} \in \left[\min(N^{\mathrm{TH}}(T_l), N^{\mathrm{TH}}(T_e)),\; \max(N^{\mathrm{TH}}(T_l), N^{\mathrm{TH}}(T_e))\right].$$
   - For any $T_l < T_e$, the emission enhancement figure of merit $\eta^{(1)}(T_e, T_l, T_d) = N^{\mathrm{ss}}(T_e, T_l)/N^{\mathrm{TH}}(T_d)$ obeys the **universal, geometry- and density-independent ceiling**
     $$\eta^{(1)}(T_e, T_l, T_d) < \frac{N^{\mathrm{TH}}(T_e)}{N^{\mathrm{TH}}(T_d)} = \frac{e^{\hbar\omega/(k_{\mathrm{B}}T_d)} - 1}{e^{\hbar\omega/(k_{\mathrm{B}}T_e)} - 1}.$$
     For 3C-SiC ($\hbar\omega_{\mathrm{L}} = 120.637\;\mathrm{meV}$, $\hbar\omega_{\mathrm{L}}/k_{\mathrm{B}} = 1399.93\;\mathrm{K}$) at $T_d = 600\;\mathrm{K}$ ($N^{\mathrm{TH}} = 0.10740$): $\eta^{(1)} < \mathbf{3.0479}$ ($T_e=1000\;\mathrm{K}$), $\mathbf{6.0350}$ ($1500\;\mathrm{K}$), $\mathbf{9.1854}$ ($2000\;\mathrm{K}$), and $\mathbf{22.2198}$ ($4000\;\mathrm{K}$).
   - Substituting $N^{\mathrm{ss}}$ into Eq. (228) gives $\Gamma^{\mathrm{LTP}}(N^{\mathrm{ss}}, T_e) = \frac{\gamma\Gamma_{\mathrm{eff}}}{\gamma + \Gamma_{\mathrm{eff}}}\big[N^{\mathrm{TH}}(T_e) - N^{\mathrm{TH}}(T_l)\big]$, proving $\eta^{(2)} \gtreqless 0 \iff T_e \gtreqless T_l$, $n_e$-independence in the weak-pumping regime ($\Gamma_{\mathrm{eff}} \ll \gamma$), and $1/n_e$ suppression in the strong-pumping saturation regime ($\Gamma_{\mathrm{eff}} \gg \gamma$).

2. **Exact audit of `arXiv:2206.03812v3` Appendix C (Conwell balance) & Appendix D (Fröhlich rate).**
   - *Appendix C:* By direct 30-dps quadrature of Eqs. (528)–(529) and (561)–(562) (with the inverted typo `sinh^{-1}(sqrt(1 - hbar w_L / eps))` at line 562 corrected to `sinh^{-1}(sqrt(eps / hbar w_L - 1))`), printed `1/\tau_\varepsilon` (line 549), `1/\tau_m` (line 570), and `(\mathcal{E}/\mathcal{E}_F)^2` (line 578) are **exact in magnitude** (relative error $< 10^{-22}$; lines 549 and 570 share a harmless minus sign matching lines 507–508). However, **line 575 ($\nu^2$) contains a spurious factor of $1/\sqrt{2}$**, so $\nu_{\mathrm{exact}}/\nu_{\mathrm{Eq.(575)}} = \mathbf{2^{1/4} = 1.189\,207\,115}$ identically at all $(T_e, T_l)$ (e.g., at $T_e=1000\;\mathrm{K}, T_l=300\;\mathrm{K}$: $2.5374\times 10^7$ vs. $2.1337\times 10^7\;\mathrm{cm\,s^{-1}}$; $\mathcal{E} = 1.0178\times 10^5\;\mathrm{V\,cm^{-1}}$ exact).
   - *Appendix D:* Line 542 inserts an extraneous factor $\frac{8\pi^3}{LA}$ into $f_{\vec{k}}(T_e)$ (and line 131 prints $N_c = 4\eta(\cdots)^{3/2}$ vs. the standard spin-2 $2\eta(\cdots)^{3/2}$ at line 544, while leaving the valley degeneracy $\eta$ unspecified for Si $m^* = 0.26 m_e$). Consequently, line 597 inflates $\Gamma^\mp_{\mathbf{q},j}$ by **`4\pi^3 = 124.025\times`** (with spin sum $2/N_c$) or **`8\pi^3 = 248.050\times`** (with $1/N_c$). Cross-validating our exact 1D-reduced Fröhlich integral against the 3D bulk Conwell emission rate yields `2.204834663369e13 s^-1` in both cases (**ratio `1.00000000000000`**). For $d=2\;\mathrm{nm}$ 3C-SiC/Si ($n=1$, $q=10^7\;\mathrm{m}^{-1}$, $T_e=1000\;\mathrm{K}$, $n_e=10^{18}\;\mathrm{cm}^{-3}$, $\gamma_m = \gamma/2 = 3.767\times 10^{11}\;\mathrm{s}^{-1}$):
     - Exact rate: $\Gamma^+/\gamma_m = \mathbf{0.1981}$ ($\eta=1$) or $\mathbf{0.0330}$ ($\eta=6$) — **weak pumping**.
     - Inflated Eq. (597): $\Gamma^+/\gamma_m = \mathbf{24.57}$ ($4\pi^3$) or $\mathbf{49.15}$ ($8\pi^3$) for $\eta=1$ — **deep saturation**.

3. **Exact NEGF detailed-balance swap & discretization typos (`arXiv:2407.00430v1`).**
   - In Eqs. (265)–(266), $\Gamma_{\mathbf{q}}^{\mathrm{in}}$ is written with $G_{ii}^>(\mathbf{k}, E) G_{ii}^<(\mathbf{k}-\mathbf{q}, E - \hbar\omega_{\mathbf{q}})$ (electron absorbs $+\hbar\omega_{\mathbf{q}}$, so the reservoir *loses* a phonon = out-scattering) and $\Gamma_{\mathbf{q}}^{\mathrm{out}}$ is written with $E + \hbar\omega_{\mathbf{q}}$ (electron emits, reservoir *gains* a phonon = in-scattering). Thus **$\Gamma_{\mathbf{q}}^{\mathrm{in}}$ and $\Gamma_{\mathbf{q}}^{\mathrm{out}}$ are swapped**. At thermal equilibrium ($f_e = f_c = f(E)$), shifting $E \to E - \hbar\omega$ gives identically
     $$\frac{\Gamma_{\mathrm{printed}}^{\mathrm{in}}}{\Gamma_{\mathrm{printed}}^{\mathrm{out}}} = \frac{(1 - f(E))f(E - \hbar\omega)}{(1 - f(E - \hbar\omega))f(E)} = e^{+\beta\hbar\omega} > 1,$$
     so in the strong-pumping limit ($\Gamma \gg \gamma$), Eq. (169) yields $N^{\mathrm{ss}} \to \frac{e^{\beta\hbar\omega}}{1 - e^{\beta\hbar\omega}} = -(N^0 + 1) < 0$ (unphysical negative occupation). Swapping them restores $N^{\mathrm{ss}} \equiv N^0$ identically. Beyond equilibrium, population inversion with $\Gamma^{\mathrm{in}} - \Gamma^{\mathrm{out}} \ge \gamma_{\mathbf{q}}$ marks the onset of stimulated-emission instability where the linear rate equation breaks down.
   - *Additional exact checks in `arXiv:2407.00430v1`:* line 275 omits `+` between bracketed terms; Eq. (333) writes $\Delta$ instead of $\Delta^2$ in $D_i$; Eqs. (378)–(379) insert the charge density term inside linear matrix $A_{ii}$ (duplicated in Eq. (384)), flip the off-diagonal sign of $A_{ij}$, and omit $\epsilon_0$; Eq. (401) omits the factor $-q$ on $\mathrm{d}n_{\mathrm{pred}}/\mathrm{d}\delta\phi_j$. Conversely, the angular integral in Eqs. (481)–(484) is verified **exact** (symbolically and to $< 10^{-22}$ numerically).

---

## 5. Theorem 5 — Quantitative Efficiency, UV Logarithmic Divergence, Kirchhoff Far-Field Ceiling, and Detectability

**Operating point:** `2 nm` 3C-SiC film in Si cladding (`arXiv:2206.03812v3` parameters), $T_e = 1000\;\mathrm{K}$, $T_l = 300\;\mathrm{K}$ (and $0, 600\;\mathrm{K}$), $n_e = 10^{18}\;\mathrm{cm}^{-3}$, $m^* = 0.26 m_e$. Using the corrected Conwell values from Theorem 4: $\nu = 2.5374\times 10^7\;\mathrm{cm\,s^{-1}}$, $\mathcal{E} = 1.0178\times 10^5\;\mathrm{V\,cm^{-1}}$, $e\mathcal{E}d = 20.357\;\mathrm{meV}$, $J = 4.065\times 10^6\;\mathrm{A\,cm^{-2}}$, and $P_{\mathrm{Joule}}(2\;\mathrm{nm}) = J\mathcal{E}d = \mathbf{8.2758\times 10^8\;\mathrm{W\,m^{-2}}}$.

### Statement

1. **Exact logarithmic UV divergence of the $\xi_q$-weighted efficiency proxy.** In the strong-pumping saturation limit ($N^{\mathrm{ss}} = N^{\mathrm{TH}}(T_e)$) with $\xi_q = c^{-1}|\mathrm{d}\omega_{\mathrm{ENZ}}/\mathrm{d}q|$, the integrand behaves as $C_{\mathrm{UV}}/q$ for $qx \gg 1$, giving
   $$\eta^{(2)}_{\mathrm{sat}}(q_{\max}) \sim C_{\mathrm{UV}} \ln(q_{\max} x), \qquad C_{\mathrm{UV}} := \frac{\gamma_m\big[N^{\mathrm{TH}}(T_e) - N^{\mathrm{TH}}(T_l)\big](\omega_{\mathrm{L}}^2 - \omega_{\mathrm{T}}^2)}{4\pi c \omega_{\mathrm{T}} x \nu n_e} = 5.1678\times 10^{-6}.$$
   Verified by numerical slope between $q_{\max} = 10^{12}$ and $10^{13}\;\mathrm{m}^{-1}$: $5.1653\times 10^{-6}$ (ratio `0.99951`).

2. **Universal Kirchhoff / Planck far-field ceiling (thermalized $T_e$ emitter).** For any passive reciprocal outcoupling grating extracting a single TM polarization into both half-spaces from modes obeying $N^{\mathrm{ss}} \le N^{\mathrm{TH}}(T_e)$ (Theorem 4), the net far-field exitance in the 3C-SiC Reststrahlen band ($796$–$973\;\mathrm{cm}^{-1}$, $\lambda = 10.28$–$12.56\;\mu\mathrm{m}$) is strictly bounded by the band-integrated Planck blackbody exitance $M_{\mathrm{Rest}}(T)$ (2 half-spaces $\times$ $\frac{1}{2}$ polarization factor $= 1$):
   $$P_{\mathrm{FF}} \le M_{\mathrm{Rest}}(T_e) - M_{\mathrm{Rest}}(T_l) = 1781.37 - 66.74 = \mathbf{1714.63\;\mathrm{W\,m^{-2}}},$$
   yielding the **universal thermalized far-field wall-plug efficiency ceiling** (at $T_e=1000\;\mathrm{K}, T_l=300\;\mathrm{K}, d=2\;\mathrm{nm}$):
   $$\eta_{\mathrm{WP}}^{\mathrm{FF}} \le \frac{P_{\mathrm{FF}}^{\max}}{P_{\mathrm{Joule}}(2\;\mathrm{nm})} = \mathbf{2.0718\times 10^{-6}}.$$
   *(Reference values: $M_{\mathrm{Rest}}(600\;\mathrm{K}) = 622.39\;\mathrm{W\,m^{-2}}$, $M_{\mathrm{Rest}}(4000\;\mathrm{K}) = 12\,262.37\;\mathrm{W\,m^{-2}}$.)* Note that summing the unclipped proxy $\xi_q = |v_g|/c$ up to $q_{\max} = 5\;\mathrm{nm}^{-1}$ gives $P_{\mathrm{rad}}^{\mathrm{sat}} = 2.904\times 10^4\;\mathrm{W\,m^{-2}}$ — **$16.94\times$ above** the Kirchhoff far-field limit because it sums evanescent phase space beyond the propagating cone.

3. **Energy-balance impossibility of full UV saturation.** Even without outcoupling, the non-radiative polariton loss power required to sustain $N^{\mathrm{ss}} = N^{\mathrm{TH}}(1000\;\mathrm{K})$ across $q \le 5\;\mathrm{nm}^{-1}$ is $P_{\mathrm{id}} = 4.7333\,P_{\mathrm{Joule}}(2\;\mathrm{nm}) > P_{\mathrm{Joule}}$, proving self-consistent carrier cooling prevents full UV saturation at this operating point.

4. **Non-equilibrium Manley–Rowe limit.** If a genuinely non-equilibrium emitter (e.g., biased barrier / RTD beyond the linear rate-equation regime) achieves $N^{\mathrm{ss}} > N^{\mathrm{TH}}(T_e)$, the thermal Kirchhoff ceiling is replaced by the Manley–Rowe bound $\eta_{\mathrm{WP}} \le \hbar\omega_{\mathrm{L}}/(eV)$: $0.6032$ ($V=0.2\;\mathrm{V}$), $0.3016$ ($0.4\;\mathrm{V}$), $0.1206$ ($1.0\;\mathrm{V}$).

### Certified Efficiency & Detectability Tables (`data/theorem5_efficiency_detectability.json`)

**Full-band ($q \le 5\;\mathrm{nm}^{-1}$) $\eta^{(2)}$ comparison ($T_e = 1000\;\mathrm{K}$, $n=1$ LO benchmark, $\xi_q = |v_g^{\mathrm{ENZ}}|/c$):**

| $T_l$ (K) | $\nu_{\mathrm{exact}}$ ($\mathrm{cm\,s^{-1}}$) | Exact $\eta^{(2)}$ ($\eta=1$) | Exact $\eta^{(2)}$ ($\eta=6$) | Inflated ($4\pi^3$, $\eta=1$) | Inflated ($8\pi^3$, $\eta=1$) | Sat. ceiling |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $0$ | $2.598\times 10^7$ | **$9.468\times 10^{-7}$** | $2.196\times 10^{-7}$ | $4.185\times 10^{-6}$ | $4.492\times 10^{-6}$ | $6.824\times 10^{-6}$ |
| $300$ | $2.537\times 10^7$ | **$9.414\times 10^{-7}$** | $2.184\times 10^{-7}$ | $4.161\times 10^{-6}$ | $4.466\times 10^{-6}$ | $6.786\times 10^{-6}$ |
| $600$ | $1.939\times 10^7$ | **$8.525\times 10^{-7}$** | $1.978\times 10^{-7}$ | $3.768\times 10^{-6}$ | $4.044\times 10^{-6}$ | $6.145\times 10^{-6}$ |

**Cutoff-resolved radiated power density & wall-plug efficiency ($T_e=1000\;\mathrm{K}, T_l=300\;\mathrm{K}$):**

| $q_{\max}$ ($\mathrm{m}^{-1}$) | $P_{\mathrm{rad}}^{\mathrm{sat}}$ ($\mathrm{W\,m^{-2}}$) | $P_{\mathrm{rad}}^{\mathrm{exact}}$ ($\eta=1$) | $P_{\mathrm{rad}}^{\mathrm{exact}}$ ($\eta=6$) | $\eta^{(2)}_{\mathrm{sat}}$ | $\eta_{\mathrm{WP}}^{\mathrm{sat}}$ | $\eta_{\mathrm{WP}}^{\mathrm{exact}}$ ($\eta=1$) | $P_{\mathrm{id}}/P_{\mathrm{Joule}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $10^7$ (micron grating) | $3.120$ | $1.176$ | $0.286$ | $6.375\times 10^{-10}$ | $3.770\times 10^{-9}$ | $1.421\times 10^{-9}$ | $2.12\times 10^{-5}$ |
| $3\times 10^7$ | $27.91$ | $10.53$ | $2.559$ | $5.724\times 10^{-9}$ | $3.373\times 10^{-8}$ | $1.272\times 10^{-8}$ | $1.98\times 10^{-4}$ |
| $10^8$ | $267.8$ | $101.2$ | $24.63$ | $5.555\times 10^{-8}$ | $3.235\times 10^{-7}$ | $1.223\times 10^{-7}$ | $2.19\times 10^{-3}$ |
| $2.5\times 10^8$ | $1265$ | $486.2$ | $119.3$ | $2.675\times 10^{-7}$ | $1.528\times 10^{-6}$ | $5.875\times 10^{-7}$ | $1.34\times 10^{-2}$ |
| $10^9$ | $8000$ | $3064$ | $755.2$ | $1.775\times 10^{-6}$ | $9.667\times 10^{-6}$ | $3.702\times 10^{-6}$ | $0.2023$ |
| $5\times 10^9$ | $2.904\times 10^4$ | $4190$ | $974.7$ | $6.786\times 10^{-6}$ | $3.509\times 10^{-5}$ | $5.063\times 10^{-6}$ | **$4.733$** |

*Note on exact $q \le 10^7\;\mathrm{m}^{-1}$ quantum efficiency:* Dividing $P_{\mathrm{rad}}^{\mathrm{exact}}$ by $\hbar\omega_{\mathrm{L}}\nu n_e$ yields $\eta^{(2)}_{\mathrm{exact}} = 2.40\times 10^{-10}$ ($\eta=1$) and $5.83\times 10^{-11}$ ($\eta=6$).

### Detectability Assessment (Direct Answer to `PC-1948`)

**Yes, conditionally — detectable in principle, but severely efficiency-limited in the thermalized single-layer regime:**
- At micron-grating-extractable wavevectors ($q \le 10^7\;\mathrm{m}^{-1}$, $\Lambda \gtrsim 628\;\mathrm{nm}$), the predicted single-layer `2 nm` 3C-SiC/Si emitted mid-IR power density is $0.29\text{--}1.18\;\mu\mathrm{W\,mm^{-2}}$ (exact $\eta=6,1$) up to $3.12\;\mu\mathrm{W\,mm^{-2}}$ (saturated), and the Kirchhoff far-field limit is $1.715\;\mathrm{mW\,mm^{-2}}$. Relative to illustrative mid-IR photodetector noise-equivalent powers ($\sim\mathrm{pW\text{--}nW\,Hz^{-1/2}}$), a $1\;\mathrm{mm}^2$ aperture exceeds detector noise by $3\text{--}9$ orders of magnitude — **provided** hot-electron LTP emission can be discriminated from spurious Joule lattice heating ($T_l \ll T_e$, since $M_{\mathrm{Rest}}(300\;\mathrm{K}) = 66.7\;\mu\mathrm{W\,mm^{-2}}$ and $M_{\mathrm{Rest}}(600\;\mathrm{K}) = 622.4\;\mu\mathrm{W\,mm^{-2}}$).
- The `~10^{-6}` per-layer quantum efficiency quoted in `arXiv:2206.03812v3` (line 233) holds **only** when summed across wavevectors up to $q \sim 5\;\mathrm{nm}^{-1}$ (near the Brillouin zone edge, where both the ENZ proxy and $P_{\mathrm{id}}/P_{\mathrm{Joule}} = 4.73 > 1$ break down). For micron-grating extraction ($q \le 10^7\;\mathrm{m}^{-1}$), the internal quantum efficiency drops by $> 10^3\times$ to $5.8\times 10^{-11}\text{--}6.4\times 10^{-10}$, and the thermalized far-field wall-plug efficiency is universally capped at $\eta_{\mathrm{WP}}^{\mathrm{FF}} \le 2.07\times 10^{-6}$ at $T_e = 1000\;\mathrm{K}, T_l = 300\;\mathrm{K}$. Higher efficiency requires either non-equilibrium population inversion ($N^{\mathrm{ss}} > N^{\mathrm{TH}}(T_e)$, bounded by Manley–Rowe $\hbar\omega_{\mathrm{L}}/eV$), resonant superlattice/cavity Purcell stacking, or strong-field pulsed operation keeping $T_l \ll T_e$.

---

## 6. Summary of Verified Primary-Source Discrepancies

| Primary Source | Location | Issue Proved |
| :--- | :--- | :--- |
| `arXiv:1908.03806v2` | Eq. (135), l. 135 | $r_{\mathrm{NL}} = A\beta_{\mathrm{L}}/\gamma = 0.6128\;\mathrm{nm}$ exact vs. `6.1 nm` printed ($9.955\times$ error) |
| `arXiv:2201.10948v1` | Eqs. (58), (114)–(116) vs. (140), (149) | Positive-definite $\hat{\mathcal{F}}$ yields blue shift ($s=-1$), contradicting red-shifted $\epsilon_{\mathrm{L,T}}$; missing $1/4$ in l. 58; duplicate $\rho$ in ll. 93, 129 |
| `arXiv:2201.10948v1` | Eqs. (671), (679), (689) | Wrong signs in longitudinal norm integral ($\xi_n^2 - |\mathbf{k}|^2$ vs. $\xi_n^2 + |\mathbf{k}|^2$; swapped continuous-$\xi$ signs) |
| `arXiv:2105.13219v2` | Eq. (137) | Removable $0/0$ zero of $G$ at $\omega=\omega_{\mathrm{L}}$; $1/|G|$ fabricates a $2.26\times 10^8\times$ fake peak vs. $\operatorname{Im}r_{\mathrm{even}}$ |
| `arXiv:2105.13219v2` | Eq. (200) | Dimensional typo $\Delta\omega_n^2$ for $\Delta\omega_n = \beta_{\mathrm{L}}^2\xi_n^2$ (quoted `3.7 cm^-1` confirmed exact at `3.688 cm^-1`) |
| `arXiv:2206.03812v3` | l. 120, Figs. 3b/4/5 | Finite-$N$ `j=u` "upper polariton" branch is a spurious truncation/$\epsilon_2=0$ artifact; only 2 physical poles exist for `2 nm` 3C-SiC/Si |
| `arXiv:2206.03812v3` | Eq. (135) | $\xi_{\mathbf{q},j} = c^{-1}\mathrm{d}\omega/\mathrm{d}q$ lacks absolute value; negative for all $q > q_{\mathrm{turn}} = 2.958\times 10^6\;\mathrm{m}^{-1}$ |
| `arXiv:2206.03812v3` | l. 131 vs. l. 544; ll. 542, 597 | $N_c = 4\eta(\cdots)^{3/2}$ vs. $2\eta(\cdots)^{3/2}$; extra $8\pi^3/LA$ in $f_{\vec{k}}$ inflates $\Gamma^\mp$ by $4\pi^3\approx 124\times$ ($8\pi^3\approx 248\times$) |
| `arXiv:2206.03812v3` | ll. 562, 575 | Inverted `asinh` argument at l. 562; spurious $1/\sqrt{2}$ in $\nu^2$ at l. 575 ($\nu_{\mathrm{exact}}/\nu_{\mathrm{Eq.(575)}}=2^{1/4}$) |
| `arXiv:2407.00430v1` | Eqs. (91), (443), (457) | $\zeta_n = 2(n-1)\pi/d$ gives $\zeta_1=0 \implies u(z)\equiv 0$ and wrong parity for $n\ge 2$ (correct: $(2n-1)\pi/d$) |
| `arXiv:2407.00430v1` | Eq. (111) | Plugs RWA $|\Omega|^2$ into non-RWA Hopfield formula expecting $|\Theta|^2$ ($2\times$ splitting underestimation) |
| `arXiv:2407.00430v1` | Eqs. (265)–(266) | Swaps $\Gamma_{\mathbf{q}}^{\mathrm{in}}$ and $\Gamma_{\mathbf{q}}^{\mathrm{out}}$; equilibrium ratio $e^{+\beta\hbar\omega}$, driving $N^{\mathrm{ss}}\to -(N^0+1) < 0$ |
| `arXiv:2407.00430v1` | ll. 275, 333, 378–379, 401 | Missing `+` (l. 275); $\Delta$ vs. $\Delta^2$ (Eq. 333); duplicate charge term/wrong off-diag sign/missing $\epsilon_0$ (Eqs. 378–379); missing $-q$ (Eq. 401) |

*Confirmed exact:* `arXiv:1908.03806v2` $l_{\mathrm{ph}}$ (3C-SiC, AlN), $l_{\mathrm{pl}}$ (Au), and hybrid Poynting sign (Eq. 244); `arXiv:2105.13219v2` 5 nm $n=2$ $\Omega_R = 3.688\;\mathrm{cm}^{-1}$ vs. `3.7`; `arXiv:2206.03812v3` Eqs. (549), (570), and (578) magnitudes; `arXiv:2407.00430v1` angular integral Eqs. (481)–(484).

---

## 7. Reproducibility

Run `PYTHONDONTWRITEBYTECODE=1 bash verify.sh` (deterministic single-core SymPy / 50-dps `mpmath` / `python-flint` Arb / `scipy` verification matching `check_output.txt` byte-for-byte) and `PYTHONDONTWRITEBYTECODE=1 python3 verify.py --tamper` (`16/16` independent mutations rejected).
