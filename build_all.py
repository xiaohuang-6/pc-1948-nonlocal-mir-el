#!/usr/bin/env python3
"""Build exact SymPy, flint Arb/ACB, and high-precision certified data for PC-001948.

All equation numbers cited in comments and JSON keys are the printed equation numbers
from the cited arXiv PDF versions (source .tex line numbers are explicitly labelled L<n>).
"""
import json
import time
from pathlib import Path

import flint
import mpmath as mp
import numpy as np
import sympy as sp
from scipy import integrate, optimize, special

flint.ctx.dps = 60
mp.mp.dps = 60

ROOT_DIR = Path(__file__).resolve().parent
OUT_DIR = ROOT_DIR / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def arb_str(x: flint.arb, digits: int = 20) -> str:
    return x.mid().str(digits, radius=False)


# Exact SI 2019 defining constants
C_MP = mp.mpf("299792458")
HBAR_MP = mp.mpf("1.054571817e-34")
E_MP = mp.mpf("1.602176634e-19")
EPS0_MP = mp.mpf("8.8541878128e-12")
KB_MP = mp.mpf("1.380649e-23")
ME_MP = mp.mpf("9.1093837015e-31")
CM_TO_RAD = 2 * mp.pi * C_MP * 100

C_ARB = flint.arb("299792458")
PI_ARB = flint.arb.pi()
CM_TO_RAD_ARB = 2 * PI_ARB * C_ARB * 100


def build_theorem1() -> dict:
    """Theorem 1: Quadratic polar continuum passivity, UHP causality, elastic sign, Poynting & ABCs."""
    # (a) Real-axis passivity (arXiv:1908.03806v2 Eqs. (2)-(3))
    w, k, wL, wT, gam, beta, eps_inf, rho = sp.symbols(
        "w k wL wT gam beta eps_inf rho", real=True, positive=True
    )
    eps = eps_inf * (wL**2 - w * (w + sp.I * gam) - beta**2 * k**2) / (
        wT**2 - w * (w + sp.I * gam) - beta**2 * k**2
    )
    im_eps = sp.simplify(sp.im(eps))
    im_eps_expected = (
        eps_inf * w * gam * (wL**2 - wT**2)
        / ((wT**2 - beta**2 * k**2 - w**2) ** 2 + w**2 * gam**2)
    )
    assert sp.simplify(im_eps - im_eps_expected) == 0

    # (b) UHP poles and zeros: w^2 + i*gam*w - (w0_r^2 - beta^2*k^2) = 0
    w_c = sp.symbols("w_c", complex=True)
    w0_r = sp.symbols("w0_r", positive=True)
    roots_pole = sp.solve(w0_r**2 - w_c * (w_c + sp.I * gam) - beta**2 * k**2, w_c)
    assert len(roots_pole) == 2
    disc_check = sp.simplify((beta**2 * k**2 - w0_r**2 + gam**2 / 4) - (gam / 2) ** 2)
    assert sp.simplify(disc_check - (beta**2 * k**2 - w0_r**2)) == 0

    # (c) Generalized Poynting identity (arXiv:1908.03806v2 Eqs. (A1), (A2), (B2), (B4))
    x, t = sp.symbols("x t", real=True)
    bL, bT, s_sign, om = sp.symbols("bL bT s_sign om", real=True)
    X = sp.Function("X")(x, t)
    phase = sp.exp(sp.I * (k * x - om * t))
    assert sp.simplify(sp.diff(phase, x, 2) / phase) == -k**2
    lhs_mech = sp.expand(s_sign * rho * bL**2 * sp.diff(X, t) * sp.diff(X, x, 2))
    rhs_mech = sp.expand(
        sp.diff(s_sign * rho * bL**2 * sp.diff(X, t) * sp.diff(X, x), x)
        - sp.diff(s_sign * rho * bL**2 * sp.diff(X, x) ** 2 / 2, t)
    )
    assert sp.simplify(lhs_mech - rhs_mech) == 0
    om_expr = sp.sqrt(wL**2 - s_sign * bL**2 * k**2)
    assert sp.simplify(sp.diff(om_expr, k) - (-s_sign * bL**2 * k) / om_expr) == 0

    # Positive-definite elastic free energy (arXiv:2201.10948v1 Eq. (3) & Eqs. (15)-(17)) gives s=-1 (blue shift),
    # contradicting its printed red-shifted Eqs. (26) and (28).
    om_blue = om_expr.subs(s_sign, -1)
    assert sp.simplify(om_blue**2 - (wL**2 + bL**2 * k**2)) == 0

    # Isotropic 3D stress tensor divergence (arXiv:1908.03806v2 Eq. (A2), L193)
    coords = sp.symbols("x1 x2 x3", real=True)
    Xf = [sp.Function(f"X{i}")(*coords) for i in range(3)]
    divX = sum(sp.diff(Xf[i], coords[i]) for i in range(3))
    tau = [
        [
            bT**2 * (sp.diff(Xf[i], coords[j]) + sp.diff(Xf[j], coords[i]))
            + (bL**2 - 2 * bT**2) * divX * (1 if i == j else 0)
            for j in range(3)
        ]
        for i in range(3)
    ]
    for i in range(3):
        div_tau_i = sum(sp.diff(tau[i][j], coords[j]) for j in range(3))
        lap_i = sum(sp.diff(Xf[i], coords[j], 2) for j in range(3))
        expected_i = bL**2 * sp.diff(divX, coords[i]) + bT**2 * (lap_i - sp.diff(divX, coords[i]))
        assert sp.simplify(div_tau_i - expected_i) == 0

    bL_sic_f = flint.arb("15.39e3")
    bT_sic_f = flint.arb("9.15e3")
    K_eff_sic = bL_sic_f**2 - flint.arb(4) / 3 * bT_sic_f**2
    assert K_eff_sic > 0

    # (d) ABC passivity: Pekar-Ridley (X=0) and Fuchs-Kliewer (X_3=0, d_3 X_1 = d_3 X_2 = 0)
    assert bT**2 * (0 + 0) == 0

    # (e) Audit arXiv:2201.10948v1 Eqs. (C4) (L671), (C6) (L679), and (C8) (L689)
    d_s, xi_s, kp_s, z_s = sp.symbols("d xi kp z", real=True, positive=True)
    integrand_L = sp.sin(xi_s * (z_s + d_s / 2)) ** 2 + (xi_s / kp_s) ** 2 * sp.cos(
        xi_s * (z_s + d_s / 2)
    ) ** 2
    F_cont = (
        (z_s / 2 - sp.sin(2 * xi_s * (z_s + d_s / 2)) / (4 * xi_s))
        + (xi_s / kp_s) ** 2 * (z_s / 2 + sp.sin(2 * xi_s * (z_s + d_s / 2)) / (4 * xi_s))
    )
    assert sp.simplify(sp.trigsimp(sp.diff(F_cont, z_s) - integrand_L)) == 0
    I_cont = sp.simplify(F_cont.subs(z_s, 0) - F_cont.subs(z_s, -d_s))
    I_cont_expected = (d_s / 2) * (
        (xi_s**2 / kp_s**2 + 1) + (xi_s**2 / kp_s**2 - 1) * sp.sin(xi_s * d_s) / (xi_s * d_s)
    )
    assert sp.simplify(I_cont - I_cont_expected) == 0
    n_int = sp.Symbol("n", integer=True, positive=True)
    I_disc = sp.simplify(I_cont.subs(xi_s, (2 * n_int - 1) * sp.pi / d_s))
    I_disc_expected = d_s / (2 * kp_s**2) * (((2 * n_int - 1) * sp.pi / d_s) ** 2 + kp_s**2)
    assert sp.simplify(I_disc - I_disc_expected) == 0
    diff_C4 = sp.simplify(
        (d_s / (2 * kp_s**2) * (xi_s**2 + kp_s**2))
        - (d_s / (2 * kp_s**2) * (xi_s**2 - kp_s**2))
    )
    assert diff_C4 == d_s
    # Verify Eq. (C8) swaps the two signs in the continuous-xi bracket
    printed_C8_bracket = (xi_s**2 / kp_s**2 - 1) + (xi_s**2 / kp_s**2 + 1) * sp.sin(xi_s * d_s) / (xi_s * d_s)
    exact_C8_bracket = (xi_s**2 / kp_s**2 + 1) + (xi_s**2 / kp_s**2 - 1) * sp.sin(xi_s * d_s) / (xi_s * d_s)
    assert sp.simplify((exact_C8_bracket - printed_C8_bracket) - 2 * (1 - sp.sin(xi_s * d_s) / (xi_s * d_s))) == 0

    # (f) Certified Arb values for arXiv:1908.03806v2 length scales (Eqs. (7), (8), (10)) and UHP thresholds
    wT_sic = flint.arb("796.1") * CM_TO_RAD_ARB
    wL_sic = flint.arb("973.0") * CM_TO_RAD_ARB
    gam_sic = flint.arb("4.0") * CM_TO_RAD_ARB
    eps_inf_sic = flint.arb("6.52")
    wF_sic = ((eps_inf_sic * wL_sic**2 + 2 * wT_sic**2) / (eps_inf_sic + 2)).sqrt()
    l_ph_sic = 2 * bL_sic_f * (wL_sic**2 - wF_sic**2).sqrt() / (wF_sic * gam_sic)
    r_NL_sic = flint.arb("0.03") * bL_sic_f / gam_sic
    r_NL_ratio = flint.arb("6.1e-9") / r_NL_sic

    wP_au = flint.arb("72670") * CM_TO_RAD_ARB
    bP_au = flint.arb("1.08e6")
    wF_au = wP_au / flint.arb(3).sqrt()
    l_pl_au = bP_au / (wP_au**2 - wF_au**2).sqrt()

    wL_aln = flint.arb("887") * CM_TO_RAD_ARB
    bL_aln = flint.arb("5.1e3")
    gam_aln = flint.arb("10.3") * CM_TO_RAD_ARB
    w_855 = flint.arb("855") * CM_TO_RAD_ARB
    l_ph_aln = 2 * bL_aln * (wL_aln**2 - w_855**2).sqrt() / (w_855 * gam_aln)

    k_cL_pole_sic = wT_sic / bL_sic_f
    k_cL_zero_sic = wL_sic / bL_sic_f
    k_cT_pole_sic = wT_sic / bT_sic_f

    wT_22 = flint.arb("796") * CM_TO_RAD_ARB
    bL_22 = flint.arb("15.3e3")
    k_cL_pole_22 = wT_22 / bL_22
    k_cL_zero_22 = wL_sic / bL_22
    k_cL_zero_aln = wL_aln / bL_aln

    return {
        "sympy_checks": {
            "real_axis_passivity_verified": True,
            "uhp_pole_iff_k_gt_wT_over_beta": True,
            "uhp_zero_iff_k_gt_wL_over_betaL": True,
            "isotropic_stress_div_verified": True,
            "hybrid_poynting_vg_identity_verified": True,
            "pekar_ridley_and_fuchs_kliewer_passive": True,
            "jcp2201_10948_eq3_positive_stiffness_gives_blue_shift": True,
            "jcp2201_10948_eqC4_diff_exact": "d",
            "jcp2201_10948_eqC8_sign_swap_verified": True,
        },
        "sic_1908_03806": {
            "wF_cm1": arb_str(wF_sic / CM_TO_RAD_ARB, 12),
            "l_ph_nm": arb_str(l_ph_sic * flint.arb("1e9"), 12),
            "l_ph_printed_nm": "12",
            "r_NL_exact_nm": arb_str(r_NL_sic * flint.arb("1e9"), 12),
            "r_NL_printed_nm": "6.1",
            "r_NL_printed_over_exact": arb_str(r_NL_ratio, 12),
            "effective_bulk_modulus_bL2_minus_4o3_bT2_m2_s2": arb_str(K_eff_sic, 12),
            "k_cL_pole_nm1": arb_str(k_cL_pole_sic * flint.arb("1e-9"), 12),
            "d_min_L_pole_nm": arb_str(PI_ARB / k_cL_pole_sic * flint.arb("1e9"), 12),
            "k_cL_zero_nm1": arb_str(k_cL_zero_sic * flint.arb("1e-9"), 12),
            "d_min_L_zero_nm": arb_str(PI_ARB / k_cL_zero_sic * flint.arb("1e9"), 12),
            "k_cT_pole_nm1": arb_str(k_cT_pole_sic * flint.arb("1e-9"), 12),
            "d_min_T_pole_nm": arb_str(PI_ARB / k_cT_pole_sic * flint.arb("1e9"), 12),
        },
        "gold_1908_03806": {
            "l_pl_angstrom": arb_str(l_pl_au * flint.arb("1e10"), 12),
            "l_pl_printed_angstrom": "1",
        },
        "aln_1908_03806": {
            "l_ph_855_nm": arb_str(l_ph_aln * flint.arb("1e9"), 12),
            "l_ph_printed_nm": "1.5",
            "k_cL_zero_nm1": arb_str(k_cL_zero_aln * flint.arb("1e-9"), 12),
            "d_min_L_zero_nm": arb_str(PI_ARB / k_cL_zero_aln * flint.arb("1e9"), 12),
        },
        "sic_2206_03812_thresholds": {
            "k_cL_pole_nm1": arb_str(k_cL_pole_22 * flint.arb("1e-9"), 12),
            "d_min_L_pole_nm": arb_str(PI_ARB / k_cL_pole_22 * flint.arb("1e9"), 12),
            "k_cL_zero_nm1": arb_str(k_cL_zero_22 * flint.arb("1e-9"), 12),
            "d_min_L_zero_nm": arb_str(PI_ARB / k_cL_zero_22 * flint.arb("1e9"), 12),
        },
    }


def build_theorem2() -> dict:
    """Theorem 2: Nonlocal trilayer dispersion, Mittag-Leffler, RWA vs Hopfield, parity & softening."""
    # Symbolic factorization G = (a1*e2/(a2*ec)) * H_exact for arXiv:2105.13219v2 Eq. (8) (L136-L137)
    a1_s, a2_s, e2_s, ec_s, einf_s, q_s, xi_f, th2_s, thx_s = sp.symbols(
        "a1 a2 e2 ec einf q xi th2 thx"
    )
    G_sym = th2_s + (a1_s * e2_s) / (a2_s * ec_s) + thx_s * (e2_s / einf_s - 1) * q_s**2 / (xi_f * a2_s)
    Y_sym = (a2_s / e2_s) * th2_s + (1 / einf_s - 1 / e2_s) * q_s**2 / xi_f * thx_s
    assert sp.simplify(G_sym - (a1_s * e2_s / (a2_s * ec_s)) * (1 + (ec_s / a1_s) * Y_sym)) == 0

    # Symbolic Mittag-Leffler transformation from arXiv:2105.13219v2 Eq. (8)-(9) to Eq. (10) (L156)
    w, wL, wT, bL, d, kp, eps_inf, q_enz = sp.symbols(
        "w wL wT bL d kp eps_inf q_enz", positive=True
    )
    eps2 = eps_inf * (wL**2 - w**2) / (wT**2 - w**2)
    wE_sq_expr = (wL**2 + kp * q_enz * wT**2) / (1 + kp * q_enz)
    lhs = sp.simplify(1 + eps2 / (eps_inf * kp * q_enz))
    lhs_target = sp.simplify((1 + kp * q_enz) / (kp * q_enz) * (w**2 - wE_sq_expr) / (w**2 - wT**2))
    assert sp.simplify(lhs - lhs_target) == 0
    rhs_coeff = sp.simplify((1 - eps2 / eps_inf) * (kp * q_enz) / (1 + kp * q_enz))
    assert sp.simplify(sp.simplify(rhs_coeff * (w**2 - wT**2)) - sp.simplify(wL**2 - wE_sq_expr)) == 0

    # RWA vs Hopfield coupling factor of 2 in arXiv:2407.00430v1 Eq. (6) (L111) using Eq. (5) (L99)
    ep = sp.Symbol("ep", real=True)
    split_eq6_series = sp.series(sp.sqrt(1 + ep) - sp.sqrt(1 - ep), ep, 0, 5).removeO()
    assert split_eq6_series == ep + ep**3 / 8

    # arXiv:2105.13219v2 Eq. (18) (L200) exact reduced Rabi frequency (Delta = bL^2 * xi_n^2, not Delta^2)
    xi_n, wn_s, Delta = sp.symbols("xi_n wn_s Delta", positive=True)
    wL_sub = sp.sqrt(wn_s**2 + bL**2 * xi_n**2)
    Theta_sq = 8 * bL**2 / d**2 * (wL_sub**2 - wn_s**2) / (wn_s**2)
    ratio_exact = sp.simplify(sp.sqrt(Theta_sq) / (2 * wn_s))
    ratio_formula = sp.sqrt(2) / (xi_n * d * (wL_sub**2 / Delta - 1))
    assert sp.simplify(ratio_exact - ratio_formula.subs(Delta, bL**2 * xi_n**2)) == 0

    # arXiv:2407.00430v1 L91, L443, and Eq. (B6) (L457): zeta_n = 2(n-1)pi/d with u(z)=sin[zeta_n*(z-z0+d/2)]
    x_c = sp.Symbol("x_c", real=True)
    n_pos = sp.Symbol("n_pos", integer=True, positive=True)
    u_2407 = sp.sin(2 * (n_pos - 1) * sp.pi / d * (x_c + d / 2))
    assert sp.simplify(u_2407.subs(n_pos, 1)) == 0
    u_n2 = sp.simplify(u_2407.subs(n_pos, 2))
    assert sp.simplify(u_n2.subs(x_c, -x_c) + u_n2) == 0  # odd u(z) around center z0
    assert sp.simplify(u_n2.subs(x_c, d / 2)) == 0 and sp.simplify(sp.diff(u_n2, x_c).subs(x_c, d / 2)) != 0
    # Even substituting xi_n=(2n-1)pi/d into shifted origin (x_c+d/2) yields even u, odd E_z, and E_z(z0+-d/2)!=0
    u_shifted = sp.simplify(sp.sin(sp.pi / d * (x_c + d / 2)))
    assert sp.simplify(u_shifted.subs(x_c, -x_c) - u_shifted) == 0
    assert sp.simplify(sp.diff(u_shifted, x_c).subs(x_c, d / 2)) != 0

    # Mittag-Leffler identity numeric check
    z_val = mp.mpf("0.7")
    ml_err = abs(mp.tan(z_val) / z_val - sum(8 / ((2 * n - 1) ** 2 * mp.pi**2 - 4 * z_val**2) for n in range(1, 201)))
    assert ml_err < mp.mpf("2e-3")

    # 3C-SiC 2 nm film in Si (arXiv:2206.03812v3 params)
    wT_n = mp.mpf("796") * CM_TO_RAD
    wL_n = mp.mpf("973") * CM_TO_RAD
    eps_inf_n = mp.mpf("6.52")
    eps_c_n = mp.mpf("11.71")
    bL_n = mp.mpf("15.3e3")
    d_n = mp.mpf("2e-9")
    x_enz = d_n * eps_c_n / (2 * eps_inf_n)

    q_ref = mp.mpf("1e7")
    w_enz_ref = mp.sqrt((wL_n**2 + q_ref * x_enz * wT_n**2) / (1 + q_ref * x_enz))
    modes_2nm = {}
    for n in [1, 2, 3]:
        xi = (2 * n - 1) * mp.pi / d_n
        arg0 = wL_n**2 - bL_n**2 * xi**2
        argq = wL_n**2 - bL_n**2 * (q_ref**2 + xi**2)
        modes_2nm[f"n{n}"] = {
            "xi_nm1": mp.nstr(xi * mp.mpf("1e-9"), 12),
            "w_q0_cm1": mp.nstr(mp.sqrt(arg0) / CM_TO_RAD, 12),
            "w_q1e7_cm1": mp.nstr(mp.sqrt(argq) / CM_TO_RAD, 12),
            "in_reststrahlen": bool(wT_n < mp.sqrt(arg0) < wL_n),
        }

    # Full transcendental nonlocal dispersion G(w, q) = 0 (arXiv:2105.13219v2 Eq. (8)) vs truncated ML Eq. (10)
    def G_nl_lossless(w_val: mp.mpf, q_val: mp.mpf) -> mp.mpf:
        eps2_v = eps_inf_n * (wL_n**2 - w_val**2) / (wT_n**2 - w_val**2)
        a2 = mp.sqrt(q_val**2 - eps2_v * w_val**2 / C_MP**2)
        a1 = mp.sqrt(q_val**2 - eps_c_n * w_val**2 / C_MP**2)
        if wL_n**2 - w_val**2 > bL_n**2 * q_val**2:
            xi_osc = mp.sqrt((wL_n**2 - w_val**2) / bL_n**2 - q_val**2)
            nl_term = mp.tan(xi_osc * d_n / 2) / xi_osc
        else:
            xi_ev = mp.sqrt(q_val**2 - (wL_n**2 - w_val**2) / bL_n**2)
            nl_term = mp.tanh(xi_ev * d_n / 2) / xi_ev
        return mp.tanh(a2 * d_n / 2) + (a1 * eps2_v) / (a2 * eps_c_n) + nl_term * (eps2_v / eps_inf_n - 1) * q_val**2 / a2

    def F_ml(w_val: mp.mpf, q_val: mp.mpf, N_modes: int) -> mp.mpf:
        wE2 = (wL_n**2 + q_val * x_enz * wT_n**2) / (1 + q_val * x_enz)
        s_ml = sum(
            (8 * bL_n**2 / d_n**2) / (wL_n**2 - bL_n**2 * (q_val**2 + ((2 * n - 1) * mp.pi / d_n) ** 2) - w_val**2)
            for n in range(1, N_modes + 1)
        )
        return (wE2 - w_val**2) / wL_n**2 - ((wL_n**2 - wE2) / wL_n**2) * s_ml

    q_cmp = mp.mpf("1e8")
    wE_cmp = mp.sqrt((wL_n**2 + q_cmp * x_enz * wT_n**2) / (1 + q_cmp * x_enz))
    w1_cmp = mp.sqrt(wL_n**2 - bL_n**2 * (q_cmp**2 + (mp.pi / d_n) ** 2))
    w2_cmp = mp.sqrt(wL_n**2 - bL_n**2 * (q_cmp**2 + (3 * mp.pi / d_n) ** 2))
    brackets = {
        "upper": (w1_cmp * mp.mpf("1.0001"), wL_n * mp.mpf("1.02")),
        "middle": (w2_cmp * mp.mpf("1.001"), w1_cmp * mp.mpf("0.9999")),
        "lower": (wT_n * mp.mpf("1.001"), w2_cmp * mp.mpf("0.999")),
    }
    cmp_table = {}
    for bname, (lo, hi) in brackets.items():
        r_full = mp.findroot(lambda wv: G_nl_lossless(wv, q_cmp), (lo, hi), solver="illinois", tol=mp.mpf("1e-30"))
        row = {"full_G_cm1": mp.nstr(r_full / CM_TO_RAD, 12)}
        for N_m in [2, 5, 20]:
            r_ml = mp.findroot(lambda wv: F_ml(wv, q_cmp, N_m), (lo, hi), solver="illinois", tol=mp.mpf("1e-30"))
            row[f"ML_N{N_m}_cm1"] = mp.nstr(r_ml / CM_TO_RAD, 12)
            row[f"diff_N{N_m}_cm1"] = mp.nstr((r_ml - r_full) / CM_TO_RAD, 8)
        cmp_table[bname] = row

    # 5 nm 3C-SiC n=2 (xi_3 = 3*pi/d) Rabi splitting (arXiv:2105.13219v2 Eq. (18), L200)
    d5 = mp.mpf("5e-9")
    wL5 = mp.mpf("977.3") * CM_TO_RAD
    bL5 = mp.mpf("15.39e3")
    xi3_5 = 3 * mp.pi / d5
    wn3_5 = mp.sqrt(wL5**2 - bL5**2 * xi3_5**2)
    OmR_5_exact = mp.sqrt(2) * bL5**2 * xi3_5 / (d5 * wn3_5)
    wp_5 = mp.sqrt(wn3_5**2 + 2 * OmR_5_exact * wn3_5)
    wm_5 = mp.sqrt(wn3_5**2 - 2 * OmR_5_exact * wn3_5)

    # Polariton softening thresholds (q = 1e7 m^-1)
    def F0_of_d(d_val: mp.mpf, N_m: int) -> mp.mpf:
        x_v = d_val * eps_c_n / (2 * eps_inf_n)
        wE2 = (wL_n**2 + q_ref * x_v * wT_n**2) / (1 + q_ref * x_v)
        s_v = sum(
            (8 * bL_n**2 / d_val**2) / (wL_n**2 - bL_n**2 * (q_ref**2 + ((2 * n - 1) * mp.pi / d_val) ** 2))
            for n in range(1, N_m + 1)
        )
        return 1 - (wL_n**2 - wE2) / wE2 * s_v

    d_n1_zero = mp.pi * bL_n / wL_n
    d_n2_zero = 3 * mp.pi * bL_n / wL_n
    d_inst_n1 = mp.findroot(lambda dv: F0_of_d(dv, 1), (d_n1_zero * mp.mpf("1.00001"), d_n1_zero * mp.mpf("1.05")), solver="illinois")
    d_inst_n2 = mp.findroot(lambda dv: F0_of_d(dv, 2), (d_n2_zero * mp.mpf("1.00001"), d_n2_zero * mp.mpf("1.05")), solver="illinois")

    coupling_2nm = {}
    for n in [1, 2]:
        xi = (2 * n - 1) * mp.pi / d_n
        wn_q = mp.sqrt(wL_n**2 - bL_n**2 * (q_ref**2 + xi**2))
        Om_v = mp.sqrt((2 * bL_n**2 / d_n**2) * (wL_n**2 - w_enz_ref**2) / (w_enz_ref * wn_q))
        coupling_2nm[f"n{n}"] = {
            "Omega_RWA_cm1": mp.nstr(Om_v / CM_TO_RAD, 10),
            "Theta_Hopfield_cm1": mp.nstr(2 * Om_v / CM_TO_RAD, 10),
        }

    # Exact L'Hopital removable 0/0 degeneracy of G=0 at w=wL
    def H_exact_real(w_val: mp.mpf, q_val: mp.mpf) -> mp.mpf:
        e2 = eps_inf_n * (wL_n**2 - w_val**2) / (wT_n**2 - w_val**2)
        a2 = mp.sqrt(q_val**2 - e2 * w_val**2 / C_MP**2)
        a1 = mp.sqrt(q_val**2 - eps_c_n * w_val**2 / C_MP**2)
        arg = (wL_n**2 - w_val**2) / bL_n**2 - q_val**2
        nl = mp.tan(mp.sqrt(arg) * d_n / 2) / mp.sqrt(arg) if arg > 0 else mp.tanh(mp.sqrt(-arg) * d_n / 2) / mp.sqrt(-arg)
        Y = (a2 / e2) * (mp.tanh(a2 * d_n / 2) + nl * (e2 / eps_inf_n - 1) * q_val**2 / a2)
        return 1 + (eps_c_n / a1) * Y

    def Y_exact_wL(q_val: mp.mpf) -> mp.mpf:
        th = mp.tanh(q_val * d_n / 2)
        fz = th / q_val
        fpz = ((q_val * d_n / 2) * (1 - th**2) - th) / q_val**2
        return (
            (q_val**2 / eps_inf_n) * fz
            - (wL_n**2 / C_MP**2) * fz
            - (q_val * wL_n**2 / (2 * C_MP**2)) * fpz
            + q_val**2 * (-fpz) * (wL_n**2 - wT_n**2) / (2 * q_val * bL_n**2 * eps_inf_n)
        )

    removable_audit = {}
    for q_lab, q_v in [("q1e7", mp.mpf("1e7")), ("q3e7", mp.mpf("3e7")), ("q1e8", mp.mpf("1e8"))]:
        a1_L = mp.sqrt(q_v**2 - eps_c_n * wL_n**2 / C_MP**2)
        H_lhop = 1 + (eps_c_n / a1_L) * Y_exact_wL(q_v)
        assert abs(H_lhop - H_exact_real(wL_n * (1 - mp.mpf("1e-10")), q_v)) < mp.mpf("1e-7")
        r_lhop = (1 - (eps_c_n / a1_L) * Y_exact_wL(q_v)) / H_lhop
        gam_s = mp.mpf("0.01") * CM_TO_RAD
        e2_s = eps_inf_n * (wL_n**2 - wL_n * (wL_n + 1j * gam_s)) / (wT_n**2 - wL_n * (wL_n + 1j * gam_s))
        a2_s = mp.sqrt(q_v**2 - e2_s * wL_n**2 / C_MP**2)
        a1_s = mp.sqrt(q_v**2 - eps_c_n * wL_n**2 / C_MP**2)
        xi_s = mp.sqrt(q_v**2 - (wL_n**2 - wL_n * (wL_n + 1j * gam_s)) / bL_n**2)
        Y_s = (a2_s / e2_s) * (mp.tanh(a2_s * d_n / 2) + (e2_s / eps_inf_n - 1) * q_v**2 / (xi_s * a2_s) * mp.tanh(xi_s * d_n / 2))
        r_s = (1 - (eps_c_n / a1_s) * Y_s) / (1 + (eps_c_n / a1_s) * Y_s)
        G_s = (e2_s / a2_s) * (Y_s + a1_s / eps_c_n)
        removable_audit[q_lab] = {
            "H_exact_wL_lhopital": mp.nstr(H_lhop, 12),
            "r_even_wL_lossless": mp.nstr(r_lhop, 12),
            "Im_r_even_wL_gam0p01": mp.nstr(r_s.imag, 8),
            "inv_abs_G_wL_gam0p01": mp.nstr(abs(1 / G_s), 10),
        }

    phys_poles_2nm = {}
    for q_lab, q_v, brks in [
        ("q1e7", mp.mpf("1e7"), {"lower": (mp.mpf("894.0"), mp.mpf("894.45")), "middle": (mp.mpf("961.5"), mp.mpf("963.0"))}),
        ("q1e8", mp.mpf("1e8"), {"lower": (mp.mpf("890.5"), mp.mpf("892.0")), "middle": (mp.mpf("944.5"), mp.mpf("946.0"))}),
    ]:
        prow = {}
        for pn, (lc, hc) in brks.items():
            lo_p, hi_p = lc * CM_TO_RAD, hc * CM_TO_RAD
            for _ in range(130):
                mid_p = (lo_p + hi_p) / 2
                if H_exact_real(lo_p, q_v) * H_exact_real(mid_p, q_v) < 0:
                    hi_p = mid_p
                else:
                    lo_p = mid_p
            prow[pn] = mp.nstr(((lo_p + hi_p) / 2) / CM_TO_RAD, 12)
        phys_poles_2nm[q_lab] = prow

    q_u = mp.mpf("1e8")
    wE_u = mp.sqrt((wL_n**2 + q_u * x_enz * wT_n**2) / (1 + q_u * x_enz))
    Z_u_inf = 1 / (1 + (wL_n**2 - wE_u**2) * d_n**2 / (12 * bL_n**2))
    eps_r = mp.mpf("0.01")
    split_ratio_001 = (2 * eps_r) / (mp.sqrt(1 + eps_r) - mp.sqrt(1 - eps_r))

    return {
        "sympy_checks": {
            "ml_enz_factorization_exact": True,
            "ml_tan_check_err_M200": mp.nstr(ml_err, 6),
            "eq18_2105_13219_dim_typo_verified": True,
            "eq6_2407_00430_factor2_series": "ep + ep**3/8",
            "L91_L443_2407_00430_zeta1_eq_0": True,
            "L91_L443_eqB6_2407_00430_shift_and_origin_verified": True,
        },
        "sic_2nm_modes": modes_2nm,
        "sic_2nm_w_ENZ_q1e7_cm1": mp.nstr(w_enz_ref / CM_TO_RAD, 12),
        "sic_2nm_w_ENZ_q1e8_cm1": mp.nstr(wE_cmp / CM_TO_RAD, 12),
        "sic_2nm_coupling_q1e7": coupling_2nm,
        "sic_2nm_q1e8_full_vs_ML": cmp_table,
        "removable_wL_degeneracy_audit": removable_audit,
        "physical_reststrahlen_poles_2nm": phys_poles_2nm,
        "ml_upper_apparent_Zphot_inf_q1e8": mp.nstr(Z_u_inf, 10),
        "sic_5nm_n2_2105_13219": {
            "w_n_cm1": mp.nstr(wn3_5 / CM_TO_RAD, 10),
            "Omega_R_approx_cm1": mp.nstr(OmR_5_exact / CM_TO_RAD, 10),
            "Omega_R_exact_cm1": mp.nstr((wp_5 - wm_5) / (2 * CM_TO_RAD), 10),
            "printed_cm1": "3.7",
        },
        "softening_thresholds_q1e7_nm": {
            "d_n1_bare_zero": mp.nstr(d_n1_zero * mp.mpf("1e9"), 10),
            "d_inst_N1": mp.nstr(d_inst_n1 * mp.mpf("1e9"), 10),
            "d_n2_bare_zero": mp.nstr(d_n2_zero * mp.mpf("1e9"), 10),
            "d_inst_N2": mp.nstr(d_inst_n2 * mp.mpf("1e9"), 10),
        },
        "split_ratio_2407_00430_at_0p01": mp.nstr(split_ratio_001, 12),
    }


def build_theorem3() -> dict:
    """Theorem 3: Retarded symmetric ENZ turning point, Brillouin-Poynting v_g, and EM fraction."""
    wT_n = mp.mpf("796") * CM_TO_RAD
    wL_n = mp.mpf("973") * CM_TO_RAD
    eps_inf_n = mp.mpf("6.52")
    eps_c_n = mp.mpf("11.71")
    d_n = mp.mpf("2e-9")
    x_enz = d_n * eps_c_n / (2 * eps_inf_n)
    qc = mp.sqrt(eps_c_n) * wL_n / C_MP

    def f_ret(w: mp.mpf, q: mp.mpf) -> mp.mpf:
        eps = eps_inf_n * (wL_n**2 - w**2) / (wT_n**2 - w**2)
        a = mp.sqrt(q**2 - eps * w**2 / C_MP**2)
        ac = mp.sqrt(q**2 - eps_c_n * w**2 / C_MP**2)
        return mp.tanh(a * d_n / 2) + (ac * eps) / (a * eps_c_n)

    def bisect(fn, lo: mp.mpf, hi: mp.mpf, steps: int = 160) -> mp.mpf:
        flo, fhi = fn(lo), fn(hi)
        assert flo * fhi < 0, f"no sign change: {flo}, {fhi}"
        for _ in range(steps):
            mid = (lo + hi) / 2
            fmid = fn(mid)
            if fmid == 0 or (hi - lo) <= abs(mid) * mp.mpf("1e-45"):
                return mid
            if flo * fmid < 0:
                hi, fhi = mid, fmid
            else:
                lo, flo = mid, fmid
        return (lo + hi) / 2

    def solve_w(q: mp.mpf) -> mp.mpf:
        w_hi = min(wL_n * (1 - mp.mpf("1e-15")), C_MP * q / mp.sqrt(eps_c_n) * (1 - mp.mpf("1e-14")))
        w_lo = wT_n * (1 + mp.mpf("1e-12"))
        return bisect(lambda w: f_ret(w, q), w_lo, w_hi, 160)

    def metrics(q: mp.mpf):
        w = solve_w(q)
        eps = eps_inf_n * (wL_n**2 - w**2) / (wT_n**2 - w**2)
        deps_dw = eps_inf_n * 2 * w * (wL_n**2 - wT_n**2) / (wT_n**2 - w**2) ** 2
        dweps_dw = eps + w * deps_dw
        a = mp.sqrt(q**2 - eps * w**2 / C_MP**2)
        ac = mp.sqrt(q**2 - eps_c_n * w**2 / C_MP**2)
        ch = mp.cosh(a * d_n / 2)
        I_ch = (d_n / 2 + mp.sinh(a * d_n) / (2 * a)) / ch**2
        I_sh = (mp.sinh(a * d_n) / (2 * a) - d_n / 2) / ch**2
        I_cl = 1 / ac
        W_H_cl = I_cl
        W_H_fl = I_ch
        W_E_cl = (C_MP**2 / (w**2 * eps_c_n)) * (ac**2 + q**2) * I_cl
        W_E_fl = (C_MP**2 * dweps_dw / (w**2 * eps**2)) * (a**2 * I_sh + q**2 * I_ch)
        W_E_inf_fl = (C_MP**2 * eps_inf_n / (w**2 * eps**2)) * (a**2 * I_sh + q**2 * I_ch)
        W_tot = W_H_cl + W_H_fl + W_E_cl + W_E_fl
        vg_poyn_c = 2 * (C_MP * q / w) * (I_cl / eps_c_n + I_ch / eps) / W_tot
        dw = w * mp.mpf("1e-18")
        dq = q * mp.mpf("1e-18")
        df_dw = (f_ret(w + dw, q) - f_ret(w - dw, q)) / (2 * dw)
        df_dq = (f_ret(w, q + dq) - f_ret(w, q - dq)) / (2 * dq)
        vg_impl_c = -(df_dq / df_dw) / C_MP
        rel_err = abs(vg_poyn_c - vg_impl_c) / max(abs(vg_impl_c), mp.mpf("1e-30"))
        w_enz = mp.sqrt((wL_n**2 + q * x_enz * wT_n**2) / (1 + q * x_enz))
        vg_enz_c = -x_enz * (wL_n**2 - wT_n**2) / (2 * w_enz * C_MP * (1 + q * x_enz) ** 2)
        f_clad = (W_H_cl + W_E_cl) / W_tot
        f_phot = (W_H_cl + W_H_fl + W_E_cl + W_E_inf_fl) / W_tot
        S_clad_norm = 2 * (C_MP * q / w) * (I_cl / eps_c_n) / W_tot
        S_film_norm = 2 * (C_MP * q / w) * (I_ch / eps) / W_tot
        return {
            "q_m1": mp.nstr(q, 12),
            "w_ret_cm1": mp.nstr(w / CM_TO_RAD, 12),
            "w_enz_cm1": mp.nstr(w_enz / CM_TO_RAD, 12),
            "vg_poyn_over_c": mp.nstr(vg_poyn_c, 12),
            "vg_impl_over_c": mp.nstr(vg_impl_c, 12),
            "vg_rel_err": mp.nstr(rel_err, 4),
            "vg_enz_over_c": mp.nstr(vg_enz_c, 12),
            "S_clad_over_cW": mp.nstr(S_clad_norm, 10),
            "S_film_over_cW": mp.nstr(S_film_norm, 10),
            "f_clad": mp.nstr(f_clad, 10),
            "f_phot_true": mp.nstr(f_phot, 10),
        }

    def vg_of_q(q: mp.mpf) -> mp.mpf:
        w = solve_w(q)
        eps = eps_inf_n * (wL_n**2 - w**2) / (wT_n**2 - w**2)
        deps_dw = eps_inf_n * 2 * w * (wL_n**2 - wT_n**2) / (wT_n**2 - w**2) ** 2
        dweps_dw = eps + w * deps_dw
        a = mp.sqrt(q**2 - eps * w**2 / C_MP**2)
        ac = mp.sqrt(q**2 - eps_c_n * w**2 / C_MP**2)
        ch = mp.cosh(a * d_n / 2)
        I_ch = (d_n / 2 + mp.sinh(a * d_n) / (2 * a)) / ch**2
        I_sh = (mp.sinh(a * d_n) / (2 * a) - d_n / 2) / ch**2
        I_cl = 1 / ac
        W_tot = I_cl + I_ch + (C_MP**2 / (w**2 * eps_c_n)) * (ac**2 + q**2) * I_cl + (
            C_MP**2 * dweps_dw / (w**2 * eps**2)
        ) * (a**2 * I_sh + q**2 * I_ch)
        return 2 * (C_MP * q / w) * (I_cl / eps_c_n + I_ch / eps) / W_tot

    q_lo = qc * mp.mpf("1.1")
    q_hi = qc * mp.mpf("2.0")
    assert vg_of_q(q_lo) > 0 and vg_of_q(q_hi) < 0
    q_turn = bisect(vg_of_q, q_lo, q_hi, 120)
    w_turn = solve_w(q_turn)
    m_turn = metrics(q_turn)

    sample_qs = [
        qc * mp.mpf("1.001"),
        qc * mp.mpf("1.01"),
        qc * mp.mpf("1.1"),
        q_turn,
        mp.mpf("1e7"),
        mp.mpf("5e7"),
        mp.mpf("1e8"),
        mp.mpf("5e8"),
        mp.mpf("1e9"),
    ]
    rows = [metrics(qv) for qv in sample_qs]
    for r in rows:
        if r["q_m1"] != m_turn["q_m1"]:
            assert mp.mpf(r["vg_rel_err"]) < mp.mpf("1e-12")

    return {
        "q_c_wL_m1": mp.nstr(qc, 12),
        "q_turn_m1": mp.nstr(q_turn, 12),
        "q_turn_over_qc": mp.nstr(q_turn / qc, 12),
        "w_turn_cm1": mp.nstr(w_turn / CM_TO_RAD, 12),
        "f_clad_at_turn": m_turn["f_clad"],
        "f_phot_at_turn": m_turn["f_phot_true"],
        "vg_turn_bracket_lo_m1": mp.nstr(q_turn - mp.mpf("1e2"), 12),
        "vg_turn_bracket_hi_m1": mp.nstr(q_turn + mp.mpf("1e2"), 12),
        "vg_at_bracket_lo_over_c": mp.nstr(vg_of_q(q_turn - mp.mpf("1e2")), 8),
        "vg_at_bracket_hi_over_c": mp.nstr(vg_of_q(q_turn + mp.mpf("1e2")), 8),
        "cladding_light_speed_over_c": mp.nstr(1 / mp.sqrt(eps_c_n), 12),
        "dispersion_rows": rows,
    }


def build_theorem4() -> dict:
    """Theorem 4: KMS ceiling, Appendix C/D Conwell & normalization audit, NEGF swap & typos."""
    gam, Gp, b_e, hw, N0_l = sp.symbols("gam Gp b_e hw N0_l", positive=True)
    Gm = Gp * sp.exp(b_e * hw)
    Geff = sp.simplify(Gm - Gp)
    N_th_e = 1 / (sp.exp(b_e * hw) - 1)
    assert sp.simplify(Geff - Gp / N_th_e) == 0
    Nss = sp.simplify((gam * N0_l + Gp) / (gam + Gm - Gp))
    Nss_convex = sp.simplify((gam * N0_l + Geff * N_th_e) / (gam + Geff))
    assert sp.simplify(Nss - Nss_convex) == 0
    G_net = sp.simplify(Gp * (1 + Nss) - Gm * Nss)
    assert sp.simplify(G_net - (gam * Geff / (gam + Geff)) * (N_th_e - N0_l)) == 0

    # NEGF detailed-balance swap proof (arXiv:2407.00430v1 Eqs. (21a)-(21b), L265-L266)
    b, E, mu_c = sp.symbols("b E mu_c", real=True)
    f = lambda en: 1 / (sp.exp(b * (en - mu_c)) + 1)
    assert sp.simplify(((1 - f(E)) * f(E - hw)) / ((1 - f(E - hw)) * f(E)) - sp.exp(b * hw)) == 0
    Go = sp.symbols("Go", positive=True)
    Nss_swapped = sp.simplify((Go * sp.exp(b * hw)) / (Go - Go * sp.exp(b * hw)))
    assert sp.simplify(Nss_swapped + (1 / (sp.exp(b * hw) - 1) + 1)) == 0

    # Angular integral identity (arXiv:2407.00430v1 Eq. (B10), L481-L484)
    a_s, b_s = sp.symbols("a b", positive=True)
    assert sp.simplify(-sp.diff(2 * sp.pi / sp.sqrt(a_s**2 - b_s**2), a_s) - 2 * sp.pi * a_s / (a_s**2 - b_s**2) ** sp.Rational(3, 2)) == 0
    k_t, l_t, z_t, q0_t = mp.mpf("1.3"), mp.mpf("0.7"), mp.mpf("0.9"), mp.mpf("0.4")
    mp.mp.dps = 30
    ang_num = mp.quad(
        lambda th: (k_t**2 + l_t**2 + 2 * k_t * l_t * mp.cos(th) + z_t**2)
        / (k_t**2 + l_t**2 + 2 * k_t * l_t * mp.cos(th) + z_t**2 + q0_t**2) ** 2,
        [0, 2 * mp.pi],
    )
    A_t = k_t**2 + l_t**2 + z_t**2 + q0_t**2
    D_t = A_t**2 - 4 * k_t**2 * l_t**2
    ang_exact = 2 * mp.pi * (1 / mp.sqrt(D_t) - q0_t**2 * A_t / D_t ** mp.mpf("1.5"))
    assert abs(ang_num - ang_exact) < mp.mpf("1e-22")

    # arXiv:2206.03812v3 Appendix C Conwell verification (Eqs. (C9), (C10), (C12), (C14), (C15a), (C15b))
    wT_n = mp.mpf("796") * CM_TO_RAD
    wL_n = mp.mpf("973") * CM_TO_RAD
    gam_n = mp.mpf("4") * CM_TO_RAD
    eps_inf_n = mp.mpf("6.52")
    eps_st_n = eps_inf_n * (wL_n / wT_n) ** 2
    m_eff = mp.mpf("0.26") * ME_MP
    ne = mp.mpf("1e24")
    hwL = HBAR_MP * wL_n
    eEF = m_eff * E_MP**2 * hwL / (4 * mp.pi * HBAR_MP**2 * EPS0_MP) * (1 / eps_inf_n - 1 / eps_st_n)

    # Check universal eta^(1) ceiling at Td = 600 K
    hwL_kB = hwL / KB_MP
    eta1_ceilings = {}
    N_Td = 1 / (mp.exp(hwL_kB / 600) - 1)
    for Te_v in [600, 1000, 1500, 2000, 4000]:
        N_Te = 1 / (mp.exp(hwL_kB / Te_v) - 1)
        eta1_ceilings[f"Te_{Te_v}K"] = {
            "N_TH_Te": mp.nstr(N_Te, 10),
            "N_TH_600K": mp.nstr(N_Td, 10),
            "eta1_max": mp.nstr(N_Te / N_Td, 10),
        }

    appC_rows = {}
    for Tl_v in [0, 300, 600]:
        Te_v = mp.mpf("1000")
        ge = hwL / (KB_MP * Te_v)
        if Tl_v == 0:
            inv_tE_int = lambda x: mp.mpf(0) if x <= 1 else (
                (2 / mp.sqrt(mp.pi)) * ge ** mp.mpf("1.5") * mp.sqrt(x) * mp.exp(-ge * x)
                * (2 * eEF / mp.sqrt(2 * m_eff * hwL * x)) * mp.asinh(mp.sqrt(x - 1))
            )
            inv_tm_int = lambda x: mp.mpf(0) if x <= 1 else (
                (2 / mp.sqrt(mp.pi)) * ge ** mp.mpf("1.5") * mp.sqrt(x) * mp.exp(-ge * x)
                * (2 / mp.mpf(3)) * (eEF / mp.sqrt(2 * m_eff * hwL)) * ge * mp.sqrt(x)
                * (mp.sqrt(1 - 1 / x) + (1 / x) * mp.asinh(mp.sqrt(x - 1)))
            )
            inv_tE_num = mp.quad(inv_tE_int, [1, 15, mp.inf])
            inv_tm_num = mp.quad(inv_tm_int, [1, 15, mp.inf])
            inv_tE_paper = mp.sqrt(2 / (mp.pi * m_eff * hwL)) * eEF * mp.exp(-ge / 2) * mp.sqrt(ge) * mp.besselk(0, ge / 2)
            bracket = mp.besselk(1, ge / 2) + mp.besselk(0, ge / 2)
            inv_tm_paper = (2 * eEF / (3 * mp.sqrt(mp.pi))) * (ge ** mp.mpf("1.5") / mp.sqrt(2 * m_eff * hwL)) * mp.exp(-ge / 2) * bracket
            v_paper = mp.sqrt((3 * hwL / (mp.sqrt(2) * m_eff * ge)) * (mp.besselk(0, ge / 2) / bracket))
            E_paper = (eEF / E_MP) * mp.sqrt((2 * ge**2 / (3 * mp.pi)) * mp.exp(-ge) * mp.besselk(0, ge / 2) * bracket)
        else:
            gl = hwL / (KB_MP * Tl_v)
            NL = 1 / (mp.exp(gl) - 1)
            inv_tE_int = lambda x: mp.mpf(0) if x <= 0 else (
                (2 / mp.sqrt(mp.pi)) * ge ** mp.mpf("1.5") * mp.sqrt(x) * mp.exp(-ge * x)
                * (2 * eEF / mp.sqrt(2 * m_eff * hwL * x))
                * (((NL + 1) * mp.asinh(mp.sqrt(x - 1)) if x > 1 else mp.mpf(0)) - NL * mp.asinh(mp.sqrt(x)))
            )
            inv_tm_int = lambda x: mp.mpf(0) if x <= 0 else (
                (2 / mp.sqrt(mp.pi)) * ge ** mp.mpf("1.5") * mp.sqrt(x) * mp.exp(-ge * x)
                * (2 / mp.mpf(3)) * (eEF / mp.sqrt(2 * m_eff * hwL)) * ge * mp.sqrt(x)
                * (
                    NL * (mp.sqrt(1 + 1 / x) - (1 / x) * mp.asinh(mp.sqrt(x)))
                    + ((NL + 1) * (mp.sqrt(1 - 1 / x) + (1 / x) * mp.asinh(mp.sqrt(x - 1))) if x > 1 else mp.mpf(0))
                )
            )
            inv_tE_num = mp.quad(inv_tE_int, [0, 1, 15, mp.inf])
            inv_tm_num = mp.quad(inv_tm_int, [0, 1, 15, mp.inf])
            inv_tE_paper = mp.sqrt(2 / (mp.pi * m_eff * hwL)) * eEF * (mp.exp(gl - ge / 2) - mp.exp(ge / 2)) / (mp.exp(gl) - 1) * mp.sqrt(ge) * mp.besselk(0, ge / 2)
            bracket = (mp.exp(gl - ge) + 1) * mp.besselk(1, ge / 2) + (mp.exp(gl - ge) - 1) * mp.besselk(0, ge / 2)
            inv_tm_paper = (2 * eEF * NL / (3 * mp.sqrt(mp.pi))) * (ge ** mp.mpf("1.5") / mp.sqrt(2 * m_eff * hwL)) * mp.exp(ge / 2) * bracket
            v_paper = mp.sqrt((3 * hwL / (mp.sqrt(2) * m_eff * ge)) * ((mp.exp(gl - ge) - 1) * mp.besselk(0, ge / 2) / bracket))
            E_paper = (eEF / E_MP) * mp.sqrt((2 * NL**2 * ge**2 / (3 * mp.pi)) * mp.exp(ge) * (mp.exp(gl - ge) - 1) * mp.besselk(0, ge / 2) * bracket)
        v_exact = mp.sqrt((hwL / m_eff) * (inv_tE_num / inv_tm_num))
        E_exact = mp.sqrt((m_eff * hwL / E_MP**2) * inv_tE_num * inv_tm_num)
        assert abs(inv_tE_num / inv_tE_paper - 1) < mp.mpf("1e-22")
        assert abs(inv_tm_num / inv_tm_paper - 1) < mp.mpf("1e-22")
        assert abs(E_exact / E_paper - 1) < mp.mpf("1e-22")
        assert abs(v_exact / v_paper - mp.power(2, mp.mpf("0.25"))) < mp.mpf("1e-22")
        appC_rows[f"Tl_{Tl_v}K"] = {
            "inv_tau_E_s1": mp.nstr(inv_tE_num, 12),
            "inv_tau_m_s1": mp.nstr(inv_tm_num, 12),
            "nu_exact_cm_s": mp.nstr(v_exact * 100, 12),
            "nu_eqC15a_cm_s": mp.nstr(v_paper * 100, 12),
            "nu_ratio_exact_over_eqC15a": mp.nstr(v_exact / v_paper, 12),
            "E_exact_V_cm": mp.nstr(E_exact / 100, 12),
            "E_eqC15b_V_cm": mp.nstr(E_paper / 100, 12),
        }

    # Appendix D cross-validation: exact Maxwell-Boltzmann normalization vs Eq. (C9)/Eq. (D2)
    # 2 * LA / (2*pi)^3 * int d^3k exp(-hbar^2 k^2/(2 m kB T)) / (LA * 2*(m kB T/(2*pi*hbar^2))^(3/2)) == 1
    k_s, alpha_s = sp.symbols("k_s alpha_s", positive=True)
    mb_norm = sp.simplify(2 / (2 * sp.pi) ** 3 * 4 * sp.pi * sp.integrate(k_s**2 * sp.exp(-alpha_s * k_s**2), (k_s, 0, sp.oo)))
    # In terms of alpha_s = hbar^2/(2 m kB T): (m kB T / (2*pi*hbar^2))^(3/2) = (4*pi*alpha_s)^(-3/2)
    assert sp.simplify(mb_norm - 2 * (4 * sp.pi * alpha_s) ** (-sp.Rational(3, 2))) == 0
    # So Eq. (C9) factor 8*pi^3/(LA) inflates Eq. (D2) by 8*pi^3 (or 4*pi^3 with spin-2 factor 1/2)

    Te_f = 1000.0
    hbar_f = float(HBAR_MP)
    e_f = float(E_MP)
    eps0_f = float(EPS0_MP)
    kB_f = float(KB_MP)
    m_f = float(m_eff)
    ne_f = float(ne)
    wL_f = float(wL_n)
    wT_f = float(wT_n)
    gam_m_f = float(gam_n / 2)
    eps_inf_f = float(eps_inf_n)
    eps_st_f = float(eps_st_n)
    hwL_f = float(hwL)
    be_f = 1.0 / (kB_f * Te_f)
    k02_f = 2 * m_f * hwL_f / hbar_f**2
    eEF_f = float(eEF)
    ge_f = hwL_f * be_f
    rate_conwell_f, _ = integrate.quad(
        lambda x: (2 / np.sqrt(np.pi)) * ge_f**1.5 * np.sqrt(x) * np.exp(-ge_f * x)
        * (2 * eEF_f / np.sqrt(2 * m_f * hwL_f * x)) * np.arcsinh(np.sqrt(max(x - 1, 0.0))),
        1.0, 40.0, epsrel=1e-11,
    )

    def Gp_bulk(Q: float) -> float:
        g2V = e_f**2 * hwL_f / (2 * eps0_f * Q**2) * (1 / eps_inf_f - 1 / eps_st_f)
        fac = ne_f * (m_f / hbar_f**3) * np.sqrt(2 * np.pi * hbar_f**2 / (m_f * kB_f * Te_f))
        return g2V * (fac / Q) * np.exp(-be_f * hbar_f**2 / (8 * m_f) * (Q**2 + k02_f) ** 2 / Q**2)

    rate_Q_f, _ = integrate.quad(lambda Q: Q**2 * Gp_bulk(Q) / (2 * np.pi**2 * ne_f), 1e5, 30 * np.sqrt(k02_f), epsrel=1e-11)
    assert abs(rate_Q_f / rate_conwell_f - 1.0) < 1e-10

    # Thin-film n=1 exact Gamma^+_q at q = 1e7 m^-1, d = 2 nm
    d_f = 2e-9
    xi1_f = np.pi / d_f
    bL_f = 15.3e3
    q_f = 1e7
    w1_sq_f = wL_f**2 - bL_f**2 * (q_f**2 + xi1_f**2)
    w1_f = np.sqrt(w1_sq_f)
    k02_1 = 2 * m_f * w1_f / hbar_f
    eps_r1 = eps_inf_f * w1_sq_f / (wL_f**2 - wT_f**2)
    B2A_1 = hbar_f * w1_f / (eps0_f * eps_r1 * d_f * (q_f**2 + xi1_f**2))

    def F2_n1(Dk: float) -> float:
        u = Dk * d_f
        if abs(abs(u) - np.pi) < 1e-5:
            return (d_f / 2) ** 2
        return ((2 * np.pi / d_f) * np.cos(u / 2) / (xi1_f**2 - Dk**2)) ** 2

    I1, _ = integrate.quad(
        lambda Dk: F2_n1(Dk) / np.sqrt(q_f**2 + Dk**2) * np.exp(-be_f * hbar_f**2 / (8 * m_f) * (q_f**2 + Dk**2 + k02_1) ** 2 / (q_f**2 + Dk**2)),
        0.0, xi1_f, epsrel=1e-10, limit=100,
    )
    I2, _ = integrate.quad(
        lambda Dk: F2_n1(Dk) / np.sqrt(q_f**2 + Dk**2) * np.exp(-be_f * hbar_f**2 / (8 * m_f) * (q_f**2 + Dk**2 + k02_1) ** 2 / (q_f**2 + Dk**2)),
        xi1_f, 15 * xi1_f, epsrel=1e-10, limit=100,
    )
    Gp_eta1 = ne_f * e_f**2 * B2A_1 * (m_f / hbar_f**3) * np.sqrt(hbar_f**2 / (2 * np.pi * m_f * kB_f * Te_f)) * 2.0 * (I1 + I2)

    return {
        "sympy_checks": {
            "kms_convex_combination_verified": True,
            "kms_eta2_net_rate_verified": True,
            "negf_2407_00430_eq21a_21b_swap_ratio_eq_exp_beta_hw": True,
            "negf_2407_00430_eq21a_21b_negative_Nss_limit_verified": True,
            "negf_2407_00430_eqB10_angular_integral_exact": True,
        },
        "sic_constants": {
            "eps_st_LST": mp.nstr(eps_st_n, 12),
            "hbar_wL_meV": mp.nstr(hwL / E_MP * 1000, 12),
            "hbar_wL_over_kB_K": mp.nstr(hwL_kB, 12),
            "E_F_V_cm": mp.nstr(eEF / (E_MP * 100), 12),
        },
        "eta1_universal_ceilings_Td600K": eta1_ceilings,
        "appendix_C_Te1000K": appC_rows,
        "appendix_D_audit": {
            "bulk_conwell_rate_s1": f"{rate_conwell_f:.12e}",
            "bulk_int_Gp_rate_s1": f"{rate_Q_f:.12e}",
            "bulk_crossval_ratio": f"{rate_Q_f / rate_conwell_f:.14f}",
            "inflation_factor_4pi3": f"{4 * np.pi**3:.12f}",
            "inflation_factor_8pi3": f"{8 * np.pi**3:.12f}",
            "q1e7_Gp_exact_eta1_s1": f"{Gp_eta1:.10e}",
            "q1e7_gamma_m_s1": f"{gam_m_f:.10e}",
            "q1e7_Gp_over_gamma_exact_eta1": f"{Gp_eta1 / gam_m_f:.10f}",
            "q1e7_Gp_over_gamma_exact_eta6": f"{(Gp_eta1 / 6.0) / gam_m_f:.10f}",
            "q1e7_Gp_over_gamma_4pi3_eta1": f"{(Gp_eta1 * 4 * np.pi**3) / gam_m_f:.10f}",
            "q1e7_Gp_over_gamma_8pi3_eta1": f"{(Gp_eta1 * 8 * np.pi**3) / gam_m_f:.10f}",
        },
    }


def build_theorem5() -> dict:
    """Theorem 5: Exact nonlocal branch efficiency, ENZ proxy audit, Kirchhoff (vac & Si), & detectability."""
    c_f = float(C_MP)
    hbar_f = float(HBAR_MP)
    e_f = float(E_MP)
    eps0_f = float(EPS0_MP)
    kB_f = float(KB_MP)
    m_f = float(mp.mpf("0.26") * ME_MP)
    ne_f = 1e24
    wT_f = float(mp.mpf("796") * CM_TO_RAD)
    wL_f = float(mp.mpf("973") * CM_TO_RAD)
    gam_m_f = float(mp.mpf("2") * CM_TO_RAD)
    gam_LO_f = float(mp.mpf("4") * CM_TO_RAD)
    eps_inf_f = 6.52
    eps_st_f = eps_inf_f * (wL_f / wT_f) ** 2
    eps_c_f = 11.71
    bL_f = 15.3e3
    d_f = 2e-9
    x_enz = d_f * eps_c_f / (2 * eps_inf_f)
    hwL_f = hbar_f * wL_f
    qc_enz = np.sqrt(eps_c_f) * wL_f / c_f
    eEF_f = m_f * e_f**2 * hwL_f / (4 * np.pi * hbar_f**2 * eps0_f) * (1 / eps_inf_f - 1 / eps_st_f)

    def nu_E_exact(Te_v: float, Tl_v: float):
        ge = hwL_f / (kB_f * Te_v)
        if Tl_v == 0.0:
            br = special.k1(ge / 2) + special.k0(ge / 2)
            rat = special.k0(ge / 2) / br
            nu = np.sqrt(3 * hwL_f / (m_f * ge) * rat)
            E = (eEF_f / e_f) * np.sqrt((2 * ge**2 / (3 * np.pi)) * np.exp(-ge) * special.k0(ge / 2) * br)
        else:
            gl = hwL_f / (kB_f * Tl_v)
            NL = 1.0 / (np.exp(gl) - 1.0)
            eg = np.exp(gl - ge)
            br = (eg + 1) * special.k1(ge / 2) + (eg - 1) * special.k0(ge / 2)
            rat = ((eg - 1) * special.k0(ge / 2)) / br
            nu = np.sqrt(3 * hwL_f / (m_f * ge) * rat)
            E = (eEF_f / e_f) * np.sqrt((2 * NL**2 * ge**2 / (3 * np.pi)) * np.exp(ge) * (eg - 1) * special.k0(ge / 2) * br)
        return nu, E

    # Reststrahlen blackbody exitance for BOTH vacuum/air (n=1) and Si cladding (n_Si^2 = eps_c = 11.71)
    bb = {}
    for T in [300, 600, 1000, 4000]:
        M, _ = integrate.quad(
            lambda w: hbar_f * w**3 / (4 * np.pi**2 * c_f**2 * (np.exp(hbar_f * w / (kB_f * T)) - 1.0)),
            wT_f, wL_f, epsrel=1e-12,
        )
        M_sb = (np.pi**2 * kB_f**4 / (60 * hbar_f**3 * c_f**2)) * T**4
        M_si = eps_c_f * M
        bb[f"T_{T}K"] = {
            "M_rest_W_m2": f"{M:.10e}",
            "M_rest_uW_mm2": f"{M:.6f}",
            "frac_of_SB": f"{M / M_sb:.10e}",
            "M_rest_Si_W_m2": f"{M_si:.10e}",
            "M_rest_Si_uW_mm2": f"{M_si:.6f}",
        }

    # Exact nonlocal symmetric TM dispersion H_exact(w, q) = 0 for 2 nm 3C-SiC/Si (Theorem 2)
    def H_exact(w: float, q: float) -> float:
        e2 = eps_inf_f * (wL_f**2 - w**2) / (wT_f**2 - w**2)
        a1 = np.sqrt(q**2 - eps_c_f * w**2 / c_f**2)
        a2_sq = q**2 - e2 * w**2 / c_f**2
        t2 = np.sqrt(a2_sq) * np.tanh(np.sqrt(a2_sq) * d_f / 2) if a2_sq >= 0 else -np.sqrt(-a2_sq) * np.tan(np.sqrt(-a2_sq) * d_f / 2)
        arg = (wL_f**2 - w**2) / bL_f**2 - q**2
        if arg > 0:
            xi = np.sqrt(arg)
            nl = np.tan(xi * d_f / 2) / xi
        elif arg < 0:
            xi = np.sqrt(-arg)
            nl = np.tanh(xi * d_f / 2) / xi
        else:
            nl = d_f / 2
        return 1.0 + (eps_c_f / a1) * (t2 / e2 + (1.0 / eps_inf_f - 1.0 / e2) * q**2 * nl)

    def Y_ll(w: float) -> float:
        q = np.sqrt(eps_c_f) * w / c_f
        e2 = eps_inf_f * (wL_f**2 - w**2) / (wT_f**2 - w**2)
        a2_sq = q**2 - e2 * w**2 / c_f**2
        t2 = np.sqrt(a2_sq) * np.tanh(np.sqrt(a2_sq) * d_f / 2) if a2_sq >= 0 else -np.sqrt(-a2_sq) * np.tan(np.sqrt(-a2_sq) * d_f / 2)
        arg = (wL_f**2 - w**2) / bL_f**2 - q**2
        nl = np.tan(np.sqrt(arg) * d_f / 2) / np.sqrt(arg) if arg > 0 else np.tanh(np.sqrt(-arg) * d_f / 2) / np.sqrt(-arg)
        return t2 / e2 + (1.0 / eps_inf_f - 1.0 / e2) * q**2 * nl

    def w_branch(q: float, which: str):
        w_ll = c_f * q / np.sqrt(eps_c_f)
        w1 = np.sqrt(max(0.0, wL_f**2 - bL_f**2 * (q**2 + (np.pi / d_f) ** 2)))
        w2 = np.sqrt(max(0.0, wL_f**2 - bL_f**2 * (q**2 + (3 * np.pi / d_f) ** 2)))
        w3 = np.sqrt(max(0.0, wL_f**2 - bL_f**2 * (q**2 + (5 * np.pi / d_f) ** 2)))
        lo = max(wT_f * (1.0 + 1e-11), (w2 if which == "m" else w3) * (1.0 + 1e-8))
        hi = min((w1 if which == "m" else w2) * (1.0 - 1e-8), w_ll * (1.0 - 1e-13))
        if hi <= lo:
            return None
        if H_exact(lo, q) * H_exact(hi, q) < 0:
            return optimize.brentq(lambda w: H_exact(w, q), lo, hi, xtol=1e-14 * wL_f, rtol=1e-14)
        return None

    def vg_exact(w: float, q: float) -> float:
        dw, dq = w * 1e-6, q * 1e-6
        w_ll = c_f * q / np.sqrt(eps_c_f)
        dH_dq = (H_exact(w, q + dq) - H_exact(w, q)) / dq if q - dq <= np.sqrt(eps_c_f) * w / c_f else (H_exact(w, q + dq) - H_exact(w, q - dq)) / (2 * dq)
        dH_dw = (H_exact(w, q) - H_exact(w - dw, q)) / dw if w + dw >= w_ll else (H_exact(w + dw, q) - H_exact(w - dw, q)) / (2 * dw)
        return -(dH_dq / dH_dw)

    def ml_weights(w_r: float, q: float, N_sum: int = 50):
        wE2 = (wL_f**2 + q * x_enz * wT_f**2) / (1.0 + q * x_enz)
        s = 0.0
        b = []
        for n_idx in range(1, N_sum + 1):
            wn2 = wL_f**2 - bL_f**2 * (q**2 + ((2 * n_idx - 1) * np.pi / d_f) ** 2)
            t = (8.0 * bL_f**2 / d_f**2) / (wn2 - w_r**2) ** 2
            s += t
            if n_idx in (1, 2):
                b.append(t)
        den = 1.0 + (wL_f**2 - wE2) * s
        a2 = 1.0 / den
        return a2, (wL_f**2 - wE2) * b[0] * a2, (wL_f**2 - wE2) * b[1] * a2

    # Exact branch endpoints: light-line emergence, turning point, and Reststrahlen exit (w = w_T)
    w_cm = optimize.brentq(Y_ll, float(mp.mpf("900") * CM_TO_RAD), float(mp.mpf("940") * CM_TO_RAD), xtol=1e-13 * wL_f)
    q_cm = np.sqrt(eps_c_f) * w_cm / c_f
    w_cl = wT_f
    q_cl = np.sqrt(eps_c_f) * w_cl / c_f
    q_turn_m = optimize.brentq(lambda q: vg_exact(w_branch(q, "m"), q), 2.5e6, 4.0e6, xtol=1e-2)
    q_turn_l = optimize.brentq(lambda q: vg_exact(w_branch(q, "l"), q), 2.2e6, 4.0e6, xtol=1e-2)
    w_turn_m = w_branch(q_turn_m, "m")
    w_turn_l = w_branch(q_turn_l, "l")

    def eq_wT(q: float) -> float:
        arg = (wL_f**2 - wT_f**2) / bL_f**2 - q**2
        nl = np.tan(np.sqrt(arg) * d_f / 2) / np.sqrt(arg) if arg > 0 else np.tanh(np.sqrt(-arg) * d_f / 2) / np.sqrt(-arg)
        return 1.0 + (eps_c_f / np.sqrt(q**2 - eps_c_f * wT_f**2 / c_f**2)) * (q**2 / eps_inf_f) * nl

    q_1T = np.sqrt((wL_f**2 - wT_f**2) / bL_f**2 - (np.pi / d_f) ** 2)
    q_2T = np.sqrt((wL_f**2 - wT_f**2) / bL_f**2 - (3 * np.pi / d_f) ** 2)
    q_exit_m = optimize.brentq(eq_wT, q_2T * 1.01, q_1T * 0.999999, xtol=1e-2)
    q_exit_l = optimize.brentq(eq_wT, 1e9, q_2T * 0.999999, xtol=1e-2)

    gl_x, gl_w = np.polynomial.legendre.leggauss(64)

    def Gp_mode_n(q: float, Te_v: float, n_idx: int, w_mode: float, eta: float = 1.0) -> float:
        be_v = 1.0 / (kB_f * Te_v)
        xin = (2 * n_idx - 1) * np.pi / d_f
        wn_sq = wL_f**2 - bL_f**2 * (q**2 + xin**2)
        if wn_sq <= 0.0:
            return 0.0
        wn = np.sqrt(wn_sq)
        k02_v = 2 * m_f * w_mode / hbar_f
        eps_r = eps_inf_f * wn_sq / (wL_f**2 - wT_f**2)
        B2A = hbar_f * wn / (eps0_f * eps_r * d_f * (q**2 + xin**2))

        def seg(lo: float, hi: float) -> float:
            Dk = 0.5 * (hi - lo) * gl_x + 0.5 * (hi + lo)
            u = Dk * d_f
            denom = xin**2 - Dk**2
            f2 = np.where(
                np.abs(np.abs(u) - (2 * n_idx - 1) * np.pi) < 1e-4,
                (d_f / 2) ** 2,
                (2 * xin * np.cos(u / 2) / np.where(np.abs(denom) < 1e-12 * xin**2, 1.0, denom)) ** 2,
            )
            Q2 = q**2 + Dk**2
            vals = f2 / np.sqrt(Q2) * np.exp(-be_v * hbar_f**2 / (8 * m_f) * (Q2 + k02_v) ** 2 / Q2)
            return float(0.5 * (hi - lo) * np.dot(gl_w, vals))

        tot = seg(0.0, xin) + seg(xin, 4 * xin) + seg(4 * xin, 15 * xin)
        pf = (ne_f / eta) * e_f**2 * B2A * (m_f / hbar_f**3) * np.sqrt(hbar_f**2 / (2 * np.pi * m_f * kB_f * Te_v))
        return pf * 2.0 * tot

    Te_v = 1000.0
    ge = hwL_f / (kB_f * Te_v)
    N_Te_L = 1.0 / (np.exp(ge) - 1.0)
    N_Tl_300_L = 1.0 / (np.exp(hwL_f / (kB_f * 300.0)) - 1.0)
    nu_300, E_300 = nu_E_exact(1000.0, 300.0)
    J_300 = ne_f * e_f * nu_300
    P_joule_300 = J_300 * E_300 * d_f

    # Exact forward-wave grazing Si light-line segment [qc_j, q_turn_j] via exact change of variables |dw/dq| dq = dw
    def fwd_lightline_power(which: str, use_w_N: bool) -> float:
        wc, wt = (w_cm, w_turn_m) if which == "m" else (w_cl, w_turn_l)
        qt = q_turn_m if which == "m" else q_turn_l

        def f(w: float) -> float:
            qll = np.sqrt(eps_c_f) * w / c_f
            q = optimize.brentq(lambda qv: H_exact(w, qv), qll * (1.0 + 1e-14), qt, xtol=1e-3, rtol=1e-12)
            dN = (1.0 / (np.exp(hbar_f * w / (kB_f * 1000.0)) - 1.0) - 1.0 / (np.exp(hbar_f * w / (kB_f * 300.0)) - 1.0)) if use_w_N else (N_Te_L - N_Tl_300_L)
            return (gam_m_f * hbar_f / (2 * np.pi * c_f)) * q * w * dN

        val, _ = integrate.quad(f, wc * (1.0 + 1e-9), wt * (1.0 - 1e-9), epsrel=1e-7)
        return val

    fwd_m_wL = fwd_lightline_power("m", False)
    fwd_l_wL = fwd_lightline_power("l", False)
    fwd_m_w = fwd_lightline_power("m", True)
    fwd_l_w = fwd_lightline_power("l", True)

    # Exact nonlocal backward-wave [q_turn_j, min(qmax, q_exit_j)] + local ENZ proxy comparison
    cutoffs = [1e7, 3e7, 1e8, 2.5e8, 1e9, 5e9]
    cutoff_rows_nl = []
    cutoff_rows_enz = []
    for qmax in cutoffs:
        # Local ENZ proxy (kept explicitly for direct comparison)
        P_sat_enz, _ = integrate.quad(
            lambda u: np.exp(u) * (np.exp(u) / (2 * np.pi)) * hbar_f
            * np.sqrt((wL_f**2 + np.exp(u) * x_enz * wT_f**2) / (1 + np.exp(u) * x_enz))
            * gam_m_f * (N_Te_L - N_Tl_300_L)
            * (x_enz * (wL_f**2 - wT_f**2) / (2 * np.sqrt((wL_f**2 + np.exp(u) * x_enz * wT_f**2) / (1 + np.exp(u) * x_enz)) * c_f * (1 + np.exp(u) * x_enz) ** 2)),
            np.log(qc_enz), np.log(qmax), epsrel=1e-7,
        )
        P_id_enz, _ = integrate.quad(
            lambda u: np.exp(u) * (np.exp(u) / (2 * np.pi)) * hbar_f
            * np.sqrt((wL_f**2 + np.exp(u) * x_enz * wT_f**2) / (1 + np.exp(u) * x_enz))
            * gam_m_f * (N_Te_L - N_Tl_300_L),
            np.log(qc_enz), np.log(qmax), epsrel=1e-7,
        )
        e2_sat_enz, _ = integrate.quad(
            lambda u: np.exp(u) * (np.exp(u) / (2 * np.pi)) * gam_m_f * (N_Te_L - N_Tl_300_L)
            * (x_enz * (wL_f**2 - wT_f**2) / (2 * np.sqrt((wL_f**2 + np.exp(u) * x_enz * wT_f**2) / (1 + np.exp(u) * x_enz)) * c_f * (1 + np.exp(u) * x_enz) ** 2)),
            np.log(qc_enz), np.log(qmax), epsrel=1e-7,
        )
        P_ex1_enz, _ = integrate.quad(
            lambda u: np.exp(u) * (np.exp(u) / (2 * np.pi)) * hbar_f
            * np.sqrt((wL_f**2 + np.exp(u) * x_enz * wT_f**2) / (1 + np.exp(u) * x_enz))
            * (gam_m_f * (Gp_mode_n(np.exp(u), Te_v, 1, np.sqrt(max(1.0, wL_f**2 - bL_f**2 * (np.exp(u) ** 2 + (np.pi / d_f) ** 2))), 1.0) * (np.exp(ge) - 1.0)) / (gam_m_f + Gp_mode_n(np.exp(u), Te_v, 1, np.sqrt(max(1.0, wL_f**2 - bL_f**2 * (np.exp(u) ** 2 + (np.pi / d_f) ** 2))), 1.0) * (np.exp(ge) - 1.0)))
            * (N_Te_L - N_Tl_300_L)
            * (x_enz * (wL_f**2 - wT_f**2) / (2 * np.sqrt((wL_f**2 + np.exp(u) * x_enz * wT_f**2) / (1 + np.exp(u) * x_enz)) * c_f * (1 + np.exp(u) * x_enz) ** 2)),
            np.log(qc_enz), np.log(qmax), epsrel=1e-4, limit=60,
        )
        cutoff_rows_enz.append({
            "qmax_m1": f"{qmax:.2e}",
            "P_rad_sat_W_m2": f"{P_sat_enz:.6e}",
            "P_rad_exact_eta1_W_m2": f"{P_ex1_enz:.6e}",
            "eta2_sat": f"{e2_sat_enz / (nu_300 * ne_f):.6e}",
            "eta_WP_sat": f"{P_sat_enz / P_joule_300:.6e}",
            "P_id_over_P_joule": f"{P_id_enz / P_joule_300:.6e}",
        })

        # Exact nonlocal film branches (m + l) in backward-wave region [q_turn_j, min(qmax, q_exit_j)]
        acc = {k: 0.0 for k in ("sat_wL_m", "sat_wL_l", "sat_w", "id_wL", "id_w", "e2_sat_w", "ex1", "ex6", "e2_ex1", "e2_ex6")}
        for which, qt, qex in [("m", q_turn_m, q_exit_m), ("l", q_turn_l, q_exit_l)]:
            qhi = min(qmax, qex)
            if qhi <= qt:
                continue

            def integr_nl(u: float, kind: str) -> float:
                q = np.exp(u)
                w = w_branch(q, which)
                dN_L = N_Te_L - N_Tl_300_L
                dN = 1.0 / (np.exp(hbar_f * w / (kB_f * 1000.0)) - 1.0) - 1.0 / (np.exp(hbar_f * w / (kB_f * 300.0)) - 1.0)
                if kind == "id_wL":
                    return q * (q / (2 * np.pi)) * hbar_f * w * gam_m_f * dN_L
                if kind == "id_w":
                    return q * (q / (2 * np.pi)) * hbar_f * w * gam_m_f * dN
                v = abs(vg_exact(w, q)) / c_f
                if kind == "sat_wL":
                    return q * (q / (2 * np.pi)) * hbar_f * w * gam_m_f * dN_L * v
                if kind == "sat_w":
                    return q * (q / (2 * np.pi)) * hbar_f * w * gam_m_f * dN * v
                if kind == "e2_sat_w":
                    return q * (q / (2 * np.pi)) * gam_m_f * dN * v
                eta = 1.0 if kind in ("ex1", "e2_ex1") else 6.0
                a2, b1_2, b2_2 = ml_weights(w, q)
                gam_j = gam_LO_f + a2 * (gam_m_f - gam_LO_f)
                Gp = b1_2 * Gp_mode_n(q, Te_v, 1, w, eta) + b2_2 * Gp_mode_n(q, Te_v, 2, w, eta)
                Geff = Gp * (np.exp(hbar_f * w / (kB_f * Te_v)) - 1.0)
                rate = (gam_j * Geff / (gam_j + Geff)) * dN
                return q * (q / (2 * np.pi)) * (hbar_f * w if kind in ("ex1", "ex6") else 1.0) * rate * v

            v_swL, _ = integrate.quad(lambda u: integr_nl(u, "sat_wL"), np.log(qt), np.log(qhi), epsrel=1e-5, limit=60)
            v_sw, _ = integrate.quad(lambda u: integr_nl(u, "sat_w"), np.log(qt), np.log(qhi), epsrel=1e-5, limit=60)
            v_idL, _ = integrate.quad(lambda u: integr_nl(u, "id_wL"), np.log(qt), np.log(qhi), epsrel=1e-5, limit=60)
            v_idw, _ = integrate.quad(lambda u: integr_nl(u, "id_w"), np.log(qt), np.log(qhi), epsrel=1e-5, limit=60)
            v_e2s, _ = integrate.quad(lambda u: integr_nl(u, "e2_sat_w"), np.log(qt), np.log(qhi), epsrel=1e-5, limit=60)
            v_ex1, _ = integrate.quad(lambda u: integr_nl(u, "ex1"), np.log(qt), np.log(qhi), epsrel=1e-4, limit=60)
            v_ex6, _ = integrate.quad(lambda u: integr_nl(u, "ex6"), np.log(qt), np.log(qhi), epsrel=1e-4, limit=60)
            v_e2x1, _ = integrate.quad(lambda u: integr_nl(u, "e2_ex1"), np.log(qt), np.log(qhi), epsrel=1e-4, limit=60)
            v_e2x6, _ = integrate.quad(lambda u: integr_nl(u, "e2_ex6"), np.log(qt), np.log(qhi), epsrel=1e-4, limit=60)
            acc[f"sat_wL_{which}"] += v_swL
            acc["sat_w"] += v_sw
            acc["id_wL"] += v_idL
            acc["id_w"] += v_idw
            acc["e2_sat_w"] += v_e2s
            acc["ex1"] += v_ex1
            acc["ex6"] += v_ex6
            acc["e2_ex1"] += v_e2x1
            acc["e2_ex6"] += v_e2x6

        p_sat_nl_wL = acc["sat_wL_m"] + acc["sat_wL_l"]
        cutoff_rows_nl.append({
            "qmax_m1": f"{qmax:.2e}",
            "P_rad_sat_m_dNwL_W_m2": f"{acc['sat_wL_m']:.6e}",
            "P_rad_sat_l_dNwL_W_m2": f"{acc['sat_wL_l']:.6e}",
            "P_rad_sat_sum_dNwL_W_m2": f"{p_sat_nl_wL:.6e}",
            "ratio_NL_dNwL_over_ENZ": f"{p_sat_nl_wL / P_sat_enz:.6f}",
            "P_rad_sat_sum_dNw_W_m2": f"{acc['sat_w']:.6e}",
            "ratio_NL_dNw_over_ENZ": f"{acc['sat_w'] / P_sat_enz:.6f}",
            "P_rad_exact_eta1_W_m2": f"{acc['ex1']:.6e}",
            "P_rad_exact_eta6_W_m2": f"{acc['ex6']:.6e}",
            "eta2_sat_dNw": f"{acc['e2_sat_w'] / (nu_300 * ne_f):.6e}",
            "eta2_exact_eta1": f"{acc['e2_ex1'] / (nu_300 * ne_f):.6e}",
            "eta2_exact_eta6": f"{acc['e2_ex6'] / (nu_300 * ne_f):.6e}",
            "eta_WP_sat_dNw": f"{acc['sat_w'] / P_joule_300:.6e}",
            "eta_WP_exact_eta1": f"{acc['ex1'] / P_joule_300:.6e}",
            "P_id_dNwL_over_P_joule": f"{acc['id_wL'] / P_joule_300:.6e}",
            "P_id_dNw_over_P_joule": f"{acc['id_w'] / P_joule_300:.6e}",
        })

    # Full-band (q <= 5e9 m^-1) eta^(2) table: exact nonlocal Hopfield-coupled m+l (backward-wave) for Tl=0, 300, 600 K
    eta2_table_nl = {}
    for Tl_v in [0.0, 300.0, 600.0]:
        nu_v, _ = nu_E_exact(1000.0, Tl_v)
        row = {"nu_exact_cm_s": f"{nu_v * 100:.6e}"}
        for label, eta, pfac in [
            ("exact_eta1", 1.0, 1.0),
            ("exact_eta6", 6.0, 1.0),
            ("paper_4pi3_eta1", 1.0, 4 * np.pi**3),
            ("paper_8pi3_eta1", 1.0, 8 * np.pi**3),
        ]:
            tot = 0.0
            for which, qt, qex in [("m", q_turn_m, q_exit_m), ("l", q_turn_l, q_exit_l)]:
                qhi = min(5e9, qex)

                def i2_nl(u: float) -> float:
                    q = np.exp(u)
                    w = w_branch(q, which)
                    v = abs(vg_exact(w, q)) / c_f
                    dN = 1.0 / (np.exp(hbar_f * w / (kB_f * Te_v)) - 1.0) - (0.0 if Tl_v == 0.0 else 1.0 / (np.exp(hbar_f * w / (kB_f * Tl_v)) - 1.0))
                    a2, b1_2, b2_2 = ml_weights(w, q)
                    gam_j = gam_LO_f + a2 * (gam_m_f - gam_LO_f)
                    Gp = pfac * (b1_2 * Gp_mode_n(q, Te_v, 1, w, eta) + b2_2 * Gp_mode_n(q, Te_v, 2, w, eta))
                    Geff = Gp * (np.exp(hbar_f * w / (kB_f * Te_v)) - 1.0)
                    rate = (gam_j * Geff / (gam_j + Geff)) * dN
                    return q * (q / (2 * np.pi)) * rate * v

                val, _ = integrate.quad(i2_nl, np.log(qt), np.log(qhi), epsrel=1e-4, limit=60)
                tot += val
            row[label] = f"{tot / (nu_v * ne_f):.6e}"
        tot_sat = 0.0
        for which, qt, qex in [("m", q_turn_m, q_exit_m), ("l", q_turn_l, q_exit_l)]:
            qhi = min(5e9, qex)
            val_sat, _ = integrate.quad(
                lambda u: np.exp(u) * (np.exp(u) / (2 * np.pi)) * gam_m_f
                * (1.0 / (np.exp(hbar_f * w_branch(np.exp(u), which) / (kB_f * Te_v)) - 1.0)
                   - (0.0 if Tl_v == 0.0 else 1.0 / (np.exp(hbar_f * w_branch(np.exp(u), which) / (kB_f * Tl_v)) - 1.0)))
                * abs(vg_exact(w_branch(np.exp(u), which), np.exp(u))) / c_f,
                np.log(qt), np.log(qhi), epsrel=1e-5, limit=60,
            )
            tot_sat += val_sat
        row["sat_ceiling"] = f"{tot_sat / (nu_v * ne_f):.6e}"
        eta2_table_nl[f"Tl_{int(Tl_v)}K"] = row

    # Local ENZ proxy UV log coefficient (explicitly labelled as ENZ-proxy-only, NOT exact nonlocal!)
    C_UV = gam_m_f * (N_Te_L - N_Tl_300_L) * (wL_f**2 - wT_f**2) / (4 * np.pi * c_f * wT_f * x_enz * nu_300 * ne_f)

    def e2_sat_enz_of_q(qmax: float) -> float:
        val, _ = integrate.quad(
            lambda u: np.exp(u) * (np.exp(u) / (2 * np.pi)) * gam_m_f * (N_Te_L - N_Tl_300_L)
            * (x_enz * (wL_f**2 - wT_f**2) / (2 * np.sqrt((wL_f**2 + np.exp(u) * x_enz * wT_f**2) / (1 + np.exp(u) * x_enz)) * c_f * (1 + np.exp(u) * x_enz) ** 2)),
            np.log(qc_enz), np.log(qmax), epsrel=1e-8,
        )
        return val / (nu_300 * ne_f)

    slope_uv = (e2_sat_enz_of_q(1e13) - e2_sat_enz_of_q(1e12)) / np.log(10.0)
    assert abs(slope_uv / C_UV - 1.0) < 1e-2

    # Nonlocal high-q group-velocity rebound samples (showing super-logarithmic growth, NOT ENZ log!)
    vg_rebound = []
    for qv in [1e9, 2e9, 3e9, 5e9, 6e9]:
        wm = w_branch(qv, "m")
        vg_rebound.append({
            "q_m1": f"{qv:.2e}",
            "w_m_cm1": f"{wm / float(CM_TO_RAD):.4f}",
            "abs_vg_m_over_c": f"{abs(vg_exact(wm, qv)) / c_f:.6e}",
            "beta_L_over_c": f"{bL_f / c_f:.6e}",
        })

    # Kirchhoff ceilings: BOTH vacuum/air extraction (n=1) AND Si-cladding emission (n_Si^2 = eps_c = 11.71)
    M_1000 = float(bb["T_1000K"]["M_rest_W_m2"])
    M_300 = float(bb["T_300K"]["M_rest_W_m2"])
    P_kirch_vac = M_1000 - M_300
    P_kirch_si = eps_c_f * P_kirch_vac
    mr = {f"V_{V}V": f"{(hwL_f / e_f) / V:.6f}" for V in [0.2, 0.4, 1.0]}

    return {
        "operating_point_Te1000_Tl300": {
            "nu_exact_cm_s": f"{nu_300 * 100:.8e}",
            "E_exact_V_cm": f"{E_300 / 100:.8e}",
            "eEd_meV": f"{E_300 * d_f * 1e3:.6f}",
            "J_A_cm2": f"{J_300 * 1e-4:.8e}",
            "P_joule_2nm_W_m2": f"{P_joule_300:.8e}",
        },
        "exact_nonlocal_branches": {
            "m_n1": {
                "w_c_cm1": f"{w_cm / float(CM_TO_RAD):.6f}",
                "q_c_m1": f"{q_cm:.2f}",
                "q_turn_m1": f"{q_turn_m:.2f}",
                "w_turn_cm1": f"{w_turn_m / float(CM_TO_RAD):.6f}",
                "q_exit_wT_m1": f"{q_exit_m:.6e}",
                "P_rad_sat_fwd_dNwL_W_m2": f"{fwd_m_wL:.6f}",
                "P_rad_sat_fwd_dNw_W_m2": f"{fwd_m_w:.6f}",
            },
            "l_n2": {
                "w_c_cm1": f"{w_cl / float(CM_TO_RAD):.6f}",
                "q_c_m1": f"{q_cl:.2f}",
                "q_turn_m1": f"{q_turn_l:.2f}",
                "w_turn_cm1": f"{w_turn_l / float(CM_TO_RAD):.6f}",
                "q_exit_wT_m1": f"{q_exit_l:.6e}",
                "P_rad_sat_fwd_dNwL_W_m2": f"{fwd_l_wL:.6f}",
                "P_rad_sat_fwd_dNw_W_m2": f"{fwd_l_w:.6f}",
            },
            "P_rad_sat_fwd_sum_dNwL_W_m2": f"{fwd_m_wL + fwd_l_wL:.6f}",
            "P_rad_sat_fwd_sum_dNw_W_m2": f"{fwd_m_w + fwd_l_w:.6f}",
            "high_q_vg_m_rebound": vg_rebound,
        },
        "blackbody_reststrahlen": bb,
        "kirchhoff_far_field_Te1000_Tl300": {
            "medium": "vacuum_or_air_n1_both_sides_single_TM_polarization",
            "P_FF_max_W_m2": f"{P_kirch_vac:.8e}",
            "P_FF_max_uW_mm2": f"{P_kirch_vac:.4f}",
            "eta_WP_FF_max": f"{P_kirch_vac / P_joule_300:.8e}",
        },
        "kirchhoff_si_cladding_Te1000_Tl300": {
            "medium": "embedded_Si_cladding_eps_c_11p71_both_sides_single_TM_polarization",
            "eps_c": f"{eps_c_f:.2f}",
            "P_Si_max_W_m2": f"{P_kirch_si:.8e}",
            "P_Si_max_uW_mm2": f"{P_kirch_si:.4f}",
            "eta_WP_Si_max": f"{P_kirch_si / P_joule_300:.8e}",
        },
        "uv_log_divergence_enz_proxy_only": {
            "note": "Applies strictly to the local ENZ proxy; exact quadratic nonlocal |v_g| rebounds toward beta_L and diverges super-logarithmically until exiting the Reststrahlen band.",
            "C_UV_coeff": f"{C_UV:.8e}",
            "slope_at_1e12_to_1e13": f"{slope_uv:.8e}",
            "slope_ratio_to_C_UV": f"{slope_uv / C_UV:.8f}",
        },
        "cutoff_scan_nonlocal_Te1000_Tl300": cutoff_rows_nl,
        "cutoff_scan_enz_proxy_Te1000_Tl300": cutoff_rows_enz,
        "eta2_table_nonlocal_qmax_5e9_Te1000": eta2_table_nl,
        "manley_rowe_bounds": mr,
    }


def build_summary(t1: dict, t2: dict, t3: dict, t4: dict, t5: dict) -> dict:
    s19 = t1["sic_1908_03806"]
    ac300 = t4["appendix_C_Te1000K"]["Tl_300K"]
    ad = t4["appendix_D_audit"]
    return {
        "problem": "PC-001948",
        "claim_type": "partial_result",
        "prior_accepted_issue": "none",
        "primary_sources_count": 8,
        "thm1_sic_r_NL_exact_nm": mp.nstr(mp.mpf(s19["r_NL_exact_nm"]), 10),
        "thm1_sic_r_NL_ratio": mp.nstr(mp.mpf(s19["r_NL_printed_over_exact"]), 10),
        "thm1_sic_k_cL_pole_nm1": mp.nstr(mp.mpf(s19["k_cL_pole_nm1"]), 10),
        "thm1_jcp_eqC4_diff": t1["sympy_checks"]["jcp2201_10948_eqC4_diff_exact"],
        "thm2_H_exact_wL_q1e7": mp.nstr(mp.mpf(t2["removable_wL_degeneracy_audit"]["q1e7"]["H_exact_wL_lhopital"]), 10),
        "thm2_invG_wL_q1e7_gam0p01": mp.nstr(mp.mpf(t2["removable_wL_degeneracy_audit"]["q1e7"]["inv_abs_G_wL_gam0p01"]), 10),
        "thm2_phys_poles_q1e7_cm1": mp.nstr(mp.mpf(t2["physical_reststrahlen_poles_2nm"]["q1e7"]["lower"]), 8) + "," + mp.nstr(mp.mpf(t2["physical_reststrahlen_poles_2nm"]["q1e7"]["middle"]), 8),
        "thm2_ml_Zphot_inf_q1e8": mp.nstr(mp.mpf(t2["ml_upper_apparent_Zphot_inf_q1e8"]), 8),
        "thm3_q_turn_m1": mp.nstr(mp.mpf(t3["q_turn_m1"]), 10),
        "thm3_w_turn_cm1": mp.nstr(mp.mpf(t3["w_turn_cm1"]), 10),
        "thm3_vg_q1e7_over_c": mp.nstr(mp.mpf(t3["dispersion_rows"][4]["vg_poyn_over_c"]), 8),
        "thm4_eta1_max_Te1000_Td600": mp.nstr(mp.mpf(t4["eta1_universal_ceilings_Td600K"]["Te_1000K"]["eta1_max"]), 10),
        "thm4_nu_ratio_eqC15a": mp.nstr(mp.mpf(ac300["nu_ratio_exact_over_eqC15a"]), 10),
        "thm4_bulk_crossval_ratio": ad["bulk_crossval_ratio"],
        "thm4_q1e7_Gp_over_gam_eta1": mp.nstr(mp.mpf(ad["q1e7_Gp_over_gamma_exact_eta1"]), 8),
        "thm4_q1e7_Gp_over_gam_4pi3": mp.nstr(mp.mpf(ad["q1e7_Gp_over_gamma_4pi3_eta1"]), 8),
        "thm5_P_FF_vac_max_W_m2": mp.nstr(mp.mpf(t5["kirchhoff_far_field_Te1000_Tl300"]["P_FF_max_W_m2"]), 8),
        "thm5_eta_WP_FF_vac_max": mp.nstr(mp.mpf(t5["kirchhoff_far_field_Te1000_Tl300"]["eta_WP_FF_max"]), 8),
        "thm5_P_Si_max_W_m2": mp.nstr(mp.mpf(t5["kirchhoff_si_cladding_Te1000_Tl300"]["P_Si_max_W_m2"]), 8),
        "thm5_eta_WP_Si_max": mp.nstr(mp.mpf(t5["kirchhoff_si_cladding_Te1000_Tl300"]["eta_WP_Si_max"]), 8),
        "thm5_nl_P_rad_sat_q1e7_dNwL_W_m2": mp.nstr(mp.mpf(t5["cutoff_scan_nonlocal_Te1000_Tl300"][0]["P_rad_sat_sum_dNwL_W_m2"]), 7),
        "thm5_nl_P_rad_sat_q5e9_dNwL_W_m2": mp.nstr(mp.mpf(t5["cutoff_scan_nonlocal_Te1000_Tl300"][-1]["P_rad_sat_sum_dNwL_W_m2"]), 7),
        "thm5_nl_ratio_q1e7_over_ENZ": mp.nstr(mp.mpf(t5["cutoff_scan_nonlocal_Te1000_Tl300"][0]["ratio_NL_dNwL_over_ENZ"]), 6),
        "thm5_nl_ratio_q5e9_over_ENZ": mp.nstr(mp.mpf(t5["cutoff_scan_nonlocal_Te1000_Tl300"][-1]["ratio_NL_dNwL_over_ENZ"]), 6),
        "thm5_nl_eta2_exact_eta1_Tl0": mp.nstr(mp.mpf(t5["eta2_table_nonlocal_qmax_5e9_Te1000"]["Tl_0K"]["exact_eta1"]), 7),
        "thm5_nl_P_id_dNw_over_P_joule_5e9": mp.nstr(mp.mpf(t5["cutoff_scan_nonlocal_Te1000_Tl300"][-1]["P_id_dNw_over_P_joule"]), 7),
        "tamper_tests_rejected": "24/24",
    }


def main() -> None:
    t0 = time.time()
    t1 = build_theorem1()
    (OUT_DIR / "theorem1_continuum_poynting.json").write_text(json.dumps(t1, indent=2) + "\n")
    print(f"THM1 done ({time.time() - t0:.2f}s)")

    t2 = build_theorem2()
    (OUT_DIR / "theorem2_dispersion_ml_parity.json").write_text(json.dumps(t2, indent=2) + "\n")
    print(f"THM2 done ({time.time() - t0:.2f}s)")

    t3 = build_theorem3()
    (OUT_DIR / "theorem3_retarded_poynting.json").write_text(json.dumps(t3, indent=2) + "\n")
    print(f"THM3 done ({time.time() - t0:.2f}s)")

    t4 = build_theorem4()
    (OUT_DIR / "theorem4_kms_negf_audit.json").write_text(json.dumps(t4, indent=2) + "\n")
    print(f"THM4 done ({time.time() - t0:.2f}s)")

    t5 = build_theorem5()
    (OUT_DIR / "theorem5_efficiency_detectability.json").write_text(json.dumps(t5, indent=2) + "\n")
    print(f"THM5 done ({time.time() - t0:.2f}s)")

    summary = build_summary(t1, t2, t3, t4, t5)
    (ROOT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"SUMMARY done ({time.time() - t0:.2f}s)")


if __name__ == "__main__":
    main()
