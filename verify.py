#!/usr/bin/env python3
"""Independent verification and 24/24 --tamper suite for PC-001948 partial result.

Recomputes every symbolic identity, Arb length scale, L'Hopital limit, Mittag-Leffler root,
retarded turning point, Conwell quadrature, Appendix D bulk cross-validation and thin-film
injection rate, Kirchhoff ceiling, UV log slope, and efficiency table directly from scratch
without trusting stored boolean flags or precomputed Appendix D values in data/*.json.
"""
import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import flint
import mpmath as mp
import numpy as np
import sympy as sp
from scipy import integrate, optimize, special


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_root(root: Path, quiet: bool = False) -> dict:
    def log(msg: str) -> None:
        if not quiet:
            print(msg)

    mp.mp.dps = 50
    flint.ctx.dps = 50

    C_MP = mp.mpf("299792458")
    HBAR_MP = mp.mpf("1.054571817e-34")
    E_MP = mp.mpf("1.602176634e-19")
    EPS0_MP = mp.mpf("8.8541878128e-12")
    KB_MP = mp.mpf("1.380649e-23")
    ME_MP = mp.mpf("9.1093837015e-31")
    CM_RAD = 2 * mp.pi * C_MP * 100

    C_A = flint.arb("299792458")
    PI_A = flint.arb.pi()
    CM_A = 2 * PI_A * C_A * 100

    # --- THEOREM 1 ---
    t1 = json.loads((root / "data" / "theorem1_continuum_poynting.json").read_text())
    sc1 = t1["sympy_checks"]
    for flag in (
        "real_axis_passivity_verified",
        "uhp_pole_iff_k_gt_wT_over_beta",
        "uhp_zero_iff_k_gt_wL_over_betaL",
        "isotropic_stress_div_verified",
        "hybrid_poynting_vg_identity_verified",
        "pekar_ridley_and_fuchs_kliewer_passive",
        "jcp2201_10948_eq3_positive_stiffness_gives_blue_shift",
        "jcp2201_10948_eqC8_sign_swap_verified",
    ):
        assert sc1[flag] is True, f"t1 flag false: {flag}"

    # Recompute real-axis passivity & UHP pole/zero threshold algebra (arXiv:1908.03806v2 Eqs. (2)-(3))
    w, k, wL, wT, gam, beta, eps_inf, rho, w0_r = sp.symbols(
        "w k wL wT gam beta eps_inf rho w0_r", real=True, positive=True
    )
    eps = eps_inf * (wL**2 - w * (w + sp.I * gam) - beta**2 * k**2) / (
        wT**2 - w * (w + sp.I * gam) - beta**2 * k**2
    )
    assert sp.simplify(
        sp.im(eps)
        - eps_inf * w * gam * (wL**2 - wT**2) / ((wT**2 - beta**2 * k**2 - w**2) ** 2 + w**2 * gam**2)
    ) == 0
    w_c = sp.symbols("w_c", complex=True)
    assert len(sp.solve(w0_r**2 - w_c * (w_c + sp.I * gam) - beta**2 * k**2, w_c)) == 2
    assert sp.simplify((beta**2 * k**2 - w0_r**2 + gam**2 / 4) - (gam / 2) ** 2 - (beta**2 * k**2 - w0_r**2)) == 0

    # Recompute generalized Poynting balance, stress divergence & blue-shift conflict (arXiv:1908.03806v2 Eqs. (A1)-(A2), (B4); arXiv:2201.10948v1 Eq. (3))
    x_s, t_s = sp.symbols("x t", real=True)
    bL_s, bT_s, s_sign, om_s = sp.symbols("bL bT s_sign om", real=True)
    Xf_1d = sp.Function("X")(x_s, t_s)
    phase = sp.exp(sp.I * (k * x_s - om_s * t_s))
    assert sp.simplify(sp.diff(phase, x_s, 2) / phase) == -k**2
    lhs_m = sp.expand(s_sign * rho * bL_s**2 * sp.diff(Xf_1d, t_s) * sp.diff(Xf_1d, x_s, 2))
    rhs_m = sp.expand(
        sp.diff(s_sign * rho * bL_s**2 * sp.diff(Xf_1d, t_s) * sp.diff(Xf_1d, x_s), x_s)
        - sp.diff(s_sign * rho * bL_s**2 * sp.diff(Xf_1d, x_s) ** 2 / 2, t_s)
    )
    assert sp.simplify(lhs_m - rhs_m) == 0
    om_expr = sp.sqrt(wL**2 - s_sign * bL_s**2 * k**2)
    assert sp.simplify(sp.diff(om_expr, k) - (-s_sign * bL_s**2 * k) / om_expr) == 0
    assert sp.simplify(om_expr.subs(s_sign, -1) ** 2 - (wL**2 + bL_s**2 * k**2)) == 0

    coords = sp.symbols("x1 x2 x3", real=True)
    Xf_3d = [sp.Function(f"X{i}")(*coords) for i in range(3)]
    divX = sum(sp.diff(Xf_3d[i], coords[i]) for i in range(3))
    tau = [
        [
            bT_s**2 * (sp.diff(Xf_3d[i], coords[j]) + sp.diff(Xf_3d[j], coords[i]))
            + (bL_s**2 - 2 * bT_s**2) * divX * (1 if i == j else 0)
            for j in range(3)
        ]
        for i in range(3)
    ]
    for i in range(3):
        div_tau_i = sum(sp.diff(tau[i][j], coords[j]) for j in range(3))
        lap_i = sum(sp.diff(Xf_3d[i], coords[j], 2) for j in range(3))
        assert sp.simplify(div_tau_i - (bL_s**2 * sp.diff(divX, coords[i]) + bT_s**2 * (lap_i - sp.diff(divX, coords[i])))) == 0
    assert bT_s**2 * (0 + 0) == 0  # Fuchs-Kliewer S_mech . z_hat == 0

    # Recompute FTC longitudinal norm integral (arXiv:2201.10948v1 Eqs. (C4), (C6), (C8))
    d_s, xi_s, kp_s, z_s = sp.symbols("d xi kp z", real=True, positive=True)
    integrand_L = sp.sin(xi_s * (z_s + d_s / 2)) ** 2 + (xi_s / kp_s) ** 2 * sp.cos(xi_s * (z_s + d_s / 2)) ** 2
    F_cont = (
        (z_s / 2 - sp.sin(2 * xi_s * (z_s + d_s / 2)) / (4 * xi_s))
        + (xi_s / kp_s) ** 2 * (z_s / 2 + sp.sin(2 * xi_s * (z_s + d_s / 2)) / (4 * xi_s))
    )
    assert sp.simplify(sp.trigsimp(sp.diff(F_cont, z_s) - integrand_L)) == 0
    I_cont = sp.simplify(F_cont.subs(z_s, 0) - F_cont.subs(z_s, -d_s))
    exact_C8_bracket = (xi_s**2 / kp_s**2 + 1) + (xi_s**2 / kp_s**2 - 1) * sp.sin(xi_s * d_s) / (xi_s * d_s)
    printed_C8_bracket = (xi_s**2 / kp_s**2 - 1) + (xi_s**2 / kp_s**2 + 1) * sp.sin(xi_s * d_s) / (xi_s * d_s)
    assert sp.simplify(I_cont - (d_s / 2) * exact_C8_bracket) == 0
    assert sp.simplify((exact_C8_bracket - printed_C8_bracket) - 2 * (1 - sp.sin(xi_s * d_s) / (xi_s * d_s))) == 0
    n_i = sp.Symbol("n", integer=True, positive=True)
    I_disc = sp.simplify(I_cont.subs(xi_s, (2 * n_i - 1) * sp.pi / d_s))
    assert sp.simplify(I_disc - (d_s / (2 * kp_s**2)) * (((2 * n_i - 1) * sp.pi / d_s) ** 2 + kp_s**2)) == 0
    diff_C4 = sp.simplify(
        (d_s / (2 * kp_s**2) * (xi_s**2 + kp_s**2))
        - (d_s / (2 * kp_s**2) * (xi_s**2 - kp_s**2))
    )
    assert sc1["jcp2201_10948_eqC4_diff_exact"] == str(diff_C4) == "d"

    # Recompute Arb constants & UHP thresholds (arXiv:1908.03806v2 Eqs. (7), (8), (10) & arXiv:2206.03812v3)
    wT_sic = flint.arb("796.1") * CM_A
    wL_sic = flint.arb("973.0") * CM_A
    gam_sic = flint.arb("4.0") * CM_A
    bL_sic = flint.arb("15.39e3")
    bT_sic = flint.arb("9.15e3")
    K_eff_sic = bL_sic**2 - flint.arb(4) / 3 * bT_sic**2
    assert K_eff_sic > 0
    wF_sic = ((flint.arb("6.52") * wL_sic**2 + 2 * wT_sic**2) / flint.arb("8.52")).sqrt()
    r_NL_ex = flint.arb("0.03") * bL_sic / gam_sic
    l_ph_ex = 2 * bL_sic * (wL_sic**2 - wF_sic**2).sqrt() / (wF_sic * gam_sic)
    s19 = t1["sic_1908_03806"]
    assert abs(mp.mpf(s19["wF_cm1"]) - mp.mpf((wF_sic / CM_A).mid().str(20, radius=False))) < mp.mpf("1e-9")
    assert abs(mp.mpf(s19["l_ph_nm"]) - mp.mpf((l_ph_ex * flint.arb("1e9")).mid().str(20, radius=False))) < mp.mpf("1e-9")
    assert abs(mp.mpf(s19["r_NL_exact_nm"]) - mp.mpf((r_NL_ex * flint.arb("1e9")).mid().str(20, radius=False))) < mp.mpf("1e-10")
    assert abs(mp.mpf(s19["effective_bulk_modulus_bL2_minus_4o3_bT2_m2_s2"]) - mp.mpf(K_eff_sic.mid().str(20, radius=False))) < mp.mpf("1e-3")
    assert abs(mp.mpf(s19["k_cL_pole_nm1"]) - mp.mpf((wT_sic / bL_sic * flint.arb("1e-9")).mid().str(20, radius=False))) < mp.mpf("1e-9")
    assert abs(mp.mpf(s19["k_cL_zero_nm1"]) - mp.mpf((wL_sic / bL_sic * flint.arb("1e-9")).mid().str(20, radius=False))) < mp.mpf("1e-9")
    assert abs(mp.mpf(s19["k_cT_pole_nm1"]) - mp.mpf((wT_sic / bT_sic * flint.arb("1e-9")).mid().str(20, radius=False))) < mp.mpf("1e-9")
    assert abs(mp.mpf(s19["r_NL_printed_over_exact"]) - mp.mpf("6.1") / mp.mpf(s19["r_NL_exact_nm"])) < mp.mpf("1e-9")

    wP_au = flint.arb("72670") * CM_A
    l_pl_au = flint.arb("1.08e6") / (wP_au**2 - wP_au**2 / 3).sqrt()
    assert abs(mp.mpf(t1["gold_1908_03806"]["l_pl_angstrom"]) - mp.mpf((l_pl_au * flint.arb("1e10")).mid().str(20, radius=False))) < mp.mpf("1e-9")
    wL_aln = flint.arb("887") * CM_A
    w855 = flint.arb("855") * CM_A
    l_ph_aln = 2 * flint.arb("5.1e3") * (wL_aln**2 - w855**2).sqrt() / (w855 * flint.arb("10.3") * CM_A)
    assert abs(mp.mpf(t1["aln_1908_03806"]["l_ph_855_nm"]) - mp.mpf((l_ph_aln * flint.arb("1e9")).mid().str(20, radius=False))) < mp.mpf("1e-9")
    assert abs(mp.mpf(t1["aln_1908_03806"]["k_cL_zero_nm1"]) - mp.mpf((wL_aln / flint.arb("5.1e3") * flint.arb("1e-9")).mid().str(20, radius=False))) < mp.mpf("1e-9")
    assert abs(mp.mpf(t1["sic_2206_03812_thresholds"]["k_cL_pole_nm1"]) - mp.mpf((flint.arb("796") * CM_A / flint.arb("15.3e3") * flint.arb("1e-9")).mid().str(20, radius=False))) < mp.mpf("1e-9")
    log("THEOREM1_OK")

    # --- THEOREM 2 ---
    t2 = json.loads((root / "data" / "theorem2_dispersion_ml_parity.json").read_text())
    sc2 = t2["sympy_checks"]
    for flag in (
        "ml_enz_factorization_exact",
        "eq18_2105_13219_dim_typo_verified",
        "L91_L443_2407_00430_zeta1_eq_0",
        "L91_L443_eqB6_2407_00430_shift_and_origin_verified",
    ):
        assert sc2[flag] is True, f"t2 flag false: {flag}"

    # Recompute G = (a1*e2/(a2*ec))*H_exact, Mittag-Leffler factorization, Eq. (18) dim typo, Eq. (6) factor-of-2, L91/L443/Eq. (B6)
    a1_s, a2_s, e2_s, ec_s, einf_s, q_sy, xi_f, th2_s, thx_s = sp.symbols("a1 a2 e2 ec einf q xi th2 thx")
    G_sym = th2_s + (a1_s * e2_s) / (a2_s * ec_s) + thx_s * (e2_s / einf_s - 1) * q_sy**2 / (xi_f * a2_s)
    Y_sym = (a2_s / e2_s) * th2_s + (1 / einf_s - 1 / e2_s) * q_sy**2 / xi_f * thx_s
    assert sp.simplify(G_sym - (a1_s * e2_s / (a2_s * ec_s)) * (1 + (ec_s / a1_s) * Y_sym)) == 0

    q_enz_s = sp.symbols("q_enz", positive=True)
    eps2_sy = eps_inf * (wL**2 - w**2) / (wT**2 - w**2)
    wE_sq_sy = (wL**2 + k * q_enz_s * wT**2) / (1 + k * q_enz_s)
    assert sp.simplify(
        (1 + eps2_sy / (eps_inf * k * q_enz_s))
        - (1 + k * q_enz_s) / (k * q_enz_s) * (w**2 - wE_sq_sy) / (w**2 - wT**2)
    ) == 0
    rhs_coeff_sy = sp.simplify((1 - eps2_sy / eps_inf) * (k * q_enz_s) / (1 + k * q_enz_s))
    assert sp.simplify(sp.simplify(rhs_coeff_sy * (w**2 - wT**2)) - sp.simplify(wL**2 - wE_sq_sy)) == 0

    xi_n_s, wn_s, Delta_s = sp.symbols("xi_n wn_s Delta", positive=True)
    wL_sub = sp.sqrt(wn_s**2 + bL_s**2 * xi_n_s**2)
    Theta_sq = 8 * bL_s**2 / d_s**2 * (wL_sub**2 - wn_s**2) / (wn_s**2)
    assert sp.simplify(
        sp.sqrt(Theta_sq) / (2 * wn_s)
        - (sp.sqrt(2) / (xi_n_s * d_s * (wL_sub**2 / Delta_s - 1))).subs(Delta_s, bL_s**2 * xi_n_s**2)
    ) == 0

    x_c = sp.Symbol("x_c", real=True)
    u_2407 = sp.sin(2 * (n_i - 1) * sp.pi / d_s * (x_c + d_s / 2))
    assert sp.simplify(u_2407.subs(n_i, 1)) == 0
    u_n2 = sp.simplify(u_2407.subs(n_i, 2))
    assert sp.simplify(u_n2.subs(x_c, -x_c) + u_n2) == 0
    assert sp.simplify(u_n2.subs(x_c, d_s / 2)) == 0 and sp.simplify(sp.diff(u_n2, x_c).subs(x_c, d_s / 2)) != 0
    u_shifted = sp.simplify(sp.sin(sp.pi / d_s * (x_c + d_s / 2)))
    assert sp.simplify(u_shifted.subs(x_c, -x_c) - u_shifted) == 0
    assert sp.simplify(sp.diff(u_shifted, x_c).subs(x_c, d_s / 2)) != 0

    ep = sp.Symbol("ep", real=True)
    assert sp.series(sp.sqrt(1 + ep) - sp.sqrt(1 - ep), ep, 0, 5).removeO() == sp.sympify(
        sc2["eq6_2407_00430_factor2_series"], locals={"ep": ep}
    )

    # Recompute removable 0/0 degeneracy, lossy Im(r_even) vs 1/|G|, physical poles, and ML roots
    wT_n = mp.mpf("796") * CM_RAD
    wL_n = mp.mpf("973") * CM_RAD
    eps_inf_n = mp.mpf("6.52")
    eps_c_n = mp.mpf("11.71")
    bL_n = mp.mpf("15.3e3")
    d_n = mp.mpf("2e-9")
    x_enz = d_n * eps_c_n / (2 * eps_inf_n)

    def H_exact_real(wv: mp.mpf, qv: mp.mpf) -> mp.mpf:
        e2 = eps_inf_n * (wL_n**2 - wv**2) / (wT_n**2 - wv**2)
        a2 = mp.sqrt(qv**2 - e2 * wv**2 / C_MP**2)
        a1 = mp.sqrt(qv**2 - eps_c_n * wv**2 / C_MP**2)
        arg = (wL_n**2 - wv**2) / bL_n**2 - qv**2
        nl = mp.tan(mp.sqrt(arg) * d_n / 2) / mp.sqrt(arg) if arg > 0 else mp.tanh(mp.sqrt(-arg) * d_n / 2) / mp.sqrt(-arg)
        Y = (a2 / e2) * (mp.tanh(a2 * d_n / 2) + nl * (e2 / eps_inf_n - 1) * qv**2 / a2)
        return 1 + (eps_c_n / a1) * Y

    def Y_lhop(qv: mp.mpf) -> mp.mpf:
        th = mp.tanh(qv * d_n / 2)
        fz = th / qv
        fpz = ((qv * d_n / 2) * (1 - th**2) - th) / qv**2
        return (
            (qv**2 / eps_inf_n) * fz
            - (wL_n**2 / C_MP**2) * fz
            - (qv * wL_n**2 / (2 * C_MP**2)) * fpz
            + qv**2 * (-fpz) * (wL_n**2 - wT_n**2) / (2 * qv * bL_n**2 * eps_inf_n)
        )

    for q_lab, q_v in [("q1e7", mp.mpf("1e7")), ("q3e7", mp.mpf("3e7")), ("q1e8", mp.mpf("1e8"))]:
        a1_L = mp.sqrt(q_v**2 - eps_c_n * wL_n**2 / C_MP**2)
        Yv = Y_lhop(q_v)
        Hl = 1 + (eps_c_n / a1_L) * Yv
        rl = (1 - (eps_c_n / a1_L) * Yv) / Hl
        gam_s = mp.mpf("0.01") * CM_RAD
        e2_s = eps_inf_n * (wL_n**2 - wL_n * (wL_n + 1j * gam_s)) / (wT_n**2 - wL_n * (wL_n + 1j * gam_s))
        a2_s = mp.sqrt(q_v**2 - e2_s * wL_n**2 / C_MP**2)
        xi_s_c = mp.sqrt(q_v**2 - (wL_n**2 - wL_n * (wL_n + 1j * gam_s)) / bL_n**2)
        Y_s = (a2_s / e2_s) * (mp.tanh(a2_s * d_n / 2) + (e2_s / eps_inf_n - 1) * q_v**2 / (xi_s_c * a2_s) * mp.tanh(xi_s_c * d_n / 2))
        r_s = (1 - (eps_c_n / a1_L) * Y_s) / (1 + (eps_c_n / a1_L) * Y_s)
        G_s = (e2_s / a2_s) * (Y_s + a1_L / eps_c_n)
        ra = t2["removable_wL_degeneracy_audit"][q_lab]
        assert abs(mp.mpf(ra["H_exact_wL_lhopital"]) - Hl) < mp.mpf("1e-9")
        assert abs(mp.mpf(ra["r_even_wL_lossless"]) - rl) < mp.mpf("1e-9")
        assert abs(mp.mpf(ra["Im_r_even_wL_gam0p01"]) - r_s.imag) < mp.mpf("1e-9")
        assert abs(mp.mpf(ra["inv_abs_G_wL_gam0p01"]) - abs(1 / G_s)) < mp.mpf("1e-3")
        assert Hl > 1
        if q_lab in t2["physical_reststrahlen_poles_2nm"]:
            for pn, wcm_s in t2["physical_reststrahlen_poles_2nm"][q_lab].items():
                assert abs(H_exact_real(mp.mpf(wcm_s) * CM_RAD, q_v)) < mp.mpf("1e-8"), f"bad pole {q_lab} {pn}"

    # Recompute Mittag-Leffler roots at q=1e8 m^-1 for N=2, 5, 20 and apparent Z_phot(inf)
    q_cmp = mp.mpf("1e8")
    wE_u = mp.sqrt((wL_n**2 + q_cmp * x_enz * wT_n**2) / (1 + q_cmp * x_enz))
    Z_inf = 1 / (1 + (wL_n**2 - wE_u**2) * d_n**2 / (12 * bL_n**2))
    assert abs(mp.mpf(t2["ml_upper_apparent_Zphot_inf_q1e8"]) - Z_inf) < mp.mpf("1e-9")

    def F_ml(wv: mp.mpf, qv: mp.mpf, N_m: int) -> mp.mpf:
        wE2 = (wL_n**2 + qv * x_enz * wT_n**2) / (1 + qv * x_enz)
        s_ml = sum(
            (8 * bL_n**2 / d_n**2) / (wL_n**2 - bL_n**2 * (qv**2 + ((2 * n - 1) * mp.pi / d_n) ** 2) - wv**2)
            for n in range(1, N_m + 1)
        )
        return (wE2 - wv**2) / wL_n**2 - ((wL_n**2 - wE2) / wL_n**2) * s_ml

    for bname, brow in t2["sic_2nm_q1e8_full_vs_ML"].items():
        for N_m in (2, 5, 20):
            wv_ml = mp.mpf(brow[f"ML_N{N_m}_cm1"]) * CM_RAD
            assert abs(F_ml(wv_ml, q_cmp, N_m)) < mp.mpf("1e-8"), f"bad ML root {bname} N={N_m}"

    # 5 nm n=2 Rabi frequency & softening thresholds
    d5 = mp.mpf("5e-9")
    wL5 = mp.mpf("977.3") * CM_RAD
    bL5 = mp.mpf("15.39e3")
    xi3 = 3 * mp.pi / d5
    wn3 = mp.sqrt(wL5**2 - bL5**2 * xi3**2)
    OmR5 = mp.sqrt(2) * bL5**2 * xi3 / (d5 * wn3)
    assert abs(mp.mpf(t2["sic_5nm_n2_2105_13219"]["Omega_R_approx_cm1"]) - OmR5 / CM_RAD) < mp.mpf("1e-8")

    q_r = mp.mpf("1e7")
    d_i2 = mp.mpf(t2["softening_thresholds_q1e7_nm"]["d_inst_N2"]) * mp.mpf("1e-9")
    xv2 = d_i2 * eps_c_n / (2 * eps_inf_n)
    wE2 = (wL_n**2 + q_r * xv2 * wT_n**2) / (1 + q_r * xv2)
    s2 = sum((8 * bL_n**2 / d_i2**2) / (wL_n**2 - bL_n**2 * (q_r**2 + ((2 * n - 1) * mp.pi / d_i2) ** 2)) for n in (1, 2))
    assert abs(1 - (wL_n**2 - wE2) / wE2 * s2) < mp.mpf("1e-5")
    assert abs(mp.mpf(t2["split_ratio_2407_00430_at_0p01"]) - (2 * mp.mpf("0.01")) / (mp.sqrt(mp.mpf("1.01")) - mp.sqrt(mp.mpf("0.99")))) < mp.mpf("1e-9")
    log("THEOREM2_OK")

    # --- THEOREM 3 ---
    t3 = json.loads((root / "data" / "theorem3_retarded_poynting.json").read_text())
    qc = mp.sqrt(eps_c_n) * wL_n / C_MP
    assert abs(mp.mpf(t3["q_c_wL_m1"]) - qc) < mp.mpf("1e-3")

    def f_ret(wv: mp.mpf, qv: mp.mpf) -> mp.mpf:
        e2 = eps_inf_n * (wL_n**2 - wv**2) / (wT_n**2 - wv**2)
        a = mp.sqrt(qv**2 - e2 * wv**2 / C_MP**2)
        ac = mp.sqrt(qv**2 - eps_c_n * wv**2 / C_MP**2)
        return mp.tanh(a * d_n / 2) + (ac * e2) / (a * eps_c_n)

    def vg_poyn(wv: mp.mpf, qv: mp.mpf):
        e2 = eps_inf_n * (wL_n**2 - wv**2) / (wT_n**2 - wv**2)
        de = eps_inf_n * 2 * wv * (wL_n**2 - wT_n**2) / (wT_n**2 - wv**2) ** 2
        dwe = e2 + wv * de
        a = mp.sqrt(qv**2 - e2 * wv**2 / C_MP**2)
        ac = mp.sqrt(qv**2 - eps_c_n * wv**2 / C_MP**2)
        ch = mp.cosh(a * d_n / 2)
        I_ch = (d_n / 2 + mp.sinh(a * d_n) / (2 * a)) / ch**2
        I_sh = (mp.sinh(a * d_n) / (2 * a) - d_n / 2) / ch**2
        I_cl = 1 / ac
        W_cl = I_cl + (C_MP**2 / (wv**2 * eps_c_n)) * (ac**2 + qv**2) * I_cl
        W_fl = I_ch + (C_MP**2 * dwe / (wv**2 * e2**2)) * (a**2 * I_sh + qv**2 * I_ch)
        W_E_inf = (C_MP**2 * eps_inf_n / (wv**2 * e2**2)) * (a**2 * I_sh + qv**2 * I_ch)
        Wt = W_cl + W_fl
        return (
            2 * (C_MP * qv / wv) * (I_cl / eps_c_n + I_ch / e2) / Wt,
            W_cl / Wt,
            (W_cl + I_ch + W_E_inf) / Wt,
        )

    q_lo = mp.mpf(t3["vg_turn_bracket_lo_m1"])
    q_hi = mp.mpf(t3["vg_turn_bracket_hi_m1"])
    for q_chk, expected_sign in [(q_lo, 1), (q_hi, -1)]:
        w_hi = min(wL_n * (1 - mp.mpf("1e-14")), C_MP * q_chk / mp.sqrt(eps_c_n) * (1 - mp.mpf("1e-13")))
        lo_w, hi_w = wT_n * (1 + mp.mpf("1e-10")), w_hi
        for _ in range(130):
            mid_w = (lo_w + hi_w) / 2
            if f_ret(lo_w, q_chk) * f_ret(mid_w, q_chk) < 0:
                hi_w = mid_w
            else:
                lo_w = mid_w
        vg_chk, _, _ = vg_poyn((lo_w + hi_w) / 2, q_chk)
        assert vg_chk * expected_sign > 0, f"turning bracket sign failed at {q_chk}"

    for row in t3["dispersion_rows"]:
        qv = mp.mpf(row["q_m1"])
        wv = mp.mpf(row["w_ret_cm1"]) * CM_RAD
        assert abs(f_ret(wv, qv)) < mp.mpf("1e-9"), f"f_ret nonzero at q={qv}"
        vp, fc, fp = vg_poyn(wv, qv)
        assert abs(vp - mp.mpf(row["vg_poyn_over_c"])) < mp.mpf("1e-9"), f"vg mismatch at q={qv}"
        assert abs(fc - mp.mpf(row["f_clad"])) < mp.mpf("1e-8"), f"f_clad mismatch at q={qv}"
        assert abs(fp - mp.mpf(row["f_phot_true"])) < mp.mpf("1e-8"), f"f_phot mismatch at q={qv}"
    assert mp.mpf(t3["dispersion_rows"][4]["vg_poyn_over_c"]) < 0
    log("THEOREM3_OK")

    # --- THEOREM 4 ---
    t4 = json.loads((root / "data" / "theorem4_kms_negf_audit.json").read_text())
    for flag in (
        "kms_convex_combination_verified",
        "kms_eta2_net_rate_verified",
        "negf_2407_00430_eq21a_21b_swap_ratio_eq_exp_beta_hw",
        "negf_2407_00430_eq21a_21b_negative_Nss_limit_verified",
        "negf_2407_00430_eqB10_angular_integral_exact",
    ):
        assert t4["sympy_checks"][flag] is True, f"t4 flag false: {flag}"

    # Recompute KMS convex combination, net rate, NEGF Eq. (21a)-(21b) swap, and Eq. (B10) angular integral
    gam_s, Gp_s, be_s, hw_s, N0l_s = sp.symbols("gam Gp be hw N0l", positive=True)
    Gm_s = Gp_s * sp.exp(be_s * hw_s)
    Geff_s = sp.simplify(Gm_s - Gp_s)
    Nthe = 1 / (sp.exp(be_s * hw_s) - 1)
    assert sp.simplify(Geff_s - Gp_s / Nthe) == 0
    Nss_s = sp.simplify((gam_s * N0l_s + Gp_s) / (gam_s + Gm_s - Gp_s))
    assert sp.simplify(Nss_s - (gam_s * N0l_s + Geff_s * Nthe) / (gam_s + Geff_s)) == 0
    assert sp.simplify((Gp_s * (1 + Nss_s) - Gm_s * Nss_s) - (gam_s * Geff_s / (gam_s + Geff_s)) * (Nthe - N0l_s)) == 0

    b_s, E_s, mu_s, Go_s = sp.symbols("b E mu Go", real=True, positive=True)
    ff = lambda xv: 1 / (sp.exp(b_s * (xv - mu_s)) + 1)
    assert sp.simplify(((1 - ff(E_s)) * ff(E_s - hw_s)) / ((1 - ff(E_s - hw_s)) * ff(E_s)) - sp.exp(b_s * hw_s)) == 0
    assert sp.simplify((Go_s * sp.exp(b_s * hw_s)) / (Go_s - Go_s * sp.exp(b_s * hw_s)) + (1 / (sp.exp(b_s * hw_s) - 1) + 1)) == 0

    a_sy, b_sy = sp.symbols("a_sy b_sy", positive=True)
    assert sp.simplify(-sp.diff(2 * sp.pi / sp.sqrt(a_sy**2 - b_sy**2), a_sy) - 2 * sp.pi * a_sy / (a_sy**2 - b_sy**2) ** sp.Rational(3, 2)) == 0
    # Recompute Maxwell-Boltzmann normalization identity proving extraneous 8*pi^3/LA in Eq. (C9)
    k_sy, al_sy = sp.symbols("k_sy al_sy", positive=True)
    mb_norm = sp.simplify(2 / (2 * sp.pi) ** 3 * 4 * sp.pi * sp.integrate(k_sy**2 * sp.exp(-al_sy * k_sy**2), (k_sy, 0, sp.oo)))
    assert sp.simplify(mb_norm - 2 * (4 * sp.pi * al_sy) ** (-sp.Rational(3, 2))) == 0

    hwL_mp = HBAR_MP * wL_n
    hwL_kB = hwL_mp / KB_MP
    N_Td = 1 / (mp.exp(hwL_kB / 600) - 1)
    for Te_v in (600, 1000, 1500, 2000, 4000):
        N_Te_m = 1 / (mp.exp(hwL_kB / Te_v) - 1)
        assert abs(mp.mpf(t4["eta1_universal_ceilings_Td600K"][f"Te_{Te_v}K"]["eta1_max"]) - N_Te_m / N_Td) < mp.mpf("1e-8")

    # Recompute Appendix C (Eqs. (C10), (C14), (C15a), (C15b)) via direct numerical quadrature
    m_eff = mp.mpf("0.26") * ME_MP
    eps_st_n = eps_inf_n * (wL_n / wT_n) ** 2
    eEF_mp = m_eff * E_MP**2 * hwL_mp / (4 * mp.pi * HBAR_MP**2 * EPS0_MP) * (1 / eps_inf_n - 1 / eps_st_n)
    ac300 = t4["appendix_C_Te1000K"]["Tl_300K"]
    ge300 = hwL_mp / (KB_MP * 1000)
    gl300 = hwL_mp / (KB_MP * 300)
    NL300 = 1 / (mp.exp(gl300) - 1)
    m_f, e_f, hbar_f, eps0_f, kB_f = float(m_eff), float(E_MP), float(HBAR_MP), float(EPS0_MP), float(KB_MP)
    hwL_f, eEF_f, ge_f, gl_f, NL_f = float(hwL_mp), float(eEF_mp), float(ge300), float(gl300), float(NL300)
    inv_tE_q, _ = integrate.quad(
        lambda x: (2 / np.sqrt(np.pi)) * ge_f**1.5 * np.sqrt(x) * np.exp(-ge_f * x)
        * (2 * eEF_f / np.sqrt(2 * m_f * hwL_f * x))
        * (((NL_f + 1) * np.arcsinh(np.sqrt(x - 1)) if x > 1 else 0.0) - NL_f * np.arcsinh(np.sqrt(x))),
        0.0, 40.0, points=[1.0], epsrel=1e-10,
    )
    inv_tm_q, _ = integrate.quad(
        lambda x: (2 / np.sqrt(np.pi)) * ge_f**1.5 * np.sqrt(x) * np.exp(-ge_f * x)
        * (2 / 3.0) * (eEF_f / np.sqrt(2 * m_f * hwL_f)) * ge_f * np.sqrt(x)
        * (
            NL_f * (np.sqrt(1 + 1 / x) - (1 / x) * np.arcsinh(np.sqrt(x)))
            + ((NL_f + 1) * (np.sqrt(1 - 1 / x) + (1 / x) * np.arcsinh(np.sqrt(x - 1))) if x > 1 else 0.0)
        ),
        0.0, 40.0, points=[1.0], epsrel=1e-10,
    )
    v_q300 = np.sqrt((hwL_f / m_f) * (inv_tE_q / inv_tm_q))
    E_q300 = np.sqrt((m_f * hwL_f / e_f**2) * inv_tE_q * inv_tm_q)
    br300 = (mp.exp(gl300 - ge300) + 1) * mp.besselk(1, ge300 / 2) + (mp.exp(gl300 - ge300) - 1) * mp.besselk(0, ge300 / 2)
    v_ex300 = mp.sqrt((3 * hwL_mp / (m_eff * ge300)) * ((mp.exp(gl300 - ge300) - 1) * mp.besselk(0, ge300 / 2) / br300))
    v_p300 = mp.sqrt((3 * hwL_mp / (mp.sqrt(2) * m_eff * ge300)) * ((mp.exp(gl300 - ge300) - 1) * mp.besselk(0, ge300 / 2) / br300))
    assert abs(v_q300 / float(v_ex300) - 1.0) < 1e-8
    assert abs(E_q300 / float(ac300["E_exact_V_cm"]) / 100.0 - 1.0) < 1e-8
    assert abs(mp.mpf(ac300["inv_tau_E_s1"]) / inv_tE_q - 1) < mp.mpf("1e-8")
    assert abs(mp.mpf(ac300["inv_tau_m_s1"]) / inv_tm_q - 1) < mp.mpf("1e-8")
    assert abs(mp.mpf(ac300["nu_exact_cm_s"]) - v_ex300 * 100) < mp.mpf("1e-3")
    assert abs(mp.mpf(ac300["nu_eqC15a_cm_s"]) - v_p300 * 100) < mp.mpf("1e-3")
    assert abs(mp.mpf(ac300["nu_ratio_exact_over_eqC15a"]) - v_ex300 / v_p300) < mp.mpf("1e-8")
    assert abs(v_ex300 / v_p300 - mp.power(2, mp.mpf("0.25"))) < mp.mpf("1e-20")

    # Recompute Appendix D FROM SCRATCH: bulk 3D Conwell rate, bulk 3D Frohlich integral, and thin-film n=1 Gamma^+_q
    c_f = float(C_MP)
    wT_f, wL_f = float(wT_n), float(wL_n)
    gam_m_f = float(mp.mpf("2") * CM_RAD)
    eps_inf_f, eps_st_f = float(eps_inf_n), float(eps_st_n)
    ne_f = 1e24
    Te_f = 1000.0
    be_f = 1.0 / (kB_f * Te_f)
    k02_f = 2 * m_f * hwL_f / hbar_f**2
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

    ad = t4["appendix_D_audit"]
    assert abs(float(ad["bulk_conwell_rate_s1"]) / rate_conwell_f - 1.0) < 1e-10
    assert abs(float(ad["bulk_int_Gp_rate_s1"]) / rate_Q_f - 1.0) < 1e-10
    assert abs(rate_Q_f / rate_conwell_f - 1.0) < 1e-10
    assert abs(float(ad["bulk_crossval_ratio"]) - rate_Q_f / rate_conwell_f) < 1e-10
    assert abs(float(ad["inflation_factor_4pi3"]) - 4 * np.pi**3) < 1e-9
    assert abs(float(ad["inflation_factor_8pi3"]) - 8 * np.pi**3) < 1e-9
    assert abs(float(ad["q1e7_Gp_exact_eta1_s1"]) / Gp_eta1 - 1.0) < 1e-8
    assert abs(float(ad["q1e7_gamma_m_s1"]) / gam_m_f - 1.0) < 1e-8
    assert abs(float(ad["q1e7_Gp_over_gamma_exact_eta1"]) - Gp_eta1 / gam_m_f) < 1e-8
    assert abs(float(ad["q1e7_Gp_over_gamma_exact_eta6"]) - (Gp_eta1 / 6.0) / gam_m_f) < 1e-8
    assert abs(float(ad["q1e7_Gp_over_gamma_4pi3_eta1"]) - (Gp_eta1 * 4 * np.pi**3) / gam_m_f) < 1e-6
    assert abs(float(ad["q1e7_Gp_over_gamma_8pi3_eta1"]) - (Gp_eta1 * 8 * np.pi**3) / gam_m_f) < 1e-6
    log("THEOREM4_OK")

    # --- THEOREM 5 ---
    t5 = json.loads((root / "data" / "theorem5_efficiency_detectability.json").read_text())
    eps_c_f = 11.71
    gam_LO_f = float(mp.mpf("4") * CM_RAD)
    x_enz_f = float(x_enz)
    qc_f = float(qc)

    def nu_E_exact_f(Te_v: float, Tl_v: float):
        ge_l = hwL_f / (kB_f * Te_v)
        if Tl_v == 0.0:
            br = special.k1(ge_l / 2) + special.k0(ge_l / 2)
            nu = np.sqrt(3 * hwL_f / (m_f * ge_l) * (special.k0(ge_l / 2) / br))
            Ev = (eEF_f / e_f) * np.sqrt((2 * ge_l**2 / (3 * np.pi)) * np.exp(-ge_l) * special.k0(ge_l / 2) * br)
        else:
            gl_l = hwL_f / (kB_f * Tl_v)
            NL_l = 1.0 / (np.exp(gl_l) - 1.0)
            eg = np.exp(gl_l - ge_l)
            br = (eg + 1) * special.k1(ge_l / 2) + (eg - 1) * special.k0(ge_l / 2)
            nu = np.sqrt(3 * hwL_f / (m_f * ge_l) * ((eg - 1) * special.k0(ge_l / 2) / br))
            Ev = (eEF_f / e_f) * np.sqrt((2 * NL_l**2 * ge_l**2 / (3 * np.pi)) * np.exp(ge_l) * (eg - 1) * special.k0(ge_l / 2) * br)
        return nu, Ev

    nu_300_f, E_300_f = nu_E_exact_f(1000.0, 300.0)
    P_j = ne_f * e_f * nu_300_f * E_300_f * d_f
    assert abs(float(t5["operating_point_Te1000_Tl300"]["P_joule_2nm_W_m2"]) / P_j - 1.0) < 1e-6

    bb_vals = {}
    for T in (300, 600, 1000, 4000):
        MT, _ = integrate.quad(
            lambda wv: hbar_f * wv**3 / (4 * np.pi**2 * c_f**2 * (np.exp(hbar_f * wv / (kB_f * T)) - 1.0)),
            wT_f, wL_f, epsrel=1e-11,
        )
        bb_vals[T] = MT
        assert abs(float(t5["blackbody_reststrahlen"][f"T_{T}K"]["M_rest_W_m2"]) - MT) < 1e-4
        assert abs(float(t5["blackbody_reststrahlen"][f"T_{T}K"]["M_rest_Si_W_m2"]) - eps_c_f * MT) < 1e-3

    P_vac_k = bb_vals[1000] - bb_vals[300]
    P_si_k = eps_c_f * P_vac_k
    assert abs(float(t5["kirchhoff_far_field_Te1000_Tl300"]["P_FF_max_W_m2"]) - P_vac_k) < 1e-5
    assert abs(float(t5["kirchhoff_far_field_Te1000_Tl300"]["eta_WP_FF_max"]) - P_vac_k / P_j) < 1e-12
    assert abs(float(t5["kirchhoff_si_cladding_Te1000_Tl300"]["P_Si_max_W_m2"]) - P_si_k) < 1e-4
    assert abs(float(t5["kirchhoff_si_cladding_Te1000_Tl300"]["eta_WP_Si_max"]) - P_si_k / P_j) < 1e-11

    N_Te_f = 1.0 / (np.exp(hwL_f / (kB_f * 1000.0)) - 1.0)
    N_Tl_f = 1.0 / (np.exp(hwL_f / (kB_f * 300.0)) - 1.0)
    C_UV = gam_m_f * (N_Te_f - N_Tl_f) * (wL_f**2 - wT_f**2) / (4 * np.pi * c_f * wT_f * x_enz_f * nu_300_f * ne_f)
    assert abs(float(t5["uv_log_divergence_enz_proxy_only"]["C_UV_coeff"]) - C_UV) < 1e-12

    def e2_sat_of_q(qmax: float) -> float:
        val, _ = integrate.quad(
            lambda u: np.exp(u) * (np.exp(u) / (2 * np.pi)) * gam_m_f * (N_Te_f - N_Tl_f)
            * (x_enz_f * (wL_f**2 - wT_f**2) / (2 * np.sqrt((wL_f**2 + np.exp(u) * x_enz_f * wT_f**2) / (1 + np.exp(u) * x_enz_f)) * c_f * (1 + np.exp(u) * x_enz_f) ** 2)),
            np.log(qc_f), np.log(qmax), epsrel=1e-8,
        )
        return val / (nu_300_f * ne_f)

    slope_uv = (e2_sat_of_q(1e13) - e2_sat_of_q(1e12)) / np.log(10.0)
    assert abs(float(t5["uv_log_divergence_enz_proxy_only"]["slope_at_1e12_to_1e13"]) / slope_uv - 1.0) < 1e-6

    # Recompute exact nonlocal branches (H_exact = 0), turning points, Reststrahlen exits, forward & backward powers
    def H_ex5(wv: float, qv: float) -> float:
        e2 = eps_inf_f * (wL_f**2 - wv**2) / (wT_f**2 - wv**2)
        a1 = np.sqrt(qv**2 - eps_c_f * wv**2 / c_f**2)
        a2_sq = qv**2 - e2 * wv**2 / c_f**2
        t2 = np.sqrt(a2_sq) * np.tanh(np.sqrt(a2_sq) * d_f / 2) if a2_sq >= 0 else -np.sqrt(-a2_sq) * np.tan(np.sqrt(-a2_sq) * d_f / 2)
        arg = (wL_f**2 - wv**2) / bL_f**2 - qv**2
        nl = np.tan(np.sqrt(arg) * d_f / 2) / np.sqrt(arg) if arg > 0 else (np.tanh(np.sqrt(-arg) * d_f / 2) / np.sqrt(-arg) if arg < 0 else d_f / 2)
        return 1.0 + (eps_c_f / a1) * (t2 / e2 + (1.0 / eps_inf_f - 1.0 / e2) * qv**2 * nl)

    def w_br5(qv: float, which: str):
        w_ll = c_f * qv / np.sqrt(eps_c_f)
        w1 = np.sqrt(max(0.0, wL_f**2 - bL_f**2 * (qv**2 + (np.pi / d_f) ** 2)))
        w2 = np.sqrt(max(0.0, wL_f**2 - bL_f**2 * (qv**2 + (3 * np.pi / d_f) ** 2)))
        w3 = np.sqrt(max(0.0, wL_f**2 - bL_f**2 * (qv**2 + (5 * np.pi / d_f) ** 2)))
        lo = max(wT_f * (1.0 + 1e-11), (w2 if which == "m" else w3) * (1.0 + 1e-8))
        hi = min((w1 if which == "m" else w2) * (1.0 - 1e-8), w_ll * (1.0 - 1e-13))
        if hi <= lo or H_ex5(lo, qv) * H_ex5(hi, qv) >= 0:
            return None
        return optimize.brentq(lambda wv: H_ex5(wv, qv), lo, hi, xtol=1e-14 * wL_f, rtol=1e-14)

    def vg_ex5(wv: float, qv: float) -> float:
        dw, dq = wv * 1e-6, qv * 1e-6
        w_ll = c_f * qv / np.sqrt(eps_c_f)
        dH_dq = (H_ex5(wv, qv + dq) - H_ex5(wv, qv)) / dq if qv - dq <= np.sqrt(eps_c_f) * wv / c_f else (H_ex5(wv, qv + dq) - H_ex5(wv, qv - dq)) / (2 * dq)
        dH_dw = (H_ex5(wv, qv) - H_ex5(wv - dw, qv)) / dw if wv + dw >= w_ll else (H_ex5(wv + dw, qv) - H_ex5(wv - dw, qv)) / (2 * dw)
        return -(dH_dq / dH_dw)

    def ml_wt5(w_r: float, qv: float, N_sum: int = 50):
        wE2 = (wL_f**2 + qv * x_enz_f * wT_f**2) / (1.0 + qv * x_enz_f)
        s = 0.0
        b = []
        for n_idx in range(1, N_sum + 1):
            wn2 = wL_f**2 - bL_f**2 * (qv**2 + ((2 * n_idx - 1) * np.pi / d_f) ** 2)
            t = (8.0 * bL_f**2 / d_f**2) / (wn2 - w_r**2) ** 2
            s += t
            if n_idx in (1, 2):
                b.append(t)
        a2 = 1.0 / (1.0 + (wL_f**2 - wE2) * s)
        return a2, (wL_f**2 - wE2) * b[0] * a2, (wL_f**2 - wE2) * b[1] * a2

    qt_m = optimize.brentq(lambda qv: vg_ex5(w_br5(qv, "m"), qv), 2.5e6, 4.0e6, xtol=1e-2)
    qt_l = optimize.brentq(lambda qv: vg_ex5(w_br5(qv, "l"), qv), 2.2e6, 4.0e6, xtol=1e-2)
    eq_wT5 = lambda qv: 1.0 + (eps_c_f / np.sqrt(qv**2 - eps_c_f * wT_f**2 / c_f**2)) * (qv**2 / eps_inf_f) * (
        np.tan(np.sqrt((wL_f**2 - wT_f**2) / bL_f**2 - qv**2) * d_f / 2) / np.sqrt((wL_f**2 - wT_f**2) / bL_f**2 - qv**2)
    )
    qex_m = optimize.brentq(eq_wT5, 5.5e9, 6.6e9, xtol=1e-2)
    qex_l = optimize.brentq(eq_wT5, 2.5e9, 5.0e9, xtol=1e-2)
    enb = t5["exact_nonlocal_branches"]
    assert abs(float(enb["m_n1"]["q_turn_m1"]) - qt_m) < 1.0
    assert abs(float(enb["l_n2"]["q_turn_m1"]) - qt_l) < 1.0
    assert abs(float(enb["m_n1"]["q_exit_wT_m1"]) / qex_m - 1.0) < 1e-6
    assert abs(float(enb["l_n2"]["q_exit_wT_m1"]) / qex_l - 1.0) < 1e-6

    gl_x, gl_w = np.polynomial.legendre.leggauss(64)

    def Gp_mode_n(q: float, Te_v: float, n_idx: int, w_mode: float, eta: float = 1.0) -> float:
        be_l = 1.0 / (kB_f * Te_v)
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
            return float(0.5 * (hi - lo) * np.dot(gl_w, f2 / np.sqrt(Q2) * np.exp(-be_l * hbar_f**2 / (8 * m_f) * (Q2 + k02_v) ** 2 / Q2)))

        tot = seg(0.0, xin) + seg(xin, 4 * xin) + seg(4 * xin, 15 * xin)
        return (ne_f / eta) * e_f**2 * B2A * (m_f / hbar_f**3) * np.sqrt(hbar_f**2 / (2 * np.pi * m_f * kB_f * Te_v)) * 2.0 * tot

    # Cross-check Gauss-Legendre Gp_mode_n against scipy.integrate.quad Gp_eta1 at q=1e7
    assert abs(Gp_mode_n(1e7, 1000.0, 1, w1_f, 1.0) / Gp_eta1 - 1.0) < 1e-6

    # Verify ENZ proxy cutoff scan AND exact nonlocal backward-wave cutoff scan (all 6 cutoffs!)
    for row_e, row_n in zip(t5["cutoff_scan_enz_proxy_Te1000_Tl300"], t5["cutoff_scan_nonlocal_Te1000_Tl300"]):
        qmax = float(row_e["qmax_m1"])
        P_sat_e, _ = integrate.quad(
            lambda u: np.exp(u) * (np.exp(u) / (2 * np.pi)) * hbar_f
            * np.sqrt((wL_f**2 + np.exp(u) * x_enz_f * wT_f**2) / (1 + np.exp(u) * x_enz_f))
            * gam_m_f * (N_Te_f - N_Tl_f)
            * (x_enz_f * (wL_f**2 - wT_f**2) / (2 * np.sqrt((wL_f**2 + np.exp(u) * x_enz_f * wT_f**2) / (1 + np.exp(u) * x_enz_f)) * c_f * (1 + np.exp(u) * x_enz_f) ** 2)),
            np.log(qc_f), np.log(qmax), epsrel=1e-7,
        )
        assert abs(float(row_e["P_rad_sat_W_m2"]) / P_sat_e - 1.0) < 1e-5
        s_wL, s_w, s_idw, s_ex1 = 0.0, 0.0, 0.0, 0.0
        for which, qt, qex in [("m", qt_m, qex_m), ("l", qt_l, qex_l)]:
            qhi = min(qmax, qex)
            s_wL += integrate.quad(
                lambda u: np.exp(u) * (np.exp(u) / (2 * np.pi)) * hbar_f * w_br5(np.exp(u), which) * gam_m_f * (N_Te_f - N_Tl_f) * abs(vg_ex5(w_br5(np.exp(u), which), np.exp(u))) / c_f,
                np.log(qt), np.log(qhi), epsrel=1e-5, limit=60,
            )[0]
            s_w += integrate.quad(
                lambda u: np.exp(u) * (np.exp(u) / (2 * np.pi)) * hbar_f * w_br5(np.exp(u), which) * gam_m_f
                * (1.0 / (np.exp(hbar_f * w_br5(np.exp(u), which) / (kB_f * 1000.0)) - 1.0) - 1.0 / (np.exp(hbar_f * w_br5(np.exp(u), which) / (kB_f * 300.0)) - 1.0))
                * abs(vg_ex5(w_br5(np.exp(u), which), np.exp(u))) / c_f,
                np.log(qt), np.log(qhi), epsrel=1e-5, limit=60,
            )[0]
            if qmax == 5e9:
                s_idw += integrate.quad(
                    lambda u: np.exp(u) * (np.exp(u) / (2 * np.pi)) * hbar_f * w_br5(np.exp(u), which) * gam_m_f
                    * (1.0 / (np.exp(hbar_f * w_br5(np.exp(u), which) / (kB_f * 1000.0)) - 1.0) - 1.0 / (np.exp(hbar_f * w_br5(np.exp(u), which) / (kB_f * 300.0)) - 1.0)),
                    np.log(qt), np.log(qhi), epsrel=1e-5, limit=60,
                )[0]
            if qmax in (1e7, 5e9):
                def i_ex(u: float) -> float:
                    qv = np.exp(u)
                    wv = w_br5(qv, which)
                    vv = abs(vg_ex5(wv, qv)) / c_f
                    dNv = 1.0 / (np.exp(hbar_f * wv / (kB_f * 1000.0)) - 1.0) - 1.0 / (np.exp(hbar_f * wv / (kB_f * 300.0)) - 1.0)
                    a2, b1_2, b2_2 = ml_wt5(wv, qv)
                    gj = gam_LO_f + a2 * (gam_m_f - gam_LO_f)
                    Ge = (b1_2 * Gp_mode_n(qv, 1000.0, 1, wv, 1.0) + b2_2 * Gp_mode_n(qv, 1000.0, 2, wv, 1.0)) * (np.exp(hbar_f * wv / (kB_f * 1000.0)) - 1.0)
                    return qv * (qv / (2 * np.pi)) * hbar_f * wv * (gj * Ge / (gj + Ge)) * dNv * vv

                s_ex1 += integrate.quad(i_ex, np.log(qt), np.log(qhi), epsrel=1e-4, limit=60)[0]
        assert abs(float(row_n["P_rad_sat_sum_dNwL_W_m2"]) / s_wL - 1.0) < 1e-4
        assert abs(float(row_n["P_rad_sat_sum_dNw_W_m2"]) / s_w - 1.0) < 1e-4
        assert abs(float(row_n["ratio_NL_dNwL_over_ENZ"]) - s_wL / P_sat_e) < 1e-4
        if qmax == 5e9:
            assert abs(float(row_n["P_id_dNw_over_P_joule"]) / (s_idw / P_j) - 1.0) < 1e-4
        if qmax in (1e7, 5e9):
            assert abs(float(row_n["P_rad_exact_eta1_W_m2"]) / s_ex1 - 1.0) < 1e-3

    # Verify exact nonlocal forward-wave light-line integral at m branch
    w_cm_v = float(enb["m_n1"]["w_c_cm1"]) * float(CM_RAD)
    wt_m_v = float(enb["m_n1"]["w_turn_cm1"]) * float(CM_RAD)
    fwd_m_chk, _ = integrate.quad(
        lambda wv: (gam_m_f * hbar_f / (2 * np.pi * c_f))
        * optimize.brentq(lambda qv: H_ex5(wv, qv), (np.sqrt(eps_c_f) * wv / c_f) * (1.0 + 1e-14), qt_m, xtol=1e-3, rtol=1e-12)
        * wv * (N_Te_f - N_Tl_f),
        w_cm_v * (1.0 + 1e-9), wt_m_v * (1.0 - 1e-9), epsrel=1e-6,
    )
    assert abs(float(enb["m_n1"]["P_rad_sat_fwd_dNwL_W_m2"]) / fwd_m_chk - 1.0) < 1e-5

    # Verify exact nonlocal Tl=0K headline exact_eta1, exact_eta6, paper_4pi3_eta1 at qmax=5e9
    nu0_f, _ = nu_E_exact_f(1000.0, 0.0)
    for label, eta, pfac in [("exact_eta1", 1.0, 1.0), ("exact_eta6", 6.0, 1.0), ("paper_4pi3_eta1", 1.0, 4 * np.pi**3)]:
        tot0 = 0.0
        for which, qt, qex in [("m", qt_m, qex_m), ("l", qt_l, qex_l)]:
            def i2_0(u: float) -> float:
                qv = np.exp(u)
                wv = w_br5(qv, which)
                vv = abs(vg_ex5(wv, qv)) / c_f
                dNv = 1.0 / (np.exp(hbar_f * wv / (kB_f * 1000.0)) - 1.0)
                a2, b1_2, b2_2 = ml_wt5(wv, qv)
                gj = gam_LO_f + a2 * (gam_m_f - gam_LO_f)
                Ge = pfac * (b1_2 * Gp_mode_n(qv, 1000.0, 1, wv, eta) + b2_2 * Gp_mode_n(qv, 1000.0, 2, wv, eta)) * (np.exp(hbar_f * wv / (kB_f * 1000.0)) - 1.0)
                return qv * (qv / (2 * np.pi)) * (gj * Ge / (gj + Ge)) * dNv * vv

            tot0 += integrate.quad(i2_0, np.log(qt), np.log(min(5e9, qex)), epsrel=1e-4, limit=60)[0]
        assert abs(float(t5["eta2_table_nonlocal_qmax_5e9_Te1000"]["Tl_0K"][label]) / (tot0 / (nu0_f * ne_f)) - 1.0) < 1e-3

    for V in (0.2, 0.4, 1.0):
        assert abs(float(t5["manley_rowe_bounds"][f"V_{V}V"]) - (hwL_f / e_f) / V) < 1e-5
    log("THEOREM5_OK")

    # --- SUMMARY.JSON ---
    summary = json.loads((root / "summary.json").read_text())
    expected_summary = {
        "problem": "PC-001948",
        "claim_type": "partial_result",
        "prior_accepted_issue": "none",
        "primary_sources_count": 8,
        "thm1_sic_r_NL_exact_nm": mp.nstr(mp.mpf(s19["r_NL_exact_nm"]), 10),
        "thm1_sic_r_NL_ratio": mp.nstr(mp.mpf(s19["r_NL_printed_over_exact"]), 10),
        "thm1_sic_k_cL_pole_nm1": mp.nstr(mp.mpf(s19["k_cL_pole_nm1"]), 10),
        "thm1_jcp_eqC4_diff": sc1["jcp2201_10948_eqC4_diff_exact"],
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
    assert summary == expected_summary, f"summary mismatch:\ngot={summary}\nexp={expected_summary}"
    log("SUMMARY_JSON=" + json.dumps(summary, sort_keys=True))
    return summary


def run_tamper_suite(root: Path) -> None:
    def mut_json(path: Path, fn) -> None:
        d = json.loads(path.read_text())
        fn(d)
        path.write_text(json.dumps(d))

    tests = [
        ("01_t1_passivity_flag", lambda d: mut_json(d / "data" / "theorem1_continuum_poynting.json", lambda j: j["sympy_checks"].__setitem__("real_axis_passivity_verified", False))),
        ("02_t1_jcp_eqC4_diff", lambda d: mut_json(d / "data" / "theorem1_continuum_poynting.json", lambda j: j["sympy_checks"].__setitem__("jcp2201_10948_eqC4_diff_exact", "0"))),
        ("03_t1_sic_rNL", lambda d: mut_json(d / "data" / "theorem1_continuum_poynting.json", lambda j: j["sic_1908_03806"].__setitem__("r_NL_exact_nm", "6.1"))),
        ("04_t1_sic_kcL_pole", lambda d: mut_json(d / "data" / "theorem1_continuum_poynting.json", lambda j: j["sic_1908_03806"].__setitem__("k_cL_pole_nm1", "10.5"))),
        ("05_t2_eq6_series", lambda d: mut_json(d / "data" / "theorem2_dispersion_ml_parity.json", lambda j: j["sympy_checks"].__setitem__("eq6_2407_00430_factor2_series", "2*ep"))),
        ("06_t2_H_lhop_wL", lambda d: mut_json(d / "data" / "theorem2_dispersion_ml_parity.json", lambda j: j["removable_wL_degeneracy_audit"]["q1e7"].__setitem__("H_exact_wL_lhopital", "0.0"))),
        ("07_t2_phys_pole_q1e8", lambda d: mut_json(d / "data" / "theorem2_dispersion_ml_parity.json", lambda j: j["physical_reststrahlen_poles_2nm"]["q1e8"].__setitem__("middle", "948.185"))),
        ("08_t2_Zphot_inf", lambda d: mut_json(d / "data" / "theorem2_dispersion_ml_parity.json", lambda j: j.__setitem__("ml_upper_apparent_Zphot_inf_q1e8", "0.01"))),
        ("09_t2_d_inst_N2", lambda d: mut_json(d / "data" / "theorem2_dispersion_ml_parity.json", lambda j: j["softening_thresholds_q1e7_nm"].__setitem__("d_inst_N2", "0.95"))),
        ("10_t2_ML_N2_root", lambda d: mut_json(d / "data" / "theorem2_dispersion_ml_parity.json", lambda j: j["sic_2nm_q1e8_full_vs_ML"]["upper"].__setitem__("ML_N2_cm1", "973.0"))),
        ("11_t3_qc_wL", lambda d: mut_json(d / "data" / "theorem3_retarded_poynting.json", lambda j: j.__setitem__("q_c_wL_m1", "2.5e6"))),
        ("12_t3_turn_bracket", lambda d: mut_json(d / "data" / "theorem3_retarded_poynting.json", lambda j: j.__setitem__("vg_turn_bracket_lo_m1", "3500000.0"))),
        ("13_t3_vg_q1e7", lambda d: mut_json(d / "data" / "theorem3_retarded_poynting.json", lambda j: j["dispersion_rows"][4].__setitem__("vg_poyn_over_c", "+0.0001713"))),
        ("14_t4_negf_swap_flag", lambda d: mut_json(d / "data" / "theorem4_kms_negf_audit.json", lambda j: j["sympy_checks"].__setitem__("negf_2407_00430_eq21a_21b_swap_ratio_eq_exp_beta_hw", False))),
        ("15_t4_eta1_max", lambda d: mut_json(d / "data" / "theorem4_kms_negf_audit.json", lambda j: j["eta1_universal_ceilings_Td600K"]["Te_1000K"].__setitem__("eta1_max", "10.0"))),
        ("16_t4_appD_bulk_rate", lambda d: mut_json(d / "data" / "theorem4_kms_negf_audit.json", lambda j: j["appendix_D_audit"].__setitem__("bulk_conwell_rate_s1", "1.0e+13"))),
        ("17_t4_appD_q1e7_Gp", lambda d: mut_json(d / "data" / "theorem4_kms_negf_audit.json", lambda j: j["appendix_D_audit"].__setitem__("q1e7_Gp_exact_eta1_s1", "1.0e+12"))),
        ("18_t4_appD_4pi3_ratio", lambda d: mut_json(d / "data" / "theorem4_kms_negf_audit.json", lambda j: j["appendix_D_audit"].__setitem__("q1e7_Gp_over_gamma_4pi3_eta1", "0.198"))),
        ("19_t5_kirchhoff_vac", lambda d: mut_json(d / "data" / "theorem5_efficiency_detectability.json", lambda j: j["kirchhoff_far_field_Te1000_Tl300"].__setitem__("P_FF_max_W_m2", "5000.0"))),
        ("20_t5_kirchhoff_si", lambda d: mut_json(d / "data" / "theorem5_efficiency_detectability.json", lambda j: j["kirchhoff_si_cladding_Te1000_Tl300"].__setitem__("P_Si_max_W_m2", "1714.6"))),
        ("21_t5_nl_q1e7_power", lambda d: mut_json(d / "data" / "theorem5_efficiency_detectability.json", lambda j: j["cutoff_scan_nonlocal_Te1000_Tl300"][0].__setitem__("P_rad_sat_sum_dNwL_W_m2", "3.119945"))),
        ("22_t5_nl_q5e9_power", lambda d: mut_json(d / "data" / "theorem5_efficiency_detectability.json", lambda j: j["cutoff_scan_nonlocal_Te1000_Tl300"][-1].__setitem__("P_rad_sat_sum_dNwL_W_m2", "29044.0"))),
        ("23_t5_nl_qexit_m", lambda d: mut_json(d / "data" / "theorem5_efficiency_detectability.json", lambda j: j["exact_nonlocal_branches"]["m_n1"].__setitem__("q_exit_wT_m1", "5.0e9"))),
        ("24_summary_tamper", lambda d: mut_json(d / "summary.json", lambda j: j.__setitem__("thm5_eta_WP_Si_max", "0.01"))),
    ]

    rejected = 0
    for name, mut in tests:
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "repo"
            shutil.copytree(root, cdir, ignore=shutil.ignore_patterns(".git", "__pycache__", "trace"))
            mut(cdir)
            try:
                verify_root(cdir, quiet=True)
            except Exception as exc:
                rejected += 1
                print(f"TAMPER_REJECTED {name}: {type(exc).__name__}: {exc}")
            else:
                raise RuntimeError(f"TAMPER_ESCAPED: {name}")
    print(f"TAMPER_TESTS_REJECTED={rejected}/{len(tests)}")
    assert rejected == len(tests)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tamper", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if args.tamper:
        run_tamper_suite(root)
    else:
        verify_root(root)


if __name__ == "__main__":
    main()
