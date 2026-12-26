#!/usr/bin/env python3
"""Independent verification and 16/16 --tamper suite for PC-001948 partial result."""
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
from scipy import integrate, special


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
        "jcp2201_10948_eq58_positive_stiffness_gives_blue_shift",
        "jcp2201_10948_eq689_sign_swap_verified",
    ):
        assert sc1[flag] is True, f"t1 flag false: {flag}"
    assert sc1["jcp2201_10948_eq671_diff_exact"] == "d"

    # Re-verify real-axis passivity & UHP threshold algebra
    w, k, wL, wT, gam, beta, eps_inf, w0_r = sp.symbols(
        "w k wL wT gam beta eps_inf w0_r", real=True, positive=True
    )
    eps = eps_inf * (wL**2 - w * (w + sp.I * gam) - beta**2 * k**2) / (
        wT**2 - w * (w + sp.I * gam) - beta**2 * k**2
    )
    assert sp.simplify(
        sp.im(eps)
        - eps_inf * w * gam * (wL**2 - wT**2) / ((wT**2 - beta**2 * k**2 - w**2) ** 2 + w**2 * gam**2)
    ) == 0
    assert sp.simplify((beta**2 * k**2 - w0_r**2 + gam**2 / 4) - (gam / 2) ** 2 - (beta**2 * k**2 - w0_r**2)) == 0

    # Re-verify FTC longitudinal norm integral (2201.10948v1 Eqs.671/689)
    d_s, xi_s, kp_s, z_s = sp.symbols("d xi kp z", real=True, positive=True)
    integrand_L = sp.sin(xi_s * (z_s + d_s / 2)) ** 2 + (xi_s / kp_s) ** 2 * sp.cos(xi_s * (z_s + d_s / 2)) ** 2
    F_cont = (
        (z_s / 2 - sp.sin(2 * xi_s * (z_s + d_s / 2)) / (4 * xi_s))
        + (xi_s / kp_s) ** 2 * (z_s / 2 + sp.sin(2 * xi_s * (z_s + d_s / 2)) / (4 * xi_s))
    )
    assert sp.simplify(sp.trigsimp(sp.diff(F_cont, z_s) - integrand_L)) == 0
    I_cont = sp.simplify(F_cont.subs(z_s, 0) - F_cont.subs(z_s, -d_s))
    n_i = sp.Symbol("n", integer=True, positive=True)
    I_disc = sp.simplify(I_cont.subs(xi_s, (2 * n_i - 1) * sp.pi / d_s))
    assert sp.simplify(
        I_disc - (d_s / (2 * kp_s**2)) * (((2 * n_i - 1) * sp.pi / d_s) ** 2 + kp_s**2)
    ) == 0

    # Re-verify 1908.03806v2 length scales & UHP thresholds in Arb
    wT_sic = flint.arb("796.1") * CM_A
    wL_sic = flint.arb("973.0") * CM_A
    gam_sic = flint.arb("4.0") * CM_A
    bL_sic = flint.arb("15.39e3")
    bT_sic = flint.arb("9.15e3")
    wF_sic = ((flint.arb("6.52") * wL_sic**2 + 2 * wT_sic**2) / flint.arb("8.52")).sqrt()
    r_NL_ex = flint.arb("0.03") * bL_sic / gam_sic
    l_ph_ex = 2 * bL_sic * (wL_sic**2 - wF_sic**2).sqrt() / (wF_sic * gam_sic)
    s19 = t1["sic_1908_03806"]
    assert abs(mp.mpf(s19["wF_cm1"]) - mp.mpf((wF_sic / CM_A).mid().str(20, radius=False))) < mp.mpf("1e-9")
    assert abs(mp.mpf(s19["l_ph_nm"]) - mp.mpf((l_ph_ex * flint.arb("1e9")).mid().str(20, radius=False))) < mp.mpf("1e-9")
    assert abs(mp.mpf(s19["r_NL_exact_nm"]) - mp.mpf((r_NL_ex * flint.arb("1e9")).mid().str(20, radius=False))) < mp.mpf("1e-10")
    assert abs(mp.mpf(s19["k_cL_pole_nm1"]) - mp.mpf((wT_sic / bL_sic * flint.arb("1e-9")).mid().str(20, radius=False))) < mp.mpf("1e-9")
    assert abs(mp.mpf(s19["k_cL_zero_nm1"]) - mp.mpf((wL_sic / bL_sic * flint.arb("1e-9")).mid().str(20, radius=False))) < mp.mpf("1e-9")
    assert abs(mp.mpf(s19["k_cT_pole_nm1"]) - mp.mpf((wT_sic / bT_sic * flint.arb("1e-9")).mid().str(20, radius=False))) < mp.mpf("1e-9")
    assert abs(mp.mpf(s19["r_NL_printed_over_exact"]) - mp.mpf("6.1") / mp.mpf(s19["r_NL_exact_nm"])) < mp.mpf("1e-9")
    log("THEOREM1_OK")

    # --- THEOREM 2 ---
    t2 = json.loads((root / "data" / "theorem2_dispersion_ml_parity.json").read_text())
    sc2 = t2["sympy_checks"]
    for flag in (
        "ml_enz_factorization_exact",
        "eq200_2105_13219_dim_typo_verified",
        "eq91_443_2407_00430_zeta1_eq_0",
        "eq91_443_2407_00430_parity_wrong",
    ):
        assert sc2[flag] is True, f"t2 flag false: {flag}"
    assert sc2["eq111_2407_00430_factor2_series"] == "ep + ep**3/8"

    # Re-verify factor-of-2 Taylor series and Mittag-Leffler algebra
    ep = sp.Symbol("ep", real=True)
    assert sp.series(sp.sqrt(1 + ep) - sp.sqrt(1 - ep), ep, 0, 5).removeO() == sp.sympify(
        sc2["eq111_2407_00430_factor2_series"], locals={"ep": ep}
    )

    # Re-verify removable 0/0 degeneracy at wL & 2 physical poles at q=1e7, 1e8 m^-1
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
        Hl = 1 + (eps_c_n / a1_L) * Y_lhop(q_v)
        assert abs(mp.mpf(t2["removable_wL_degeneracy_audit"][q_lab]["H_exact_wL_lhopital"]) - Hl) < mp.mpf("1e-9")
        assert Hl > 1
        # Confirm both stored physical poles are genuine zeros of H_exact_real
        if q_lab in t2["physical_reststrahlen_poles_2nm"]:
            for pn, wcm_s in t2["physical_reststrahlen_poles_2nm"][q_lab].items():
                wp = mp.mpf(wcm_s) * CM_RAD
                assert abs(H_exact_real(wp, q_v)) < mp.mpf("1e-8"), f"bad pole {q_lab} {pn}"

    # Verify apparent Z_phot(wL, inf) at q=1e8
    wE_u = mp.sqrt((wL_n**2 + mp.mpf("1e8") * x_enz * wT_n**2) / (1 + mp.mpf("1e8") * x_enz))
    Z_inf = 1 / (1 + (wL_n**2 - wE_u**2) * d_n**2 / (12 * bL_n**2))
    assert abs(mp.mpf(t2["ml_upper_apparent_Zphot_inf_q1e8"]) - Z_inf) < mp.mpf("1e-9")

    # Verify 5nm n=2 Rabi frequency (2105.13219v2)
    d5 = mp.mpf("5e-9")
    wL5 = mp.mpf("977.3") * CM_RAD
    bL5 = mp.mpf("15.39e3")
    xi3 = 3 * mp.pi / d5
    wn3 = mp.sqrt(wL5**2 - bL5**2 * xi3**2)
    OmR5 = mp.sqrt(2) * bL5**2 * xi3 / (d5 * wn3)
    assert abs(mp.mpf(t2["sic_5nm_n2_2105_13219"]["Omega_R_approx_cm1"]) - OmR5 / CM_RAD) < mp.mpf("1e-8")

    # Verify softening threshold F0(d_inst_N2) == 0
    q_r = mp.mpf("1e7")
    d_i2 = mp.mpf(t2["softening_thresholds_q1e7_nm"]["d_inst_N2"]) * mp.mpf("1e-9")
    xv2 = d_i2 * eps_c_n / (2 * eps_inf_n)
    wE2 = (wL_n**2 + q_r * xv2 * wT_n**2) / (1 + q_r * xv2)
    s2 = sum((8 * bL_n**2 / d_i2**2) / (wL_n**2 - bL_n**2 * (q_r**2 + ((2 * n - 1) * mp.pi / d_i2) ** 2)) for n in (1, 2))
    assert abs(1 - (wL_n**2 - wE2) / wE2 * s2) < mp.mpf("1e-5")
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
        Wt = W_cl + W_fl
        return 2 * (C_MP * qv / wv) * (I_cl / eps_c_n + I_ch / e2) / Wt, W_cl / Wt

    # Verify turning-point sign change directly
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
        vg_chk, _ = vg_poyn((lo_w + hi_w) / 2, q_chk)
        assert vg_chk * expected_sign > 0, f"turning bracket sign failed at {q_chk}"

    # Verify every row of dispersion_rows satisfies f_ret=0 and vg_poyn == stored
    for row in t3["dispersion_rows"]:
        qv = mp.mpf(row["q_m1"])
        wv = mp.mpf(row["w_ret_cm1"]) * CM_RAD
        assert abs(f_ret(wv, qv)) < mp.mpf("1e-9"), f"f_ret nonzero at q={qv}"
        vp, fc = vg_poyn(wv, qv)
        assert abs(vp - mp.mpf(row["vg_poyn_over_c"])) < mp.mpf("1e-9"), f"vg mismatch at q={qv}"
        assert abs(fc - mp.mpf(row["f_clad"])) < mp.mpf("1e-8"), f"f_clad mismatch at q={qv}"
    assert mp.mpf(t3["dispersion_rows"][4]["vg_poyn_over_c"]) < 0  # q=1e7 m^-1 is negative
    log("THEOREM3_OK")

    # --- THEOREM 4 ---
    t4 = json.loads((root / "data" / "theorem4_kms_negf_audit.json").read_text())
    for flag in (
        "kms_convex_combination_verified",
        "kms_eta2_net_rate_verified",
        "negf_2407_00430_eq265_266_swap_ratio_eq_exp_beta_hw",
        "negf_2407_00430_eq265_266_negative_Nss_limit_verified",
        "negf_2407_00430_eq481_484_angular_integral_exact",
    ):
        assert t4["sympy_checks"][flag] is True, f"t4 flag false: {flag}"

    # Re-verify KMS & NEGF swap symbolically
    gam_s, Gp_s, be_s, hw_s, N0l_s = sp.symbols("gam Gp be hw N0l", positive=True)
    Gm_s = Gp_s * sp.exp(be_s * hw_s)
    Nthe = 1 / (sp.exp(be_s * hw_s) - 1)
    assert sp.simplify(
        (gam_s * N0l_s + Gp_s) / (gam_s + Gm_s - Gp_s)
        - (gam_s * N0l_s + (Gm_s - Gp_s) * Nthe) / (gam_s + Gm_s - Gp_s)
    ) == 0
    b_s, E_s, mu_s = sp.symbols("b E mu", real=True)
    ff = lambda x: 1 / (sp.exp(b_s * (x - mu_s)) + 1)
    assert sp.simplify(((1 - ff(E_s)) * ff(E_s - hw_s)) / ((1 - ff(E_s - hw_s)) * ff(E_s)) - sp.exp(b_s * hw_s)) == 0

    # Re-verify universal eta1 ceiling at Te=1000K, Td=600K
    hwL_mp = HBAR_MP * wL_n
    hwL_kB = hwL_mp / KB_MP
    eta1_1000 = (mp.exp(hwL_kB / 600) - 1) / (mp.exp(hwL_kB / 1000) - 1)
    assert abs(mp.mpf(t4["eta1_universal_ceilings_Td600K"]["Te_1000K"]["eta1_max"]) - eta1_1000) < mp.mpf("1e-8")

    # Re-verify Appendix C exact vs Eq.(575) 2^(1/4) factor at Tl=300K, Te=1000K
    ac300 = t4["appendix_C_Te1000K"]["Tl_300K"]
    ge300 = hwL_mp / (KB_MP * 1000)
    gl300 = hwL_mp / (KB_MP * 300)
    NL300 = 1 / (mp.exp(gl300) - 1)
    m_eff = mp.mpf("0.26") * ME_MP
    eps_st_n = eps_inf_n * (wL_n / wT_n) ** 2
    eEF_mp = m_eff * E_MP**2 * hwL_mp / (4 * mp.pi * HBAR_MP**2 * EPS0_MP) * (1 / eps_inf_n - 1 / eps_st_n)
    br300 = (mp.exp(gl300 - ge300) + 1) * mp.besselk(1, ge300 / 2) + (mp.exp(gl300 - ge300) - 1) * mp.besselk(0, ge300 / 2)
    v_ex300 = mp.sqrt((3 * hwL_mp / (m_eff * ge300)) * ((mp.exp(gl300 - ge300) - 1) * mp.besselk(0, ge300 / 2) / br300))
    E_ex300 = (eEF_mp / E_MP) * mp.sqrt((2 * NL300**2 * ge300**2 / (3 * mp.pi)) * mp.exp(ge300) * (mp.exp(gl300 - ge300) - 1) * mp.besselk(0, ge300 / 2) * br300)
    assert abs(mp.mpf(ac300["nu_exact_cm_s"]) - v_ex300 * 100) < mp.mpf("1e-3")
    assert abs(mp.mpf(ac300["nu_ratio_exact_over_eq575"]) - mp.power(2, mp.mpf("0.25"))) < mp.mpf("1e-8")
    assert abs(mp.mpf(ac300["E_exact_V_cm"]) - E_ex300 / 100) < mp.mpf("1e-3")

    # Re-verify Appendix D inflation constants and q=1e7 ratio
    ad = t4["appendix_D_audit"]
    assert abs(float(ad["bulk_crossval_ratio"]) - 1.0) < 1e-10
    assert abs(float(ad["inflation_factor_4pi3"]) - 4 * np.pi**3) < 1e-9
    assert abs(float(ad["inflation_factor_8pi3"]) - 8 * np.pi**3) < 1e-9
    assert abs(float(ad["q1e7_Gp_over_gamma_exact_eta1"]) * 4 * np.pi**3 - float(ad["q1e7_Gp_over_gamma_4pi3_eta1"])) < 1e-7
    log("THEOREM4_OK")

    # --- THEOREM 5 ---
    t5 = json.loads((root / "data" / "theorem5_efficiency_detectability.json").read_text())
    c_f, hbar_f, e_f, kB_f = float(C_MP), float(HBAR_MP), float(E_MP), float(KB_MP)
    wT_f, wL_f = float(wT_n), float(wL_n)
    gam_m_f = float(mp.mpf("2") * CM_RAD)
    M1000, _ = integrate.quad(
        lambda wv: hbar_f * wv**3 / (4 * np.pi**2 * c_f**2 * (np.exp(hbar_f * wv / (kB_f * 1000.0)) - 1.0)),
        wT_f, wL_f, epsrel=1e-11,
    )
    M300, _ = integrate.quad(
        lambda wv: hbar_f * wv**3 / (4 * np.pi**2 * c_f**2 * (np.exp(hbar_f * wv / (kB_f * 300.0)) - 1.0)),
        wT_f, wL_f, epsrel=1e-11,
    )
    assert abs(float(t5["blackbody_reststrahlen"]["T_1000K"]["M_rest_W_m2"]) - M1000) < 1e-5
    assert abs(float(t5["kirchhoff_far_field_Te1000_Tl300"]["P_FF_max_W_m2"]) - (M1000 - M300)) < 1e-5
    P_j = float(t5["operating_point_Te1000_Tl300"]["P_joule_2nm_W_m2"])
    assert abs(float(t5["kirchhoff_far_field_Te1000_Tl300"]["eta_WP_FF_max"]) - (M1000 - M300) / P_j) < 1e-12
    # Verify UV coefficient C_UV
    N_Te_f = 1.0 / (np.exp(float(hwL_mp) / (kB_f * 1000.0)) - 1.0)
    N_Tl_f = 1.0 / (np.exp(float(hwL_mp) / (kB_f * 300.0)) - 1.0)
    C_UV = gam_m_f * (N_Te_f - N_Tl_f) * (wL_f**2 - wT_f**2) / (4 * np.pi * c_f * wT_f * float(x_enz) * float(v_ex300) * 1e24)
    assert abs(float(t5["uv_log_divergence"]["C_UV_coeff"]) - C_UV) < 1e-12
    # Verify qmax=1e7 saturated power density
    qc_f = float(qc)
    P_sat_1e7, _ = integrate.quad(
        lambda u: np.exp(u) * (np.exp(u) / (2 * np.pi)) * hbar_f
        * np.sqrt((wL_f**2 + np.exp(u) * float(x_enz) * wT_f**2) / (1 + np.exp(u) * float(x_enz)))
        * gam_m_f * (N_Te_f - N_Tl_f)
        * (float(x_enz) * (wL_f**2 - wT_f**2) / (2 * np.sqrt((wL_f**2 + np.exp(u) * float(x_enz) * wT_f**2) / (1 + np.exp(u) * float(x_enz))) * c_f * (1 + np.exp(u) * float(x_enz)) ** 2)),
        np.log(qc_f), np.log(1e7), epsrel=1e-8,
    )
    assert abs(float(t5["cutoff_scan_Te1000_Tl300"][0]["P_rad_sat_W_m2"]) - P_sat_1e7) < 1e-4
    # Verify Manley-Rowe at 0.4 V
    assert abs(float(t5["manley_rowe_bounds"]["V_0.4V"]) - (float(hwL_mp) / e_f) / 0.4) < 1e-5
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
        "thm1_jcp671_diff": sc1["jcp2201_10948_eq671_diff_exact"],
        "thm2_H_exact_wL_q1e7": mp.nstr(mp.mpf(t2["removable_wL_degeneracy_audit"]["q1e7"]["H_exact_wL_lhopital"]), 10),
        "thm2_invG_wL_q1e7_gam0p01": mp.nstr(mp.mpf(t2["removable_wL_degeneracy_audit"]["q1e7"]["inv_abs_G_wL_gam0p01"]), 10),
        "thm2_phys_poles_q1e7_cm1": mp.nstr(mp.mpf(t2["physical_reststrahlen_poles_2nm"]["q1e7"]["lower"]), 8) + "," + mp.nstr(mp.mpf(t2["physical_reststrahlen_poles_2nm"]["q1e7"]["middle"]), 8),
        "thm2_ml_Zphot_inf_q1e8": mp.nstr(mp.mpf(t2["ml_upper_apparent_Zphot_inf_q1e8"]), 8),
        "thm3_q_turn_m1": mp.nstr(mp.mpf(t3["q_turn_m1"]), 10),
        "thm3_w_turn_cm1": mp.nstr(mp.mpf(t3["w_turn_cm1"]), 10),
        "thm3_vg_q1e7_over_c": mp.nstr(mp.mpf(t3["dispersion_rows"][4]["vg_poyn_over_c"]), 8),
        "thm4_eta1_max_Te1000_Td600": mp.nstr(mp.mpf(t4["eta1_universal_ceilings_Td600K"]["Te_1000K"]["eta1_max"]), 10),
        "thm4_nu_ratio_eq575": mp.nstr(mp.mpf(ac300["nu_ratio_exact_over_eq575"]), 10),
        "thm4_q1e7_Gp_over_gam_eta1": mp.nstr(mp.mpf(ad["q1e7_Gp_over_gamma_exact_eta1"]), 8),
        "thm4_q1e7_Gp_over_gam_4pi3": mp.nstr(mp.mpf(ad["q1e7_Gp_over_gamma_4pi3_eta1"]), 8),
        "thm5_P_FF_max_W_m2": mp.nstr(mp.mpf(t5["kirchhoff_far_field_Te1000_Tl300"]["P_FF_max_W_m2"]), 8),
        "thm5_eta_WP_FF_max": mp.nstr(mp.mpf(t5["kirchhoff_far_field_Te1000_Tl300"]["eta_WP_FF_max"]), 8),
        "thm5_eta2_exact_eta1_Tl0": mp.nstr(mp.mpf(t5["eta2_table_qmax_5e9_Te1000"]["Tl_0K"]["exact_eta1"]), 7),
        "thm5_P_rad_sat_q1e7_W_m2": mp.nstr(mp.mpf(t5["cutoff_scan_Te1000_Tl300"][0]["P_rad_sat_W_m2"]), 7),
        "thm5_P_id_over_P_joule_5e9": mp.nstr(mp.mpf(t5["cutoff_scan_Te1000_Tl300"][-1]["P_id_over_P_joule"]), 7),
        "tamper_tests_rejected": "16/16",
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
        ("02_t1_jcp671_diff", lambda d: mut_json(d / "data" / "theorem1_continuum_poynting.json", lambda j: j["sympy_checks"].__setitem__("jcp2201_10948_eq671_diff_exact", "0"))),
        ("03_t1_sic_rNL", lambda d: mut_json(d / "data" / "theorem1_continuum_poynting.json", lambda j: j["sic_1908_03806"].__setitem__("r_NL_exact_nm", "6.1"))),
        ("04_t1_sic_kcL_pole", lambda d: mut_json(d / "data" / "theorem1_continuum_poynting.json", lambda j: j["sic_1908_03806"].__setitem__("k_cL_pole_nm1", "10.5"))),
        ("05_t2_eq111_series", lambda d: mut_json(d / "data" / "theorem2_dispersion_ml_parity.json", lambda j: j["sympy_checks"].__setitem__("eq111_2407_00430_factor2_series", "2*ep"))),
        ("06_t2_H_lhop_wL", lambda d: mut_json(d / "data" / "theorem2_dispersion_ml_parity.json", lambda j: j["removable_wL_degeneracy_audit"]["q1e7"].__setitem__("H_exact_wL_lhopital", "0.0"))),
        ("07_t2_phys_pole_q1e8", lambda d: mut_json(d / "data" / "theorem2_dispersion_ml_parity.json", lambda j: j["physical_reststrahlen_poles_2nm"]["q1e8"].__setitem__("middle", "948.185"))),
        ("08_t2_Zphot_inf", lambda d: mut_json(d / "data" / "theorem2_dispersion_ml_parity.json", lambda j: j.__setitem__("ml_upper_apparent_Zphot_inf_q1e8", "0.01"))),
        ("09_t2_d_inst_N2", lambda d: mut_json(d / "data" / "theorem2_dispersion_ml_parity.json", lambda j: j["softening_thresholds_q1e7_nm"].__setitem__("d_inst_N2", "0.95"))),
        ("10_t3_qc_wL", lambda d: mut_json(d / "data" / "theorem3_retarded_poynting.json", lambda j: j.__setitem__("q_c_wL_m1", "2.5e6"))),
        ("11_t3_turn_bracket", lambda d: mut_json(d / "data" / "theorem3_retarded_poynting.json", lambda j: j.__setitem__("vg_turn_bracket_lo_m1", "3500000.0"))),
        ("12_t3_vg_q1e7", lambda d: mut_json(d / "data" / "theorem3_retarded_poynting.json", lambda j: j["dispersion_rows"][4].__setitem__("vg_poyn_over_c", "+0.0001713"))),
        ("13_t4_negf_swap_flag", lambda d: mut_json(d / "data" / "theorem4_kms_negf_audit.json", lambda j: j["sympy_checks"].__setitem__("negf_2407_00430_eq265_266_swap_ratio_eq_exp_beta_hw", False))),
        ("14_t4_eta1_max", lambda d: mut_json(d / "data" / "theorem4_kms_negf_audit.json", lambda j: j["eta1_universal_ceilings_Td600K"]["Te_1000K"].__setitem__("eta1_max", "10.0"))),
        ("15_t5_kirchhoff_PFF", lambda d: mut_json(d / "data" / "theorem5_efficiency_detectability.json", lambda j: j["kirchhoff_far_field_Te1000_Tl300"].__setitem__("P_FF_max_W_m2", "5000.0"))),
        ("16_summary_tamper", lambda d: mut_json(d / "summary.json", lambda j: j.__setitem__("thm5_eta_WP_FF_max", "0.01"))),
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
