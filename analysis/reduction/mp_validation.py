#!/usr/bin/env python
"""V1/V2 scalar validation of the HNN++ reduced form in 60-digit arithmetic.

Independent of HyperJAX and of the NumPy reduced-form module.  Every formula
is transcribed here from the papers / first principles with mpmath:

V1  literal HNN++ chain (Shimizu et al., ICLR 2021, Eqs. 6-7, curvature -c):
      x = exp0(q), lambda_x = 2/(1-c|x|^2),
      A_k = lambda_x <sqrt(c) x, zhat_k> cosh(2 sqrt(c) r_k) - (lambda_x-1) sinh(2 sqrt(c) r_k),
      v_k = 2|z_k|/sqrt(c) asinh(A_k),  w_k = sinh(sqrt(c) v_k)/sqrt(c),
      y = w/(1+sqrt(1+c|w|^2)),  T = log0(y)
    compared with the reduced form
      s = sqrt(c)|q|, a_k = sinh(2s) cos(theta_k) cosh(rho_k) - cosh(2s) sinh(rho_k),
      g_k = sinh(2|z_k| asinh(a_k)),  T = asinh(|g|)/(2 sqrt(c)|g|) g.
V2  (a) Eq. 6 re-derived geometrically: v_k = 2|z_k| * signed geodesic distance
        from x to the Poincare hyperplane through p_k = exp0(r_k zhat_k) with
        normal direction zhat_k (Ganea et al. 2018 distance formula, Mobius
        addition written out independently);
    (b) geodesic midpoint: Mobius gyro-line x (+) (1/2 (x) ((-x) (+) y)) versus
        the normalised hyperboloid sum used by the NumPy reduced form, plus the
        metric identities d(m,x) = d(m,y) = d(x,y)/2;
    (c) layer-norm identity LN_eps(kappa g) = LN_0(g) rms_T / hypot(rms_T, sqrt(eps));
    (d) flat limit T(c) -> 2(<q,z_k> - |z_k| r_k) with error O(c);
    (e) curvature/offset scale identity sqrt(c) T_c(q, z, r) = T_1(sqrt(c) q, z, sqrt(c) r).
"""

from __future__ import annotations

import json
import random
import sys

import mpmath as mp

mp.mp.dps = int(sys.argv[1]) if len(sys.argv) > 1 else 60


def norm(v):
    return mp.sqrt(mp.fsum(x * x for x in v))


def dot(a, b):
    return mp.fsum(x * y for x, y in zip(a, b))


def scal(a, v):
    return [a * x for x in v]


def add(a, b):
    return [x + y for x, y in zip(a, b)]


def exp0(t, c):
    n = norm(t)
    if n == 0:
        return list(t)
    return scal(mp.tanh(mp.sqrt(c) * n) / (mp.sqrt(c) * n), t)


def log0(x, c):
    n = norm(x)
    if n == 0:
        return list(x)
    return scal(mp.atanh(mp.sqrt(c) * n) / (mp.sqrt(c) * n), x)


def mobius_add(x, y, c):
    xy, x2, y2 = dot(x, y), dot(x, x), dot(y, y)
    num = add(scal(1 + 2 * c * xy + c * y2, x), scal(1 - c * x2, y))
    den = 1 + 2 * c * xy + c * c * x2 * y2
    return scal(1 / den, num)


def mobius_scalar(r, x, c):
    n = norm(x)
    if n == 0:
        return list(x)
    return scal(mp.tanh(r * mp.atanh(mp.sqrt(c) * n)) / (mp.sqrt(c) * n), x)


def dist(x, y, c):
    return 2 / mp.sqrt(c) * mp.atanh(mp.sqrt(c) * norm(mobius_add(scal(-1, x), y, c)))


def hnnpp_literal(x, zs, rs, c):
    """HNN++ Eq. (6) scores and Eq. (7) output point, transcribed literally."""
    sc = mp.sqrt(c)
    lam = 2 / (1 - c * dot(x, x))
    a_list, v = [], []
    for z, r in zip(zs, rs):
        zn = norm(z)
        zh = scal(1 / zn, z)
        a = lam * dot(scal(sc, x), zh) * mp.cosh(2 * sc * r) - (lam - 1) * mp.sinh(2 * sc * r)
        a_list.append(a)
        v.append(2 * zn / sc * mp.asinh(a))
    w = [mp.sinh(sc * vk) / sc for vk in v]
    y = scal(1 / (1 + mp.sqrt(1 + c * dot(w, w))), w)
    return a_list, v, y


def hnnpp_geometric_scores(x, zs, rs, c):
    """V2: v_k = 2|z_k| * signed distance of x to H_k (Ganea et al. 2018)."""
    sc = mp.sqrt(c)
    out = []
    for z, r in zip(zs, rs):
        zn = norm(z)
        zh = scal(1 / zn, z)
        p = exp0(scal(r, zh), c)  # hyperplane base point exp0(r_k zhat_k)
        m = mobius_add(scal(-1, p), x, c)
        signed = mp.asinh(2 * sc * dot(m, zh) / (1 - c * dot(m, m))) / sc
        out.append(2 * zn * signed)
    return out


def reduced(q, zs, rs, c):
    sc = mp.sqrt(c)
    qn = norm(q)
    s = sc * qn
    a_list, g = [], []
    for z, r in zip(zs, rs):
        zn = norm(z)
        cos_t = dot(q, z) / (qn * zn) if qn != 0 else mp.mpf(0)
        rho = 2 * sc * r
        a = mp.sinh(2 * s) * cos_t * mp.cosh(rho) - mp.cosh(2 * s) * mp.sinh(rho)
        a_list.append(a)
        g.append(mp.sinh(2 * zn * mp.asinh(a)))
    gn = norm(g)
    kappa = mp.asinh(gn) / (2 * sc * gn)
    return a_list, g, scal(kappa, g)


def layer_norm(t, eps, sigma=1):
    n = len(t)
    mu = mp.fsum(t) / n
    cen = [x - mu for x in t]
    rms = mp.sqrt(mp.fsum(x * x for x in cen) / n)
    den = mp.sqrt(rms**2 + eps)
    return [sigma * x / den for x in cen], rms


def rand_case(rng, dim, k, s_target, rho_max, zmax, c):
    q = [mp.mpf(rng.gauss(0, 1)) for _ in range(dim)]
    q = scal(s_target / (mp.sqrt(c) * norm(q)), q)
    zs = []
    for _ in range(k):
        z = [mp.mpf(rng.gauss(0, 1)) for _ in range(dim)]
        zs.append(scal(mp.mpf(rng.uniform(0.05, zmax)) / norm(z), z))
    rs = [mp.mpf(rng.uniform(-rho_max, rho_max)) / (2 * mp.sqrt(c)) for _ in range(k)]
    return q, zs, rs


def main() -> None:
    rng = random.Random(20261108)
    worst = {k: mp.mpf(0) for k in (
        "A_literal_vs_reduced", "sqrtc_v_vs_2|z|asinh(a)", "T_literal_vs_reduced_rel",
        "eq6_vs_signed_distance_rel", "midpoint_mobius_vs_hyperboloid_rel",
        "midpoint_equidistance", "midpoint_half_distance", "layernorm_identity",
        "scale_identity_rel")}
    cases = 0
    for c in (mp.mpf("0.1"), mp.mpf(1), mp.mpf("0.01")):
        for s_target in (mp.mpf("1e-3"), mp.mpf("0.3"), mp.mpf(1), mp.mpf(2), mp.mpf(3)):
            for _ in range(8):
                dim, k = rng.randint(3, 16), rng.randint(1, 6)
                q, zs, rs = rand_case(rng, dim, k, s_target, 3.0, 5.0, c)
                x = exp0(q, c)
                a_lit, v_lit, y = hnnpp_literal(x, zs, rs, c)
                t_lit = log0(y, c)
                a_red, g, t_red = reduced(q, zs, rs, c)
                for al, ar in zip(a_lit, a_red):
                    worst["A_literal_vs_reduced"] = max(worst["A_literal_vs_reduced"], abs(al - ar) / max(1, abs(al)))
                for vk, z, ar in zip(v_lit, zs, a_red):
                    e = abs(mp.sqrt(c) * vk - 2 * norm(z) * mp.asinh(ar))
                    worst["sqrtc_v_vs_2|z|asinh(a)"] = max(worst["sqrtc_v_vs_2|z|asinh(a)"], e / max(1, abs(mp.sqrt(c) * vk)))
                rel = norm(add(t_lit, scal(-1, t_red))) / max(norm(t_lit), mp.mpf("1e-300"))
                worst["T_literal_vs_reduced_rel"] = max(worst["T_literal_vs_reduced_rel"], rel)
                v_geo = hnnpp_geometric_scores(x, zs, rs, c)
                for a1, a2 in zip(v_lit, v_geo):
                    worst["eq6_vs_signed_distance_rel"] = max(worst["eq6_vs_signed_distance_rel"], abs(a1 - a2) / max(1, abs(a1)))
                # (c) layer-norm identity with a positive per-pixel factor kappa
                if len(g) > 1:
                    eps = mp.mpf("1e-5")
                    ln_t, rms_t = layer_norm(t_red, eps)
                    ln_g, _ = layer_norm(g, 0)
                    fac = rms_t / mp.sqrt(rms_t**2 + eps)
                    e = max(abs(a - fac * b) for a, b in zip(ln_t, ln_g))
                    worst["layernorm_identity"] = max(worst["layernorm_identity"], e)
                # (e) scale identity
                _, _, t_one = reduced(scal(mp.sqrt(c), q), zs, [mp.sqrt(c) * r for r in rs], mp.mpf(1))
                e = norm(add(scal(mp.sqrt(c), t_red), scal(-1, t_one))) / max(norm(t_one), mp.mpf("1e-300"))
                worst["scale_identity_rel"] = max(worst["scale_identity_rel"], e)
                cases += 1
        # (b) geodesic midpoints
        for _ in range(40):
            dim = rng.randint(2, 12)
            tx = [mp.mpf(rng.gauss(0, 1)) for _ in range(dim)]
            ty = [mp.mpf(rng.gauss(0, 1)) for _ in range(dim)]
            tx = scal(mp.mpf(rng.uniform(0, 1.2)) / (mp.sqrt(c) * norm(tx)), tx)
            ty = scal(mp.mpf(rng.uniform(0, 1.2)) / (mp.sqrt(c) * norm(ty)), ty)
            x, y = exp0(tx, c), exp0(ty, c)
            m_mob = mobius_add(x, mobius_scalar(mp.mpf("0.5"), mobius_add(scal(-1, x), y, c), c), c)
            # hyperboloid (dimensionless u = sqrt(c) t, Riemannian length 2|u|)
            ux, uy = scal(mp.sqrt(c), tx), scal(mp.sqrt(c), ty)

            def lift(u):
                n = norm(u)
                return mp.cosh(2 * n), scal(mp.sinh(2 * n) / n if n else 2, u)

            x0, xs = lift(ux)
            y0, ys = lift(uy)
            ss = add(xs, ys)
            nrm = mp.sqrt(2 + 2 * (x0 * y0 - dot(xs, ys)))
            ms = scal(1 / nrm, ss)
            um = scal(mp.asinh(norm(ms)) / (2 * norm(ms)), ms)
            t_hyp = scal(1 / mp.sqrt(c), um)
            t_mob = log0(m_mob, c)
            e = norm(add(t_hyp, scal(-1, t_mob))) / max(norm(t_mob), mp.mpf("1e-300"))
            worst["midpoint_mobius_vs_hyperboloid_rel"] = max(worst["midpoint_mobius_vs_hyperboloid_rel"], e)
            dxy = dist(x, y, c)
            worst["midpoint_equidistance"] = max(worst["midpoint_equidistance"], abs(dist(m_mob, x, c) - dist(m_mob, y, c)))
            worst["midpoint_half_distance"] = max(worst["midpoint_half_distance"], abs(2 * dist(m_mob, x, c) - dxy))
    # (d) flat limit: T(c) -> 2(<q,z> - |z| r), q, z, r fixed (c-independent)
    flat = []
    q, zs, rs_c = rand_case(rng, 10, 4, mp.mpf(1), 2.0, 3.0, mp.mpf("0.1"))
    rs = rs_c  # fixed offsets r_k (independent of c from here on)
    t_flat = [2 * (dot(q, z) - norm(z) * r) for z, r in zip(zs, rs)]
    for c in (mp.mpf("1e-2"), mp.mpf("1e-4"), mp.mpf("1e-6"), mp.mpf("1e-8")):
        _, _, t_red = reduced(q, zs, rs, c)
        err = norm(add(t_red, scal(-1, t_flat))) / norm(t_flat)
        flat.append({"c": float(c), "rel_err": float(err), "rel_err_over_c": float(err / c)})
    result = {
        "precision_digits": mp.mp.dps,
        "random_cases": cases,
        "worst": {k: float(v) for k, v in worst.items()},
        "flat_limit_single_conv": flat,
    }
    json.dump(result, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
