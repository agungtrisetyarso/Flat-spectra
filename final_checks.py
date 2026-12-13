import itertools, math, json
from verify_annals import *

def corollary_predicts(q, p1, p2, x, m):
    """signed criterion: exists eps, eps' with Frobenius congruences + trace congruence."""
    phi = {p1: p1 - 1, p2: p2 - 1, q: (p1 - 1) * (p2 - 1)}
    def frob_ok(v):     # v: dict d -> signed integer value (rational data)
        return all((v[pi] - v[q] ** pj) % pj == 0 for pi, pj in ((p1, p2), (p2, p1)))
    for e in itertools.product((1, -1), repeat=3):
        va = {p1: e[0] * x[p1], p2: e[1] * x[p2], q: e[2] * x[q]}
        if not frob_ok(va): continue
        for ep in itertools.product((1, -1), repeat=3):
            vb = {p1: ep[0] * (m - x[p1]), p2: ep[1] * (m - x[p2]), q: ep[2] * (m - x[q])}
            if not frob_ok(vb): continue
            Ta = sum(phi[d] * va[d] for d in va); Tb = sum(phi[d] * vb[d] for d in vb)
            if (Tb - Ta - m) % q == 0 or (Tb - Ta + m) % q == 0:
                return (va, vb)
    return None

def build_and_certify(q, p1, p2, va, vb, m, x):
    ga = realize({d: [v] for d, v in va.items()}, q)
    gb = realize({d: [v] for d, v in vb.items()}, q)
    A, B = sum(ga), sum(gb)
    for target in (m, -m):
        if (A - B - target) % q == 0:
            lam = (A - B - target) // q
            gb = [c + lam for c in gb]; break
    else:
        return False
    if is_norm_flat(ga, gb, q) != m * m: return False
    # check modulus profile of alpha exactly
    for d in (p1, p2, q):
        r = pmod(ga, list(cyclo(d)))
        if r not in ([x[d]], [-x[d]]) and not (x[d] == 0 and r == [0]): return False
    return True


def main():
    out = {}
    # --- Example 6.6: is the modulus profile (x3,x9)=(2,1) realized by a SYMMETRIC channel?
    g = [0]*9; g[3] = g[6] = -1                         # gamma = -(r^3 + r^6)
    out["ex66_values"] = dict(on9=pmod(g, list(cyclo(9))), on3=pmod(g, list(cyclo(3))))
    be = [0]*9; be[0] = -1; be[3] = be[6] = 1           # beta = r^3 + r^6 - e
    out["ex66_symmetric_element_level"] = is_norm_flat(g, be, 9)
    out["ex66_spectrally_flat"] = is_spectrally_flat(g, be, 9)

    # --- Remark 8.5: u_h + w_h for x = phi^2 at m = 3, q = 5 (f_gamma)
    gam = [2, 1, 0, 0, 1]; bet = vadd(gam, delta(0, 5, -3))
    assert is_norm_flat(gam, bet, 5) == 9
    Ra, Rb = autocorr(gam, 5), autocorr(bet, 5)
    S = [Ra[k] + Rb[k] for k in range(5)]
    out["remark85_sum_uw_vector"] = S                     # constant off 0  <=>  u_h + w_h constant in h
    out["remark85_uw_constant"] = len(set(S[1:])) == 1

    res = {}
    for q, p1, p2 in ((15, 3, 5), (21, 3, 7), (35, 5, 7), (55, 5, 11)):
        tot = pred = built = 0
        for m in range(1, 7):
            for x3, x5, x15 in itertools.product(range(m + 1), repeat=3):
                x = {p1: x3, p2: x5, q: x15}
                tot += 1
                r = corollary_predicts(q, p1, p2, x, m)
                if r is not None:
                    pred += 1
                    built += build_and_certify(q, p1, p2, r[0], r[1], m, x)
        res[q] = dict(profiles=tot, predicted_realizable=pred, built_and_certified=built)
    out["coprime_realization"] = res
    print(json.dumps(out, indent=1))
    json.dump(out, open("results_final_checks.json", "w"), indent=1)

if __name__ == '__main__':
    main()
