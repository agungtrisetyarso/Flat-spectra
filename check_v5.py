"""Checks for v5: Corollary (coprime level parameters) and census at q = 9."""
import itertools, math, json
import numpy as np
from verify_annals import *
from final_checks import corollary_predicts

out = {}
# (a) necessity with ARBITRARY channels: certified census at q = 9, C = 1
q = 9; C = 1
vecs = list(itertools.product(range(-C, C + 1), repeat=q))
S = np.array([sum(v) for v in vecs]); n = len(vecs)
LO = np.zeros((n, 4)); HI = np.zeros_like(LO)
for i, v in enumerate(vecs): LO[i], HI[i] = channel_bounds(v, q)
stats = dict(NF=0, coprime_m=0, coprime_m_congruence_ok=0, p_divides_m=0, p_divides_m_congruence_fails=0)
def gen_poly(al, be, m, d):
    Ra, Rb = autocorr(al, q), autocorr(be, q)
    P = [Ra[k] - Rb[k] for k in range(q)]; P[0] += m * m
    r = pmod(P, list(cyclo(d)))
    assert all(c % (2 * m) == 0 for c in r)
    return [c // (2 * m) for c in r]
for i in range(n):
    m_ = np.abs(S[i] - S)
    ok = (m_ > 0) & np.all(LO[i] + LO <= m_[:, None] + 1e-9, axis=1) & np.all(HI[i] + HI >= m_[:, None] - 1e-9, axis=1)
    for j in np.nonzero(ok)[0]:
        al, be = list(vecs[i]), list(vecs[j])
        c = is_norm_flat(al, be, q)
        if c is None: continue
        stats["NF"] += 1; m = math.isqrt(c)
        x9, x3 = gen_poly(al, be, m, 9), gen_poly(al, be, m, 3)
        lhs = pmod(pmul(pmul(x9, x9), x9), list(cyclo(9)))
        rhs = pmod(compose_pow(x3, 3, q), list(cyclo(9)))
        cong = cong_mod(lhs, rhs, 3, 9)
        if m % 3:
            stats["coprime_m"] += 1; stats["coprime_m_congruence_ok"] += cong
        else:
            stats["p_divides_m"] += 1; stats["p_divides_m_congruence_fails"] += (not cong)
out["census_q9_C1"] = stats

# (b) sufficiency: plain congruences => universal construction, all integer profiles, gcd(m,q)=1
def plain_ok(q, layers, x):
    for d in layers:
        for p in (2, 3, 5, 7, 11):
            if q % (p * d) == 0 and (p * d) in x and d in x:
                if (x[d] - x[p * d] ** p) % p: return False
    return True
res = {}
for q, layers in ((9, (3, 9)), (25, (5, 25)), (15, (3, 5, 15)), (21, (3, 7, 21)), (35, (5, 7, 35))):
    tot = ok_cong = built = agree_cor610 = 0
    for m in range(1, 8):
        if math.gcd(m, q) != 1: continue
        for vals in itertools.product(range(m + 1), repeat=len(layers)):
            x = dict(zip(layers, vals)); tot += 1
            pc = plain_ok(q, layers, x)
            if len(layers) == 3:
                p1, p2 = layers[0], layers[1]
                agree_cor610 += (pc == (corollary_predicts(q, p1, p2, x, m) is not None))
            if not pc: continue
            ok_cong += 1
            g = realize({d: [x[d]] for d in layers}, q)
            assert g is not None
            # make symmetric? realize() returns the unique interpolant; real data => symmetric
            assert all(g[k] == g[(-k) % q] for k in range(q))
            be = vadd(g, delta(0, q, -m))
            built += (is_norm_flat(g, be, q) == m * m)
    res[q] = dict(profiles=tot, satisfy_plain=ok_cong, universal_built_certified=built,
                  agrees_with_cor610=(agree_cor610 if len(layers) == 3 else "n/a"))
out["coprime_level"] = res
print(json.dumps(out, indent=1)); json.dump(out, open("results_v5.json", "w"), indent=1)
