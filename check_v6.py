"""Checks for Theorem 6.15 (universal realization at coprime levels)."""
import itertools, math, json, random
from verify_annals import *

def T(xs, q):
    """T_j(x) for integer data x_d (rational generator family)."""
    return [sum(x * ramanujan(d, j) for d, x in xs.items()) for j in range(q)]

def theorem_criterion(xs, q):
    t = T(xs, q); return all((tj - t[0]) % q == 0 for tj in t)

out = {}
# worked example from the report
out["q27_m5_(4,1,1)"] = dict(T0=T({3: 4, 9: 1, 27: 1}, 27)[0], T1=T({3: 4, 9: 1, 27: 1}, 27)[1],
                             criterion=theorem_criterion({3: 4, 9: 1, 27: 1}, 27))

rng = random.Random(2026)
res = {}
for q, NT in ((9,1500),(15,8000),(21,8000),(25,1500),(27,8000),(45,6000),(63,4000)):
    divs = [d for d in divisors(q) if d > 1]
    st = dict(built=0, coprime=0, coprime_ok=0, noncoprime=0, noncoprime_fail=0,
              constructive_tested=0, constructive_ok=0, nonsymmetric_channels=0)
    for trial in range(NT):
        m = rng.randint(1, 7) if trial % 2 else rng.choice([k for k in range(1, 8) if math.gcd(k, q) == 1])
        xs = {d: rng.randint(0, m) for d in divs}
        # random twists (signs and phases) on both channels -> genuinely complex data
        da, db = {}, {}
        for d in divs:
            e, t = rng.choice((1, -1)), rng.randrange(d)
            e2, t2 = rng.choice((1, -1)), rng.randrange(d)
            da[d] = [c * e * xs[d] for c in pmod(Xpow(t, q), list(cyclo(d)))]
            db[d] = [c * e2 * (m - xs[d]) for c in pmod(Xpow(t2, q), list(cyclo(d)))]
        ga, gb = realize(da, q), realize(db, q)
        if ga is None or gb is None: continue
        A, B = sum(ga), sum(gb); ok = False
        for target in (m, -m):
            if (A - B - target) % q == 0:
                gb = [c + (A - B - target) // q for c in gb]; ok = True; break
        if not ok: continue
        if is_norm_flat(ga, gb, q) != m * m: continue
        st["built"] += 1
        if any(ga[k] != ga[(-k) % q] for k in range(q)): st["nonsymmetric_channels"] += 1
        if math.gcd(m, q) == 1:
            st["coprime"] += 1; st["coprime_ok"] += theorem_criterion(xs, q)
        else:
            st["noncoprime"] += 1; st["noncoprime_fail"] += (not theorem_criterion(xs, q))
    # (ii) => (iii): random families satisfying the criterion, explicit gamma_j = (T_j - T_0)/q
    for trial in range(400):
        m = rng.choice([k for k in range(1, 9) if math.gcd(k, q) == 1])
        xs = {d: rng.randint(0, m) for d in divs}
        if not theorem_criterion(xs, q): continue
        t = T(xs, q); g = [(tj - t[0]) // q for tj in t]
        st["constructive_tested"] += 1
        good = (is_norm_flat(g, vadd(g, delta(0, q, -m)), q) == m * m and
                all(pmod(g, list(cyclo(d))) == ptrim([xs[d]]) for d in divs))
        st["constructive_ok"] += good
    res[q] = st
out["random"] = res
# tower consequence: at q = p^k, gcd(m,p)=1, generator family (x,1,...,1) iff x = 1 mod p^(k-1)
tw = {}
for p, k in ((3, 3), (3, 4), (5, 3)):
    q = p ** k; divs = [p ** j for j in range(1, k + 1)]
    agree = tot = 0
    for m in range(1, 60):
        if m % p == 0: continue
        for x in range(0, m + 1):
            xs = {d: 1 for d in divs}; xs[p] = x
            if m < 1: continue
            tot += 1; agree += (theorem_criterion(xs, q) == (x % p ** (k - 1) == 1 % p ** (k - 1)))
    tw[f"p{p}k{k}"] = dict(tested=tot, agree=agree)
out["tower_plus_branch"] = tw
print(json.dumps(out, indent=1)); json.dump(out, open("results_v6.json", "w"), indent=1)
