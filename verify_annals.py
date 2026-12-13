#!/usr/bin/env python3
"""
verify_annals.py -- independent certified verification for
"Flat elements of dihedral group rings: a dyadic parity law,
 its breakdown, and singular spectra" (Annals of Combinatorics version).

Certification policy
--------------------
* Every equality decision is made in exact integer arithmetic.
* Every sign decision is made with RATIONAL interval enclosures:
  pi is enclosed by two 50-digit rationals, cos is enclosed by a
  Taylor polynomial with an explicit Lagrange remainder, and all
  arithmetic on the enclosures is exact (fractions.Fraction).
  No floating-point value and no libm call enters any decision.
* Floating point is used only in the census SIEVE.  The sieve works
  with outward-rounded float bounds that are themselves verified
  against the rational enclosures, so a true solution can never be
  discarded (completeness); everything the sieve keeps is then
  certified exactly (soundness).

Usage:  python3 verify_annals.py [all|census|gen|tower|coprime|examples|matrix]
Writes results_annals.json.  Python >= 3.10, NumPy.
"""
import sys, json, math, itertools, random
from fractions import Fraction as Fr
from functools import lru_cache
import numpy as np

# ------------------------------------------------------------------
# exact polynomial helpers (lists of ints, low degree first)
# ------------------------------------------------------------------
def ptrim(a):
    a = list(a)
    while len(a) > 1 and a[-1] == 0:
        a.pop()
    return a

def pmul(a, b):
    r = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                r[i + j] += x * y
    return r

def pdivmod_monic(a, m):
    a = list(a); dm = len(m) - 1
    q = [0] * max(1, len(a) - dm)
    for i in range(len(a) - 1, dm - 1, -1):
        c = a[i]
        if c:
            q[i - dm] = c
            for j in range(dm + 1):
                a[i - dm + j] -= c * m[j]
    return ptrim(q), ptrim(a[:dm] if dm else [0])

def pmod(a, m):
    return pdivmod_monic(a, m)[1]

@lru_cache(None)
def cyclo(n):
    """n-th cyclotomic polynomial as a tuple (exact)."""
    num = [-1] + [0] * (n - 1) + [1]          # X^n - 1
    for d in range(1, n):
        if n % d == 0:
            qd, r = pdivmod_monic(num, list(cyclo(d)))
            assert r == [0]
            num = qd
    return tuple(num)

def divisors(n):
    return [d for d in range(1, n + 1) if n % d == 0]

def order_of(h, q):
    return q // math.gcd(h, q)

def cyc_conv(a, b, q):
    r = [0] * q
    for i in range(q):
        if a[i]:
            for j in range(q):
                r[(i + j) % q] += a[i] * b[j]
    return r

def autocorr(a, q):            # R(k) = sum_j a_j a_{j+k}
    return [sum(a[j] * a[(j + k) % q] for j in range(q)) for k in range(q)]

def vanishes_at_order(a, d):
    """Exact test: hat(a)(h) = 0 for h of order d  <=>  Phi_d | a(X)."""
    return pmod(a, list(cyclo(d))) == [0]

# ------------------------------------------------------------------
# rigorous rational enclosures of cos(2 pi k / q)
# ------------------------------------------------------------------
PI_LO = Fr("3.14159265358979323846264338327950288419716939937510")
PI_HI = PI_LO + Fr(1, 10**50)
SCALE = 2**110

def _cos_taylor(r):
    """Enclosure [lo, hi] of cos(r) for rational 0 <= r <= 4."""
    s, term, n = Fr(0), Fr(1), 0
    while True:
        s += term if n % 2 == 0 else -term
        n += 1
        term = term * r * r / ((2 * n - 1) * (2 * n))
        if term < Fr(1, 2**130):
            return s - term, s + term   # alternating tail bounded by next term

@lru_cache(None)
def cosI(k, q):
    """Rigorous rational interval containing cos(2*pi*k/q)."""
    k %= q
    kk = min(k, q - k)                 # theta in [0, pi]
    if kk == 0:
        return (Fr(1), Fr(1))
    th_lo = 2 * kk * PI_LO / q
    th_hi = 2 * kk * PI_HI / q
    lo = _cos_taylor(th_hi)[0]          # cos decreasing on [0, pi]
    hi = _cos_taylor(th_lo)[1]
    lo = Fr(math.floor(lo * SCALE), SCALE)
    hi = Fr(math.ceil(hi * SCALE), SCALE)
    return lo, hi

def evalI(P, h, q):
    """Enclosure of sum_k P_k cos(2 pi h k / q) (= hat P(h) for symmetric data)."""
    lo = hi = Fr(0)
    for k, c in enumerate(P):
        if c:
            a, b = cosI(h * k, q)
            if c > 0:
                lo += c * a; hi += c * b
            else:
                lo += c * b; hi += c * a
    return lo, hi

def sign_certified(P, h, q):
    lo, hi = evalI(P, h, q)
    if lo > 0: return 1
    if hi < 0: return -1
    return 0    # undecided (caller decides zero exactly)

# ------------------------------------------------------------------
# certified flatness tests for f = alpha + beta s in Z[D_q]
# ------------------------------------------------------------------
def is_spectrally_flat(al, be, q):
    Ra, Rb, cv = autocorr(al, q), autocorr(be, q), cyc_conv(al, be, q)
    rot = [Ra[k] + Rb[k] for k in range(q)]
    t = 2 * cv[0]
    if any(2 * c != t for c in cv): return None
    if any(rot[k] != t for k in range(1, q)): return None
    c = rot[0] - t
    return c if c != 0 else None

def is_norm_flat(al, be, q, stats=None):
    """Certified norm flatness; returns level c=m^2 or None."""
    A, B = sum(al), sum(be)
    m = abs(A - B)
    if m == 0: return None
    c = m * m
    Ra, Rb = autocorr(al, q), autocorr(be, q)
    P = [-Ra[k] - Rb[k] for k in range(q)]; P[0] += c
    F = cyc_conv(P, P, q); G = cyc_conv(Ra, Rb, q)
    F = [F[k] - 4 * G[k] for k in range(q)]
    if any(x != F[0] for x in F): return None          # identity fails
    for h in range(1, q // 2 + 1):
        d = order_of(h, q)
        if vanishes_at_order(al, d) or vanishes_at_order(be, d):
            continue                                    # uw = 0: branches agree
        s = sign_certified(P, h, q)
        if s == 0:
            raise RuntimeError("undecided sign -- refine enclosure")
        if stats is not None: stats["sign_decisions"] += 1
        if s < 0: return None                           # wrong branch
    return c

# ------------------------------------------------------------------
# census
# ------------------------------------------------------------------
def channel_bounds(v, q):
    """outward-rounded float bounds for |hat v(h)|, h = 1..D, from rational enclosures."""
    R = autocorr(v, q); D = (q - 1) // 2
    lo_l, hi_l = [], []
    for h in range(1, D + 1):
        lo, hi = evalI(R, h, q)
        lo = max(lo, Fr(0))
        s = math.sqrt(float(lo))
        while Fr(s) ** 2 > lo: s = math.nextafter(s, 0.0)
        S = math.sqrt(float(hi))
        while Fr(S) ** 2 < hi: S = math.nextafter(S, math.inf)
        lo_l.append(s); hi_l.append(S)
    return lo_l, hi_l

def census(q, C):
    vecs = list(itertools.product(range(-C, C + 1), repeat=q))
    n = len(vecs)
    S = np.array([sum(v) for v in vecs], dtype=np.int64)
    LO = np.zeros((n, (q - 1) // 2)); HI = np.zeros_like(LO)
    for i, v in enumerate(vecs):
        LO[i], HI[i] = channel_bounds(v, q)
    TOL = 1e-9   # > float addition error (values < 100, ulp < 2e-14)
    stats = dict(sign_decisions=0)
    res = dict(q=q, C=C, pairs=n * n, NF=0, SF=0, NFminusSF=0,
               viol_NFminusSF=0, viol_SF=0, exotic=0, dich_fail=0,
               sieve_survivors=0, weighing=0, weighing_one_coset=0,
               sds=0, sds_full=0, sds_viol=0, sds_even_zero_entry=0)
    sc = any(pow(2, j, q) == q - 1 for j in range(1, q))
    for i in range(n):
        m = np.abs(S[i] - S)
        ok = (m > 0)
        ok &= np.all(LO[i] + LO <= m[:, None] + TOL, axis=1)
        ok &= np.all(HI[i] + HI >= m[:, None] - TOL, axis=1)
        for j in np.nonzero(ok)[0]:
            res["sieve_survivors"] += 1
            al, be = list(vecs[i]), list(vecs[j])
            c = is_norm_flat(al, be, q, stats)
            if c is None: continue
            res["NF"] += 1
            sf = is_spectrally_flat(al, be, q)
            if sf is not None: assert sf == c
            mm = int(math.isqrt(c)); t = (mm & -mm).bit_length() - 1
            coeffs = al + be
            prim = any(x % 2 for x in coeffs)
            viol = prim and t >= 1 and len({x % (2 ** t) for x in coeffs}) > 1
            Ra = autocorr(al, q)
            exotic = len(set(Ra[1:])) > 1
            if sf is not None:
                res["SF"] += 1
                if viol: res["viol_SF"] += 1
                if len(set(al)) > 1 and len(set(be)) > 1: res["dich_fail"] += 1
                if set(coeffs) <= {-1, 0, 1}:
                    res["sds"] += 1
                    full = 0 not in coeffs
                    if full: res["sds_full"] += 1
                    if (full and mm % 2) or (sc and not full and mm % 2 == 0):
                        res["sds_viol"] += 1
                    if (not full) and mm % 2 == 0: res["sds_even_zero_entry"] += 1
                    # weighing matrix: ff* = n e  (t = 0)
                    if True:
                        Rr = [autocorr(al, q)[k] + autocorr(be, q)[k] for k in range(q)]
                        if all(x == 0 for x in Rr[1:]) and all(x == 0 for x in cyc_conv(al, be, q)):
                            res["weighing"] += 1
                            if all(x == 0 for x in al) or all(x == 0 for x in be):
                                res["weighing_one_coset"] += 1
            else:
                res["NFminusSF"] += 1
                if viol: res["viol_NFminusSF"] += 1
            if exotic: res["exotic"] += 1
    res["certified_sign_decisions"] = stats["sign_decisions"]
    return res

# ------------------------------------------------------------------
# generators, distinct spectra (q = 5 exact in Z[sqrt5]; q = 7 exact cubic)
# ------------------------------------------------------------------
def sgn_sqrt5(a, b):          # sign of a + b*sqrt5, exact
    if a >= 0 and b >= 0: return (a > 0 or b > 0) * 1
    if a <= 0 and b <= 0: return -1 if (a < 0 or b < 0) else 0
    d = a * a - 5 * b * b
    return (1 if d > 0 else -1 if d < 0 else 0) * (1 if a > 0 else -1)

def generators_q5(m):
    """x = u + v*theta, theta = zeta5+zeta5^-1 = (-1+sqrt5)/2.  Exact."""
    G = []
    R = 4 * m + 6
    for u in range(-R, R + 1):
        for v in range(-R, R + 1):
            ok = True
            for s in (1, -1):                       # the two embeddings
                a, b = 2 * u - v, s * v             # 2x = a + b sqrt5
                if sgn_sqrt5(a, b) < 0 or sgn_sqrt5(2 * m - a, -b) < 0:
                    ok = False; break
            if ok: G.append((u, v))
    return G

def spectra_q5(m):
    G = generators_q5(m)
    keys = set()
    for u, v in G:
        a, b = 2 * u - v - m, v                     # y = 2x - m = a + b sqrt5
        keys.add((a * a + 5 * b * b, abs(2 * a * b)))   # {y^2, y'^2} as a multiset
    Gs = set(G); seen = set(); orbits = 0; nonfree = 0
    for g in G:
        if g in seen: continue
        orb = set(); stack = [g]
        while stack:
            u, v = stack.pop()
            if (u, v) in orb: continue
            orb.add((u, v))
            stack += [(u - v, -v), (m - u, -v)]     # Galois, channel swap
        assert orb <= Gs
        seen |= orb; orbits += 1
        if len(orb) < 4: nonfree += 1
    return dict(m=m, N=len(G), distinct_spectra=len(keys), orbits=orbits,
                nonfree_orbits=nonfree, asymptotic=round(m * m / math.sqrt(5), 2),
                orbit_asymptotic=round(m * m / (4 * math.sqrt(5)), 2))

# q = 7: basis (1, t1, t2), t_j = zeta^j + zeta^-j, t3 = -1 - t1 - t2
def mul7(x, y):
    a0, a1, a2 = x; b0, b1, b2 = y
    # t1^2 = t2 + 2, t1 t2 = -1 - t2 ... derived: t1*t2 = t1 + t3 = -1 - t2
    # t2^2 = t4 + 2 = t3 + 2 = 1 - t1 - t2
    c = [a0 * b0, a0 * b1 + a1 * b0, a0 * b2 + a2 * b0]
    t11 = a1 * b1; t12 = a1 * b2 + a2 * b1; t22 = a2 * b2
    c[0] += 2 * t11 - t12 + t22
    c[2] += t11 - t12 - t22
    c[1] += -t22
    return tuple(c)

def gal7(x):                                       # t1->t2, t2->t3
    a0, a1, a2 = x
    return (a0 - a2, -a2, a1 - a2)

def charpoly7(x):
    cols = [mul7(x, e) for e in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
    M = [[cols[j][i] for j in range(3)] for i in range(3)]
    tr = M[0][0] + M[1][1] + M[2][2]
    s2 = (M[0][0] * M[1][1] - M[0][1] * M[1][0] + M[0][0] * M[2][2] - M[0][2] * M[2][0]
          + M[1][1] * M[2][2] - M[1][2] * M[2][1])
    det = (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
           - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
           + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]))
    return (tr, s2, det)

def generators_q7(m):
    G = []; R = 2 * m + 3
    for a0 in range(-3 * R, 3 * R + 1):
        for a1 in range(-R, R + 1):
            for a2 in range(-R, R + 1):
                x = (a0, a1, a2); ok = True
                if a1 == 0 and a2 == 0:
                    ok = 0 <= a0 <= m
                else:
                    for k in range(3):                 # embeddings t_j -> 2cos(2pi jk'/7)
                        P = [0] * 7                    # x as symmetric vector in Z^7
                        y = x
                        for _ in range(k): y = gal7(y)
                        P[0] = y[0]; P[1] = P[6] = y[1]; P[2] = P[5] = y[2]
                        lo, hi = evalI(P, 1, 7)        # value = y at zeta
                        if hi < 0 or lo > m: ok = False; break
                        if not (lo > 0 and hi < m):    # irrational value: never exactly 0 or m
                            raise RuntimeError("undecided")
                if ok: G.append(x)
    return G

def spectra_q7(m):
    G = generators_q7(m)
    keys = set()
    for x in G:
        y = (2 * x[0] - m, 2 * x[1], 2 * x[2])
        keys.add(charpoly7(mul7(y, y)))
    Gs = set(G); seen = set(); orbits = 0
    for g in G:
        if g in seen: continue
        orb = set(); st = [g]
        while st:
            x = st.pop()
            if x in orb: continue
            orb.add(x); st += [gal7(x), (m - x[0], -x[1], -x[2])]
        assert orb <= Gs
        seen |= orb; orbits += 1
    return dict(m=m, N=len(G), distinct_spectra=len(keys), orbits=orbits,
                asymptotic=round(m ** 3 / 7, 2))

# ------------------------------------------------------------------
# integral realization criterion via rational CRT idempotents
# ------------------------------------------------------------------
def ramanujan(d, n):
    g = math.gcd(n, d)
    def mu(k):
        r, p = 1, 2
        while p * p <= k:
            if k % p == 0:
                k //= p
                if k % p == 0: return 0
                r = -r
            p += 1
        return -r if k > 1 else r
    def phi(k):
        return sum(1 for i in range(1, k + 1) if math.gcd(i, k) == 1)
    return mu(d // g) * phi(d) // phi(d // g)

@lru_cache(None)
def idem(q, d):
    """q * e_d as an integer vector (e_d = CRT idempotent of Phi_d)."""
    return tuple(ramanujan(d, j) for j in range(q))

def realize(data, q):
    """data: {d: poly (list) representing the value family mod Phi_d}, d>1.
    Returns integer gamma (trivial value chosen) or None.  Exact."""
    acc = np.zeros(q, dtype=object)
    for d, a in data.items():
        e = idem(q, d)
        for i, c in enumerate(a):
            if c:
                acc += np.array([c * e[(j - i) % q] for j in range(q)], dtype=object)
    r = [int(x) % q for x in acc]
    if len(set(r)) != 1: return None
    shift = (-r[0]) % q                # choose trivial value so everything is integral
    return [ (int(x) + shift) // q for x in acc ]

def check_values(gamma, data, q):
    for d, a in data.items():
        if pmod([x for x in gamma], list(cyclo(d))) != ptrim(pmod(a, list(cyclo(d)))):
            return False
    return True

def Xpow(s, q):
    p = [0] * q; p[s % q] = 1; return p

# ------------------------------------------------------------------
# tower theorem
# ------------------------------------------------------------------
def tower_construct(p, k, x):
    """gamma = eps*delta_0 + pullback((x-eps)/p^(k-1)); valid iff x = eps mod p^(k-1)."""
    q = p ** k; P = p ** (k - 1)
    for eps in (1, -1):
        if (x - eps) % P == 0:
            w = (x - eps) // P
            g = [0] * q
            for j in range(q):
                if j % p == 0: g[j] += w      # pullback of w*delta_0 from Z_p
            g[0] += eps
            return eps, g
    return None, None

def tower_profile_ok(g, p, k, x):
    q = p ** k
    for j in range(2, k + 1):
        r = pmod(g, list(cyclo(p ** j)))
        if r not in ([1], [-1]): return False
    return pmod(g, list(cyclo(p))) == [x]

def tower_search_27(x):
    """sign-twist search at q=27 for the modulus profile (x,1,1); valid
    (complete) when x has principal fibre in Z[zeta_3]."""
    q = 27; found = []
    for e3, s3, e9, s9, e27, s27 in itertools.product((1, -1), range(3), (1, -1), range(9),
                                                       (1, -1), range(27)):
        data = {3: [c * e3 * x for c in pmod(Xpow(s3, q), list(cyclo(3)))],
                9: [c * e9 for c in pmod(Xpow(s9, q), list(cyclo(9)))],
                27: [c * e27 for c in pmod(Xpow(s27, q), list(cyclo(27)))]}
        g = realize(data, q)
        if g is not None:
            found.append((e3, s3, e9, s9, e27, s27)); break
    return len(found) > 0

def principal_fibre_Z3(x):
    """x>0 integer has principal fibre in Z[zeta_3] iff no prime = 1 mod 3 divides x."""
    k, p = x, 2
    while p * p <= k:
        if k % p == 0:
            if p % 3 == 1: return False
            while k % p == 0: k //= p
        p += 1
    return not (k > 1 and k % 3 == 1)

# ------------------------------------------------------------------
# coprime two-layer criterion (unsigned vs signed)
# ------------------------------------------------------------------
def sym_poly(coeffs, q):
    p = [0] * q
    p[0] += coeffs[0]
    for k, c in enumerate(coeffs[1:], start=1):
        p[k % q] += c; p[(-k) % q] += c
    return p

def compose_pow(a, e, q):       # a(X^e) mod X^q - 1
    r = [0] * q
    for i, c in enumerate(a): r[(i * e) % q] += c
    return r

def cong_mod(a, b, p, d):        # a == b mod (p, Phi_d)
    r = pmod([x - y for x, y in itertools.zip_longest(a, b, fillvalue=0)], list(cyclo(d)))
    return all(c % p == 0 for c in r)

def _qpow(base, e, q):
    r = [1]
    for _ in range(e): r = pmod(pmul(r, base), list(cyclo(q)))
    return r

def unsigned_holds(xpi, xq, pj, q):
    A = compose_pow(xpi, pj, q)
    B = _qpow(xq, pj, q)
    A2 = pmod(pmul(A, A), list(cyclo(q))); B2 = pmod(pmul(B, B), list(cyclo(q)))
    return cong_mod(A2, B2, pj, q)

def hypothesis(pi, pj):          # <pj, -1> = (Z/pi)^*
    H = {1}; frontier = [1]
    while frontier:
        x = frontier.pop()
        for g in (pj % pi, pi - 1):
            y = x * g % pi
            if y not in H: H.add(y); frontier.append(y)
    return len(H) == pi - 1

def coprime_experiment(q, p1, p2, trials, seed=1, force_random=()):
    """Random real data (x_p1, x_p2, x_q).  On a side where the hypothesis
    holds (and not forced random) data are drawn as +-E + p_j*(random) half
    of the time and uniformly small otherwise; on other sides uniformly small.
    Records: unsigned congruences vs. realizability up to layer signs."""
    rng = random.Random(seed)
    hyp = {p1: hypothesis(p1, p2), p2: hypothesis(p2, p1)}
    st = dict(q=q, hyp_p1=hyp[p1], hyp_p2=hyp[p2], trials=trials, unsigned=0,
              unsigned_both_random=0, realizable=0, unsigned_not_realizable=0,
              realizable_not_unsigned=0, example=None)
    for _ in range(trials):
        g0 = sym_poly([rng.randint(-3, 3) for _ in range(q // 2 + 1)], q)
        xq = pmod(g0, list(cyclo(q)))
        xs, mode = {}, {}
        for pi, pj in ((p1, p2), (p2, p1)):
            if hyp[pi] and pi not in force_random and rng.random() < 0.5:
                E = pmod(g0, list(cyclo(pi))); e = rng.choice((1, -1))
                R = pmod(sym_poly([rng.randint(-2, 2) for _ in range(pi // 2 + 1)], q), list(cyclo(pi)))
                xs[pi] = ptrim([e * a + pj * b for a, b in itertools.zip_longest(E, R, fillvalue=0)])
                mode[pi] = "biased"
            else:
                xs[pi] = pmod(sym_poly([rng.randint(-4, 4) for _ in range(pi // 2 + 1)], q), list(cyclo(pi)))
                mode[pi] = "random"
        u = unsigned_holds(xs[p1], xq, p2, q) and unsigned_holds(xs[p2], xq, p1, q)
        real = False
        for e1, e2 in itertools.product((1, -1), repeat=2):
            data = {q: xq, p1: [e1 * c for c in xs[p1]], p2: [e2 * c for c in xs[p2]]}
            g = realize(data, q)
            if g is not None:
                assert check_values(g, data, q); real = True; break
        st["unsigned"] += u; st["realizable"] += real
        if u and mode[p1] == mode[p2] == "random": st["unsigned_both_random"] += 1
        if u and not real:
            st["unsigned_not_realizable"] += 1
            if st["example"] is None:
                st["example"] = dict(x_q=xq, x_p1=xs[p1], x_p2=xs[p2])
        if real and not u: st["realizable_not_unsigned"] += 1
    return st

# ------------------------------------------------------------------
# examples and group matrices
# ------------------------------------------------------------------
def delta(j, q, c=1):
    v = [0] * q; v[j % q] = c; return v

def vadd(*vs):
    return [sum(t) for t in zip(*vs)]

def examples():
    out = {}
    def rec(name, al, be, q, want_level, want_sf):
        c = is_norm_flat(al, be, q); s = is_spectrally_flat(al, be, q)
        ok = (c == want_level) and ((s is not None) == want_sf)
        out[name] = dict(q=q, level=c, spectrally_flat=s is not None, ok=ok)
        assert ok, (name, c, s)
    rec("q9_dichotomy_fails", [1,0,0,-2,0,0,1,0,0], [1,0,0,1,0,0,1,0,0], 9, 9, True)
    rec("q7_sharpness", vadd(delta(0,7,2), delta(1,7), delta(2,7), delta(4,7)), [1]*7, 7, 4, True)
    rec("q3_attained_4", [3,1,1], [1,1,1], 3, 4, True)
    rec("q3_attained_36", [5,-1,-1], [-1,-1,-1], 3, 36, True)
    for q in range(3, 17, 2):
        rec(f"fullsupport_sds_q{q}", vadd([1]*q, delta(0,q,-2)), [1]*q, q, 4, True)
        rec(f"e_minus_s_q{q}", delta(0,q), delta(0,q,-1), q, 4, False)
        if q >= 5:
            g = vadd(delta(0,q,2), delta(1,q), delta(-1,q))
            rec(f"universal_exotic_q{q}", g, vadd(g, delta(0,q,-4)), q, 16, False)
    rec("golden_q5", [2,2,1,0,1], [2,1,-1,1,-2], 5, 25, False)
    rec("exotic_even_q5", [-2,-2,-1,1,-1], [-2,1,-1,1,2], 5, 36, False)
    rec("phase_twisted_q9", vadd(delta(4,9), delta(7,9)), vadd(delta(0,9), delta(3,9,-1), delta(6,9,-1)), 9, 9, False)
    a15 = [0]*15
    for j in (3,6,9,12): a15[j] = -1
    rec("coprime_q15", a15, vadd([-x for x in a15], delta(0,15,-3)), 15, 25, False)
    eps, g = tower_construct(3, 3, 10)
    rec("tower_10_1_1_q27", g, vadd(g, delta(0,27,-10)), 27, 100, False)
    return out

def int_det(M):
    """exact determinant by fraction-free Bareiss."""
    M = [row[:] for row in M]; n = len(M); sign = 1; prev = 1
    for k in range(n - 1):
        if M[k][k] == 0:
            sw = next((i for i in range(k + 1, n) if M[i][k] != 0), None)
            if sw is None: return 0
            M[k], M[sw] = M[sw], M[k]; sign = -sign
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                M[i][j] = (M[i][j] * M[k][k] - M[i][k] * M[k][j]) // prev
        prev = M[k][k]
    return sign * M[n - 1][n - 1]

def group_matrix(al, be, q):
    els = [(j, 0) for j in range(q)] + [(j, 1) for j in range(q)]
    idx = {e: i for i, e in enumerate(els)}
    def mul(a, b):                 # (r^i s^e)(r^j s^f) = r^{i + (-1)^e j} s^{e+f}
        i, e = a; j, f = b
        return ((i + (j if e == 0 else -j)) % q, (e + f) % 2)
    def inv(a):
        i, e = a
        return ((-i) % q, 0) if e == 0 else (i, 1)
    coef = {(j, 0): al[j] for j in range(q)}; coef.update({(j, 1): be[j] for j in range(q)})
    n = 2 * q
    return [[coef[mul(els[k], inv(els[h]))] for h in range(n)] for k in range(n)]

def matrix_checks():
    out = {}
    # golden element at q=5: predicted det = (A^2-B^2) m^{q-1} N(2x-m)^2 = 35*625*1
    al, be = [2,2,1,0,1], [2,1,-1,1,-2]
    M = group_matrix(al, be, 5)
    d = int_det(M)
    out["golden_det"] = dict(exact=d, predicted=35 * 5**4 * 1, ok=(d == 35 * 625))
    sv = np.linalg.svd(np.array(M, dtype=float), compute_uv=False)
    phi = (1 + 5 ** 0.5) / 2
    pred = sorted([7.0, 5.0] + [5.0] * 4 + [phi**3] * 2 + [phi**-3] * 2, reverse=True)
    out["golden_singular_values_max_err"] = float(np.max(np.abs(np.sort(sv)[::-1] - pred)))
    # e - s: singular
    for q in (3, 5, 7):
        M = group_matrix(delta(0, q), delta(0, q, -1), q)
        out[f"e_minus_s_det_q{q}"] = int_det(M)
    # universal exotic family at q=7: det = (A^2-B^2) m^{q-1} N(2x-m)^2, x=2+t1, m=4
    q = 7; g = vadd(delta(0,q,2), delta(1,q), delta(-1,q)); be = vadd(g, delta(0,q,-4))
    M = group_matrix(g, be, q); d = int_det(M)
    y = (0, 2, 0)                                  # 2x - m = 2 t1
    Nm = charpoly7(y)[2]                           # norm = det of multiplication
    A, B = sum(g), sum(be)
    out["exotic_q7_det"] = dict(exact=d, predicted=(A*A - B*B) * 4**6 * Nm**2,
                                ok=(d == (A*A - B*B) * 4**6 * Nm**2))
    # random norm-flat elements via universal construction at q=5,7: det formula
    rng = random.Random(7); okc = 0; tot = 0
    for q in (5, 7):
        for _ in range(20):
            m = rng.randint(1, 6)
            G = generators_q5(m) if q == 5 else generators_q7(m)
            x = rng.choice(G)
            if q == 5:
                u, v = x; gam = vadd(delta(0, 5, u), delta(1, 5, v), delta(-1, 5, v))
            else:
                gam = vadd(delta(0, 7, x[0]), delta(1, 7, x[1]), delta(-1, 7, x[1]),
                           delta(2, 7, x[2]), delta(-2, 7, x[2]))
            be = vadd(gam, delta(0, q, -m))
            assert is_norm_flat(gam, be, q) == m * m
            d = int_det(group_matrix(gam, be, q))
            if q == 5:
                u, v = x; a, b = 2*u - v - m, v                  # 2x-m = a + b sqrt5
                N = a * a - 5 * b * b
            else:
                N = charpoly7((2*x[0] - m, 2*x[1], 2*x[2]))[2]
            A, B = sum(gam), sum(be)
            tot += 1; okc += (d == (A*A - B*B) * m**(q - 1) * N**2)
    out["det_formula_random"] = dict(tested=tot, agree=okc)
    return out

# ------------------------------------------------------------------
def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    R = {}
    if what in ("all", "examples"):
        R["examples"] = examples(); print("examples ok:", all(v["ok"] for v in R["examples"].values()))
    if what in ("all", "matrix"):
        R["matrix"] = matrix_checks(); print(R["matrix"])
    if what in ("all", "gen"):
        R["q5_spectra"] = [spectra_q5(m) for m in range(1, 21)]
        R["q7_spectra"] = [spectra_q7(m) for m in range(1, 7)]
        for r in R["q5_spectra"] + R["q7_spectra"]: print(r)
    if what in ("all", "tower"):
        T = {}
        for p, k, xs in ((3, 3, range(1, 60)), (3, 4, range(1, 90)), (5, 3, range(1, 80)), (7, 3, range(1, 100))):
            good = []
            for x in xs:
                eps, g = tower_construct(p, k, x)
                if g is not None:
                    assert tower_profile_ok(g, p, k, x); good.append(x)
            T[f"p{p}_k{k}"] = good
        srch = {}
        for x in range(1, 31):
            if principal_fibre_Z3(x):
                srch[x] = tower_search_27(x)
        T["q27_search_principal"] = srch
        T["q27_search_agrees"] = all(v == (x % 9 in (1, 8)) for x, v in srch.items())
        R["tower"] = T; print(T)
    if what in ("all", "coprime"):
        R["coprime"] = [coprime_experiment(15, 3, 5, 1500), coprime_experiment(21, 3, 7, 800),
                        coprime_experiment(35, 5, 7, 400), coprime_experiment(55, 5, 11, 1500, seed=3),
                        coprime_experiment(39, 3, 13, 3000, seed=5)]
        # explicit CRT counterexample at q = 55 (Theorem: converse direction)
        q = 55
        x5 = pmod(sym_poly([3, 6], q), list(cyclo(5)))        # 3 + 6(z5 + z5^-1)
        x11 = [1]; xq = [1]
        uns = unsigned_holds(x5, xq, 11, q) and unsigned_holds(x11, xq, 5, q)
        reals = [realize({q: xq, 5: [e1 * c for c in x5], 11: [e2 * x11[0]]}, q) is not None
                 for e1, e2 in itertools.product((1, -1), repeat=2)]
        R["coprime_crt_q55"] = dict(unsigned=uns, any_sign_realizable=any(reals))
        print(R["coprime_crt_q55"])
        for r in R["coprime"]: print(r)
    if what in ("all", "census"):
        R["census"] = [census(3, 3), census(5, 2), census(7, 1)]
        for r in R["census"]: print(r)
    with open("results_annals.json" if what == "all" else f"results_annals_{what}.json", "w") as fh:
        json.dump(R, fh, indent=1, default=str)

if __name__ == "__main__":
    main()
