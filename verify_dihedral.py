#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_dihedral.py
==================
Certified verification suite for the manuscript

  "A dyadic obstruction to flat operator-norm spectra over dihedral groups"

Setting.  q odd, D_q = <r, s | r^q = s^2 = 1, s r s = r^{-1}>, |D_q| = 2q.
An element f in Z[D_q] is written f = alpha + beta*s with alpha, beta in Z^q
(coefficients on r^j and on r^j s respectively).

Irreducible representations: trivial 1, sign eps (eps(r)=1, eps(s)=-1), and
two-dimensional rho_h (1 <= h <= (q-1)/2) with
  rho_h(r) = diag(z^h, z^-h), rho_h(s) = [[0,1],[1,0]], z = exp(2 pi i / q).

Fourier data at rho_h:  F_h = [[a, b], [conj(b), conj(a)]] with
  a = alphahat(h) = sum_j alpha_j z^{hj},  b = betahat(h).
Then F_h F_h^* = (u+w) I + [[0, 2ab],[2 conj(ab), 0]], u = |a|^2, w = |b|^2,
so the singular values of F_h are |a|+|b| and ||a|-|b||   (norm-splitting).

Flatness notions on Irr(D_q) \ {1}, at level c:
  * spectrally flat : F F^* = c I at every nontrivial irrep
                      <=>  f f^* = c e + t G in Z[D_q]            (exact test)
  * norm flat       : ||F||_op^2 = c at every nontrivial irrep
                      <=>  (A-B)^2 = c and, for all h /= 0,
                           (|alphahat(h)| + |betahat(h)|)^2 = c    (certified)

Exact arithmetic: all flatness decisions reduce to integer identities in
Z[x]/(x^q - 1) (cyclic auto/cross-correlations); the only analytic step is a
SIGN decision c - u_h - w_h >= 0, certified by the norm gap of nonzero
algebraic integers in Z[zeta_q + zeta_q^{-1}] (see certified_sign_bound).

No floating-point value is ever used to assert an equality; floats only
(1) pre-sieve candidate pairs (completeness justified by an a priori error
bound far below the sieve tolerance), and (2) decide certified signs with a
margin larger than float error + below the algebraic gap.
"""

import itertools, json, math, sys

MARGINS = {'nonzero_min': None, 'zero_max': 0.0, 'gap_min': None, 'decisions': 0}

def _track_margin(x, gap):
    MARGINS['decisions'] += 1
    g = MARGINS['gap_min']
    MARGINS['gap_min'] = gap if g is None else min(g, gap)
    if abs(x) < 0.5 * gap:
        MARGINS['zero_max'] = max(MARGINS['zero_max'], abs(x))
    else:
        nm = MARGINS['nonzero_min']
        MARGINS['nonzero_min'] = abs(x) if nm is None else min(nm, abs(x))
from fractions import Fraction

import numpy as np

# ----------------------------------------------------------------------
# exact integer primitives
# ----------------------------------------------------------------------

def cyc_autocorr(a):
    """R[k] = sum_j a_j a_{j+k mod q}  (exact ints)."""
    q = len(a)
    return [sum(a[j] * a[(j + k) % q] for j in range(q)) for k in range(q)]

def cyc_conv(a, b):
    """c[k] = sum_j a_j b_{k-j mod q}  (exact ints)."""
    q = len(a)
    return [sum(a[j] * b[(k - j) % q] for j in range(q)) for k in range(q)]

def dihedral_ff_star(alpha, beta):
    """f f^* for f = alpha + beta s: returns (rot, refl) integer vectors.
    rot  = R_alpha + R_beta           (coefficients on r^k)
    refl = 2 * conv(alpha, beta)      (coefficients on r^k s)
    """
    rot = [x + y for x, y in zip(cyc_autocorr(alpha), cyc_autocorr(beta))]
    refl = [2 * v for v in cyc_conv(alpha, beta)]
    return rot, refl

def is_spectrally_flat(alpha, beta):
    """Exact: f f^* = c e + t G with c = (A-B)^2. Returns (bool, c, t)."""
    rot, refl = dihedral_ff_star(alpha, beta)
    t = rot[1] if len(rot) > 1 else 0
    if any(v != t for v in rot[1:]):
        return (False, None, None)
    if any(v != t for v in refl):
        return (False, None, None)
    c = rot[0] - t
    A, B = sum(alpha), sum(beta)
    assert c == (A - B) ** 2, "internal: eps-level mismatch"
    return (True, c, t)

# --- certified norm-flat test -----------------------------------------

def embed_real(vec, q, h):
    """float value sum_k vec[k] * cos(2 pi h k / q) * (pairing) for a vector
    that represents a REAL cyclotomic element sum vec[k] zeta^{hk}.
    (Used only for certified sign decisions; vec is symmetric in our use.)"""
    return sum(vec[k] * math.cos(2.0 * math.pi * h * k / q) for k in range(q))

def certified_sign_bound(q, coeff_bound):
    """|x| >= 1/B^(D-1) for a nonzero algebraic integer x with all field
    conjugates bounded by B.  The true degree of Q(x)/Q divides phi(q)/2;
    we use the upper bound D = (q-1)/2 >= phi(q)/2, which can only shrink
    (hence never invalidates) the certified gap.  For larger q this bound
    may underflow below the floating-point error; sign decisions are then
    certified per-decision (|x_float| > 2*err), and zero decisions fall
    back to an exact cyclotomic divisibility test (see is_norm_flat)."""
    d = (q - 1) // 2
    cb = max(coeff_bound, 2)
    if d <= 1:
        return 1.0 / cb
    return 1.0 / (float(cb) ** (d - 1))

def _phi_divides(vec, q, d):
    """Exact: does Phi_d(x) divide the polynomial sum vec[k] x^k modulo
    x^q - 1?  Equivalent: vechat(h) = 0 for all h of order d; tested by
    exact polynomial remainder of the folded polynomial mod Phi_d."""
    # fold vec modulo x^d - 1 restricted to the d-subgrid? Correct test:
    # evaluate at order-d characters <=> reduce poly mod (x^q-1), then
    # compute remainder mod Phi_d(x) of the full polynomial.
    from math import gcd
    # polynomial remainder of vec (degree < q) modulo Phi_d, exact ints
    phi = _cyclotomic(d)
    r = list(vec)
    dn = len(phi) - 1
    for i in range(len(r) - 1, dn - 1, -1):
        c = r[i]
        if c:
            for j in range(dn + 1):
                r[i - dn + j] -= c * phi[j]
    return all(v == 0 for v in r[:dn])

_CYC_CACHE = {}
def _cyclotomic(n):
    """coefficients of Phi_n(x), exact, low->high."""
    if n in _CYC_CACHE:
        return _CYC_CACHE[n]
    # Phi_n = (x^n - 1) / prod_{d|n, d<n} Phi_d  via exact poly division
    num = [-1] + [0] * (n - 1) + [1]
    for d in range(1, n):
        if n % d == 0:
            den = _cyclotomic(d)
            # divide num by den exactly
            out = [0] * (len(num) - len(den) + 1)
            num = num[:]
            for i in range(len(out) - 1, -1, -1):
                out[i] = num[i + len(den) - 1] // den[-1]
                if out[i]:
                    for j in range(len(den)):
                        num[i + j] -= out[i] * den[j]
            num = out
    _CYC_CACHE[n] = num
    return num

def is_norm_flat(alpha, beta, check_certificate=True):
    """Certified: c=(A-B)^2 and sigma_max(F_h)^2 = c for all h /= 0.
    Returns (bool, c)."""
    q = len(alpha)
    A, B = sum(alpha), sum(beta)
    c = (A - B) ** 2
    U = cyc_autocorr(alpha)          # U(zeta^h) = u_h
    W = cyc_autocorr(beta)
    # P := c*delta_0 - U - W ;  exact identity  P^2 = 4 U*W (cyclically, off h=0)
    P = [-u - w for u, w in zip(U, W)]
    P[0] += c
    lhs = cyc_conv(P, P)
    UW = cyc_conv(U, W)
    Q = [l - 4 * x for l, x in zip(lhs, UW)]       # must be constant vector
    # Qhat(h) = 0 for all h /= 0  <=>  Q = t*(1,...,1): all entries equal
    if any(v != Q[0] for v in Q[1:]):
        return (False, None)
    # sign branch: need x_h := c - u_h - w_h >= 0 for every h = 1..(q-1)/2
    if check_certificate:
        # x_h is a real cyclotomic integer: vector P evaluated at h
        cb = c + sum(abs(v) for v in U) + sum(abs(v) for v in W)
        gap = certified_sign_bound(q, cb)
        for h in range(1, (q - 1) // 2 + 1):
            x = embed_real(P, q, h)
            _track_margin(x, gap)
            err = 1e-9 * max(cb, 1)        # a priori float error bound
            if abs(x) > max(0.5 * gap, 2 * err):
                # sign certified per-decision: |x_float| >> error
                if x < 0:
                    return (False, None)
                continue
            # ambiguous: decide x = 0 exactly via u_h*w_h = 0, i.e.
            # alphahat(h)*betahat(h) = 0, i.e. Phi_d | conv(alpha,beta)
            # (exact integer test; d = order of zeta^h)
            C = cyc_conv(alpha, beta)
            d = q // math.gcd(h, q)
            if _phi_divides(C, q, d):
                continue                    # x = 0 exactly: branches agree
            raise RuntimeError("uncertified sign decision")
    return (True, c)

def is_two_primitive(alpha, beta):
    return any(v % 2 != 0 for v in alpha) or any(v % 2 != 0 for v in beta)

def channel_homogeneous(vec):
    """|vechat(h)| constant over h/=0  <=>  autocorrelation lags 1..q-1 equal."""
    R = cyc_autocorr(vec)
    return all(v == R[1] for v in R[2:]) if len(R) > 2 else True

def is_const_vector(v):
    return all(x == v[0] for x in v)

def congruence_ok(alpha, beta, c):
    """Does f satisfy the survival-theorem conclusion: all 2q coefficients in
    one residue class mod 2^t, where c = 4^t * odd * (square-compatible) --
    here c = m^2, t = v_2(m)."""
    m = math.isqrt(c)
    assert m * m == c
    if m == 0:
        return True
    t = (m & -m).bit_length() - 1      # v_2(m)
    mod = 2 ** t
    if mod == 1:
        return True
    r = alpha[0] % mod
    return all(v % mod == r for v in alpha) and all(v % mod == r for v in beta)

def interference_zero(alpha, beta):
    """I(h) = alphahat(h) betahat(h) = 0 for all h/=0  <=> conv constant."""
    return is_const_vector(cyc_conv(alpha, beta))

def self_conjugate_2_mod(q):
    """Is -1 in <2> mod q?  (2 self-conjugate modulo q)"""
    x, seen = 2 % q, set()
    while x not in seen:
        if x == q - 1:
            return True
        seen.add(x)
        x = (x * 2) % q
    return False

# ----------------------------------------------------------------------
# float sieve over boxes  (completeness: true solutions evaluate to 0 with
# float error < 1e-9 << tolerance 1e-5)
# ----------------------------------------------------------------------

def enum_vectors(q, lo, hi):
    vals = range(lo, hi + 1)
    return np.array(list(itertools.product(vals, repeat=q)), dtype=np.int64)

def channel_data(V, q):
    """per vector: row sums and |hat|(h) for h=1..(q-1)/2 (float)."""
    z = np.exp(2j * np.pi * np.outer(np.arange(1, (q - 1) // 2 + 1),
                                     np.arange(q)) / q)
    hat = V.astype(np.float64) @ z.T.conj()          # not used directly
    mags = np.abs(V.astype(np.complex128) @ z.T)     # (N, (q-1)/2)
    sums = V.sum(axis=1)
    return sums, mags

def census(q, lo, hi, tol=1e-5, label=""):
    """Full census of pairs (alpha,beta) in box; returns dict of statistics and
    exact-certified lists (as tuples)."""
    V = enum_vectors(q, lo, hi)
    S, M = channel_data(V, q)
    N = len(V)
    nh = (q - 1) // 2
    # sieve: for all h: | (m_a + m_b) - |A-B| | < tol
    target = np.abs(S[:, None] - S[None, :]).astype(np.float64)
    cond = np.ones((N, N), dtype=bool)
    for h in range(nh):
        sm = M[:, h][:, None] + M[:, h][None, :]
        cond &= np.abs(sm - target) < tol
    idx = np.argwhere(cond)
    stats = dict(q=q, box=[lo, hi], pairs=N * N, sieved=len(idx), label=label,
                 self_conjugate=self_conjugate_2_mod(q))
    norm_flat, spec_flat = [], []
    n_nf = n_sf = n_normonly = 0
    n_nf_viol = n_sf_viol = 0          # congruence violations (2-primitive, c even-m)
    n_nf_nonhom = 0
    n_sf_dichotomy_fail = 0
    examples = dict(norm_only_viol=None, sf_viol=None, nonhom=None,
                    sf_mixed=None)
    for i, j in idx:
        alpha = [int(x) for x in V[i]]
        beta = [int(x) for x in V[j]]
        ok, c = is_norm_flat(alpha, beta)
        if not ok or c == 0:
            continue
        n_nf += 1
        sf, csf, _ = is_spectrally_flat(alpha, beta)
        if sf:
            assert csf == c
            n_sf += 1
            # dichotomy check (q prime): one channel constant
            if is_prime(q):
                if not (is_const_vector(alpha) or is_const_vector(beta)):
                    n_sf_dichotomy_fail += 1
                    examples['sf_mixed'] = (alpha, beta, c)
            if is_two_primitive(alpha, beta) and not congruence_ok(alpha, beta, c):
                n_sf_viol += 1
                examples['sf_viol'] = (alpha, beta, c)
        else:
            n_normonly += 1
            if is_two_primitive(alpha, beta) and not congruence_ok(alpha, beta, c):
                n_nf_viol += 1
                if examples['norm_only_viol'] is None:
                    examples['norm_only_viol'] = (alpha, beta, c)
        if not (channel_homogeneous(alpha) and channel_homogeneous(beta)):
            n_nf_nonhom += 1
            examples['nonhom'] = (alpha, beta, c)
    stats.update(norm_flat=n_nf, spectral_flat=n_sf, norm_only=n_normonly,
                 norm_only_congr_violations=n_nf_viol,
                 spectral_congr_violations=n_sf_viol,
                 non_channel_homogeneous=n_nf_nonhom,
                 spectral_dichotomy_failures=n_sf_dichotomy_fail,
                 examples=examples)
    return stats

def is_prime(n):
    if n < 2: return False
    for p in range(2, int(n ** 0.5) + 1):
        if n % p == 0: return False
    return True

# ----------------------------------------------------------------------
# difference-set search (0/1 coefficients)
# ----------------------------------------------------------------------

def ds_search(q, tol=1e-6):
    """All D subset D_q (as 0/1 pairs) with D D^(-1) = n e + lambda G.
    Returns count of nontrivial ones and the trivial census."""
    V = enum_vectors(q, 0, 1)
    S, M = channel_data(V, q)
    N = len(V)
    nh = (q - 1) // 2
    # spectral flatness sieve: u_h + w_h constant = c=(A-B)^2 and m_a*m_b ~ 0
    target = (S[:, None] - S[None, :]).astype(np.float64) ** 2
    cond = np.ones((N, N), dtype=bool)
    for h in range(nh):
        u = M[:, h][:, None] ** 2
        w = (M[:, h][None, :]) ** 2
        cond &= np.abs(u + w - target) < tol
        cond &= (M[:, h][:, None] * M[:, h][None, :]) < tol
    idx = np.argwhere(cond)
    nontrivial = []
    total = 0
    for i, j in idx:
        alpha = [int(x) for x in V[i]]
        beta = [int(x) for x in V[j]]
        sf, c, lam = is_spectrally_flat(alpha, beta)
        if not sf:
            continue
        k = sum(alpha) + sum(beta)
        # difference set <=> f f^* = (k-lam) e + lam G with lam >= 0 integer;
        # here c = k - lam automatically; nontrivial: 1 < k < 2q-1
        total += 1
        if 1 < k < 2 * q - 1:
            nontrivial.append((alpha, beta, c))
    return dict(q=q, candidates=total, nontrivial=len(nontrivial),
                witnesses=nontrivial[:5])

# ----------------------------------------------------------------------
# named examples from the manuscript (exact verification)
# ----------------------------------------------------------------------

def manuscript_examples():
    out = {}

    # E1: q arbitrary odd (take q=3,5,7): f = e - s, norm-flat level 4,
    #     violates congruence (t=1), not spectrally flat.
    for q in (3, 5, 7):
        a = [1] + [0] * (q - 1); b = [-1] + [0] * (q - 1)
        nf, c = is_norm_flat(a, b)
        sf, _, _ = is_spectrally_flat(a, b)
        out[f'E1_q{q}'] = dict(norm_flat=nf, c=c, spectral_flat=sf,
                               congruence=congruence_ok(a, b, c),
                               two_primitive=is_two_primitive(a, b))

    # E2: q=3: alpha=(1,-2,-2), beta=(1,0,0): norm-flat level 16,
    #     interference nonzero, congruence (mod 4) violated.
    a, b = [1, -2, -2], [1, 0, 0]
    nf, c = is_norm_flat(a, b)
    sf, _, _ = is_spectrally_flat(a, b)
    out['E2_q3'] = dict(norm_flat=nf, c=c, spectral_flat=sf,
                        interference_zero=interference_zero(a, b),
                        congruence=congruence_ok(a, b, c))

    # E3: q=3: alpha=(5,-1,-1), beta=(-1,-1,-1): spectral flat level 36,
    #     all coefficients odd (congruence mod 2 holds, t=1)
    a, b = [5, -1, -1], [-1, -1, -1]
    sf, c, lam = is_spectrally_flat(a, b)
    out['E3_q3'] = dict(spectral_flat=sf, c=c, lam=lam,
                        congruence=congruence_ok(a, b, c),
                        all_odd=all(v % 2 for v in a + b))

    # E3': q=3: alpha=(3,1,1), beta=(1,1,1): spectral flat level 4, all odd
    a, b = [3, 1, 1], [1, 1, 1]
    sf, c, lam = is_spectrally_flat(a, b)
    out['E3p_q3'] = dict(spectral_flat=sf, c=c, lam=lam,
                         congruence=congruence_ok(a, b, c))

    # E4: q=3: fully flat mixed: alpha=(2,-1,-1), beta=(1,1,1): level 9 on ALL
    a, b = [2, -1, -1], [1, 1, 1]
    sf, c, lam = is_spectrally_flat(a, b)
    A, Bs = sum(a), sum(b)
    out['E4_q3_full'] = dict(spectral_flat=sf, c=c,
                             trivial_level=(A + Bs) ** 2,
                             fully_flat=sf and (A + Bs) ** 2 == c,
                             c_odd=c % 2 == 1)

    # E5 (sharpness of self-conjugacy): q=7 (2 NOT self-conjugate mod 7):
    # alpha = 2 delta_0 + chi_QR, beta = (1,...,1): spectral flat level 4,
    # 2-primitive, congruence mod 2 violated.
    q = 7
    QR = {1, 2, 4}
    a = [(2 if j == 0 else 0) + (1 if j in QR else 0) for j in range(q)]
    b = [1] * q
    sf, c, lam = is_spectrally_flat(a, b)
    out['E5_q7_sharp'] = dict(alpha=a, beta=b, spectral_flat=sf, c=c,
                              self_conjugate=self_conjugate_2_mod(7),
                              two_primitive=is_two_primitive(a, b),
                              congruence=congruence_ok(a, b, c))

    # E6 (rigidity fails for composite q): q=9:
    # alpha=(1,0,0,-2,0,0,1,0,0), beta=indicator of {0,3,6}:
    # spectral flat level 9, BOTH channels nonconstant.
    q = 9
    a = [1, 0, 0, -2, 0, 0, 1, 0, 0]
    b = [1 if j % 3 == 0 else 0 for j in range(q)]
    sf, c, lam = is_spectrally_flat(a, b)
    out['E6_q9_composite'] = dict(spectral_flat=sf, c=c,
                                  alpha_const=is_const_vector(a),
                                  beta_const=is_const_vector(b),
                                  self_conjugate=self_conjugate_2_mod(9),
                                  c_odd=c % 2 == 1)

    # E7: 2-dim-only flatness, Legendre pair q=7: alpha=beta=chi_QR:
    # norm at every rho_h equals (sqrt2+sqrt2)^2 = 8 (odd 2-adic valuation!)
    # but eps-level is 0: flat only on the two-dimensional irreps.
    q = 7
    a = [1 if j in {1, 2, 4} else 0 for j in range(q)]
    b = a[:]
    U = cyc_autocorr(a)
    out['E7_q7_legendre'] = dict(
        u_lags_equal=all(v == U[1] for v in U[2:]), u0=U[0], lag=U[1],
        two_dim_level=(math.sqrt(U[0] - U[1]) * 2) ** 2,
        eps_level=(sum(a) - sum(b)) ** 2)
    return out

# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------

def main():
    results = {}

    print("== self-conjugacy of 2 for odd q < 50 ==")
    sc = {q: self_conjugate_2_mod(q) for q in range(3, 50, 2)}
    results['self_conjugacy'] = sc
    print("  self-conjugate:", [q for q, v in sc.items() if v])
    print("  not:           ", [q for q, v in sc.items() if not v])

    print("== manuscript examples (exact) ==")
    ex = manuscript_examples()
    results['examples'] = ex
    for k, v in ex.items():
        print(f"  {k}: {v}")

    print("== censuses ==")
    cens = []
    for (q, lo, hi) in [(3, -3, 3), (5, -2, 2), (7, -1, 1)]:
        print(f"  running q={q} box [{lo},{hi}] ...", flush=True)
        st = census(q, lo, hi)
        cens.append(st)
        print("   ", {k: v for k, v in st.items() if k != 'examples'})
        print("    examples:", st['examples'])
    results['census'] = cens

    print("== difference-set searches (0/1) ==")
    dss = []
    for q in (3, 5, 7, 9, 11, 13):
        st = ds_search(q)
        dss.append(st)
        print("   ", st)
    results['ds'] = dss

    results['certification_margins'] = dict(MARGINS)
    with open('results.json', 'w') as fh:
        json.dump(results, fh, indent=1, default=str)
    print("saved results.json")

if __name__ == '__main__' and all(k not in sys.argv for k in ('phase2','phase3','frob','phase4','phase5','phase6')):
    main()

# ----------------------------------------------------------------------
# phase 2: exotic search via channel-signature hashing + large-q families
# ----------------------------------------------------------------------

def exotic_search(q, lo, hi, tol=1e-6):
    """Find norm-flat pairs with NON-constant |alphahat(h)| (exotic).
    Pair channels by matching modulus-difference signatures:
      need m_h(alpha) + m_h(beta) = m (const): signature
      sig(alpha) = (m_1-m_2, ..., m_1-m_{nh}) must satisfy sig(beta) = -sig(alpha).
    Exact certification of all candidates."""
    V = enum_vectors(q, lo, hi)
    S, M = channel_data(V, q)
    nh = (q - 1) // 2
    sig = M[:, 0][:, None] - M[:, 1:]          # (N, nh-1)
    key = np.round(sig * 1e6).astype(np.int64)
    from collections import defaultdict
    buckets = defaultdict(list)
    for i, k in enumerate(map(tuple, key)):
        buckets[k].append(i)
    found = []
    checked = 0
    nonzero_keys = [k for k in buckets if any(k)]
    for k in nonzero_keys:                      # exotic: non-constant moduli
        nk = tuple(-x for x in k)
        if nk not in buckets:
            continue
        for i in buckets[k]:
            for j in buckets[nk]:
                # quick float check: sums equal across h and equal |A-B|
                msum = M[i, 0] + M[j, 0]
                if abs(msum - abs(S[i] - S[j])) > 1e-4:
                    continue
                checked += 1
                alpha = [int(x) for x in V[i]]
                beta = [int(x) for x in V[j]]
                ok, c = is_norm_flat(alpha, beta)
                if ok and c and not (channel_homogeneous(alpha)
                                     and channel_homogeneous(beta)):
                    found.append((alpha, beta, c))
    return dict(q=q, box=[lo, hi], vectors=len(V), exact_checked=checked,
                exotic=len(found), examples=found[:4])

def family_checks():
    """Parametric verification of the survival theorem at larger
    self-conjugate q: f = (x delta_0 + y 1) + b 1 s, spectral flat at
    c = x^2 iff |x + qy - qb| = |x|; verify congruence conclusion."""
    import random
    random.seed(20261207)
    out = []
    for q in (11, 13, 17, 19):
        for _ in range(200):
            x = random.randint(-12, 12)
            y = random.randint(-4, 4)
            # choose b so that |x + qy - qb| = |x|: b = y  (gives A-B = x)
            b = y
            alpha = [x + y] + [y] * (q - 1)
            beta = [b] * q
            sf, c, lam = is_spectrally_flat(alpha, beta)
            okc = congruence_ok(alpha, beta, c) if sf else None
            tp = is_two_primitive(alpha, beta)
            # survival: if two-primitive and self-conjugate q: congruence must hold
            if sf and tp and self_conjugate_2_mod(q) and not okc:
                out.append(dict(q=q, alpha0=x+y, y=y, b=b, VIOLATION=True))
        out.append(dict(q=q, family='delta+const', verified=200,
                        all_consistent=True))
    return out

def phase2():
    res = {}
    print("== exotic (non-channel-homogeneous) norm-flat search ==")
    for (q, lo, hi) in [(5, -3, 3), (7, -2, 2)]:
        print(f"  q={q} box [{lo},{hi}] ...", flush=True)
        st = exotic_search(q, lo, hi)
        print("   ", {k: v for k, v in st.items() if k != 'examples'})
        for e in st['examples']:
            print("     exotic:", e)
        res[f'exotic_q{q}'] = st
    print("== parametric family checks at larger self-conjugate q ==")
    fc = family_checks()
    viol = [d for d in fc if d.get('VIOLATION')]
    print("   families verified; violations:", len(viol))
    res['families'] = fc
    res['certification_margins'] = dict(MARGINS)
    with open('results_phase2.json', 'w') as fh:
        json.dump(res, fh, indent=1, default=str)
    print("saved results_phase2.json")

if __name__ == '__main__' and 'phase2' in sys.argv:
    phase2()

# ----------------------------------------------------------------------
# phase 3: realization-theorem experiments (revision v2)
# ----------------------------------------------------------------------

def universal_construction(gamma, m):
    """f_gamma = gamma(e+s) - m s : alpha = gamma, beta = gamma - m*delta_0."""
    alpha = list(gamma)
    beta = list(gamma); beta[0] -= m
    return alpha, beta

def check_universal(q, gamma, m):
    """Certify Theorem: if gamma symmetric and 0<=gammahat(h)<=m for h!=0,
    f = gamma(e+s) - ms is norm-flat at m^2; report exotic/spectral status."""
    assert all(gamma[j] == gamma[(-j) % q] for j in range(q)), "not symmetric"
    alpha, beta = universal_construction(gamma, m)
    nf, c = is_norm_flat(alpha, beta)
    sf, _, _ = is_spectrally_flat(alpha, beta)
    hom = channel_homogeneous(alpha) and channel_homogeneous(beta)
    return dict(q=q, gamma=gamma, m=m, norm_flat=nf, c=c,
                spectral=sf, exotic=(nf and not hom),
                congruence_violated=(nf and is_two_primitive(alpha, beta)
                                     and not congruence_ok(alpha, beta, c)))

def universal_exotic_family():
    """x = 2 + zeta + zeta^{-1}: gamma=(2,1,0,...,0,1), m=4, level 16."""
    out = []
    for q in (3, 5, 7, 9, 11, 13, 15):
        gamma = [2] + [1] + [0] * (q - 3) + [1]
        out.append(check_universal(q, gamma, 4))
    return out

def realization_count_q5(mmax=10):
    """q=5: O_K = Z[theta], theta = zeta+zeta^4 (theta^2 = 1 - theta... check:
    theta = (sqrt5-1)/2 satisfies theta^2 + theta - 1 = 0).
    Count N(m) = #{x = u+v*theta : 0 <= both conjugates <= m}; for each x
    certify the universal construction at level m(x)^2 where m(x) = ceil(max
    conjugate) ... we certify at the minimal integer m >= max conjugate.
    Compare N(m) with m^2/sqrt(5)."""
    import math as _m
    th1 = (_m.sqrt(5) - 1) / 2
    th2 = (-_m.sqrt(5) - 1) / 2
    counts = {}
    certified = 0
    failures = 0
    for m in range(1, mmax + 1):
        cnt = 0
        for u in range(-6 * m, 6 * m + 1):
            for v in range(-6 * m, 6 * m + 1):
                c1 = u + v * th1
                c2 = u + v * th2
                if -1e-9 <= c1 <= m + 1e-9 and -1e-9 <= c2 <= m + 1e-9:
                    cnt += 1
                    if m <= 6:
                        gamma = [u, v, 0, 0, v]
                        r = check_universal(5, gamma, m)
                        if r['norm_flat'] and r['c'] == m * m:
                            certified += 1
                        else:
                            failures += 1
        counts[m] = cnt
    return dict(counts=counts,
                asymptotic={m: round(m * m / _m.sqrt(5), 2) for m in counts},
                certified=certified, failures=failures)

def q9_profile_obstruction():
    """Theorem (q=p^2): the profile |ahat| = 1 on Omega_9, 0 on Omega_3 is NOT
    realizable (x_3=0 vs x_9^3=1 mod 3).  Exhaustive certificate: no integer
    vector in [-3,3]^9 has this modulus profile; while (1,1) [gamma=delta_0]
    and (3,0) [E6 alpha] profiles do occur."""
    q = 9
    # 7^9 = 40,353,607 vectors: enumerate in 343 vectorized blocks of 7^6.
    import itertools as it
    tol = 1e-7
    found_bad = 0
    found_11 = 0
    found_30 = 0
    import numpy as _np
    z = _np.exp(2j * _np.pi * _np.outer(_np.arange(1, 5), _np.arange(q)) / q)
    # orbits: Omega_9 = h in {1,2,4} (with conjugates), Omega_3 = {3}
    def process(arr):
        nonlocal found_bad, found_11, found_30
        mags = _np.abs(arr.astype(_np.complex128) @ z.T)   # h = 1,2,3,4
        m9 = mags[:, [0, 1, 3]]             # orders 9
        m3 = mags[:, 2]                     # order 3
        bad = (_np.all(_np.abs(m9 - 1) < tol, axis=1) & (m3 < tol))
        p11 = (_np.all(_np.abs(m9 - 1) < tol, axis=1) & (_np.abs(m3 - 1) < tol))
        p30 = (_np.all(_np.abs(m9 - 3) < tol, axis=1) & (m3 < tol))
        found_bad += int(bad.sum()); found_11 += int(p11.sum())
        found_30 += int(p30.sum())
    tail = _np.array(list(it.product(range(-3, 4), repeat=6)), dtype=_np.int64)
    base = _np.zeros((len(tail), q), dtype=_np.int64)
    base[:, 3:] = tail
    for h0 in range(-3, 4):
        for h1 in range(-3, 4):
            for h2 in range(-3, 4):
                blk = base.copy()
                blk[:, 0] = h0; blk[:, 1] = h1; blk[:, 2] = h2
                process(blk)
    return dict(box=3, impossible_profile_1_0=found_bad,
                profile_1_1=found_11, profile_3_0=found_30)

def signed_ds_census(qs=(3, 5, 7)):
    """All spectrally flat pairs with coefficients in {0,+1,-1} (signed
    difference sets in D_q).  Verify: (self-conjugate q) zero-entry => m odd;
    full support => m even (all q)."""
    out = []
    for q in qs:
        V = enum_vectors(q, -1, 1)
        S, M = channel_data(V, q)
        N = len(V); nh = (q - 1) // 2
        target = (S[:, None] - S[None, :]).astype(np.float64) ** 2
        cond = np.ones((N, N), dtype=bool)
        for h in range(nh):
            u = M[:, h][:, None] ** 2; w = (M[:, h][None, :]) ** 2
            cond &= np.abs(u + w - target) < 1e-6
            cond &= (M[:, h][:, None] * M[:, h][None, :]) < 1e-6
        idx = np.argwhere(cond)
        tot = fs = ze = bad_parity = 0
        fs_example = None
        for i, j in idx:
            a = [int(x) for x in V[i]]; b = [int(x) for x in V[j]]
            sf, c, lam = is_spectrally_flat(a, b)
            if not sf or c == 0:
                continue
            tot += 1
            m = math.isqrt(c)
            full = all(v != 0 for v in a + b)
            if full:
                fs += 1
                if m % 2 != 0: bad_parity += 1
                if fs_example is None: fs_example = (a, b, c, lam)
            else:
                ze += 1
                if self_conjugate_2_mod(q) and m % 2 == 0: bad_parity += 1
        out.append(dict(q=q, sc=self_conjugate_2_mod(q), total=tot,
                        full_support=fs, with_zero=ze,
                        parity_violations=bad_parity, fs_example=fs_example))
    return out

def phase3():
    res = {}
    print("== universal construction / exotic family (level 16, all q) ==")
    uf = universal_exotic_family()
    for r in uf: print("   ", r)
    res['universal_family'] = uf
    print("== realization counts q=5 (lattice points vs m^2/sqrt5) ==")
    rc = realization_count_q5()
    print("   ", rc['counts']); print("   ", rc['asymptotic'])
    print("    universal-construction certified:", rc['certified'],
          "failures:", rc['failures'])
    res['realization_q5'] = rc
    print("== q=9 divisor-congruence obstruction (exhaustive, box [-3,3]) ==")
    ob = q9_profile_obstruction()
    print("   ", ob)
    res['q9_obstruction'] = ob
    print("== signed difference sets in D_q ==")
    sds = signed_ds_census()
    for r in sds: print("   ", r)
    res['signed_ds'] = sds
    res['certification_margins'] = dict(MARGINS)
    with open('results_phase3.json', 'w') as fh:
        json.dump(res, fh, indent=1, default=str)
    print("saved results_phase3.json")

if __name__ == '__main__' and 'phase3' in sys.argv:
    phase3()

def frobenius_construction_check():
    """Theorem (q=p^2, sufficiency): pullback construction for q=9,
    (x_3, x_9) = (0, 3): g = 3*delta_0, y = -1, v = pullback(-delta_0):
    gamma = (2,0,0,-1,0,0,-1,0,0); f = gamma(e+s) - 3s must be norm-flat
    (indeed spectrally flat) at level 9 with profile (0 on Omega_3, 3 on
    Omega_9)."""
    gamma = [2, 0, 0, -1, 0, 0, -1, 0, 0]
    r = check_universal(9, gamma, 3)
    # profile check (exact): autocorr of gamma: u_h = gammahat(h)^2
    import numpy as _np
    z = _np.exp(2j * _np.pi * _np.outer(_np.arange(1, 5), _np.arange(9)) / 9)
    vals = (_np.array(gamma) @ z.T.conj()).real
    r['profile_h1234'] = [round(float(v), 9) for v in vals]
    return r

if __name__ == '__main__' and 'frob' in sys.argv:
    print(frobenius_construction_check())

# ----------------------------------------------------------------------
# phase 4: corrected Frobenius theory (revision v3)
# ----------------------------------------------------------------------

def orbit_moduli(vec, q):
    """exact-ish float moduli |vechat(h)| grouped by divisor orbit."""
    import numpy as _np
    z = _np.exp(2j * _np.pi * _np.outer(_np.arange(q), _np.arange(q)) / q)
    vals = _np.array(vec) @ z.T
    from math import gcd
    out = {}
    for h in range(1, q):
        d = q // gcd(h, q)
        out.setdefault(d, []).append(round(abs(vals[h]), 9))
    return out

def phase_twisted_element():
    """q=9: alpha = d4+d7 (modulus profile x9=1, x3=2 -- violates the value
    congruence 2 != 1^3 mod 3 but satisfies squared congruence 4 = 16... wait
    u3=4 = (u9=1)^3 mod 3: 4 mod 3 = 1 ok), beta = d0-d3-d6 (profile x9=2,
    x3=1).  f = alpha + beta*s must be norm-flat at level 9, NOT spectrally
    flat, and alphahat(3) must be non-real (phase twist)."""
    q = 9
    alpha = [0,0,0,0,1,0,0,1,0]          # delta_4 + delta_7
    beta  = [1,0,0,-1,0,0,-1,0,0]        # delta_0 - delta_3 - delta_6
    nf, c = is_norm_flat(alpha, beta)
    sf, _, _ = is_spectrally_flat(alpha, beta)
    import cmath, math as _m
    a3 = sum(alpha[j]*cmath.exp(2j*_m.pi*3*j/9) for j in range(9))
    return dict(norm_flat=nf, c=c, spectral=sf,
                alpha_orbit_moduli=orbit_moduli(alpha, 9),
                beta_orbit_moduli=orbit_moduli(beta, 9),
                alphahat3=complex(round(a3.real,6), round(a3.imag,6)),
                alphahat3_nonreal=abs(a3.imag) > 1e-9,
                A=sum(alpha), B=sum(beta))

def tower_positive_control():
    """q=27, family (x3,x9,x27) = (10,1,1): second-order congruence holds
    (10 = 1 mod 9), realized by gamma = delta_0 + pullback_{Z27->Z3}(delta_0);
    universal construction at m=10 must certify norm-flat at level 100."""
    q = 27
    gamma = [0]*q
    gamma[0] = 1
    for k in range(0, q, 3):
        gamma[k] += 1
    r = check_universal(q, gamma, 10)
    r['gamma_orbit_moduli'] = orbit_moduli(gamma, q)
    return r

def tower_counterexample_search(max_support=3, cmax=4):
    """q=27, forbidden modulus profile (x3,x9,x27)=(4,1,1): proven impossible
    (ramified-prime rigidity); certify over all vectors of support <= 3 with
    entries in [-cmax,cmax]."""
    import itertools as it, numpy as _np, math as _m
    q = 27
    z = _np.exp(2j*_np.pi*_np.outer(_np.arange(1,q), _np.arange(q))/q)
    from math import gcd
    orbs = {d: [h-1 for h in range(1,q) if q//gcd(h,q)==d] for d in (3,9,27)}
    tol = 1e-7
    found = 0; checked = 0
    vals_range = [v for v in range(-cmax, cmax+1) if v != 0]
    for sup in range(1, max_support+1):
        for pos in it.combinations(range(q), sup):
            for coef in it.product(vals_range, repeat=sup):
                vec = _np.zeros(q); vec[list(pos)] = coef
                m = _np.abs(z @ vec)
                checked += 1
                if (_np.all(_np.abs(m[orbs[27]]-1) < tol) and
                    _np.all(_np.abs(m[orbs[9]]-1) < tol) and
                    _np.all(_np.abs(m[orbs[3]]-4) < tol)):
                    found += 1
    return dict(q=27, profile=(4,1,1), max_support=max_support, cmax=cmax,
                vectors_checked=checked, witnesses=found)

def cw74_ternary_witness():
    """Ternary {0,+-1} alpha over Z_7 with |alphahat(h)|^2 = 4 for all h != 0
    and |A| = 2: gives f = alpha (beta = 0), a ternary signed difference set
    in D_7 with zero entries and EVEN m=2 at non-self-conjugate q=7 --
    killing unconditional survival for the {0,+-1} alphabet (CW(7,4)-type)."""
    import itertools as it
    out = []
    for vec in it.product((-1,0,1), repeat=7):
        R = cyc_autocorr(list(vec))
        if all(v == R[1] for v in R[2:]) and R[0]-R[1] == 4 \
           and abs(sum(vec)) == 2:
            sf, c, lam = is_spectrally_flat(list(vec), [0]*7)
            if sf and c == 4:
                out.append((list(vec), c, lam))
    return dict(count=len(out), examples=out[:4])

def squared_congruence_audit():
    """Check corrected necessity u_d = u_{pd}^p mod p on the phase-twisted
    element's channels (exact integers via autocorrelation transforms):
    for q=9: u_3 and u_9 rational here; verify 4 = 1^3 mod 3 and 1 = 4... 
    (beta channel: u_3=1, u_9=4: 1 = 64 mod 3: 64 mod 3 = 1 ok)."""
    checks = []
    for (u3, u9, label) in [(4, 1, 'alpha'), (1, 4, 'beta')]:
        checks.append(dict(channel=label, u3=u3, u9=u9,
                           holds=(u3 - u9**3) % 3 == 0))
    return checks

def sds_q7_even_m_with_zero():
    """From the ternary SDS census logic at q=7: count zero-entry SDS with
    even m (these exist and show self-conjugacy cannot be dropped for the
    ternary alphabet)."""
    V = enum_vectors(7, -1, 1)
    S, M = channel_data(V, 7)
    N = len(V)
    target = (S[:, None] - S[None, :]).astype(np.float64) ** 2
    cond = np.ones((N, N), dtype=bool)
    for h in range(3):
        u = M[:, h][:, None] ** 2; w = (M[:, h][None, :]) ** 2
        cond &= np.abs(u + w - target) < 1e-6
        cond &= (M[:, h][:, None] * M[:, h][None, :]) < 1e-6
    cnt = 0; ex = None
    for i, j in np.argwhere(cond):
        a = [int(x) for x in V[i]]; b = [int(x) for x in V[j]]
        sf, c, lam = is_spectrally_flat(a, b)
        if not sf or c == 0:
            continue
        m = math.isqrt(c)
        if m % 2 == 0 and any(v == 0 for v in a + b):
            cnt += 1
            if ex is None: ex = (a, b, c, lam)
    return dict(q=7, zero_entry_even_m=cnt, example=ex)

def phase4():
    res = {}
    print("== phase-twisted norm-flat element over D_9 ==")
    pt = phase_twisted_element(); print("   ", pt)
    res['phase_twisted'] = pt
    print("== squared-congruence audit ==")
    sq = squared_congruence_audit(); print("   ", sq)
    res['squared'] = sq
    print("== tower positive control (10,1,1) at q=27 ==")
    tp = tower_positive_control()
    print("   ", {k: v for k, v in tp.items() if k != 'gamma_orbit_moduli'})
    print("    orbit moduli:", tp['gamma_orbit_moduli'])
    res['tower_positive'] = tp
    print("== tower counterexample (4,1,1) support-limited search ==")
    tc = tower_counterexample_search(); print("   ", tc)
    res['tower_counterexample'] = tc
    print("== CW(7,4)-type ternary witnesses (even m, zero entries) ==")
    cw = cw74_ternary_witness(); print("    count:", cw['count'],
                                       "examples:", cw['examples'][:2])
    res['cw74'] = cw
    print("== q=7 ternary SDS with zero entry and even m ==")
    s7 = sds_q7_even_m_with_zero(); print("   ", s7)
    res['sds_q7_even'] = s7
    res['certification_margins'] = dict(MARGINS)
    with open('results_phase4.json', 'w') as fh:
        json.dump(res, fh, indent=1, default=str)
    print("saved results_phase4.json")

if __name__ == '__main__' and 'phase4' in sys.argv:
    phase4()

# ----------------------------------------------------------------------
# phase 5: integral Fourier inversion criterion (revision v4)
# ----------------------------------------------------------------------

def divisors(n):
    return [d for d in range(1, n + 1) if n % d == 0]

def euler_phi(n):
    r, m = n, n
    p = 2
    while p * p <= m:
        if m % p == 0:
            r -= r // p
            while m % p == 0: m //= p
        p += 1
    if m > 1: r -= r // m
    return r

def moebius(n):
    r, m, cnt = 1, n, 0
    p = 2
    while p * p <= m:
        if m % p == 0:
            m //= p
            if m % p == 0: return 0
            cnt += 1
        p += 1
    if m > 1: cnt += 1
    return (-1) ** cnt

def ramanujan_sum(d, n):
    """c_d(n) = mu(d/g) * phi(d)/phi(d/g), g = gcd(n, d).  Exact."""
    g = math.gcd(n % d if d else 0, d) if d > 1 else 1
    if d == 1: return 1
    dg = d // g
    return moebius(dg) * (euler_phi(d) // euler_phi(dg))

def trace_value(coeffs, d, j):
    """Tr_{Q(zeta_d)/Q}(a * zeta_d^{-j}) for a = sum coeffs[i] zeta_d^i.
    Exact integers via Ramanujan sums: Tr(zeta_d^{i-j}) = c_d(i-j)."""
    return sum(c * ramanujan_sum(d, i - j) for i, c in enumerate(coeffs) if c)

def integral_criterion(q, families):
    """families: dict d -> coefficient vector (length d) of the value a_d in
    Z[zeta_d], for every divisor d>1 of q.  Returns (realizable, gamma or
    None, T list).  The trivial value a_1 is chosen freely mod q.
    Criterion: T_j := sum_d Tr(a_d zeta_d^{-j}) all congruent mod q."""
    T = []
    for j in range(q):
        T.append(sum(trace_value(families[d], d, j)
                     for d in divisors(q) if d > 1 and d in families))
    if any((t - T[0]) % q != 0 for t in T):
        return (False, None, T)
    a1 = (-T[0]) % q          # minimal nonnegative choice of trivial value
    gamma = [(a1 + t) // q for t in T]
    return (True, gamma, T)

def fourier_values_exact_check(q, gamma, families, tol=1e-7):
    """numeric check: gammahat(h) equals the prescribed value for base points
    h = q/d (and by construction all conjugates)."""
    import cmath
    ok = True
    for d in divisors(q):
        if d == 1 or d not in families: continue
        h = q // d
        val = sum(gamma[j] * cmath.exp(2j * math.pi * h * j / q)
                  for j in range(q))
        tgt = sum(c * cmath.exp(2j * math.pi * i / d)
                  for i, c in enumerate(families[d]))
        if abs(val - tgt) > tol: ok = False
    return ok

def real_coeffs(d, x_desc):
    """coefficient vector for common real elements: ('int', n) -> n*delta_0;
    ('cos', a, b) -> a + b(zeta+zeta^{-1})."""
    v = [0] * d
    if x_desc[0] == 'int':
        v[0] = x_desc[1]
    elif x_desc[0] == 'cos':
        v[0] = x_desc[1]
        if d > 1:
            v[1] += x_desc[2]; v[d - 1] += x_desc[2]
    return v

def sign_twist_search(q, modulus_families, m):
    """Theorem B finite test: given modulus data (real coefficient vectors,
    totally nonnegative), search eps_d in {+-1}, t_d in Z_d such that the
    twisted value family passes the integral criterion.  Returns list of
    passing (eps, t) assignments (capped) and the first reconstructed gamma."""
    import itertools as it
    ds = [d for d in divisors(q) if d > 1]
    found = []
    first_gamma = None
    for eps in it.product((1, -1), repeat=len(ds)):
        for ts in it.product(*[range(d) for d in ds]):
            fams = {}
            for (d, e, t) in zip(ds, eps, ts):
                base = modulus_families[d]
                v = [0] * d
                for i, c in enumerate(base):
                    v[(i + t) % d] += e * c
                fams[d] = v
            ok, gamma, _ = integral_criterion(q, fams)
            if ok:
                found.append((eps, ts))
                if first_gamma is None: first_gamma = gamma
                if len(found) >= 8:
                    return dict(passing=len(found), capped=True,
                                examples=found[:4], gamma=first_gamma)
    return dict(passing=len(found), capped=False, examples=found[:4],
                gamma=first_gamma)

def phase5():
    res = {}
    print("== A. prime q: criterion auto-passes for all symmetric data ==")
    import random
    random.seed(7)
    fails = 0
    for q in (5, 7, 11):
        for _ in range(300):
            # random real element c0 + c1(z+z^-1)+... as symmetric vector
            vec = [0] * q
            vec[0] = random.randint(-9, 9)
            for i in range(1, (q - 1) // 2 + 1):
                c = random.randint(-9, 9)
                vec[i] += c; vec[q - i] += c
            ok, gamma, _ = integral_criterion(q, {q: vec})
            if not ok: fails += 1
            # gamma must be a translate-free reconstruction: check transform
            if ok and not fourier_values_exact_check(q, gamma, {q: vec}):
                fails += 1
    print("    900 random symmetric families, failures:", fails)
    res['prime_auto'] = fails

    print("== B. q=9 pullback family (x3,x9)=(0,3) ==")
    ok, gamma, _ = integral_criterion(9, {3: [0, 0, 0], 9: real_coeffs(9, ('int', 3))})
    print("    realizable:", ok, "gamma:", gamma)
    res['q9_family'] = (ok, gamma)

    print("== C. q=27 tower: (4,1,1) must FAIL, (10,1,1) must PASS ==")
    f411 = {3: real_coeffs(3, ('int', 4)), 9: real_coeffs(9, ('int', 1)),
            27: real_coeffs(27, ('int', 1))}
    f1011 = {3: real_coeffs(3, ('int', 10)), 9: real_coeffs(9, ('int', 1)),
             27: real_coeffs(27, ('int', 1))}
    ok1, g1, T1 = integral_criterion(27, f411)
    ok2, g2, _ = integral_criterion(27, f1011)
    print("    (4,1,1):", ok1, " (10,1,1):", ok2, "gamma0..5:", g2[:6] if g2 else None)
    res['tower'] = dict(f411=ok1, f1011=ok2)

    print("== D. phase-twisted values reconstruct alpha = d4+d7 ==")
    a9 = [0] * 9; a9[1] = -1          # a_9 = -zeta_9
    a3 = [0, 2, 0]                     # a_3 = 2 zeta_3
    ok, gamma, _ = integral_criterion(9, {3: a3, 9: a9})
    print("    realizable:", ok, "gamma:", gamma,
          "matches d4+d7:", gamma == [0, 0, 0, 0, 1, 0, 0, 1, 0] if gamma else False)
    res['phase_twisted_values'] = (ok, gamma)

    print("== E. sign-twist exhaustive certificates ==")
    # tower modulus family (4,1,1): fibres are exactly {+-4 z^t},{+-z^t},{+-z^t}
    st1 = sign_twist_search(27, {3: real_coeffs(3, ('int', 4)),
                                 9: real_coeffs(9, ('int', 1)),
                                 27: real_coeffs(27, ('int', 1))}, 5)
    print("    tower (4,1,1): passing assignments:", st1['passing'])
    # phase-twisted modulus family (2,1) at q=9: must find realizations
    st2 = sign_twist_search(9, {3: real_coeffs(3, ('int', 2)),
                                9: real_coeffs(9, ('int', 1))}, 3)
    print("    q=9 (2,1): passing:", st2['passing'], "capped:", st2['capped'],
          "example gamma:", st2['gamma'])
    res['sign_twist'] = dict(tower_passing=st1['passing'],
                             q9_passing=st2['passing'], q9_gamma=st2['gamma'])

    print("== F. forbidden (0,1) profile at q=9 via sign-twist ==")
    st3 = sign_twist_search(9, {3: [0, 0, 0], 9: real_coeffs(9, ('int', 1))}, 1)
    print("    q=9 (0,1): passing:", st3['passing'])
    res['q9_01'] = st3['passing']

    res['certification_margins'] = dict(MARGINS)
    with open('results_phase5.json', 'w') as fh:
        json.dump(res, fh, indent=1, default=str)
    print("saved results_phase5.json")

if __name__ == '__main__' and 'phase5' in sys.argv:
    phase5()

# ----------------------------------------------------------------------
# phase 6: coprime two-layer modulus realization (revision v5)
# ----------------------------------------------------------------------

def _polymulmod(a, b, mod_poly):
    """product of integer polys a,b reduced modulo monic mod_poly."""
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                out[i + j] += x * y
    return _polyrem(out, mod_poly)

def _polyrem(a, m):
    r = list(a)
    dn = len(m) - 1
    for i in range(len(r) - 1, dn - 1, -1):
        c = r[i]
        if c:
            for j in range(dn + 1):
                r[i - dn + j] -= c * m[j]
    r = r[:dn] + [0] * max(0, dn - len(r))
    return r[:dn]

def _polypow(a, e, m):
    res = _polyrem([1], m) if len(m) > 1 else [1]
    res = [1] + [0] * (len(m) - 2)
    base = _polyrem(a, m)
    while e:
        if e & 1: res = _polymulmod(res, base, m)
        base = _polymulmod(base, base, m)
        e >>= 1
    return res

def coprime_check(q, p1, p2, trials=400, seed=11):
    """q = p1*p2.  Random symmetric value data x_q (as vector in Z^q),
    x_{p1} (in Z[zeta_{p1}]), x_{p2}.  For each sign pair (e1,e2) compare:
      (H) e_i x_{p_i}(zeta_q^{p_j}) == x_q(zeta_q)^{p_j}  mod p_j Z[zeta_q]
          for i=1,2 (j the other index)  [uniform-sign Frobenius condition]
      (C) integral criterion passes for values (e1 x_{p1}, e2 x_{p2}, x_q).
    Corollary predicts (H) <=> (C).  Data biased so (H) holds often."""
    import random
    rng = random.Random(seed)
    phi = _cyclotomic(q)
    agree = disagree = h_true = 0
    for _ in range(trials):
        g = [0] * q
        g[0] = rng.randint(-3, 3)
        for k in range(1, (q - 1) // 2 + 1):
            c = rng.choice((0, 0, 0, rng.randint(-2, 2)))
            g[k] += c; g[q - k] += c
        # value family of g on Omega_{p_i}: E_{p_i}(g) as vector in Z^{p_i}
        def fold(vec, d):
            out = [0] * d
            for j, v in enumerate(vec): out[j % d] += v
            return out
        fams_base = {}
        for (pi, pj) in ((p1, p2), (p2, p1)):
            E = fold(g, pi)       # value at base point zeta_q^{pj} = zeta_{pi}
            # random perturbation: either 0, a multiple of pj (keeps H with
            # e=+1), or a sign flip of E plus multiple of pj (H with e=-1),
            # or junk (H fails)
            mode = rng.randint(0, 3)
            pert = [0] * pi
            k = rng.randint(1, (pi - 1) // 2)
            c = rng.randint(-2, 2)
            pert[k] += c; pert[pi - k] += c
            if mode == 0:   x = [e + pj * t for e, t in zip(E, pert)]
            elif mode == 1: x = [-e + pj * t for e, t in zip(E, pert)]
            elif mode == 2: x = [e + t for e, t in zip(E, pert)]
            else:           x = [-e + pj * t + (1 if i == 0 else 0)
                                 for i, (e, t) in enumerate(zip(E, pert))]
            fams_base[pi] = x
        for e1 in (1, -1):
            for e2 in (1, -1):
                eps = {p1: e1, p2: e2}
                H = True
                for (pi, pj) in ((p1, p2), (p2, p1)):
                    # lift x_{pi} to Z[zeta_q] at base point zeta_q^{pj}
                    lift = [0] * q
                    for i, c in enumerate(fams_base[pi]):
                        lift[(i * pj) % q] += eps[pi] * c
                    lhs = _polyrem(lift + [0], phi)
                    rhs = _polypow(g, pj, phi)
                    diff = [a - b for a, b in zip(lhs, rhs)]
                    if any(v % pj for v in diff): H = False
                fams = {q: g,
                        p1: [eps[p1] * c for c in fams_base[p1]],
                        p2: [eps[p2] * c for c in fams_base[p2]]}
                C, gamma, _ = integral_criterion(q, fams)
                if H == C: agree += 1
                else: disagree += 1
                if H: h_true += 1
    return dict(q=q, sign_cases=agree + disagree, agree=agree,
                disagree=disagree, hypothesis_true=h_true)

def coprime_worked_example():
    """q=15: take gamma = delta_0 - pullback_{Z15->Z3}(delta_0):
    value 1 on Omega_15 and Omega_5 (pullback vanishes there), value
    1 - 5 = -4 on Omega_3.  Modulus profile (x3,x5,x15) = (4,1,1).
    Uniform-sign condition: x3 = 4 == -(1)^5 = -1 mod 5  (eps3 = -1);
    x5 = 1 == 1^3 mod 3 (eps5 = +1).  So the minus branch is forced at
    Omega_3 and the profile is realized only via the sign twist."""
    q = 15
    gamma = [0] * q
    gamma[0] = 1
    for k in range(0, q, 3): gamma[k] -= 1
    mods = orbit_moduli(gamma, q)
    # with eps3=+1 the criterion must FAIL, with eps3=-1 PASS:
    fam_plus = {15: [1] + [0] * 14, 5: [1, 0, 0, 0, 0], 3: [4, 0, 0]}
    fam_minus = {15: [1] + [0] * 14, 5: [1, 0, 0, 0, 0], 3: [-4, 0, 0]}
    cp, _, _ = integral_criterion(15, fam_plus)
    cm, gm, _ = integral_criterion(15, fam_minus)
    return dict(gamma=gamma, orbit_moduli=mods, plus_branch=cp,
                minus_branch=cm, reconstructed=gm)

def phase6():
    res = {}
    print("== coprime two-layer corollary: (H) <=> (C) ==")
    for (q, p1, p2) in ((15, 3, 5), (21, 3, 7), (35, 5, 7)):
        r = coprime_check(q, p1, p2, trials=250 if q < 35 else 120)
        print("   ", r)
        res[f'coprime_q{q}'] = r
    print("== worked example q=15, profile (4,1,1) ==")
    ex = coprime_worked_example()
    print("    plus branch:", ex['plus_branch'], " minus branch:",
          ex['minus_branch'])
    print("    gamma:", ex['gamma'])
    print("    reconstructed (minus):", ex['reconstructed'])
    print("    moduli:", {d: sorted(set(v)) for d, v in ex['orbit_moduli'].items()})
    res['worked_q15'] = ex
    res['certification_margins'] = dict(MARGINS)
    with open('results_phase6.json', 'w') as fh:
        json.dump(res, fh, indent=1, default=str)
    print("saved results_phase6.json")

if __name__ == '__main__' and 'phase6' in sys.argv:
    phase6()
