# -*- coding: utf-8 -*-
"""
Conjugate Beam Method Solver  -  Streamlit app (100 % offline)
================================================================
Libraries : streamlit, plotly, numpy, sympy   (no CDN, no web fonts, no remote images)
Run       : streamlit run app.py

Sign conventions (used everywhere)
  * x measured left -> right, A is the left-most station.
  * Loads: P, w positive DOWN.  Point moment M0 positive CLOCKWISE.
  * Bending moment M(x): sagging (+).  Shear V(x): upward force on the left of a cut (+).
  * Slope theta = dy/dx : counter-clockwise (+).  Deflection Delta = y : upward (+).
  * Conjugate beam: elastic load w* = M/EI acts UPWARD where M > 0, so
        V*(x) = theta(x)   and   M*(x) = Delta(x).
  * Guided support = restrains rotation + horizontal movement, free to slide vertically
    (reactions H and M).  Fixed / Guided supports must be at a beam end.
"""
from __future__ import annotations

import html as _html
from datetime import datetime

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import sympy as sp

x, s_, t_ = sp.symbols("x s t")

# =============================================================================
# 1.  UNITS, LABELS, PRESETS
# =============================================================================
UNITS = {
    "SI Metric (kN, m)": dict(L="m", F="kN", w="kN/m", Mo="kN·m", EI="kN·m²", E="GPa", I="mm⁴",
                              dU="mm", dU2="m", dfac=1000.0, dfac2=1.0,
                              lf=1.0, ff=1.0, ef=1.0, if_=1.0, ei_conv=1e-6),
    "SI Small (N, mm)": dict(L="mm", F="N", w="N/mm", Mo="N·mm", EI="N·mm²", E="MPa", I="mm⁴",
                             dU="mm", dU2=None, dfac=1.0, dfac2=None,
                             lf=1000.0, ff=1000.0, ef=1000.0, if_=1.0, ei_conv=1.0),
    "US Customary (kips, ft)": dict(L="ft", F="kips", w="kips/ft", Mo="kip·ft", EI="kip·ft²", E="ksi", I="in⁴",
                                    dU="in", dU2="ft", dfac=12.0, dfac2=1.0,
                                    lf=3.280839895, ff=0.2248089431, ef=145.0377377, if_=1 / 25.4 ** 4,
                                    ei_conv=1 / 144.0),
}
SUP_LABEL = {"pin": "Pin (r = 2)", "roller": "Roller (r = 1)", "fixed": "Fixed (r = 3)",
             "guided": "Guided (r = 2)", "hinge": "Internal Hinge (c = 1)", "free": "Free Overhang (r = 0)"}
SUP_NAME = {"pin": "Pin", "roller": "Roller", "fixed": "Fixed", "guided": "Guided",
            "hinge": "Internal Hinge", "free": "Free"}
SUP_R = {"pin": 2, "roller": 1, "fixed": 3, "guided": 2, "hinge": 0, "free": 0}
SUP_CODES = list(SUP_LABEL)
LOAD_LABEL = {"point": "Point Load  P at x", "udl": "UDL  w from x₁ to x₂",
              "trap": "Triangular / Trapezoidal  w₁→w₂", "moment": "Point Moment  M₀ at x"}
LOAD_FIELDS = {"point": ["P", "x"], "udl": ["w", "x1", "x2"], "trap": ["w1", "w2", "x1", "x2"], "moment": ["M", "x"]}

# presets are written in SI (kN, m) and converted to the active unit system
PRESETS = {
    "1 · Simply Supported UDL": dict(
        L=8, EI=20000, supports=[("pin", 0), ("roller", 8)],
        loads=[("udl", dict(w=10, x1=0, x2=8))], zones=[]),
    "2 · Overhang + Triangular Load": dict(
        L=9, EI=20000, supports=[("pin", 0), ("roller", 6)],
        loads=[("trap", dict(w1=0, w2=12, x1=3, x2=9))], zones=[]),
    "3 · Stepped 2EI/EI + Hinge + Trapezoid": dict(
        L=10, EI=20000, supports=[("fixed", 0), ("hinge", 4), ("roller", 10)],
        loads=[("trap", dict(w1=6, w2=12, x1=2, x2=10)), ("point", dict(P=20, x=7))],
        zones=[(0, 4, 2.0)]),
    "4 · Indeterminate 3-Support Beam": dict(
        L=10, EI=20000, supports=[("pin", 0), ("roller", 5), ("roller", 10)],
        loads=[("udl", dict(w=10, x1=0, x2=10))], zones=[]),
}


def g4(v, nd=4):
    v = float(v)
    if abs(v) < 1e-12:
        return "0"
    return f"{v:.{nd}g}"


def Rr(v):
    return sp.Rational(f"{float(v):.10g}")


def letter(i):
    s, i = "", i + 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


# =============================================================================
# 2.  SYMPY HELPERS / ENGINE
# =============================================================================
class AnalysisError(Exception):
    pass


def tex(expr, nd=5):
    """Compact LaTeX of an exact expression using decimals."""
    e = sp.sympify(expr)
    if e == 0:
        return "0"
    e = sp.N(sp.expand(e), nd)
    rep = {}
    for a in e.atoms(sp.Float):
        if abs(a) < 1e-9:
            rep[a] = sp.Integer(0)
        elif abs(a - round(float(a))) < 1e-9 * max(1, abs(a)):
            rep[a] = sp.Integer(round(float(a)))
    e = e.xreplace(rep)
    return sp.latex(e, full_prec=False)


def txt(expr, nd=5):
    e = sp.sympify(expr)
    if e == 0:
        return "0"
    e = sp.N(sp.expand(e), nd)
    rep = {a: sp.Integer(0) for a in e.atoms(sp.Float) if abs(a) < 1e-9}
    e = e.xreplace(rep)
    return sp.sstr(e, full_prec=False).replace("**", "^").replace("*", "·")


def mk_num(expr, subs=None):
    e = sp.sympify(expr)
    if subs:
        e = e.subs(subs)
    f = sp.lambdify(x, e, "numpy")

    def g(a):
        a = np.asarray(a, float)
        r = np.asarray(f(a), float)
        return r * np.ones_like(a) if r.shape != a.shape else r
    return g


def profile(items, xs):
    """Cut-method engine. items: ('P',x,F_up) ('M',x,M_cw) ('W',x1,x2,q(s) up-positive)."""
    n, z = len(xs), sp.Integer(0)

    def Pat(v):
        return sum((it[2] for it in items if it[0] == "P" and it[1] == v), z)

    def Mat(v):
        return sum((it[2] for it in items if it[0] == "M" and it[1] == v), z)
    Vm, Vp, Mm, Mp = [z] * n, [z] * n, [z] * n, [z] * n
    Vp[0], Mp[0] = Pat(xs[0]), Mat(xs[0])
    segs = []
    for i in range(n - 1):
        xa, xb = xs[i], xs[i + 1]
        q = sum((it[3] for it in items if it[0] == "W" and it[1] <= xa and it[2] >= xb), z)
        qx = sp.expand(sp.sympify(q).subs(s_, x))
        Vx = sp.expand(Vp[i] + sp.integrate(qx.subs(x, t_), (t_, xa, x)))
        Mx = sp.expand(Mp[i] + sp.integrate(Vx.subs(x, t_), (t_, xa, x)))
        segs.append(dict(i=i, xa=xa, xb=xb, q=qx, V=Vx, M=Mx))
        Vm[i + 1], Mm[i + 1] = sp.expand(Vx.subs(x, xb)), sp.expand(Mx.subs(x, xb))
        Vp[i + 1], Mp[i + 1] = sp.expand(Vm[i + 1] + Pat(xb)), sp.expand(Mm[i + 1] + Mat(xb))
    return dict(segs=segs, Vm=Vm, Vp=Vp, Mm=Mm, Mp=Mp)


def solve_linear(eqs, syms, what):
    A, b = sp.linear_eq_to_matrix(eqs, syms)
    if A.shape[0] != A.shape[1] or A.shape[0] == 0 or A.det() == 0:
        raise AnalysisError(f"{what}: equilibrium equations are singular (unstable / indeterminate).")
    sol = A.LUsolve(b)
    return {sy: sp.expand(v) for sy, v in zip(syms, sol)}


# =============================================================================
# 3.  BEAM MODEL, STATIONS, DETERMINACY
# =============================================================================
def build_stations(m):
    L, d = m["L"], {}

    def add(v, kind, desc):
        d.setdefault(Rr(min(max(v, 0.0), L)), []).append((kind, desc))
    F, Ln, U = m["U"]["F"], m["U"]["L"], m["U"]
    add(0, "end", "Beam start"); add(L, "end", "Beam end")
    for s in m["supports"]:
        add(s["x"], "support", {"free": "Free overhang point"}.get(s["type"], SUP_NAME[s["type"]] + (" Support" if s["type"] != "hinge" else "")))
    for ld in m["loads"]:
        k = ld["kind"]
        if k == "point":
            add(ld["x"], "load", f"Point Load P = {g4(ld['P'])} {F}")
        elif k == "moment":
            add(ld["x"], "load", f"Point Moment M₀ = {g4(ld['M'])} {U['Mo']}")
        else:
            nm = "UDL" if k == "udl" else "Triangular/Trapezoidal load"
            w = f"w = {g4(ld['w'])}" if k == "udl" else f"w = {g4(ld['w1'])}→{g4(ld['w2'])}"
            add(ld["x1"], "load", f"{nm} start ({w} {U['w']})"); add(ld["x2"], "load", f"{nm} end")
    for z in m["zones"]:
        add(z["x1"], "ei", f"EI step ({g4(z['k'])}EI begins)"); add(z["x2"], "ei", f"EI step ({g4(z['k'])}EI ends)")
    xs = sorted(d)
    lab = {v: letter(i) for i, v in enumerate(xs)}
    seg_k = []
    for i in range(len(xs) - 1):
        mid, k = (xs[i] + xs[i + 1]) / 2, sp.Integer(1)
        for z in m["zones"]:
            if Rr(z["x1"]) <= mid <= Rr(z["x2"]):
                k = Rr(z["k"])
        seg_k.append(k)
    desc = {}
    for v in xs:
        seen = []
        for _, t in d[v]:
            if t not in seen:
                seen.append(t)
        desc[v] = " / ".join(seen)
    return dict(xs=xs, xf=[float(v) for v in xs], lab=lab, desc=desc, seg_k=seg_k, n=len(xs))


def sup_r_count(m):
    return sum(SUP_R[s["type"]] for s in m["supports"])


def validate(m):
    errs, L = [], m["L"]
    if L <= 0:
        errs.append("Beam length must be positive.")
    if m["ei_sym"] is False and m["EI"] <= 0:
        errs.append("EI must be positive.")
    for ld in m["loads"]:
        if ld["kind"] in ("udl", "trap") and not ld["x1"] < ld["x2"]:
            errs.append("A distributed load needs x₁ < x₂.")
    for z in m["zones"]:
        if not z["x1"] < z["x2"]:
            errs.append("An EI zone needs x₁ < x₂.")
        if z["k"] <= 0:
            errs.append("EI multipliers must be positive.")
    tol = 1e-9 * max(L, 1)
    for s in m["supports"]:
        if s["type"] == "hinge" and (s["x"] <= tol or s["x"] >= L - tol):
            errs.append("An internal hinge must lie strictly inside the beam (0 < x < L).")
        if s["type"] in ("fixed", "guided") and tol < s["x"] < L - tol:
            errs.append(f"{SUP_NAME[s['type']]} supports must be placed at a beam end (x = 0 or x = L) in this app.")
    real = [s for s in m["supports"] if s["type"] != "free"]
    xsr = [Rr(s["x"]) for s in real]
    if len(set(xsr)) != len(xsr):
        errs.append("Duplicate supports/hinges at exactly the same x — the geometry is unstable.")
    return list(dict.fromkeys(errs))


def build_real_unknowns(m, lab):
    unk, ritems, rinfo = [], [], []
    for s in m["supports"]:
        xv, nm = Rr(s["x"]), lab[Rr(s["x"])]
        if s["type"] in ("pin", "roller", "fixed"):
            sy = sp.Symbol(f"R_{nm}"); unk.append(sy); ritems.append(("P", xv, sy))
            rinfo.append(dict(sym=sy, kind="R", st=nm, x=xv, type=s["type"]))
        if s["type"] in ("fixed", "guided"):
            sy = sp.Symbol(f"M_{nm}"); unk.append(sy); ritems.append(("M", xv, sy))
            rinfo.append(dict(sym=sy, kind="M", st=nm, x=xv, type=s["type"]))
    return unk, ritems, rinfo


def determinacy(m, ST):
    errs = validate(m)
    lab, xs = ST["lab"], ST["xs"]
    rows, r, c = [], 0, 0
    real = [s for s in m["supports"] if s["type"] != "free"]
    for s in m["supports"]:
        ri = SUP_R[s["type"]]
        rows.append(dict(st=lab[Rr(s["x"])], type=s["type"], x=s["x"], r=ri))
        r += ri
        c += 1 if s["type"] == "hinge" else 0
    eqn = 3 + c
    out = dict(rows=rows, r=r, c=c, eqn=eqn, errors=errs, notes=[], status="")
    if errs:
        out["status"] = "invalid"; return out
    if r > eqn:
        out["status"] = "indeterminate"; out["degree"] = r - eqn
        out["notes"].append(f"Degree of indeterminacy = r − (3 + c) = {r} − {eqn} = {r - eqn}.")
        return out
    if r < eqn:
        out["status"] = "unstable"
        out["notes"].append(f"Too few restraints: r = {r} < 3 + c = {eqn} → the beam is a mechanism.")
        return out
    nH = sum(1 for s in real if s["type"] in ("pin", "fixed", "guided"))
    unk, ritems, _ = build_real_unknowns(m, lab)
    ok = False
    if unk:
        p = profile(ritems, xs)
        hidx = [xs.index(Rr(s["x"])) for s in m["supports"] if s["type"] == "hinge"]
        eqs = [p["Vp"][-1], p["Mp"][-1]] + [p["Mm"][i] for i in hidx]
        A, _b = sp.linear_eq_to_matrix(eqs, unk)
        ok = A.shape[0] == A.shape[1] and A.det() != 0
    if nH == 0:
        out["notes"].append("No support restrains horizontal movement (need a Pin, Fixed or Guided support).")
    if not ok:
        out["notes"].append("The vertical/rotational equilibrium equations are singular: the supports and hinges "
                            "form an unstable arrangement (insufficient or badly placed restraint).")
    out["status"] = "determinate" if (ok and nH >= 1) else "unstable"
    return out


# =============================================================================
# 4.  FULL ANALYSIS
# =============================================================================
def conj_layout(m, ST):
    L, lab = m["L"], ST["lab"]
    tol = 1e-9 * max(L, 1)
    items, marks, unk = [], [], []

    def sup_at(xv):
        for s in m["supports"]:
            if abs(s["x"] - xv) <= tol and s["type"] in ("pin", "roller", "fixed", "guided"):
                return s["type"]
        return None
    for xv in (0.0, L):
        xr_, nm, t = Rr(xv), lab[Rr(xv)], sup_at(xv)
        if t in ("pin", "roller"):
            sy = sp.Symbol(f"R^*_{nm}"); unk.append(sy); items.append(("P", xr_, sy)); marks.append(dict(kind="roller", x=xr_, name=sy))
        elif t == "fixed":
            marks.append(dict(kind="free", x=xr_))
        elif t == "guided":
            sy = sp.Symbol(f"M^*_{nm}"); unk.append(sy); items.append(("M", xr_, sy)); marks.append(dict(kind="guided", x=xr_, name=sy))
        else:
            s1, s2 = sp.Symbol(f"R^*_{nm}"), sp.Symbol(f"M^*_{nm}")
            unk += [s1, s2]; items += [("P", xr_, s1), ("M", xr_, s2)]
            marks.append(dict(kind="fixed", x=xr_, name=s1))
    hinges = []
    for s in m["supports"]:
        if tol < s["x"] < L - tol:
            xr_, nm = Rr(s["x"]), lab[Rr(s["x"])]
            if s["type"] in ("pin", "roller"):
                hinges.append(xr_); marks.append(dict(kind="hinge", x=xr_))
            elif s["type"] == "hinge":
                sy = sp.Symbol(f"R^*_{nm}"); unk.append(sy); items.append(("P", xr_, sy))
                marks.append(dict(kind="roller", x=xr_, name=sy))
    return items, unk, hinges, marks


def solve_conj(res, w_items):
    xs = res["xs"]
    items, unk, hinges, marks = res["conj_layout"]
    p0 = profile(w_items + items, xs)
    hidx = [xs.index(h) for h in hinges]
    eqs = [p0["Vp"][-1], p0["Mp"][-1]] + [p0["Mm"][i] for i in hidx]
    sol = solve_linear(eqs, unk, "Conjugate beam")
    solved = [(it[0], it[1], sp.sympify(it[2]).subs(sol)) for it in items]
    prof = profile(w_items + solved, xs)
    return dict(sol=sol, eqs=eqs, prof=prof, unk=unk)


def analyze(m):
    ST = build_stations(m)
    xs, lab, xf = ST["xs"], ST["lab"], ST["xf"]
    EIs = sp.Symbol("EI", positive=True) if m["ei_sym"] else Rr(m["EI"])
    unk, ritems, rinfo = build_real_unknowns(m, lab)
    litems, named = [], []
    for ld in m["loads"]:
        k = ld["kind"]
        if k == "point":
            xv = Rr(ld["x"]); litems.append(("P", xv, -Rr(ld["P"])))
            named.append(dict(name=f"P_{lab[xv]}", k="P", x=xv, v=-Rr(ld["P"])))
        elif k == "moment":
            xv = Rr(ld["x"]); litems.append(("M", xv, Rr(ld["M"])))
            named.append(dict(name=f"M0_{lab[xv]}", k="M", x=xv, v=Rr(ld["M"])))
        else:
            x1, x2 = Rr(ld["x1"]), Rr(ld["x2"])
            w1, w2 = (Rr(ld["w"]), Rr(ld["w"])) if k == "udl" else (Rr(ld["w1"]), Rr(ld["w2"]))
            q = -(w1 + (w2 - w1) * (s_ - x1) / (x2 - x1))
            litems.append(("W", x1, x2, q))
            named.append(dict(name=f"w_{lab[x1]}{lab[x2]}", k="W", x1=x1, x2=x2, q=q))
    real0 = profile(litems + ritems, xs)
    hidx = [xs.index(Rr(s["x"])) for s in m["supports"] if s["type"] == "hinge"]
    eqs = [real0["Vp"][-1], real0["Mp"][-1]] + [real0["Mm"][i] for i in hidx]
    sol = solve_linear(eqs, unk, "Real beam")
    rsolved = [(it[0], it[1], sp.sympify(it[2]).subs(sol)) for it in ritems]
    for ri in rinfo:
        ri["val"] = sol[ri["sym"]]
        named.append(dict(name=str(ri["sym"]), k=ri["kind"] == "R" and "P" or "M", x=ri["x"], v=ri["val"]))
    real = profile(litems + rsolved, xs)
    ME = []
    for sg, k in zip(real["segs"], ST["seg_k"]):
        ME.append(sp.expand(sg["M"] / (k * EIs)))
    w_net = [("W", sg["xa"], sg["xb"], me.subs(x, s_)) for sg, me in zip(real["segs"], ME)]
    res = dict(m=m, ST=ST, xs=xs, xf=xf, lab=lab, EIs=EIs, rinfo=rinfo, sol=sol, eqs=eqs, real0=real0, real=real,
               ME=ME, named=named, w_net=w_net, litems=litems, rsolved=rsolved,
               subs=({EIs: 1} if m["ei_sym"] else None))
    res["conj_layout"] = conj_layout(m, ST)
    res["conjB"] = solve_conj(res, w_net)
    return res


def ei_regions(res):
    xs, ks, out = res["xs"], res["ST"]["seg_k"], []
    for i, k in enumerate(ks):
        if out and out[-1][2] == k:
            out[-1] = (out[-1][0], xs[i + 1], k)
        else:
            out.append((xs[i], xs[i + 1], k))
    return out


def by_parts(res, ri):
    """Moment diagram by parts referenced to station index ri, then conjugate solution."""
    xs, EIs, xr = res["xs"], res["EIs"], res["xs"][ri]
    comps = []

    def add(name, shape, n, xa, xb, expr):
        if xb > xa:
            comps.append(dict(name=name, shape=shape, n=n, xa=xa, xb=xb, expr=sp.expand(expr)))
    for it in res["named"]:
        if it["k"] == "P":
            xf_, F = it["x"], it["v"]
            if xf_ > xr:
                add(it["name"], "Triangle", 1, xr, xf_, F * (xf_ - x))
            elif xf_ < xr:
                add(it["name"], "Triangle", 1, xf_, xr, F * (x - xf_))
        elif it["k"] == "M":
            a, v = it["x"], it["v"]
            if a > xr:
                add(it["name"], "Rectangle", 0, xr, a, -v)
            elif a < xr:
                add(it["name"], "Rectangle", 0, a, xr, v)
        else:
            x1, x2, q = it["x1"], it["x2"], it["q"]

            def pref(far, sign, sub):
                qe, dq = q.subs(s_, far), sp.diff(q, s_)
                if far > xr:
                    k, u, xa, xb = -dq, far - x, xr, far
                else:
                    k, u, xa, xb = dq, x - far, far, xr
                if qe != 0:
                    add(it["name"] + sub, "Parabolic spandrel", 2, xa, xb, sign * qe * u ** 2 / 2)
                if k != 0:
                    add(it["name"] + sub, "Cubic spandrel", 3, xa, xb, sign * k * u ** 3 / 6)
            if x1 >= xr:
                pref(x2, 1, " (+)"); pref(x1, -1, " (−)")
            elif x2 <= xr:
                pref(x1, 1, " (+)"); pref(x2, -1, " (−)")
            else:
                pref(x1, 1, " (left)"); pref(x2, 1, " (right)")
    regs = ei_regions(res)
    pieces = []
    for c in comps:
        for ra, rb, k in regs:
            pa, pb = max(c["xa"], ra), min(c["xb"], rb)
            if pb <= pa:
                continue
            e = c["expr"] / (k * EIs)
            A = sp.integrate(e, (x, pa, pb))
            mom = sp.integrate(x * e, (x, pa, pb))
            near = pa if abs(pa - xr) <= abs(pb - xr) else pb
            pieces.append(dict(c, tag=len(pieces) + 1, pa=pa, pb=pb, k=k, A=sp.expand(A), Ax=sp.expand(mom),
                               xbar=(sp.simplify(mom / A) if A != 0 else (pa + pb) / 2),
                               h=c["expr"].subs(x, near), b=pb - pa, pure=(pa == c["xa"] and pb == c["xb"])))
    w_items = [("W", p["pa"], p["pb"], (p["expr"] / (p["k"] * EIs)).subs(x, s_)) for p in pieces]
    cj = solve_conj(res, w_items)
    # cut-section station terms (theta, delta from the parts to the left)
    items, _unk, _h, _marks = res["conj_layout"]
    solved = [(it[0], it[1], sp.sympify(it[2]).subs(cj["sol"]), it[2]) for it in items]
    st_terms = []
    for i in range(1, len(xs)):
        X, th, de = xs[i], [], []
        for it in solved:
            if it[0] == "P" and it[1] < X:
                th.append((str(it[3]), it[2])); de.append((f"{it[3]}({res['lab'][X]}-{res['lab'][it[1]]})", it[2] * (X - it[1])))
            if it[0] == "M" and it[1] < X:
                de.append((str(it[3]), it[2]))
        for p in pieces:
            if p["pa"] < X:
                e = p["expr"] / (p["k"] * EIs)
                pb = min(p["pb"], X)
                Ai = sp.integrate(e, (x, p["pa"], pb)); Mi = sp.integrate(e * (X - x), (x, p["pa"], pb))
                th.append((f"A_{{{p['tag']}}}", Ai)); de.append((f"A_{{{p['tag']}}}(\\cdot)", Mi))
        st_terms.append(dict(i=i, th=th, de=de))
    return dict(comps=comps, pieces=pieces, conj=cj, w_items=w_items, st_terms=st_terms, ref=ri)


# =============================================================================
# 5.  NUMERIC HELPERS FOR OUTPUT
# =============================================================================
def seg_xy(res, segs, key, scale=1.0, n=40):
    f_subs = res["subs"]
    X, Y = [], []
    for sg in segs:
        a, b = float(sg["xa"]), float(sg["xb"])
        xx = np.linspace(a, b, n)
        X.append(xx); Y.append(mk_num(sg[key], f_subs)(xx) * scale)
    return np.concatenate(X), np.concatenate(Y)


def value_at(res, segs, key, xv, side="auto"):
    f_subs = res["subs"]
    for sg in segs:
        if float(sg["xa"]) - 1e-12 <= xv <= float(sg["xb"]) + 1e-12:
            if side == "plus" and abs(xv - float(sg["xb"])) < 1e-12 and sg is not segs[-1]:
                continue
            return float(mk_num(sg[key], f_subs)(np.array([xv]))[0])
    return 0.0


def unit_conv(m):
    U = m["U"]
    return U["dfac"], U["dU"], U["dfac2"], U["dU2"]


def fmt_val(res, expr, factor=1.0, nd=5):
    """number or  c/EI  string"""
    e = sp.sympify(expr)
    if res["m"]["ei_sym"]:
        c = float(sp.simplify(e * res["EIs"]).subs(res["EIs"], 1)) * factor
        return f"{g4(c, nd)}/EI"
    return g4(float(e) * factor, nd)


def station_table(res, conj):
    m, ST = res["m"], res["ST"]
    dfac, dU, dfac2, dU2 = unit_conv(m)
    pr, rows = conj["prof"], []
    sym = m["ei_sym"]
    nst = len(ST["xs"])
    for i, X in enumerate(ST["xs"]):
        lab = ST["lab"][X]
        jump = sp.simplify(pr["Vp"][i] - pr["Vm"][i]) != 0 or sp.simplify(pr["Mp"][i] - pr["Mm"][i]) != 0
        if i == 0:
            sides = [("", pr["Vp"][i], pr["Mp"][i])]
        elif i == nst - 1:
            sides = [("", pr["Vm"][i], pr["Mm"][i])]
        elif jump:
            sides = [("−", pr["Vm"][i], pr["Mm"][i]), ("+", pr["Vp"][i], pr["Mp"][i])]
        else:
            sides = [("", pr["Vm"][i], pr["Mm"][i])]
        for side, V, M in sides:
            row = {"Station": lab + side, "x": g4(ST["xf"][i])}
            if sym:
                row["θ (rad)"] = fmt_val(res, V); row["θ (deg)"] = "—"
                row[f"Δ ({dU})"] = fmt_val(res, M, dfac)
            else:
                row["θ (rad)"] = fmt_val(res, V); row["θ (deg)"] = fmt_val(res, V, 180 / np.pi)
                row[f"Δ ({dU})"] = fmt_val(res, M, dfac)
                if dU2:
                    row[f"Δ ({dU2})"] = fmt_val(res, M, dfac2)
            rows.append(row)
    return rows


def vm_extremes(res):
    segs = res["real"]["segs"]
    cands = []
    for sg in segs:
        pts = [float(sg["xa"]), float(sg["xb"])]
        try:
            for r in sp.Poly(sg["V"], x).nroots() if sp.Poly(sg["V"], x).degree() > 0 else []:
                if abs(sp.im(r)) < 1e-9 and float(sg["xa"]) < float(sp.re(r)) < float(sg["xb"]):
                    pts.append(float(sp.re(r)))
        except Exception:
            pass
        for p in pts:
            cands.append((p, float(sg["M"].subs(x, p)), float(sg["V"].subs(x, p))))
    return cands


# =============================================================================
# 6.  PLOTLY DRAWINGS
# =============================================================================
CFG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}
INK = "#1f3b57"


def _layout(fig, L, height, yr=None, title=None):
    fig.update_layout(height=height, margin=dict(l=60, r=20, t=34 if title else 8, b=28), showlegend=False,
                      plot_bgcolor="white", paper_bgcolor="white", title=dict(text=title, x=0.01, font=dict(size=14)) if title else None,
                      font=dict(family="Arial, Helvetica, sans-serif", size=12, color="#222"))
    fig.update_xaxes(range=[-0.05 * L, 1.05 * L], showgrid=False, zeroline=False, ticks="outside", showline=True, linecolor="#999")
    if yr:
        fig.update_yaxes(range=yr, visible=False, showgrid=False, zeroline=False)


def _sup(fig, kind, xv, u, L):
    h = 0.012 * L
    if kind == "pin":
        fig.add_trace(go.Scatter(x=[xv], y=[-0.55 * u], mode="markers", marker=dict(symbol="triangle-up", size=22, color="#355c7d", line=dict(color=INK, width=1)), hoverinfo="skip"))
    elif kind == "roller":
        fig.add_trace(go.Scatter(x=[xv], y=[-0.5 * u], mode="markers", marker=dict(symbol="triangle-up", size=18, color="#7aa3c7", line=dict(color=INK, width=1)), hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[xv], y=[-1.15 * u], mode="markers", marker=dict(symbol="circle", size=8, color="white", line=dict(color=INK, width=1.5)), hoverinfo="skip"))
    elif kind in ("fixed", "guided"):
        side = -1 if xv <= 1e-9 * max(L, 1) else 1
        fig.add_shape(type="line", x0=xv, x1=xv, y0=-1.4 * u, y1=1.4 * u, line=dict(color=INK, width=5))
        for yy in np.linspace(-1.2 * u, 1.2 * u, 7):
            fig.add_shape(type="line", x0=xv, x1=xv + side * 2.2 * h, y0=yy, y1=yy - 0.3 * u, line=dict(color=INK, width=1))
        if kind == "guided":
            fig.add_trace(go.Scatter(x=[xv, xv], y=[-0.7 * u, 0.7 * u], mode="markers", marker=dict(symbol="circle", size=8, color="white", line=dict(color=INK, width=1.5)), hoverinfo="skip"))
    elif kind == "hinge":
        fig.add_trace(go.Scatter(x=[xv], y=[0], mode="markers", marker=dict(symbol="circle", size=13, color="white", line=dict(color="#c0392b", width=2.5)), hoverinfo="skip"))


def _stations(fig, ST, u, L, primes=False, dims=True, ytxt=-1.95, ydim=-2.9):
    p = "'" if primes else ""
    for X, xv in zip(ST["xs"], ST["xf"]):
        fig.add_shape(type="line", x0=xv, x1=xv, y0=-1.45 * u, y1=-1.65 * u, line=dict(color="#888", width=1, dash="dot"))
        fig.add_annotation(x=xv, y=ytxt * u, text=f"<b>{ST['lab'][X]}{p}</b>", showarrow=False, font=dict(size=14, color="#0b3d91"),
                           bgcolor="#eaf1ff", bordercolor="#0b3d91", borderwidth=1, borderpad=2)
    if dims:
        U = None
        for i in range(len(ST["xs"]) - 1):
            a, b = ST["xf"][i], ST["xf"][i + 1]
            fig.add_annotation(x=b, y=ydim * u, ax=a, ay=ydim * u, xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                               arrowhead=2, arrowsize=0.8, arrowwidth=1, arrowside="start+end", arrowcolor="#777", text="")
            fig.add_annotation(x=(a + b) / 2, y=(ydim - 0.5) * u, text=f"{ST['lab'][ST['xs'][i]]}{ST['lab'][ST['xs'][i + 1]]} = {g4(b - a)}", showarrow=False, font=dict(size=10, color="#555"))


def _arrow(fig, xv, y0, y1, color="#c0392b", w=2):
    fig.add_annotation(x=xv, y=y1, ax=xv, ay=y0, xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                       arrowhead=2, arrowsize=1.1, arrowwidth=w, arrowcolor=color, text="")


def beam_fig(m, ST, height=340, reactions=None, title=None, loads=True):
    L, U = m["L"], m["U"]
    u = L * 0.075
    fig = go.Figure()
    for i in range(len(ST["xs"]) - 1):
        k = float(ST["seg_k"][i])
        wd = min(max(5 + 5 * (k - 1), 3), 18)
        fig.add_trace(go.Scatter(x=[ST["xf"][i], ST["xf"][i + 1]], y=[0, 0], mode="lines", line=dict(color=INK, width=wd, shape="linear"), hoverinfo="skip"))
        if m["zones"]:
            fig.add_annotation(x=(ST["xf"][i] + ST["xf"][i + 1]) / 2, y=0.65 * u, text=f"{g4(k)}EI" if k != 1 else "EI", showarrow=False, font=dict(size=10, color="#8e44ad"))
    for s in m["supports"]:
        _sup(fig, {"free": None}.get(s["type"], s["type"]), s["x"], u, L)
    if loads:
        wmax = max([abs(v) for ld in m["loads"] for v in (ld.get("w", 0), ld.get("w1", 0), ld.get("w2", 0))] + [1e-12])
        for ld in m["loads"]:
            k = ld["kind"]
            if k == "point":
                sg = 1 if ld["P"] >= 0 else -1
                y0, y1 = (3.0 * u, 0.25 * u) if sg > 0 else (-2.6 * u, -0.25 * u)
                _arrow(fig, ld["x"], y0, y1, "#c0392b", 3)
                fig.add_annotation(x=ld["x"], y=3.35 * u if sg > 0 else -2.9 * u, text=f"P = {g4(ld['P'])} {U['F']}", showarrow=False, font=dict(size=11, color="#c0392b"))
            elif k == "moment":
                cw = 1 if ld["M"] >= 0 else -1
                ang = np.radians(np.linspace(150, 30, 25) if cw > 0 else np.linspace(30, 150, 25))
                ax_, ay_ = ld["x"] + 0.03 * L * np.cos(ang), 1.2 * u + 0.9 * u * np.sin(ang)
                fig.add_trace(go.Scatter(x=ax_, y=ay_, mode="lines", line=dict(color="#16a085", width=3), hoverinfo="skip"))
                fig.add_annotation(x=ax_[-1], y=ay_[-1], ax=ax_[-3], ay=ay_[-3], xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=2, arrowwidth=3, arrowcolor="#16a085", text="")
                fig.add_annotation(x=ld["x"], y=2.5 * u, text=f"M₀ = {g4(abs(ld['M']))} {U['Mo']} {'↻' if cw > 0 else '↺'}", showarrow=False, font=dict(size=11, color="#16a085"))
            else:
                w1, w2 = (ld["w"], ld["w"]) if k == "udl" else (ld["w1"], ld["w2"])
                x1, x2 = ld["x1"], ld["x2"]
                hh = lambda w: 0.25 * u + 1.9 * u * abs(w) / wmax
                sgn = 1 if (w1 + w2) >= 0 else -1
                xx = [x1, x2, x2, x1]
                yy = [sgn * 0.25 * u, sgn * 0.25 * u, sgn * hh(w2), sgn * hh(w1)]
                fig.add_trace(go.Scatter(x=xx + [x1], y=yy + [yy[0]], fill="toself", mode="lines", fillcolor="rgba(231,76,60,0.18)", line=dict(color="#c0392b", width=1.5), hoverinfo="skip"))
                for xv in np.linspace(x1, x2, 7):
                    wv = w1 + (w2 - w1) * (xv - x1) / (x2 - x1)
                    if abs(wv) > 1e-12 * wmax:
                        _arrow(fig, xv, sgn * hh(wv), sgn * 0.27 * u, "#c0392b", 1.2)
                fig.add_annotation(x=x1, y=sgn * (hh(w1) + 0.45 * u), text=f"{g4(w1)}", showarrow=False, font=dict(size=10, color="#c0392b"))
                fig.add_annotation(x=x2, y=sgn * (hh(w2) + 0.45 * u), text=f"{g4(w2)} {U['w']}", showarrow=False, font=dict(size=10, color="#c0392b"))
    _stations(fig, ST, u, L)
    if reactions:
        for X, lines in reactions.items():
            fig.add_annotation(x=float(X), y=-4.3 * u, text="<br>".join(lines), showarrow=False, font=dict(size=11, color="#1e8449"), align="center")
    _layout(fig, L, height, [-5.4 * u if reactions else -4.2 * u, 4.2 * u], title)
    fig.update_xaxes(title_text=f"x ({U['L']})")
    return fig


def conj_fig(res, parts=None, height=330, title=None):
    m, ST, L = res["m"], res["ST"], res["m"]["L"]
    u = L * 0.075
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, L], y=[0, 0], mode="lines", line=dict(color=INK, width=5), hoverinfo="skip"))
    for mk in res["conj_layout"][3]:
        if mk["kind"] != "free":
            _sup(fig, mk["kind"], float(mk["x"]), u, L)
    sub = res["subs"]
    pieces = parts["pieces"] if parts else None
    allv = []
    curves = []
    if pieces:
        for p in pieces:
            xx = np.linspace(float(p["pa"]), float(p["pb"]), 40)
            yy = mk_num(p["expr"] / (p["k"] * res["EIs"]), sub)(xx)
            curves.append((p["tag"], xx, yy)); allv += list(np.abs(yy))
    else:
        for i, sg in enumerate(res["real"]["segs"]):
            xx = np.linspace(float(sg["xa"]), float(sg["xb"]), 40)
            yy = mk_num(res["ME"][i], sub)(xx)
            curves.append((None, xx, yy)); allv += list(np.abs(yy))
    mx = max(allv + [1e-30])
    sc = 2.4 * u / mx
    pal = ["#2e86c1", "#e67e22", "#27ae60", "#8e44ad", "#c0392b", "#16a085", "#d4ac0d", "#7f8c8d"]
    for j, (tag, xx, yy) in enumerate(curves):
        col = pal[j % len(pal)] if tag else "#2e86c1"
        fig.add_trace(go.Scatter(x=xx, y=yy * sc, mode="lines", fill="tozeroy", line=dict(color=col, width=1.5),
                                 fillcolor=(col + "33") if tag else "rgba(46,134,193,0.25)", hoverinfo="skip"))
        if tag:
            k = int(np.argmax(np.abs(yy)))
            fig.add_annotation(x=xx[k], y=yy[k] * sc, text=f"#{tag}", showarrow=False, font=dict(size=10, color=col))
    _stations(fig, ST, u, L, primes=True, dims=False, ytxt=-3.0)
    ex = "M/EI" + (" (EI = 1)" if m["ei_sym"] else "")
    fig.add_annotation(x=0.5 * L, y=3.1 * u, text=f"Elastic load w* = {ex} (peak ≈ {g4(mx)}; upward if +)", showarrow=False, font=dict(size=11, color="#2e86c1"))
    _layout(fig, L, height, [-4.0 * u, 3.8 * u], title)
    return fig


def curve_fig(res, segs, key, scale, ylab, color, title, height=260, extremes=True, probe=None):
    m, ST, L = res["m"], res["ST"], res["m"]["L"]
    X, Y = seg_xy(res, segs, key, scale)
    fig = go.Figure(go.Scatter(x=X, y=Y, mode="lines", fill="tozeroy", line=dict(color=color, width=2.2), fillcolor=color + "22",
                               hovertemplate="x = %{x:.4g}<br>value = %{y:.5g}<extra></extra>"))
    ymax, ymin = float(np.max(Y)), float(np.min(Y))
    pad = max(abs(ymax), abs(ymin), 1e-12) * 0.25
    for X0, xv in zip(ST["xs"], ST["xf"]):
        fig.add_shape(type="line", x0=xv, x1=xv, y0=ymin - pad, y1=ymax + pad, line=dict(color="#9aa", width=1, dash="dot"))
        fig.add_annotation(x=xv, y=ymax + pad, text=f"<b>{ST['lab'][X0]}</b>", showarrow=False, yshift=10, font=dict(size=13, color="#0b3d91"))
    if extremes:
        for val, tag in ((ymax, "max"), (ymin, "min")):
            if abs(val) > 1e-12:
                k = int(np.argmax(Y) if tag == "max" else np.argmin(Y))
                fig.add_annotation(x=X[k], y=Y[k], text=f"{g4(val)}", showarrow=True, arrowhead=2, ax=0, ay=-26 if val >= 0 else 26, font=dict(size=11, color=color))
    if probe is not None:
        fig.add_trace(go.Scatter(x=[probe[0]], y=[probe[1]], mode="markers", marker=dict(size=11, color="#111", symbol="diamond"), hoverinfo="skip"))
    _layout(fig, L, height, None, title)
    fig.update_yaxes(title_text=ylab, zeroline=True, zerolinecolor="#555", showgrid=True, gridcolor="#eee", range=[ymin - 1.6 * pad, ymax + 2.0 * pad])
    return fig


def parts_fig(res, parts, label_on=True, height=420):
    m, ST, L = res["m"], res["ST"], res["m"]["L"]
    sub = res["subs"]
    fig = go.Figure()
    pal = ["#2e86c1", "#e67e22", "#27ae60", "#8e44ad", "#c0392b", "#16a085", "#d4ac0d", "#7f8c8d"]
    ymax = ymin = 0.0
    for j, p in enumerate(parts["pieces"]):
        col = pal[j % len(pal)]
        xx = np.linspace(float(p["pa"]), float(p["pb"]), 50)
        yy = mk_num(p["expr"] / (p["k"] * res["EIs"]), sub)(xx)
        ymax, ymin = max(ymax, yy.max()), min(ymin, yy.min())
        A = float(p["A"].subs(res["EIs"], 1)) if m["ei_sym"] else float(p["A"])
        xb = float(p["xbar"])
        fig.add_trace(go.Scatter(x=xx, y=yy, mode="lines", fill="tozeroy", line=dict(color=col, width=1.5), fillcolor=col + "30",
                                 name=f"#{p['tag']} {p['name']}", hovertemplate=f"#{p['tag']} {p['name']}<br>x=%{{x:.4g}}<br>M/EI=%{{y:.5g}}<extra></extra>"))
        if label_on:
            k = int(np.argmax(np.abs(yy)))
            hp = float(sp.sympify(p["h"] / (p["k"] * res["EIs"])).subs(res["EIs"], 1))
            fig.add_annotation(x=xx[k], y=yy[k], showarrow=True, arrowhead=2, arrowwidth=1, arrowcolor=col, ax=0, ay=-24 if yy[k] >= 0 else 24,
                               text=f"#{p['tag']} n={p['n']}<br>h={g4(hp,3)}, b={g4(float(p['b']),3)}<br>A={g4(A,3)}, x̄={g4(xb,3)}",
                               font=dict(size=9, color=col), bgcolor="rgba(255,255,255,0.8)")
            fig.add_trace(go.Scatter(x=[xb], y=[0], mode="markers", marker=dict(symbol="x", size=8, color=col), hoverinfo="skip", showlegend=False))
    for X0, xv in zip(ST["xs"], ST["xf"]):
        fig.add_shape(type="line", x0=xv, x1=xv, y0=0, y1=1, yref="paper", line=dict(color="#9aa", width=1, dash="dot"))
        fig.add_annotation(x=xv, y=1, yref="paper", text=f"<b>{ST['lab'][X0]}</b>" + ("  (ref)" if X0 == res["xs"][parts["ref"]] else ""), showarrow=False, yshift=10, font=dict(size=13, color="#0b3d91"))
    _layout(fig, L, height, None, "Moment diagram by parts (M/EI)  —  + above axis, − below" + ("   [EI = 1]" if m["ei_sym"] else ""))
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.2, font=dict(size=10)), margin=dict(l=60, r=20, t=50, b=60))
    pad = max(abs(ymax), abs(ymin), 1e-12) * 0.4
    fig.update_yaxes(zeroline=True, zerolinecolor="#222", zerolinewidth=2, showgrid=True, gridcolor="#eee", range=[ymin - pad, ymax + pad], title_text="M/EI")
    return fig


# =============================================================================
# 7.  LaTeX / TEXT BUILDERS
# =============================================================================
def seg_name(res, sg):
    return f"{res['lab'][sg['xa']]}{res['lab'][sg['xb']]}"


def rng_tex(res, sg):
    return rf"\;\left({g4(float(sg['xa']))} \le x \le {g4(float(sg['xb']))}\right)"


def reaction_strings(res):
    U, out = res["m"]["U"], {}
    for ri in res["rinfo"]:
        v = float(ri["val"])
        if ri["kind"] == "R":
            s = f"R_{ri['st']} = {g4(abs(v))} {U['F']} {'↑' if v >= 0 else '↓'}"
        else:
            s = f"M_{ri['st']} = {g4(abs(v))} {U['Mo']} {'↻' if v >= 0 else '↺'}"
        out.setdefault(float(ri["x"]), []).append(s)
    return out


def build_report_text(res, method, parts, ref_lab):
    m, ST = res["m"], res["ST"]
    U = m["U"]
    cj = parts["conj"] if parts else res["conjB"]
    L_ = []
    P = L_.append
    P("CONJUGATE BEAM METHOD - SOLUTION REPORT")
    P(f"Generated: {datetime.now():%Y-%m-%d %H:%M}")
    P(f"Units: {m['unit']}   Beam length L = {g4(m['L'])} {U['L']}")
    P("EI: " + ("symbolic (results in terms of 1/EI)" if m["ei_sym"] else f"{g4(m['EI'])} {U['EI']}"))
    P(f"Method: {method}" + (f"  (reference point {ref_lab})" if parts else ""))
    P("\nSTATIONS")
    for X in ST["xs"]:
        P(f"  {ST['lab'][X]}: x = {g4(float(X))} {U['L']}  -  {ST['desc'][X]}")
    P("\nREACTIONS")
    for ri in res["rinfo"]:
        P(f"  {ri['sym']} = {g4(float(ri['val']))} " + (U["F"] if ri["kind"] == "R" else U["Mo"]))
    P("\nBENDING MOMENT M(x) (sagging +)")
    for sg in res["real"]["segs"]:
        P(f"  M_{seg_name(res, sg)}(x) = {txt(sg['M'])}   for {g4(float(sg['xa']))} <= x <= {g4(float(sg['xb']))}")
    P("\nM(x)/EI")
    for sg, me in zip(res["real"]["segs"], res["ME"]):
        P(f"  [M/EI]_{seg_name(res, sg)} = {txt(me)}")
    if parts:
        P("\nAREA & CENTROID TABLE (moment diagram by parts)")
        for p in parts["pieces"]:
            P(f"  #{p['tag']} {p['name']:12s} {p['shape']:18s} n={p['n']}  {g4(float(p['pa']))}..{g4(float(p['pb']))}  A={txt(p['A'])}  xbar={g4(float(p['xbar']))}")
    P("\nCONJUGATE REACTIONS")
    for k, v in cj["sol"].items():
        P(f"  {k} = {txt(v)}")
    P("\nSLOPE theta(x) = V*(x)")
    for sg in cj["prof"]["segs"]:
        P(f"  theta_{seg_name(res, sg)}(x) = {txt(sg['V'])}")
    P("\nDEFLECTION Delta(x) = M*(x)   (internal length unit)")
    for sg in cj["prof"]["segs"]:
        P(f"  Delta_{seg_name(res, sg)}(x) = {txt(sg['M'])}")
    P("\nVALUES AT STATIONS")
    for r in station_table(res, cj):
        P("  " + "   ".join(f"{k}: {v}" for k, v in r.items()))
    return "\n".join(L_)


def build_report_html(res, method, parts, ref_lab, figs):
    body = _html.escape(build_report_text(res, method, parts, ref_lab))
    css = ("body{font-family:Arial,Helvetica,sans-serif;margin:24px auto;max-width:1100px;color:#222}"
           "h1{color:#0b3d91}pre{background:#f5f7fa;border:1px solid #d0d7de;padding:14px;border-radius:8px;white-space:pre-wrap;font-size:13px}"
           ".fig{margin:14px 0;border:1px solid #e1e4e8;border-radius:8px;padding:6px}")
    parts_html, first = "", True
    for f in figs:
        parts_html += '<div class="fig">' + f.to_html(include_plotlyjs=True if first else False, full_html=False, config=CFG) + "</div>"
        first = False
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Conjugate Beam Report</title><style>{css}</style></head>"
            f"<body><h1>Conjugate Beam Method – Solution Report</h1>{parts_html}<pre>{body}</pre></body></html>")


# =============================================================================
# 8.  SESSION STATE / MODEL FROM WIDGETS
# =============================================================================
def ss():
    return st.session_state


def go_step(n):
    ss().step = n


def new_id():
    ss().next_id += 1
    return ss().next_id


def clear_keys(prefixes):
    for k in [k for k in list(ss().keys()) if any(k.startswith(p) for p in prefixes)]:
        del ss()[k]
    sh = ss().get("_shadow", {})
    for k in [k for k in list(sh) if any(k.startswith(p) for p in prefixes)]:
        del sh[k]


# Streamlit forgets widget values on screens where the widget is not drawn (e.g. screens 3-4),
# so the beam definition is mirrored in a shadow dict and restored at the start of every run.
PERSIST_PREFIX = ("sup_t_", "sup_x_", "sup_s_", "ld_", "zn_")
PERSIST_KEYS = ("unit", "L", "ei_mode", "ei_input", "EI_val", "E_val", "I_val", "ei_sym", "new_sup_type", "new_load_kind",
                "method", "ref_sel", "probe", "embed")


def _persistent(k):
    return k.startswith(PERSIST_PREFIX) or k in PERSIST_KEYS


def restore_state(overwrite=False):
    for k, v in ss().get("_shadow", {}).items():
        if overwrite or k not in ss():
            ss()[k] = v


def save_state():
    ss()["_shadow"] = {k: v for k, v in ss().items() if _persistent(k)}


def set_sup(i, typ, xv):
    L = ss().L
    ss()[f"sup_t_{i}"] = typ; ss()[f"sup_x_{i}"] = float(xv); ss()[f"sup_s_{i}"] = int(round(float(xv) / L * 1000))


def set_load(kind, vals):
    i = new_id(); ss().load_ids.append(i); ss()[f"ldk_{i}"] = kind
    for f in LOAD_FIELDS[kind]:
        ss()[f"ld_{f}_{i}"] = float(vals[f])


def set_zone(x1, x2, k):
    i = new_id(); ss().zone_ids.append(i)
    ss()[f"zn_x1_{i}"], ss()[f"zn_x2_{i}"], ss()[f"zn_k_{i}"] = float(x1), float(x2), float(k)


def apply_preset(name):
    s = ss(); P = PRESETS[name]; U = UNITS[s.unit]
    lf, ff = U["lf"], U["ff"]
    clear_keys(["sup_", "ld_", "ldk_", "zn_"])
    s.sup_ids, s.load_ids, s.zone_ids = [], [], []
    s.L = P["L"] * lf
    s.EI_val = P["EI"] * ff * lf ** 2
    s.E_val = 200.0 * U["ef"]                       # 200 GPa steel
    s.I_val = P["EI"] * 5000.0 * U["if_"]            # I in mm^4 so that E*I = EI
    for typ, xv in P["supports"]:
        i = new_id(); s.sup_ids.append(i); set_sup(i, typ, xv * lf)
    for kind, v in P["loads"]:
        conv = {"P": ff, "w": ff / lf, "w1": ff / lf, "w2": ff / lf, "x": lf, "x1": lf, "x2": lf, "M": ff * lf}
        set_load(kind, {k: val * conv[k] for k, val in v.items()})
    for a, b, k in P["zones"]:
        set_zone(a * lf, b * lf, k)
    s.ei_mode = "Stepped / Varying EI" if P["zones"] else "Constant EI"
    s.ei_input = "Direct EI value"
    s.show_vm = None
    s.pop("_cache", None)
    save_state()


def on_unit_change():
    s = ss(); old, new = UNITS[s.prev_unit], UNITS[s.unit]
    r = lambda k: new[k] / old[k]
    lf, ff = r("lf"), r("ff")
    s.L = s.L * lf
    for i in s.sup_ids:
        s[f"sup_x_{i}"] = s[f"sup_x_{i}"] * lf
    for i in s.load_ids:
        for f in LOAD_FIELDS[s[f"ldk_{i}"]]:
            fac = {"P": ff, "w": ff / lf, "w1": ff / lf, "w2": ff / lf, "x": lf, "x1": lf, "x2": lf, "M": ff * lf}[f]
            s[f"ld_{f}_{i}"] = s[f"ld_{f}_{i}"] * fac
    for i in s.zone_ids:
        s[f"zn_x1_{i}"] *= lf; s[f"zn_x2_{i}"] *= lf
    s.EI_val *= ff * lf ** 2; s.E_val *= r("ef"); s.I_val *= r("if_")
    s.prev_unit = s.unit
    s.pop("_cache", None)


def on_L_change():
    s = ss(); s.L = max(float(s.L), 1e-6)
    for i in s.sup_ids:
        v = min(max(s[f"sup_x_{i}"], 0.0), s.L); s[f"sup_x_{i}"] = v; s[f"sup_s_{i}"] = int(round(v / s.L * 1000))
    for i in s.load_ids:
        for f in LOAD_FIELDS[s[f"ldk_{i}"]]:
            if f.startswith("x"):
                s[f"ld_{f}_{i}"] = min(max(s[f"ld_{f}_{i}"], 0.0), s.L)
    for i in s.zone_ids:
        for f in ("x1", "x2"):
            s[f"zn_{f}_{i}"] = min(max(s[f"zn_{f}_{i}"], 0.0), s.L)


def sup_num_changed(i):
    s = ss(); v = min(max(s[f"sup_x_{i}"], 0.0), s.L)
    s[f"sup_x_{i}"] = v; s[f"sup_s_{i}"] = int(round(v / s.L * 1000))


def sup_sld_changed(i):
    s = ss(); s[f"sup_x_{i}"] = s[f"sup_s_{i}"] / 1000.0 * s.L


def add_support():
    s = ss(); i = new_id(); s.sup_ids.append(i)
    set_sup(i, s.new_sup_type, s.L * 0.5)


def del_support(i):
    s = ss(); s.sup_ids.remove(i); clear_keys([f"sup_t_{i}", f"sup_x_{i}", f"sup_s_{i}"])


def add_load():
    s = ss(); L = s.L; U = UNITS[s.unit]; ff, lf = U["ff"], U["lf"]
    k = s.new_load_kind
    defaults = {"point": dict(P=10 * ff, x=L / 2), "udl": dict(w=10 * ff / lf, x1=0.0, x2=L),
                "trap": dict(w1=0.0, w2=10 * ff / lf, x1=0.0, x2=L), "moment": dict(M=10 * ff * lf, x=L / 2)}
    set_load(k, defaults[k])


def del_load(i):
    s = ss(); s.load_ids.remove(i); clear_keys([f"ld_{f}_{i}" for f in ("P", "w", "w1", "w2", "x", "x1", "x2", "M")] + [f"ldk_{i}"])


def add_zone():
    set_zone(0.0, ss().L / 2, 2.0)


def del_zone(i):
    s = ss(); s.zone_ids.remove(i); clear_keys([f"zn_x1_{i}", f"zn_x2_{i}", f"zn_k_{i}"])


def init_state():
    s = ss()
    if "init" in s:
        return
    s.init = True; s.step = 1; s.unit = list(UNITS)[0]; s.prev_unit = s.unit; s.next_id = 0
    s.sup_ids, s.load_ids, s.zone_ids = [], [], []
    s.ei_sym = False; s.show_vm = None; s.new_sup_type = "roller"; s.new_load_kind = "point"
    s.L = 8.0
    apply_preset(list(PRESETS)[0])


def get_model():
    s = ss(); U = UNITS[s.unit]
    L = max(float(s.L), 1e-6)
    cl = lambda v: min(max(float(v), 0.0), L)
    sup = sorted([dict(id=i, type=s[f"sup_t_{i}"], x=cl(s[f"sup_x_{i}"])) for i in s.sup_ids], key=lambda d: d["x"])
    loads = []
    for i in s.load_ids:
        k = s[f"ldk_{i}"]; d = dict(id=i, kind=k)
        for f in LOAD_FIELDS[k]:
            v = float(s[f"ld_{f}_{i}"]); d[f] = cl(v) if f.startswith("x") else v
        loads.append(d)
    zones = []
    if s.ei_mode == "Stepped / Varying EI":
        zones = [dict(id=i, x1=cl(s[f"zn_x1_{i}"]), x2=cl(s[f"zn_x2_{i}"]), k=float(s[f"zn_k_{i}"])) for i in s.zone_ids]
    EI = float(s.EI_val) if s.ei_input == "Direct EI value" else float(s.E_val) * float(s.I_val) * U["ei_conv"]
    return dict(unit=s.unit, U=U, L=L, supports=sup, loads=loads, zones=zones, EI=EI, ei_sym=bool(s.ei_sym),
                E=float(s.E_val), I=float(s.I_val))


def model_key(m):
    return repr((m["unit"], m["L"], [(d["type"], d["x"]) for d in m["supports"]],
                 [tuple(sorted((k, v) for k, v in d.items() if k != "id")) for d in m["loads"]],
                 [(d["x1"], d["x2"], d["k"]) for d in m["zones"]], m["EI"], m["ei_sym"]))


def get_res(m):
    key = model_key(m)
    c = ss().get("_cache")
    if c and c[0] == key:
        return c[1]
    res = analyze(m)
    ss()._cache = (key, res); ss()._parts_cache = None
    return res


# =============================================================================
# 9.  UI HELPERS
# =============================================================================
def badge(n, text):
    st.markdown(f"<span style='background:#1f6feb;color:#fff;padding:4px 14px;border-radius:14px;font-weight:600;font-size:0.85rem'>Step {n} of 4</span>"
                f"&nbsp;&nbsp;<span style='color:#57606a'>{text}</span>", unsafe_allow_html=True)


import inspect as _inspect
_STRETCH = ({"width": "stretch"} if "width" in _inspect.signature(st.button).parameters
            and "stretch" in str(_inspect.signature(st.button).parameters["width"].annotation) else {"use_container_width": True})


def plot(fig, key):
    st.plotly_chart(fig, key=key, config=CFG, **_STRETCH)


def tex_unit(s):
    return (s.replace("·", r"\cdot ").replace("²", "^2").replace("⁴", "^4"))


# ---------------------------------------------------------------- Screen 1
def screen1():
    badge(1, "Welcome")
    st.title("Hello & Welcome to the Conjugate Beam Solver")
    with st.container(border=True):
        st.markdown(
            "The **Conjugate Beam Method** turns a real beam into a fictitious *conjugate* beam of the same length that is loaded with the "
            "real beam's bending-moment diagram divided by stiffness, **M/EI**. "
            "In the conjugate beam, the **shear V\\*** equals the real **slope θ** and the **bending moment M\\*** equals the real **deflection Δ** — "
            "so finding slopes and deflections becomes an ordinary statics problem. "
            "It applies to **statically determinate** beams, and this app does the whole job for you, step by step and fully offline.")
        c1, c2 = st.columns(2)
        with c1:
            st.latex(r"V^{*}(x)=\theta(x)")
        with c2:
            st.latex(r"M^{*}(x)=\Delta(x)")
        st.caption("Four quick steps:  1 Welcome → 2 Draw your beam → 3 Determinacy check → 4 Conjugate beam solution.")
    st.button("Next → Draw Your Beam", type="primary", on_click=go_step, args=(2,), **_STRETCH)


# ---------------------------------------------------------------- Screen 2
def screen2():
    s = ss()
    st.button("← Back to Intro", on_click=go_step, args=(1,))
    badge(2, "Draw your beam — the drawing updates live")
    st.title("Draw Your Beam")
    m = get_model(); U = m["U"]
    ST = build_stations(m)
    plot(beam_fig(m, ST, 360, title="Live beam drawing — stations A, B, C, … are assigned automatically"), "live_beam")
    errs = validate(m)
    for e in errs:
        st.warning(e)
    with st.expander("Station table (auto-labelled left → right)", expanded=False):
        st.table([{"Station": ST["lab"][X], f"x ({U['L']})": g4(f), "What is there": ST["desc"][X]} for X, f in zip(ST["xs"], ST["xf"])])

    with st.container(border=True):
        st.subheader("1 · Units, length and stiffness")
        c1, c2, c3 = st.columns([2, 1.3, 1.3])
        c1.selectbox("Unit system", list(UNITS), key="unit", on_change=on_unit_change,
                     help="Switch anytime — every stored value is converted automatically.")
        c2.number_input(f"Beam length L ({U['L']})", min_value=1e-6, key="L", format="%.6g", on_change=on_L_change,
                        help="Total length of the beam from the left end (x = 0) to the right end (x = L).")
        c3.checkbox("Symbolic EI mode", key="ei_sym", help="Show θ and Δ as numbers divided by EI (e.g. −125.0/EI).")
        c1, c2 = st.columns(2)
        c1.radio("Flexural rigidity", ["Constant EI", "Stepped / Varying EI"], key="ei_mode", horizontal=True,
                 help="Stepped EI lets you define stiffness zones such as 2EI or 0.5EI.")
        c2.radio("EI entry", ["Direct EI value", "Separate E and I"], key="ei_input", horizontal=True)
        if s.ei_sym:
            st.info("Symbolic mode: no numeric EI is needed. Zone multipliers (2EI, 0.5EI …) are still used.")
        elif s.ei_input == "Direct EI value":
            st.number_input(f"EI ({U['EI']})", min_value=1e-12, key="EI_val", format="%.6g")
            st.caption("EI = modulus of elasticity × moment of inertia. Larger EI → stiffer beam → smaller deflection.")
        else:
            a, b = st.columns(2)
            a.number_input(f"E ({U['E']})", min_value=1e-12, key="E_val", format="%.6g")
            b.number_input(f"I ({U['I']})", min_value=1e-12, key="I_val", format="%.6g")
            st.caption(f"EI = E·I = {g4(m['EI'])} {U['EI']} (converted automatically).")
        if s.ei_mode == "Stepped / Varying EI":
            st.markdown("**Stiffness zones** (outside any zone the beam has 1·EI)")
            for i in list(s.zone_ids):
                c = st.columns([1.2, 1.2, 1.2, 0.6])
                c[0].number_input(f"x₁ ({U['L']})", min_value=0.0, key=f"zn_x1_{i}", format="%.6g")
                c[1].number_input(f"x₂ ({U['L']})", min_value=0.0, key=f"zn_x2_{i}", format="%.6g")
                c[2].number_input("Multiplier k  (k·EI)", min_value=1e-6, key=f"zn_k_{i}", format="%.4g")
                c[3].button("🗑", key=f"zdel_{i}", on_click=del_zone, args=(i,))
            st.button("➕ Add stiffness zone", on_click=add_zone)

    with st.container(border=True):
        st.subheader("2 · Supports, reactions and hinges")
        st.caption("Each support has a numeric distance **and** a slider. Fixed / Guided supports must be at an end. "
                   "Guided = no rotation, no horizontal movement, free to slide vertically.")
        for d in m["supports"]:
            i = d["id"]
            with st.container(border=True):
                c = st.columns([1.6, 1.2, 2.6, 0.5])
                c[0].selectbox("Type", SUP_CODES, key=f"sup_t_{i}", format_func=lambda k: SUP_LABEL[k])
                c[1].number_input(f"x ({U['L']})", min_value=0.0, key=f"sup_x_{i}", format="%.6g", on_change=sup_num_changed, args=(i,))
                c[2].slider("Slide along beam (0 → L)", 0, 1000, key=f"sup_s_{i}", format="%d‰", on_change=sup_sld_changed, args=(i,))
                c[3].button("🗑", key=f"sdel_{i}", on_click=del_support, args=(i,), help="Delete")
        c = st.columns([2, 1])
        c[0].selectbox("New support / hinge type", SUP_CODES, key="new_sup_type", format_func=lambda k: SUP_LABEL[k])
        c[1].write(""); c[1].button("➕ Add support", on_click=add_support, **_STRETCH)

    with st.container(border=True):
        st.subheader("3 · Loads")
        st.caption("P, w positive = downward.  M₀ positive = clockwise (↻).")
        lab = {"point": f"P ({U['F']})", "w": f"w ({U['w']})", "w1": f"w₁ ({U['w']})", "w2": f"w₂ ({U['w']})", "M": f"M₀ ({U['Mo']})"}
        for ld in m["loads"]:
            i = ld["id"]
            with st.container(border=True):
                fields = LOAD_FIELDS[ld["kind"]]
                c = st.columns([1.5] + [1] * len(fields) + [0.5])
                c[0].markdown(f"**{LOAD_LABEL[ld['kind']]}**")
                for j, f in enumerate(fields):
                    if f.startswith("x"):
                        c[j + 1].number_input(f"{f.replace('x', 'x')} ({U['L']})", min_value=0.0, key=f"ld_{f}_{i}", format="%.6g")
                    else:
                        c[j + 1].number_input(lab.get(f, f"{f} ({U['F']})") if f != "P" else lab["point"], key=f"ld_{f}_{i}", format="%.6g")
                c[-1].button("🗑", key=f"ldel_{i}", on_click=del_load, args=(i,))
        c = st.columns([2, 1])
        c[0].selectbox("New load type", list(LOAD_LABEL), key="new_load_kind", format_func=lambda k: LOAD_LABEL[k])
        c[1].write(""); c[1].button("➕ Add load", on_click=add_load, **_STRETCH)

    with st.container(border=True):
        st.subheader("Quick presets")
        cols = st.columns(4)
        for col, name in zip(cols, PRESETS):
            col.button(name, key=f"pre_{name}", on_click=apply_preset, args=(name,), **_STRETCH)
    st.button("Check Determinacy →", type="primary", on_click=go_step, args=(3,), **_STRETCH)


# ---------------------------------------------------------------- Screen 3
def screen3():
    st.button("← Back to Edit Beam", on_click=go_step, args=(2,))
    badge(3, "Is the beam statically determinate and stable?")
    st.title("Static Determinacy & Stability Check")
    m = get_model(); U = m["U"]; ST = build_stations(m)
    plot(beam_fig(m, ST, 330, title="Your beam"), "beam3")
    D = determinacy(m, ST)
    st.subheader("Step-by-step check")
    st.markdown("**1. Support reactions (unknowns) and their distances**")
    if not D["rows"]:
        st.warning("No supports have been placed.")
    for k, r in enumerate(D["rows"], 1):
        kind = SUP_NAME[r["type"]]
        extra = r"\;(\text{hinge: } c=1)" if r["type"] == "hinge" else ""
        st.latex(rf"\text{{Support {r['st']}: {kind} at }} x={g4(r['x'])}\,\text{{{U['L']}}}\;\rightarrow\; r_{{{k}}}={r['r']}{extra}")
    st.markdown("**2. Count reactions and equilibrium equations**")
    terms = " + ".join(str(r["r"]) for r in D["rows"]) or "0"
    st.latex(rf"r=\sum r_i = {terms} = {D['r']}")
    st.latex(rf"c = {D['c']}\;\text{{(internal hinge condition equations)}}")
    st.latex(rf"\text{{Available equations}} = 3 + c = 3 + {D['c']} = {D['eqn']}")
    st.markdown("**3. Compare r with 3 + c**")
    sym = {"determinate": "=", "indeterminate": ">", "unstable": "<"}.get(D["status"], "?")
    st.latex(rf"r = {D['r']} \;\; {sym} \;\; 3+c = {D['eqn']}")
    st.markdown("**4. Geometric stability check**")
    for e in D["errors"]:
        st.error(e)
    for n in D["notes"]:
        st.warning(n)
    if not D["errors"] and not D["notes"] and D["status"] == "determinate":
        st.write("✓ No duplicate supports, restraint is sufficient and the equilibrium equations are solvable (no mechanism).")
    st.divider()
    if D["status"] == "determinate":
        st.success("Statically Determinate & Stable ($r = 3 + c$)")
        st.button("Next → Proceed to Conjugate Beam Calculation", type="primary", on_click=go_step, args=(4,), **_STRETCH)
    else:
        st.error("We cannot proceed to calculation: This beam is statically indeterminate (or unstable). "
                 "The Conjugate Beam Method only applies to statically determinate beams.")
        st.button("← Modify Beam Supports", type="primary", on_click=go_step, args=(2,), **_STRETCH)


# ---------------------------------------------------------------- Screen 4
def reset_all():
    apply_preset(list(PRESETS)[0]); go_step(2)


def screen4():
    s = ss()
    c = st.columns([1, 1, 4])
    c[0].button("← Back to Determinacy Check", on_click=go_step, args=(3,))
    c[1].button("Start New Beam", on_click=reset_all)
    badge(4, "Conjugate beam calculation")
    st.title("Conjugate Beam Solution")
    m = get_model(); U = m["U"]; ST = build_stations(m)
    D = determinacy(m, ST)
    if D["status"] != "determinate":
        st.error("The beam is no longer statically determinate/stable. Please go back and fix it."); return
    try:
        res = get_res(m)
    except AnalysisError as e:
        st.error(str(e)); return
    xs, lab = res["xs"], ST["lab"]
    method = st.radio("Solution method", ["A · Moment Diagram by Parts (Area-Moment / Centroid method)", "B · Composite / Piecewise Polynomial Integration"],
                      horizontal=False, key="method")
    useA = method.startswith("A")
    parts, ref_lab = None, ""
    if useA:
        n = len(xs)
        if s.get("ref_sel", 0) >= n:
            s.ref_sel = 0
        opts = list(range(n))
        fmt = lambda i: f"Point {lab[xs[i]]} — {ST['desc'][xs[i]]} (x = {g4(ST['xf'][i])} {U['L']})"
        ri = st.selectbox("Reference point for the moment diagram by parts", opts, format_func=fmt, key="ref_sel",
                          help="Everything left of this point and everything right of it is treated as a cantilever fixed at this point.")
        ref_lab = lab[xs[ri]]
        pc = s.get("_parts_cache")
        if not pc or pc[0] != (model_key(m), ri):
            s._parts_cache = ((model_key(m), ri), by_parts(res, ri))
        parts = s._parts_cache[1]
    conj = parts["conj"] if parts else res["conjB"]
    prof = conj["prof"]
    dfac, dU, dfac2, dU2 = unit_conv(m)
    sym = m["ei_sym"]

    # ---------- four diagrams
    st.subheader("Diagrams")
    plot(beam_fig(m, ST, 380, reactions=reaction_strings(res), title="(1) Real beam with support reactions"), "d1")
    plot(conj_fig(res, parts, 340, title="(2) Conjugate beam loaded with M/EI" + (" — individual parts shown" if parts else "")), "d2")
    probe = ss().get("probe", 500)
    xp = probe / 1000.0 * m["L"]
    th_p, de_p = value_at(res, prof["segs"], "V", xp), value_at(res, prof["segs"], "M", xp)
    thlab = "θ·EI (rad·EI)" if sym else "θ (rad)"
    delab = f"Δ·EI ({dU}·EI)" if sym else f"Δ ({dU})"
    plot(curve_fig(res, prof["segs"], "V", 1.0, thlab, "#2e86c1", "(3) Slope θ(x) = V*(x)" + ("   [EI = 1]" if sym else ""), probe=(xp, th_p)), "d3")
    plot(curve_fig(res, prof["segs"], "M", dfac, delab, "#c0392b", "(4) Deflection Δ(x) = M*(x)" + ("   [EI = 1]" if sym else ""), probe=(xp, de_p * dfac)), "d4")
    with st.container(border=True):
        st.markdown("**Probe any position x**")
        st.slider("Position x along the beam (0 → L, in ‰ of L)", 0, 1000, 500, key="probe", format="%d‰")
        xp = ss().probe / 1000.0 * m["L"]
        th_p, de_p = value_at(res, prof["segs"], "V", xp), value_at(res, prof["segs"], "M", xp)
        seg = next((sg for sg in prof["segs"] if float(sg["xa"]) - 1e-12 <= xp <= float(sg["xb"]) + 1e-12), prof["segs"][-1])
        st.write(f"x = **{g4(xp)} {U['L']}** (segment {seg_name(res, seg)})")
        if sym:
            thx = sp.simplify(seg["V"].subs(x, Rr(xp)) * res["EIs"]); dex = sp.simplify(seg["M"].subs(x, Rr(xp)) * res["EIs"])
            st.latex(rf"\theta = \dfrac{{{tex(thx)}}}{{EI}}\ \text{{rad}},\qquad \Delta = \dfrac{{{tex(dex * dfac)}}}{{EI}}\ \text{{{dU}}}")
        else:
            a, b, c3 = st.columns(3)
            a.metric("Slope θ (rad)", g4(th_p)); b.metric("Slope θ (deg)", g4(np.degrees(th_p)))
            c3.metric(f"Deflection Δ ({dU})", g4(de_p * dfac))
            if dU2:
                st.caption(f"Δ = {g4(de_p * dfac2)} {dU2}")

    # ---------- solution
    st.subheader("Complete step-by-step solution")
    st.markdown(f"**Unit system:** {m['unit']} · **EI** = " + ("symbolic" if sym else f"{g4(m['EI'])} {U['EI']}") + " · Positive θ = counter-clockwise, positive Δ = upward.")
    st.markdown("#### Step 1 — Real beam reactions")
    st.latex(r"\sum F_y = 0:\quad " + tex(res["real0"]["Vp"][-1]) + " = 0")
    st.latex(rf"\sum M_{{{lab[xs[-1]]}}} = 0:\quad " + tex(res["real0"]["Mp"][-1]) + " = 0")
    for i, X in enumerate(xs):
        if any(s_["type"] == "hinge" and Rr(s_["x"]) == X for s_ in m["supports"]):
            st.latex(rf"M_{{{lab[X]}}}^{{\text{{left}}}} = 0\ (\text{{hinge}}):\quad " + tex(res["real0"]["Mm"][i]) + " = 0")
    for ri_ in res["rinfo"]:
        st.latex(sp.latex(ri_["sym"]) + " = " + tex(ri_["val"]) + (r"\ \text{" + U["F"] + "}" if ri_["kind"] == "R" else r"\ \text{" + tex_unit(U["Mo"]) + "}") + r"\qquad(\text{+ is "
                 + ("upward" if ri_["kind"] == "R" else "clockwise") + ")")
    st.markdown("#### Step 2 — Bending moment M(x) (sagging +) and M/EI")
    for sg, me, k in zip(res["real"]["segs"], res["ME"], ST["seg_k"]):
        nm = seg_name(res, sg)
        st.latex(rf"M_{{{nm}}}(x) = " + tex(sg["M"]) + rng_tex(res, sg))
        ktxt = "" if k == 1 else rf"\;(\text{{EI}}\to {g4(float(k))}EI)"
        st.latex(rf"\left[\frac{{M}}{{EI}}\right]_{{{nm}}} = " + tex(me) + ktxt)

    if useA:
        st.markdown(f"#### Step 3 — Moment diagram by parts (reference point {ref_lab}, x = {g4(float(xs[parts['ref']]))} {U['L']})")
        st.caption("Loads/reactions left of the reference cantilever toward it from the left, loads/reactions to its right cantilever toward it from the right. "
                   "A distributed load is split into ‘(+)’ and ‘(−)’ spandrels that start at the reference point. Parts crossing an EI step are split there. "
                   "Area of a full spandrel: A = b·h/((n+1)·k·EI); centroid x̄ measured from the reference point = b/(n+2).")
        plot(parts_fig(res, parts), "parts")
        sc = (lambda v: float(sp.sympify(v * res["EIs"]).subs(res["EIs"], 1))) if sym else (lambda v: float(v))
        rows = []
        for p in parts["pieces"]:
            rows.append({"#": p["tag"], "Part": p["name"], "Shape": p["shape"], "Degree n": p["n"],
                         "From–To": f"{lab[p['pa']]}–{lab[p['pb']]}", f"Base b ({U['L']})": g4(float(p["b"])),
                         "Peak h (M)": g4(float(p["h"])), "EI factor": g4(float(p["k"])),
                         "Area A" + (" (×1/EI)" if sym else ""): g4(sc(p["A"]), 6),
                         f"x̄ ({U['L']})": g4(float(p["xbar"]), 6), "A·x̄" + (" (×1/EI)" if sym else ""): g4(sc(p["Ax"]), 6),
                         "Area formula": "bh/((n+1)·k·EI)" if p["pure"] else "∫ (zone piece)"})
        st.table(rows)
        sumA = sum((p["A"] for p in parts["pieces"]), sp.Integer(0)); sumAx = sum((p["Ax"] for p in parts["pieces"]), sp.Integer(0))
        st.latex(r"\sum A_i = " + tex(sumA) + r"\qquad \sum A_i\bar{x}_i = " + tex(sumAx))
        st.markdown("#### Step 4 — Conjugate beam supports and reactions")
        st.latex(r"\sum F^*_y = 0:\quad " + tex(parts["conj"]["eqs"][0]) + " = 0")
        st.latex(rf"\sum M^*_{{{lab[xs[0]]}}}\ \text{{(about the right end)}} = 0:\quad " + tex(parts["conj"]["eqs"][1]) + " = 0")
    else:
        st.markdown("#### Step 3 — Conjugate beam supports and reactions")
        st.latex(r"\sum F^*_y = 0:\quad " + tex(res["conjB"]["eqs"][0]) + " = 0")
        st.latex(r"\sum M^* = 0:\quad " + tex(res["conjB"]["eqs"][1]) + " = 0")
    mapping = ["Real **fixed** end ↔ conjugate **free** end", "Real **free** end ↔ conjugate **fixed** end",
               "Real **pin/roller at an end** ↔ conjugate **pin/roller**", "Real **interior support** ↔ conjugate **internal hinge**",
               "Real **internal hinge** ↔ conjugate **interior roller**", "Real **guided end** ↔ conjugate **guided end**"]
    with st.expander("Real → conjugate support conversion rules"):
        st.markdown("\n".join("- " + t for t in mapping))
    hid = [xs.index(h) for h in res["conj_layout"][2]]
    for i in hid:
        st.latex(rf"M^*_{{{lab[xs[i]]}'}}\,(\text{{hinge}}) = 0:\quad " + tex((parts["conj"] if parts else res["conjB"])["eqs"][2 + hid.index(i)]) + " = 0")
    for k_, v_ in conj["sol"].items():
        st.latex(sp.latex(k_) + " = " + tex(v_))

    st.markdown(f"#### Step {'5' if useA else '4'} — Slope θ(x) = V*(x) and deflection Δ(x) = M*(x)")
    sp_s = sp.Symbol("s")
    for i, sg in enumerate(prof["segs"]):
        nm = seg_name(res, sg); xa_l = lab[sg["xa"]]
        v0, m0 = prof["Vp"][i], prof["Mp"][i]
        st.markdown(f"**Segment {nm}**  ({g4(float(sg['xa']))} ≤ x ≤ {g4(float(sg['xb']))} {U['L']})")
        st.latex(rf"\theta_{{{nm}}}(x)=V^*_{{{nm}}}(x)=V^*_{{{xa_l}'}}{{}}^{{+}}+\int_{{{g4(float(sg['xa']))}}}^{{x}}\frac{{M}}{{EI}}\,ds = "
                 + tex(v0) + r" + \int_{" + g4(float(sg["xa"])) + r"}^{x}\left(" + tex(res["ME"][i].subs(x, sp_s)) + r"\right)ds")
        st.latex(r"\theta_{" + nm + "}(x) = " + tex(sg["V"]))
        st.latex(rf"\Delta_{{{nm}}}(x)=M^*_{{{nm}}}(x)=M^*_{{{xa_l}'}}{{}}^{{+}}+\int_{{{g4(float(sg['xa']))}}}^{{x}}\theta\,ds = "
                 + tex(m0) + r" + \int_{" + g4(float(sg["xa"])) + r"}^{x}\left(" + tex(sg["V"].subs(x, sp_s)) + r"\right)ds")
        st.latex(r"\Delta_{" + nm + "}(x) = " + tex(sg["M"]))
    if useA:
        st.markdown("**Cut-section check from the parts (θ and Δ just left of each station)**")
        for t in parts["st_terms"]:
            X = xs[t["i"]]; L_ = lab[X]
            if t["th"]:
                names = " + ".join(n.replace("A_", "A_") for n, _ in t["th"]); vals = " + ".join(f"({tex(v)})" for _, v in t["th"])
                tot = sum((v for _, v in t["th"]), sp.Integer(0))
                st.latex(rf"\theta_{{{L_}}} = {names} = {vals} = {tex(tot)}")
            tot2 = sum((v for _, v in t["de"]), sp.Integer(0))
            st.latex(rf"\Delta_{{{L_}}} = \sum(\text{{conjugate forces}}\times\text{{arms to }}{L_}\,) = {tex(tot2)}")
        net = res["conjB"]["prof"]["segs"]
        same = all(sp.expand(a["M"] - b["M"]) == 0 and sp.expand(a["V"] - b["V"]) == 0 for a, b in zip(prof["segs"], net))
        (st.success if same else st.error)("Check: by-parts result " + ("matches" if same else "DOES NOT match") + " the piecewise-integration result (θ and Δ identical on every segment).")

    st.markdown("#### Results at the stations")
    st.table(station_table(res, conj))
    if not sym:
        X_, Y_ = seg_xy(res, prof["segs"], "M", dfac)
        k = int(np.argmax(np.abs(Y_)))
        st.info(f"Maximum |Δ| = **{g4(abs(Y_[k]))} {dU}** at x ≈ {g4(X_[k])} {U['L']}.")

    # ---------- downloads
    figs = [beam_fig(m, ST, 380, reactions=reaction_strings(res), title="Real beam"), conj_fig(res, parts, 340, title="Conjugate beam"),
            curve_fig(res, prof["segs"], "V", 1.0, thlab, "#2e86c1", "Slope θ(x)"), curve_fig(res, prof["segs"], "M", dfac, delab, "#c0392b", "Deflection Δ(x)")]
    mname = "Moment diagram by parts" if useA else "Piecewise polynomial integration"
    rtxt = build_report_text(res, mname, parts, ref_lab)
    with st.container(border=True):
        st.markdown("**Download Solution Report (.html / .txt)** — completely self-contained, inline CSS only, works offline.")
        embed = st.checkbox("Embed interactive diagrams in the .html (adds ≈ 4 MB of inlined plotly.js)", value=True, key="embed")
        c1, c2 = st.columns(2)
        html_doc = build_report_html(res, mname, parts, ref_lab, figs if embed else [])
        c1.download_button("⬇ Download report (.html)", html_doc, "conjugate_beam_report.html", "text/html", **_STRETCH)
        c2.download_button("⬇ Download report (.txt)", rtxt, "conjugate_beam_report.txt", "text/plain", **_STRETCH)

    # ---------- V & M prompt
    with st.container(border=True):
        st.subheader("Would you like us to show the Shear and Moment Diagram of this beam?")
        c1, c2, _ = st.columns([1.3, 1, 3])
        if c1.button("Yes, Show V & M Diagrams", type="primary"):
            s.show_vm = True
        if c2.button("No, Thanks"):
            s.show_vm = False
        if s.show_vm is False:
            st.caption("No problem — you can change your mind anytime.")
    if s.show_vm:
        st.subheader("Real Shear Force V(x) and Bending Moment M(x)")
        segs = res["real"]["segs"]
        plot(curve_fig(res, segs, "V", 1.0, f"V ({U['F']})", "#27ae60", "Shear force V(x)", 270, extremes=True), "dV")
        plot(curve_fig(res, segs, "M", 1.0, f"M ({U['Mo']})", "#8e44ad", "Bending moment M(x) (sagging +)", 270, extremes=True), "dM")
        cands = vm_extremes(res)
        if cands:
            mx = max(cands, key=lambda c: c[1]); mn = min(cands, key=lambda c: c[1])
            vmx = max(cands, key=lambda c: abs(c[2]))
            st.info(f"Peak positive M = **{g4(mx[1])} {U['Mo']}** at x = {g4(mx[0])} {U['L']}  ·  Peak negative M = **{g4(mn[1])} {U['Mo']}** at x = {g4(mn[0])} {U['L']}  ·  "
                    f"Largest |V| = **{g4(abs(vmx[2]))} {U['F']}** at x = {g4(vmx[0])} {U['L']}")
        st.markdown("**Equations used** (V = sum of upward forces to the left of the cut, M = V integrated; M′ = V)")
        for sg in segs:
            nm = seg_name(res, sg)
            st.latex(rf"V_{{{nm}}}(x) = " + tex(sg["V"]) + r"\qquad M_{" + nm + "}(x) = " + tex(sg["M"]) + rng_tex(res, sg))


# =============================================================================
# 10.  MAIN
# =============================================================================
def main():
    st.set_page_config(page_title="Conjugate Beam Solver", page_icon="🏗️", layout="wide")
    init_state()
    step = ss().step
    restore_state(overwrite=(ss().get("_last_step") != step))   # screen change -> shadow copy is the truth
    ss()["_last_step"] = step
    {1: screen1, 2: screen2, 3: screen3, 4: screen4}[step]()
    if step == 2:                       # only the edit screen can change the beam
        save_state()
    st.divider()
    st.caption("Offline app — streamlit · plotly · numpy · sympy. No internet connection is used at runtime.")


if __name__ == "__main__":
    main()
