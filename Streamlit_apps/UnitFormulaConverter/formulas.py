"""
🧪 Lab formula solvers (a tab in InkConvert).

Pick a formula, choose which variable to solve for, fill in the rest (each with its own unit).
To add a formula, add one entry to FORMULAS at the bottom — no other code changes needed.
"""

import math

import streamlit as st


# ----------------------------------------------------------------------------
# Units: label -> (family, to_base, from_base).  Only same-family units can be mixed.
# ----------------------------------------------------------------------------
def lin(family, factor):
    return (family, lambda x: x * factor, lambda x: x / factor)


UNITS = {
    "vol": {  # base: litre
        "L": lin("vol", 1), "mL": lin("vol", 1e-3), "µL": lin("vol", 1e-6),
        "nL": lin("vol", 1e-9), "m³": lin("vol", 1e3),
    },
    "conc": {  # base: M (molar) | g/L (mass) | fraction (v/v) | X (stock multiples)
        "M": lin("molar", 1), "mM": lin("molar", 1e-3), "µM": lin("molar", 1e-6),
        "nM": lin("molar", 1e-9), "pM": lin("molar", 1e-12),
        "g/L": lin("mass", 1), "mg/mL": lin("mass", 1), "µg/mL": lin("mass", 1e-3),
        "mg/L": lin("mass", 1e-3), "ng/µL": lin("mass", 1e-3), "ng/mL": lin("mass", 1e-6),
        "% (w/v)": lin("mass", 10),
        "% (v/v)": lin("vv", 0.01),
        "X": lin("x", 1),
    },
    "molar": {  # base: M
        "M": lin("molar", 1), "mM": lin("molar", 1e-3), "µM": lin("molar", 1e-6), "nM": lin("molar", 1e-9),
    },
    "mass": {  # base: g
        "g": lin("mass", 1), "mg": lin("mass", 1e-3), "µg": lin("mass", 1e-6),
        "ng": lin("mass", 1e-9), "kg": lin("mass", 1e3),
    },
    "mw": {  # base: g/mol
        "g/mol": lin("mw", 1), "kDa": lin("mw", 1e3), "Da": lin("mw", 1),
    },
    "amount": {  # base: mol
        "mol": lin("amt", 1), "mmol": lin("amt", 1e-3), "µmol": lin("amt", 1e-6), "nmol": lin("amt", 1e-9),
    },
    "pressure": {  # base: Pa
        "atm": lin("p", 101325), "kPa": lin("p", 1e3), "Pa": lin("p", 1), "bar": lin("p", 1e5),
        "mmHg": lin("p", 133.322368), "torr": lin("p", 133.322368), "psi": lin("p", 6894.757),
    },
    "temp": {  # base: kelvin
        "K": ("t", lambda x: x, lambda x: x),
        "°C": ("t", lambda x: x + 273.15, lambda k: k - 273.15),
        "°F": ("t", lambda x: (x - 32) * 5 / 9 + 273.15, lambda k: (k - 273.15) * 9 / 5 + 32),
        "°R": ("t", lambda x: x * 5 / 9, lambda k: k * 9 / 5),
    },
    "length": {  # base: cm
        "cm": lin("len", 1), "mm": lin("len", 0.1), "m": lin("len", 100), "µm": lin("len", 1e-4),
    },
    "eps": {  # base: M⁻¹cm⁻¹
        "M⁻¹cm⁻¹": lin("eps", 1), "L/(mol·cm)": lin("eps", 1), "mM⁻¹cm⁻¹": lin("eps", 1e3),
    },
    "abs": {"AU": lin("abs", 1)},
    "density": {  # base: g/mL
        "g/mL": lin("rho", 1), "g/cm³": lin("rho", 1), "kg/L": lin("rho", 1),
        "g/L": lin("rho", 1e-3), "kg/m³": lin("rho", 1e-3), "mg/mL": lin("rho", 1e-3),
    },
}


# ----------------------------------------------------------------------------
# Formatting helpers
# ----------------------------------------------------------------------------
def fmt(x: float) -> str:
    if x == 0:
        return "0"
    if abs(x) >= 1e12 or abs(x) < 1e-6:
        return f"{x:.6e}"
    return f"{x:,.8g}"


def tex_num(x: float) -> str:
    s = f"{x:.6g}"
    if "e" in s:
        m, e = s.split("e")
        return rf"{m}\times10^{{{int(e)}}}"
    return s


def tex_unit(u: str) -> str:
    for a, b in (("%", r"\%"), ("µ", r"\mu "), ("⁻¹", "^{-1}"), ("³", "^{3}"),
                 ("°", r"^{\circ}"), ("·", r"\cdot "), (" ", r"\ ")):
        u = u.replace(a, b)
    return rf"\mathrm{{{u}}}"


def auto_vol(liters: float) -> str:
    for unit, f in (("L", 1), ("mL", 1e-3), ("µL", 1e-6), ("nL", 1e-9)):
        if abs(liters) >= f or unit == "nL":
            return f"{fmt(liters / f)} {unit}"


# ----------------------------------------------------------------------------
# Formula definitions.  `eq[target] = (function(base_values), latex_rhs_with_@tokens@)`
# ----------------------------------------------------------------------------
R_PA_L = 8314.462618  # Pa·L / (mol·K)


def dilution_extras(b):
    items, warns = [], []
    if b["C2"] > b["C1"] * (1 + 1e-12):
        warns.append("The final concentration is higher than the stock, so this can't be reached by diluting.")
    elif b["V2"] >= b["V1"]:
        items.append(("Add diluent", auto_vol(b["V2"] - b["V1"])))
    if b["C2"] > 0:
        items.append(("Dilution factor", f"{fmt(b['C1'] / b['C2'])}×"))
    return items, warns


FORMULAS = {
    "Dilution  (C₁V₁ = C₂V₂)": dict(
        id="dilution",
        latex=r"C_1V_1 = C_2V_2",
        about="Find the stock volume, final volume, or either concentration when diluting a solution.",
        vars=[
            dict(key="C1", plain="C₁", sym="C_1", label="Stock concentration", group="conc", unit="mM", value=10.0),
            dict(key="V1", plain="V₁", sym="V_1", label="Stock volume", group="vol", unit="mL", value=10.0),
            dict(key="C2", plain="C₂", sym="C_2", label="Final concentration", group="conc", unit="mM", value=1.0),
            dict(key="V2", plain="V₂", sym="V_2", label="Final volume", group="vol", unit="mL", value=100.0),
        ],
        link=[("C1", "C2")],
        default="V1",
        eq={
            "C1": (lambda v: v["C2"] * v["V2"] / v["V1"], r"\frac{@C2@\times @V2@}{@V1@}"),
            "V1": (lambda v: v["C2"] * v["V2"] / v["C1"], r"\frac{@C2@\times @V2@}{@C1@}"),
            "C2": (lambda v: v["C1"] * v["V1"] / v["V2"], r"\frac{@C1@\times @V1@}{@V2@}"),
            "V2": (lambda v: v["C1"] * v["V1"] / v["C2"], r"\frac{@C1@\times @V1@}{@C2@}"),
        },
        extras=dilution_extras,
    ),
    "Solution prep  (mass = M × V × MW)": dict(
        id="prep",
        latex=r"m = M \times V \times MW",
        about="How much solid to weigh out to make a solution of a given molarity and volume.",
        vars=[
            dict(key="m", plain="m", sym="m", label="Mass of solute", group="mass", unit="g", value=1.0),
            dict(key="M", plain="M", sym="M", label="Molarity", group="molar", unit="mM", value=100.0),
            dict(key="V", plain="V", sym="V", label="Volume", group="vol", unit="mL", value=100.0),
            dict(key="MW", plain="MW", sym="MW", label="Molecular weight", group="mw", unit="g/mol", value=58.44),
        ],
        default="m",
        eq={
            "m": (lambda v: v["M"] * v["V"] * v["MW"], r"@M@\times @V@\times @MW@"),
            "M": (lambda v: v["m"] / (v["V"] * v["MW"]), r"\frac{@m@}{@V@\times @MW@}"),
            "V": (lambda v: v["m"] / (v["M"] * v["MW"]), r"\frac{@m@}{@M@\times @MW@}"),
            "MW": (lambda v: v["m"] / (v["M"] * v["V"]), r"\frac{@m@}{@M@\times @V@}"),
        },
    ),
    "Ideal gas law  (PV = nRT)": dict(
        id="gas",
        latex=r"PV = nRT",
        about="Uses R = 8.314 J/(mol·K). Temperature is converted to kelvin automatically.",
        vars=[
            dict(key="P", plain="P", sym="P", label="Pressure", group="pressure", unit="atm", value=1.0),
            dict(key="V", plain="V", sym="V", label="Volume", group="vol", unit="L", value=22.414),
            dict(key="n", plain="n", sym="n", label="Amount of gas", group="amount", unit="mol", value=1.0),
            dict(key="T", plain="T", sym="T", label="Temperature", group="temp", unit="°C", value=0.0),
        ],
        default="n",
        eq={
            "P": (lambda v: v["n"] * R_PA_L * v["T"] / v["V"], r"\frac{@n@\times R\times @T@}{@V@}"),
            "V": (lambda v: v["n"] * R_PA_L * v["T"] / v["P"], r"\frac{@n@\times R\times @T@}{@P@}"),
            "n": (lambda v: v["P"] * v["V"] / (R_PA_L * v["T"]), r"\frac{@P@\times @V@}{R\times @T@}"),
            "T": (lambda v: v["P"] * v["V"] / (R_PA_L * v["n"]), r"\frac{@P@\times @V@}{@n@\times R}"),
        },
    ),
    "Beer–Lambert  (A = ε·l·c)": dict(
        id="beer",
        latex=r"A = \varepsilon \, l \, c",
        about="Absorbance, molar absorptivity, path length and concentration for spectrophotometry.",
        vars=[
            dict(key="A", plain="A", sym="A", label="Absorbance", group="abs", unit="AU", value=0.5),
            dict(key="e", plain="ε", sym=r"\varepsilon", label="Molar absorptivity", group="eps", unit="M⁻¹cm⁻¹", value=6220.0),
            dict(key="l", plain="l", sym="l", label="Path length", group="length", unit="cm", value=1.0),
            dict(key="c", plain="c", sym="c", label="Concentration", group="molar", unit="µM", value=50.0),
        ],
        default="c",
        eq={
            "A": (lambda v: v["e"] * v["l"] * v["c"], r"@e@\times @l@\times @c@"),
            "e": (lambda v: v["A"] / (v["l"] * v["c"]), r"\frac{@A@}{@l@\times @c@}"),
            "l": (lambda v: v["A"] / (v["e"] * v["c"]), r"\frac{@A@}{@e@\times @c@}"),
            "c": (lambda v: v["A"] / (v["e"] * v["l"]), r"\frac{@A@}{@e@\times @l@}"),
        },
    ),
    "Density  (ρ = m / V)": dict(
        id="density",
        latex=r"\rho = \frac{m}{V}",
        about="Density, mass and volume of a sample.",
        vars=[
            dict(key="rho", plain="ρ", sym=r"\rho", label="Density", group="density", unit="g/mL", value=1.0),
            dict(key="m", plain="m", sym="m", label="Mass", group="mass", unit="g", value=250.0),
            dict(key="V", plain="V", sym="V", label="Volume", group="vol", unit="mL", value=250.0),
        ],
        default="V",
        eq={  # m in g, V in L, rho in g/mL  (1 L = 1000 mL)
            "rho": (lambda v: v["m"] / (v["V"] * 1000), r"\frac{@m@}{@V@}"),
            "m": (lambda v: v["rho"] * v["V"] * 1000, r"@rho@\times @V@"),
            "V": (lambda v: v["m"] / (v["rho"] * 1000), r"\frac{@m@}{@rho@}"),
        },
    ),
}


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
def _fill(rhs: str, tokens: dict) -> str:
    for k, v in tokens.items():
        rhs = rhs.replace(f"@{k}@", v)
    return rhs


def render_formulas():
    name = st.selectbox("Formula", list(FORMULAS), key="formula_name")
    F = FORMULAS[name]
    fid, vars_ = F["id"], F["vars"]
    by = {v["key"]: v for v in vars_}
    keys = list(by)

    st.latex(F["latex"])
    st.caption(F["about"])

    target = st.radio(
        "Solve for", keys, index=keys.index(F["default"]), horizontal=True, key=f"{fid}_target",
        format_func=lambda k: f'{by[k]["plain"]}  ·  {by[k]["label"]}',
    )

    slots = {k: st.container() for k in keys}  # keep visual order; fill known values first
    vals, picked = {}, {}
    for k in keys:
        if k == target:
            continue
        v = by[k]
        opts = list(UNITS[v["group"]])
        with slots[k]:
            c1, c2 = st.columns([2, 1.2], vertical_alignment="bottom")
            vals[k] = c1.number_input(f'{v["plain"]}  ·  {v["label"]}', value=float(v["value"]),
                                      format="%g", key=f"{fid}_{k}_v")
            picked[k] = c2.selectbox("Unit", opts, index=opts.index(v["unit"]),
                                     key=f"{fid}_{k}_u", label_visibility="collapsed")

    tv = by[target]
    tgroup = UNITS[tv["group"]]
    topts = list(tgroup)
    for a, b in F.get("link", []):
        partner = b if target == a else a if target == b else None
        if partner:
            fam = tgroup[picked[partner]][0]
            topts = [u for u in topts if tgroup[u][0] == fam]
    with slots[target]:
        c1, c2 = st.columns([2, 1.2], vertical_alignment="bottom")
        c1.markdown(f'**{tv["plain"]}  ·  {tv["label"]}**  \n:violet[answer shown in →]')
        tunit = c2.selectbox("Answer unit", topts, index=topts.index(tv["unit"]) if tv["unit"] in topts else 0,
                             key=f"{fid}_{target}_u_out", label_visibility="collapsed")

    # ---- validate + solve ----
    for a, b in F.get("link", []):
        if a in picked and b in picked and UNITS[by[a]["group"]][picked[a]][0] != UNITS[by[b]["group"]][picked[b]][0]:
            st.error(f"{by[a]['plain']} and {by[b]['plain']} must use the same kind of unit "
                     "(e.g. both molar, or both mass-per-volume).")
            return
    base = {k: UNITS[by[k]["group"]][picked[k]][1](vals[k]) for k in vals}
    if any(x < 0 for x in base.values()):
        st.error("Values must be zero or positive (for temperature, above absolute zero).")
        return
    try:
        res = F["eq"][target][0](base)
    except ZeroDivisionError:
        st.error("One of the values you're dividing by is zero.")
        return
    if not math.isfinite(res) or res < 0:
        st.error("That combination gives an impossible (negative) result — check your inputs.")
        return

    out = tgroup[tunit][2](res)
    st.markdown(
        f"""<div class="result-card"><div class="lhs">{tv["plain"]} =</div>
        <div class="rhs">{fmt(out)}<span class="unit">{tunit}</span></div></div>""",
        unsafe_allow_html=True,
    )

    # ---- extras (e.g. how much diluent to add) ----
    if F.get("extras"):
        items, warns = F["extras"]({**base, target: res})
        for w in warns:
            st.warning(w)
        if items:
            cols = st.columns(len(items))
            for col, (lbl, text) in zip(cols, items):
                col.metric(lbl, text)

    # ---- working ----
    with st.expander("Show working"):
        rhs = F["eq"][target][1]
        sym_tokens = {k: by[k]["sym"] for k in keys}
        num_tokens = {k: f"{tex_num(vals[k])}\\,{tex_unit(picked[k])}" for k in vals}
        st.latex(f"{tv['sym']} = {_fill(rhs, sym_tokens)}")
        st.latex(f"{tv['sym']} = {_fill(rhs, num_tokens)} = {tex_num(out)}\\,{tex_unit(tunit)}")
