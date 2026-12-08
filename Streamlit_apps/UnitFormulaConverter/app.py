"""
✍️ InkConvert — a clean, light unit converter where you can HANDWRITE the units.

Run:  streamlit run app.py
Handwriting is read offline with EasyOCR, then matched against the known unit list.
"""

import base64
import difflib
import io
import re
from pathlib import Path

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image
from formulas import render_formulas
from pint import UnitRegistry

st.set_page_config(page_title="InkConvert", page_icon="✍️", layout="centered")

# ----------------------------------------------------------------------------
# Light theme styling
# ----------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: linear-gradient(180deg, #f5f7ff 0%, #eef1ff 100%); color: #1c2140; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 2.2rem; max-width: 820px; }

.hero h1 {
    font-weight: 800; font-size: 2.6rem; letter-spacing: -0.03em; margin: 0;
    background: linear-gradient(90deg, #4f6bff, #9a5bff 60%, #ff6b9a);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero p { color: #5d6591; margin: .25rem 0 1.2rem; font-weight: 400; }

.result-card {
    background: #ffffff; border: 1px solid #e3e7fb; border-radius: 20px;
    padding: 1.4rem 1.6rem; margin-top: .6rem;
    box-shadow: 0 10px 30px rgba(79, 107, 255, .12);
}
.result-card .lhs { color: #6b7399; font-size: .95rem; }
.result-card .rhs { font-size: 2.3rem; font-weight: 800; letter-spacing: -0.02em;
                    word-break: break-all; color: #1c2140; }
.result-card .unit { color: #7c4dff; font-weight: 600; font-size: 1.1rem; margin-left: .45rem; }

.stButton > button {
    border-radius: 12px; border: 1px solid #d5dbf7; background: #ffffff;
    color: #2a3060; font-weight: 600;
}
.stButton > button:hover { border-color: #4f6bff; color: #4f6bff; }
.stButton > button[kind="primary"] { background: #4f6bff; color: #fff; border-color: #4f6bff; }
.stButton > button[kind="primary"]:hover { background: #3f59e6; color: #fff; }
div[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 18px; background: #ffffffaa; }
</style>
""",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Unit catalogue  (pint expression, display label)
# ----------------------------------------------------------------------------
CATALOG = {
    "📏 Length": [
        ("meter", "Meter (m)"), ("kilometer", "Kilometer (km)"), ("centimeter", "Centimeter (cm)"),
        ("millimeter", "Millimeter (mm)"), ("micrometer", "Micrometer (µm)"), ("nanometer", "Nanometer (nm)"),
        ("mile", "Mile (mi)"), ("yard", "Yard (yd)"), ("foot", "Foot (ft)"), ("inch", "Inch (in)"),
        ("nautical_mile", "Nautical mile"), ("light_year", "Light year"),
    ],
    "⚖️ Mass": [
        ("kilogram", "Kilogram (kg)"), ("gram", "Gram (g)"), ("milligram", "Milligram (mg)"),
        ("metric_ton", "Metric ton (t)"), ("pound", "Pound (lb)"), ("ounce", "Ounce (oz)"),
        ("stone", "Stone (st)"), ("short_ton", "US ton"), ("long_ton", "UK ton"),
    ],
    "🌡️ Temperature": [
        ("degC", "Celsius (°C)"), ("degF", "Fahrenheit (°F)"), ("kelvin", "Kelvin (K)"), ("degR", "Rankine (°R)"),
    ],
    "🧪 Volume": [
        ("liter", "Liter (L)"), ("milliliter", "Milliliter (mL)"), ("cubic_meter", "Cubic meter (m³)"),
        ("cubic_centimeter", "Cubic centimeter (cm³)"), ("gallon", "Gallon (US)"), ("quart", "Quart (US)"),
        ("pint", "Pint (US)"), ("cup", "Cup (US)"), ("fluid_ounce", "Fluid ounce (US)"),
        ("tablespoon", "Tablespoon"), ("teaspoon", "Teaspoon"), ("imperial_gallon", "Gallon (UK)"),
        ("cubic_foot", "Cubic foot"), ("cubic_inch", "Cubic inch"),
    ],
    "🗺️ Area": [
        ("square_meter", "Square meter (m²)"), ("square_kilometer", "Square kilometer (km²)"),
        ("square_centimeter", "Square centimeter (cm²)"), ("hectare", "Hectare (ha)"), ("acre", "Acre"),
        ("square_foot", "Square foot (ft²)"), ("square_inch", "Square inch (in²)"),
        ("square_yard", "Square yard (yd²)"), ("square_mile", "Square mile (mi²)"),
    ],
    "🚀 Speed": [
        ("meter/second", "Meter/second (m/s)"), ("kilometer/hour", "Kilometer/hour (km/h)"),
        ("mile/hour", "Mile/hour (mph)"), ("knot", "Knot (kn)"), ("foot/second", "Foot/second (ft/s)"),
    ],
    "⏱️ Time": [
        ("second", "Second (s)"), ("millisecond", "Millisecond (ms)"), ("microsecond", "Microsecond (µs)"),
        ("minute", "Minute (min)"), ("hour", "Hour (hr)"), ("day", "Day"), ("week", "Week"),
        ("month", "Month"), ("year", "Year"),
    ],
    "⚡ Energy": [
        ("joule", "Joule (J)"), ("kilojoule", "Kilojoule (kJ)"), ("calorie", "Calorie (cal)"),
        ("kilocalorie", "Kilocalorie (kcal)"), ("watt_hour", "Watt-hour (Wh)"),
        ("kilowatt_hour", "Kilowatt-hour (kWh)"), ("british_thermal_unit", "BTU"),
        ("electron_volt", "Electron-volt (eV)"),
    ],
    "🔌 Power": [
        ("watt", "Watt (W)"), ("kilowatt", "Kilowatt (kW)"), ("megawatt", "Megawatt (MW)"),
        ("horsepower", "Horsepower (hp)"), ("british_thermal_unit/hour", "BTU/hour"),
    ],
    "🎈 Pressure": [
        ("pascal", "Pascal (Pa)"), ("kilopascal", "Kilopascal (kPa)"), ("bar", "Bar"),
        ("atmosphere", "Atmosphere (atm)"), ("psi", "PSI"), ("mmHg", "mmHg"), ("torr", "Torr"),
    ],
    "💾 Data": [
        ("bit", "Bit"), ("byte", "Byte (B)"), ("kilobyte", "Kilobyte (kB)"), ("megabyte", "Megabyte (MB)"),
        ("gigabyte", "Gigabyte (GB)"), ("terabyte", "Terabyte (TB)"), ("kibibyte", "Kibibyte (KiB)"),
        ("mebibyte", "Mebibyte (MiB)"), ("gibibyte", "Gibibyte (GiB)"),
    ],
    "📐 Angle": [
        ("degree", "Degree (°)"), ("radian", "Radian (rad)"), ("gradian", "Gradian"),
        ("turn", "Turn"), ("arcminute", "Arcminute"), ("arcsecond", "Arcsecond"),
    ],
    "🏋️ Force": [
        ("newton", "Newton (N)"), ("kilonewton", "Kilonewton (kN)"), ("pound_force", "Pound-force (lbf)"),
        ("dyne", "Dyne"), ("kilogram_force", "Kilogram-force (kgf)"),
    ],
}

# Extra spellings people write -> catalogue expression
ALIASES = {
    "c": "degC", "°c": "degC", "celsius": "degC", "centigrade": "degC",
    "f": "degF", "°f": "degF", "fahrenheit": "degF", "k": "kelvin",
    "lb": "pound", "lbs": "pound", "pounds": "pound", "oz": "ounce", "ounces": "ounce",
    "kg": "kilogram", "kgs": "kilogram", "g": "gram", "mg": "milligram",
    "m": "meter", "meters": "meter", "metre": "meter", "metres": "meter", "km": "kilometer",
    "cm": "centimeter", "mm": "millimeter", "mi": "mile", "miles": "mile",
    "ft": "foot", "feet": "foot", "in": "inch", "inches": "inch", "yd": "yard", "yds": "yard",
    "l": "liter", "litre": "liter", "litres": "liter", "liters": "liter", "ml": "milliliter",
    "gal": "gallon", "gallons": "gallon", "qt": "quart", "pt": "pint",
    "tsp": "teaspoon", "tbsp": "tablespoon", "fl oz": "fluid_ounce", "floz": "fluid_ounce",
    "cc": "cubic_centimeter", "cm3": "cubic_centimeter", "m3": "cubic_meter", "ft3": "cubic_foot",
    "in3": "cubic_inch",
    "mph": "mile/hour", "kph": "kilometer/hour", "kmh": "kilometer/hour", "km/h": "kilometer/hour",
    "m/s": "meter/second", "ft/s": "foot/second", "kn": "knot", "knots": "knot",
    "s": "second", "sec": "second", "secs": "second", "ms": "millisecond", "min": "minute",
    "mins": "minute", "h": "hour", "hr": "hour", "hrs": "hour", "hours": "hour", "days": "day",
    "j": "joule", "kj": "kilojoule", "cal": "calorie", "kcal": "kilocalorie", "wh": "watt_hour",
    "kwh": "kilowatt_hour", "btu": "british_thermal_unit", "ev": "electron_volt",
    "w": "watt", "kw": "kilowatt", "mw": "megawatt", "hp": "horsepower", "btu/h": "british_thermal_unit/hour",
    "pa": "pascal", "kpa": "kilopascal", "atm": "atmosphere", "mmhg": "mmHg",
    "b": "byte", "kb": "kilobyte", "mb": "megabyte", "gb": "gigabyte", "tb": "terabyte",
    "kib": "kibibyte", "mib": "mebibyte", "gib": "gibibyte",
    "deg": "degree", "degrees": "degree", "rad": "radian",
    "n": "newton", "lbf": "pound_force", "kgf": "kilogram_force",
    "t": "metric_ton", "tonne": "metric_ton", "tonnes": "metric_ton", "ton": "short_ton",
    "sq ft": "square_foot", "ft2": "square_foot", "sq m": "square_meter", "m2": "square_meter",
    "sq km": "square_kilometer", "km2": "square_kilometer", "sq mi": "square_mile", "mi2": "square_mile",
    "sq in": "square_inch", "in2": "square_inch", "sq yd": "square_yard", "yd2": "square_yard",
    "cm2": "square_centimeter", "ha": "hectare",
}


@st.cache_resource
def get_registry():
    return UnitRegistry()


ureg = get_registry()


@st.cache_data
def valid_catalog():
    """Drop any unit the installed pint version doesn't understand."""
    out = {}
    for cat, units in CATALOG.items():
        ok = []
        for expr, label in units:
            try:
                ureg.parse_units(expr)
                ok.append((expr, label))
            except Exception:
                pass
        if len(ok) >= 2:
            out[cat] = ok
    return out


CATALOG_OK = valid_catalog()
# expr -> (category, label)
INDEX = {e: (cat, label) for cat, units in CATALOG_OK.items() for e, label in units}


@st.cache_data
def build_vocab():
    """Everything a person might write for a unit -> catalogue expression."""
    vocab = {}
    for expr, (_, label) in INDEX.items():
        vocab[expr.lower()] = expr
        vocab[expr.lower().replace("_", " ")] = expr
        vocab[label.split(" (")[0].lower()] = expr
        m = re.search(r"\((.+?)\)", label)
        if m:
            vocab[m.group(1).lower()] = expr
    for k, v in ALIASES.items():
        if v in INDEX:
            vocab[k] = v
    for k in list(vocab):  # simple plurals
        if k.isalpha() and len(k) > 3 and not k.endswith("s"):
            vocab.setdefault(k + "s", vocab[k])
    return vocab


VOCAB = build_vocab()


def norm(text: str) -> str:
    s = text.strip().lower()
    for a, b in (("º", "°"), ("˚", "°"), ("²", "2"), ("³", "3"), ("^", ""), (".", ""), ("*", "")):
        s = s.replace(a, b)
    return re.sub(r"\s+", " ", s)


def candidates(text: str, n: int = 4):
    """Best-matching catalogue units for noisy handwriting text."""
    s = norm(text)
    if not s:
        return []
    out = []
    if s in VOCAB:
        out.append(VOCAB[s])
    keys = list(VOCAB)
    for pool_cutoff in (0.7, 0.5):
        for m in difflib.get_close_matches(s, keys, n=12, cutoff=pool_cutoff):
            if VOCAB[m] not in out:
                out.append(VOCAB[m])
        if len(out) >= n:
            break
    return out[:n]


# ----------------------------------------------------------------------------
# Conversion helpers
# ----------------------------------------------------------------------------
def fmt(x: float) -> str:
    if x == 0:
        return "0"
    if abs(x) >= 1e12 or abs(x) < 1e-6:
        return f"{x:.8e}"
    return f"{x:,.10g}"


def convert(value: float, src_expr: str, dst_expr: str) -> float:
    return ureg.Quantity(value, ureg.parse_units(src_expr)).to(ureg.parse_units(dst_expr)).magnitude


# ----------------------------------------------------------------------------
# Handwriting: canvas component + EasyOCR
# ----------------------------------------------------------------------------
_ink_canvas = components.declare_component("ink_canvas", path=str(Path(__file__).parent / "ink_canvas"))

ALLOW = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789°/ ²³^"


def data_url_to_png(url):
    if not url or "," not in url:
        return None
    return base64.b64decode(url.split(",", 1)[1])


def tight_crop(png: bytes):
    """Crop to the ink and rescale so OCR sees a comfortably sized word."""
    img = Image.open(io.BytesIO(png)).convert("L")
    ys, xs = np.where(np.array(img) < 200)
    if len(xs) == 0:
        return None
    pad = 40
    box = (max(xs.min() - pad, 0), max(ys.min() - pad, 0),
           min(xs.max() + pad, img.width), min(ys.max() + pad, img.height))
    img = img.crop(box)
    scale = min(max(160 / img.height, 0.5), 3.0)
    return img.resize((max(int(img.width * scale), 1), max(int(img.height * scale), 1)))


@st.cache_resource(show_spinner="Loading the offline handwriting model (first run downloads ~100 MB)…")
def get_reader():
    import easyocr

    return easyocr.Reader(["en"], gpu=False)


def recognize(png: bytes) -> str:
    crop = tight_crop(png)
    if crop is None:
        return ""
    arr = np.array(crop.convert("RGB"))
    words = get_reader().readtext(arr, detail=0, paragraph=False, allowlist=ALLOW)
    return " ".join(words).strip()


# ----------------------------------------------------------------------------
# Callbacks
# ----------------------------------------------------------------------------
def swap_units():
    cat = st.session_state["cat"]
    kf, kt = f"from_{cat}", f"to_{cat}"
    if kf in st.session_state and kt in st.session_state:
        st.session_state[kf], st.session_state[kt] = st.session_state[kt], st.session_state[kf]


def apply_unit(expr: str):
    cat, label = INDEX[expr]
    target = "from" if st.session_state.get("hw_target", "From") == "From" else "to"
    st.session_state["cat"] = cat
    st.session_state[f"{target}_{cat}"] = label
    st.session_state["hw_applied"] = f"Set **{target.upper()}** to **{label}**"


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.markdown(
    '<div class="hero"><h1>InkConvert</h1>'
    "<p>Convert units — type them or write them by hand — and solve lab formulas.</p></div>",
    unsafe_allow_html=True,
)

tab_conv, tab_lab = st.tabs(["🔁 Unit converter", "🧪 Lab formulas"])

with tab_conv:
    st.session_state.setdefault("cat", list(CATALOG_OK)[0])
    st.session_state.setdefault("hw_text", "")
    st.session_state.setdefault("canvas_gen", 0)

    cat = st.selectbox("Category", list(CATALOG_OK), key="cat", label_visibility="collapsed")
    units = CATALOG_OK[cat]
    labels = [l for _, l in units]
    expr_of = {l: e for e, l in units}

    c1, c2, c3, c4 = st.columns([1.2, 1.6, 0.35, 1.6], vertical_alignment="bottom")
    value = c1.number_input("Value", value=1.0, format="%g", key=f"val_{cat}")
    from_label = c2.selectbox("From", labels, index=0, key=f"from_{cat}")
    c3.button("⇄", on_click=swap_units, help="Swap units")
    to_label = c4.selectbox("To", labels, index=min(1, len(labels) - 1), key=f"to_{cat}")

    try:
        out = convert(value, expr_of[from_label], expr_of[to_label])
        st.markdown(
            f"""<div class="result-card"><div class="lhs">{fmt(value)} {from_label} =</div>
            <div class="rhs">{fmt(out)}<span class="unit">{to_label}</span></div></div>""",
            unsafe_allow_html=True,
        )
    except Exception as e:
        st.error(f"Couldn't convert: {e}")

    with st.expander("See all conversions in this category"):
        rows = []
        for e, l in units:
            try:
                rows.append({"Unit": l, "Value": fmt(convert(value, expr_of[from_label], e))})
            except Exception:
                pass
        st.dataframe(rows, hide_index=True)

    # ---- Handwrite a unit ------------------------------------------------------
    st.markdown("### ✍️ Write a unit")
    with st.container(border=True):
        st.radio("Fill in the", ["From", "To"], horizontal=True, key="hw_target",
                 help="Which box should the unit you write go into?")
        mode = st.radio("Input", ["Draw", "Photo"], horizontal=True, label_visibility="collapsed")

        png = None
        if mode == "Draw":
            png = data_url_to_png(_ink_canvas(height=160, key=f"canvas_{st.session_state.canvas_gen}", default=None))
        else:
            src = st.file_uploader("Photo of a handwritten unit", type=["png", "jpg", "jpeg", "webp"]) \
                or st.camera_input("…or take a photo", label_visibility="collapsed")
            if src:
                buf = io.BytesIO()
                Image.open(src).convert("RGB").save(buf, format="PNG")
                png = buf.getvalue()

        b1, b2, _ = st.columns([1.3, 1, 3])
        go = b1.button("✨ Read my unit", type="primary")
        if b2.button("🗑️ Clear"):
            st.session_state.canvas_gen += 1
            st.session_state.hw_text = ""
            st.session_state.pop("hw_applied", None)
            st.rerun()

        if go:
            if png is None or tight_crop(png) is None:
                st.warning("Write a unit first (like km, lb or °F).")
            else:
                try:
                    st.session_state.hw_text = recognize(png)
                    st.session_state.pop("hw_applied", None)
                except ImportError:
                    st.error("EasyOCR isn't installed. Run `pip install easyocr` (see README).")
                except Exception as e:
                    st.error(f"Couldn't read that: {e}")

        st.text_input("Reads as (fix it if needed)", key="hw_text", placeholder="e.g. km")

        cands = candidates(st.session_state.hw_text)
        if st.session_state.hw_text.strip() and not cands:
            st.info("No matching unit found — try writing it larger or more clearly.")
        if cands:
            st.caption("Tap the unit you meant:")
            cols = st.columns(len(cands))
            for col, e in zip(cols, cands):
                col.button(INDEX[e][1], key=f"cand_{e}", on_click=apply_unit, args=(e,))
        if st.session_state.get("hw_applied"):
            st.success(st.session_state["hw_applied"])

with tab_lab:
    render_formulas()

st.markdown(
    "<p style='text-align:center;color:#8a91b4;font-size:.8rem;margin-top:2rem'>"
    "Built with Streamlit · pint · EasyOCR</p>",
    unsafe_allow_html=True,
)
