"""
✍️ InkConvert — a sleek unit converter you can handwrite into.

Run:  streamlit run app.py

Handwriting recognition backends
  1. Claude vision (best accuracy)  -> needs ANTHROPIC_API_KEY
  2. EasyOCR (offline, optional)    -> pip install easyocr   (weaker on handwriting)
"""

import base64
import io
import os
import re

import numpy as np
import streamlit as st
from PIL import Image
from pint import UnitRegistry
from pint.errors import DimensionalityError

# ----------------------------------------------------------------------------
# Page setup + styling
# ----------------------------------------------------------------------------
st.set_page_config(page_title="InkConvert", page_icon="✍️", layout="centered")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp {
    background: radial-gradient(1200px 600px at 10% -10%, #1f2a5a 0%, transparent 60%),
                radial-gradient(900px 500px at 110% 10%, #4b1d5e 0%, transparent 55%),
                #0b0d17;
    color: #e8eaf6;
}
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 2rem; max-width: 820px; }

.hero h1 {
    font-weight: 800; font-size: 2.6rem; letter-spacing: -0.03em; margin: 0;
    background: linear-gradient(90deg, #8ab4ff, #c58bff 60%, #ff8fb1);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero p { color: #9aa3c7; margin: .25rem 0 1.4rem; font-weight: 300; }

.result-card {
    background: linear-gradient(135deg, rgba(138,180,255,.14), rgba(197,139,255,.14));
    border: 1px solid rgba(255,255,255,.12);
    border-radius: 20px; padding: 1.4rem 1.6rem; margin-top: .6rem;
    backdrop-filter: blur(10px);
    box-shadow: 0 10px 40px rgba(0,0,0,.35);
}
.result-card .lhs { color: #9aa3c7; font-size: .95rem; }
.result-card .rhs { font-size: 2.3rem; font-weight: 800; letter-spacing: -0.02em; word-break: break-all; }
.result-card .unit { color: #c58bff; font-weight: 600; font-size: 1.1rem; margin-left: .4rem; }

div[data-baseweb="tab-list"] { gap: 6px; }
button[data-baseweb="tab"] {
    background: rgba(255,255,255,.05); border-radius: 12px; padding: .5rem 1.1rem;
}
button[data-baseweb="tab"][aria-selected="true"] { background: rgba(138,180,255,.2); }
div[data-baseweb="tab-highlight"] { display: none; }

.stButton > button {
    border-radius: 12px; border: 1px solid rgba(255,255,255,.15);
    background: rgba(255,255,255,.06); color: #e8eaf6; font-weight: 600;
}
.stButton > button:hover { border-color: #8ab4ff; color: #8ab4ff; }
div[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 18px; }
.chip { display:inline-block; padding:.2rem .7rem; margin:.15rem; border-radius:99px;
        background:rgba(255,255,255,.07); color:#b9c1e6; font-size:.85rem; }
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
        ("square_meter", "Square meter"), ("square_kilometer", "Square kilometer"),
        ("square_centimeter", "Square centimeter"), ("hectare", "Hectare"), ("acre", "Acre"),
        ("square_foot", "Square foot"), ("square_inch", "Square inch"), ("square_yard", "Square yard"),
        ("square_mile", "Square mile"),
    ],
    "🚀 Speed": [
        ("meter/second", "Meter/second (m/s)"), ("kilometer/hour", "Kilometer/hour (km/h)"),
        ("mile/hour", "Mile/hour (mph)"), ("knot", "Knot (kn)"), ("foot/second", "Foot/second (ft/s)"),
    ],
    "⏱️ Time": [
        ("second", "Second (s)"), ("millisecond", "Millisecond (ms)"), ("microsecond", "Microsecond (µs)"),
        ("minute", "Minute"), ("hour", "Hour"), ("day", "Day"), ("week", "Week"), ("month", "Month"),
        ("year", "Year"),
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

# Words people (and handwriting) commonly use -> pint expressions
ALIASES = {
    "c": "degC", "°c": "degC", "celsius": "degC", "centigrade": "degC",
    "f": "degF", "°f": "degF", "fahrenheit": "degF", "k": "kelvin",
    "lb": "pound", "lbs": "pound", "oz": "ounce", "kg": "kilogram", "g": "gram", "mg": "milligram",
    "m": "meter", "km": "kilometer", "cm": "centimeter", "mm": "millimeter",
    "mi": "mile", "miles": "mile", "ft": "foot", "feet": "foot", "'": "foot", '"': "inch",
    "in": "inch", "inch": "inch", "inches": "inch", "yd": "yard",
    "l": "liter", "litre": "liter", "litres": "liter", "liters": "liter", "ml": "milliliter",
    "gal": "gallon", "gallons": "gallon", "qt": "quart", "pt": "pint", "tsp": "teaspoon", "tbsp": "tablespoon",
    "fl oz": "fluid_ounce", "floz": "fluid_ounce", "cc": "cubic_centimeter",
    "mph": "mile/hour", "kph": "kilometer/hour", "kmh": "kilometer/hour", "km/h": "kilometer/hour",
    "m/s": "meter/second", "kn": "knot", "knots": "knot",
    "s": "second", "sec": "second", "secs": "second", "min": "minute", "mins": "minute", "h": "hour",
    "hr": "hour", "hrs": "hour",
    "j": "joule", "kj": "kilojoule", "cal": "calorie", "kcal": "kilocalorie", "wh": "watt_hour",
    "kwh": "kilowatt_hour", "btu": "british_thermal_unit", "ev": "electron_volt",
    "w": "watt", "kw": "kilowatt", "mw": "megawatt", "hp": "horsepower",
    "pa": "pascal", "kpa": "kilopascal", "atm": "atmosphere", "mmhg": "mmHg",
    "b": "byte", "kb": "kilobyte", "mb": "megabyte", "gb": "gigabyte", "tb": "terabyte",
    "deg": "degree", "degrees": "degree", "rad": "radian",
    "n": "newton", "lbf": "pound_force", "kgf": "kilogram_force",
    "t": "metric_ton", "tonne": "metric_ton", "tonnes": "metric_ton", "ton": "short_ton",
    "sq ft": "foot**2", "sq m": "meter**2", "sq km": "kilometer**2", "sq mi": "mile**2",
    "m2": "meter**2", "m3": "meter**3", "ft2": "foot**2", "ft3": "foot**3",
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


# ----------------------------------------------------------------------------
# Helpers: parsing + formatting
# ----------------------------------------------------------------------------
def fmt(x: float) -> str:
    if x == 0:
        return "0"
    if abs(x) >= 1e12 or abs(x) < 1e-6:
        return f"{x:.8e}"
    return f"{x:,.10g}"


def to_unit(text: str):
    """Turn free text like 'Kilometers', 'sq ft', '°F', 'm/s^2' into a pint Unit."""
    s = text.strip().strip(".")
    s = s.replace("²", "**2").replace("³", "**3").replace("^", "**").replace("·", "*")
    s = re.sub(r"\bper\b", "/", s, flags=re.I)
    s = re.sub(r"\s+", " ", s)
    low = s.lower()
    candidates = []
    if low in ALIASES:
        candidates.append(ALIASES[low])
    candidates += [s, low, s.replace(" ", "_"), low.replace(" ", "_")]
    for c in candidates:
        try:
            return ureg.parse_units(c)
        except Exception:
            continue
    raise ValueError(f"I couldn't recognise the unit “{text}”.")


QUERY_RE = re.compile(
    r"^\s*(?P<num>[-+]?(?:\d[\d,]*\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)?\s*"
    r"(?P<src>.+?)\s*(?:->|→|=>|=|\bto\b|\binto\b|\bas\b)\s*(?P<dst>.+?)\s*$",
    re.I,
)
FALLBACK_IN_RE = re.compile(
    r"^\s*(?P<num>[-+]?(?:\d[\d,]*\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)?\s*(?P<src>.+?)\s+in\s+(?P<dst>.+?)\s*$",
    re.I,
)


def parse_query(text: str):
    """'5 km to miles' -> (5.0, 'km', 'miles')"""
    t = text.strip().replace("−", "-").replace("×", "*")
    m = QUERY_RE.match(t) or FALLBACK_IN_RE.match(t)
    if not m:
        raise ValueError("Write something like “5 km to miles” or “72 °F to °C”.")
    num = m.group("num")
    value = float(num.replace(",", "")) if num else 1.0
    return value, m.group("src"), m.group("dst")


def convert(value: float, src, dst) -> float:
    return ureg.Quantity(value, src).to(dst).magnitude


def result_card(lhs: str, rhs: str, unit: str):
    st.markdown(
        f"""<div class="result-card"><div class="lhs">{lhs}</div>
        <div class="rhs">{rhs}<span class="unit">{unit}</span></div></div>""",
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------------
# Handwriting recognition
# ----------------------------------------------------------------------------
PROMPT = (
    "This image contains handwriting for a unit conversion request, for example "
    "'5 km to miles', '72 °F to °C' or '3 lb in kg'. Transcribe exactly what is written. "
    "Reply with ONLY the transcription — no quotes, no commentary."
)


def to_white_png(img: Image.Image) -> bytes:
    img = img.convert("RGBA")
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    bg.alpha_composite(img)
    buf = io.BytesIO()
    bg.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def is_blank(png: bytes) -> bool:
    arr = np.array(Image.open(io.BytesIO(png)).convert("L"))
    return arr.min() > 245


def recognize_claude(png: bytes, api_key: str, model: str) -> str:
    import anthropic

    client = anthropic.Anthropic(api_key=api_key)
    msg = client.messages.create(
        model=model,
        max_tokens=100,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image", "source": {
                    "type": "base64", "media_type": "image/png",
                    "data": base64.b64encode(png).decode()}},
                {"type": "text", "text": PROMPT},
            ],
        }],
    )
    return "".join(b.text for b in msg.content if b.type == "text").strip()


@st.cache_resource(show_spinner="Loading offline OCR model (first time only)…")
def get_easyocr():
    import easyocr

    return easyocr.Reader(["en"], gpu=False)


def recognize_easyocr(png: bytes) -> str:
    reader = get_easyocr()
    arr = np.array(Image.open(io.BytesIO(png)).convert("RGB"))
    return " ".join(reader.readtext(arr, detail=0)).strip()


def get_secret_key() -> str:
    try:
        return st.secrets.get("ANTHROPIC_API_KEY", "") or os.getenv("ANTHROPIC_API_KEY", "")
    except Exception:
        return os.getenv("ANTHROPIC_API_KEY", "")


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Handwriting engine")
    backend = st.radio(
        "Recognizer",
        ["Claude vision (best)", "EasyOCR (offline)"],
        label_visibility="collapsed",
    )
    api_key = ""
    model = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")
    if backend.startswith("Claude"):
        api_key = st.text_input("Anthropic API key", value=get_secret_key(), type="password",
                                help="Or set ANTHROPIC_API_KEY as an env var / in .streamlit/secrets.toml")
        model = st.text_input("Model", value=model)
    else:
        st.caption("Requires `pip install easyocr`. Works best with neat, printed-style writing.")

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.markdown(
    '<div class="hero"><h1>InkConvert</h1>'
    "<p>Convert anything — type it, pick it, or just write it by hand.</p></div>",
    unsafe_allow_html=True,
)

catalog = valid_catalog()
tab_conv, tab_ink = st.tabs(["⚡ Converter", "✍️ Handwrite"])

# ----------------------------------------------------------------------------
# Tab 1: classic converter
# ----------------------------------------------------------------------------
with tab_conv:
    cat = st.selectbox("Category", list(catalog.keys()), label_visibility="collapsed")
    units = catalog[cat]
    labels = [l for _, l in units]
    exprs = {l: e for e, l in units}
    kf, kt = f"from_{cat}", f"to_{cat}"

    def swap():
        st.session_state[kf], st.session_state[kt] = st.session_state[kt], st.session_state[kf]

    c1, c2, c3, c4 = st.columns([1.2, 1.6, 0.35, 1.6], vertical_alignment="bottom")
    value = c1.number_input("Value", value=1.0, format="%g", key=f"val_{cat}")
    from_label = c2.selectbox("From", labels, index=0, key=kf)
    c3.button("⇄", on_click=swap, key=f"swap_{cat}", help="Swap units")
    to_label = c4.selectbox("To", labels, index=1, key=kt)

    try:
        out = convert(value, ureg.parse_units(exprs[from_label]), ureg.parse_units(exprs[to_label]))
        result_card(f"{fmt(value)} {from_label}  =", fmt(out), to_label)
    except Exception as e:
        st.error(f"Couldn't convert: {e}")

    with st.expander("See all conversions in this category"):
        rows = []
        for e, l in units:
            try:
                rows.append({"Unit": l, "Value": fmt(convert(value, ureg.parse_units(exprs[from_label]),
                                                             ureg.parse_units(e)))})
            except Exception:
                pass
        st.dataframe(rows, use_container_width=True, hide_index=True)

# ----------------------------------------------------------------------------
# Tab 2: handwriting
# ----------------------------------------------------------------------------
with tab_ink:
    st.markdown(
        '<span class="chip">5 km to miles</span><span class="chip">72 °F to °C</span>'
        '<span class="chip">3 lb to kg</span><span class="chip">60 mph to m/s</span>',
        unsafe_allow_html=True,
    )

    st.session_state.setdefault("canvas_gen", 0)
    st.session_state.setdefault("hw_text", "")
    png = None

    mode = st.radio("Input", ["Draw", "Upload / camera"], horizontal=True, label_visibility="collapsed")

    if mode == "Draw":
        try:
            from streamlit_drawable_canvas import st_canvas

            canvas = st_canvas(
                fill_color="rgba(255,255,255,0)",
                stroke_width=4,
                stroke_color="#111111",
                background_color="#ffffff",
                height=200,
                width=700,
                drawing_mode="freedraw",
                key=f"canvas_{st.session_state.canvas_gen}",
            )
            if canvas.image_data is not None:
                png = to_white_png(Image.fromarray(canvas.image_data.astype("uint8"), "RGBA"))
        except ImportError:
            st.error("Install the canvas component:  `pip install streamlit-drawable-canvas==0.9.3`")
    else:
        up = st.file_uploader("Photo of your handwriting", type=["png", "jpg", "jpeg", "webp"])
        cam = st.camera_input("…or take a photo", label_visibility="collapsed")
        src = up or cam
        if src:
            buf = io.BytesIO()
            Image.open(src).convert("RGB").save(buf, format="PNG")
            png = buf.getvalue()

    b1, b2, _ = st.columns([1.2, 1, 3])
    recognize = b1.button("✨ Recognize", type="primary")
    if b2.button("🗑️ Clear"):
        st.session_state.canvas_gen += 1
        st.session_state.hw_text = ""
        st.rerun()

    if recognize:
        if png is None or is_blank(png):
            st.warning("Write (or upload) something first.")
        else:
            try:
                with st.spinner("Reading your handwriting…"):
                    if backend.startswith("Claude"):
                        if not api_key:
                            raise RuntimeError("Add your Anthropic API key in the sidebar (or use EasyOCR).")
                        text = recognize_claude(png, api_key, model)
                    else:
                        text = recognize_easyocr(png)
                st.session_state.hw_text = text
            except ImportError as e:
                st.error(f"Missing package: {e}")
            except Exception as e:
                st.error(f"Recognition failed: {e}")

    st.text_input("Recognized text (edit if it misread something)", key="hw_text",
                  placeholder="e.g. 5 km to miles")

    if st.session_state.hw_text.strip():
        try:
            val, src_txt, dst_txt = parse_query(st.session_state.hw_text)
            src_u, dst_u = to_unit(src_txt), to_unit(dst_txt)
            out = convert(val, src_u, dst_u)
            result_card(f"{fmt(val)} {src_u:~P}  =", fmt(out), f"{dst_u:~P}")
        except DimensionalityError:
            st.error("Those units measure different things, so they can't be converted.")
        except Exception as e:
            st.error(str(e))

st.markdown(
    "<p style='text-align:center;color:#5c6490;font-size:.8rem;margin-top:2rem'>"
    "Built with Streamlit · pint · Claude vision</p>",
    unsafe_allow_html=True,
)
