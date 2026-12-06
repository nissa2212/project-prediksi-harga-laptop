import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# =========================================================
# KONFIGURASI APLIKASI
# =========================================================
st.set_page_config(
    page_title="Laptop Price Intelligence",
    page_icon="💻",
    layout="wide",
    initial_sidebar_state="collapsed"
)

MODEL_PATH = Path(__file__).parent / "model_prediksi_harga_laptop.joblib"

# =========================================================
# CUSTOM CSS
# =========================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

:root {
    color-scheme: light;
    --ink: #17243b;
    --muted: #68778d;
    --blue: #2563eb;
    --line: #e3eaf4;
    --surface: #ffffff;
    --page: #f3f6fb;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    color: #17243b;
}

.stApp {
    background: var(--page);
    color: #17243b;
}

/* Global text contrast: avoid pale text on pale backgrounds */
.stApp p, .stApp li, .stApp label,
.stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stCaptionContainer"] {
    color: #26364d;
}

.stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp h5, .stApp h6 {
    color: #14233b !important;
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
}

.stApp small, .stApp .stCaption {
    color: #5d6d84 !important;
}

[data-testid="stHeader"] {
    background: rgba(243, 246, 251, 0.96);
}

.block-container {
    max-width: 1320px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

#MainMenu, footer {
    visibility: hidden;
}

/* Hero */
.hero {
    position: relative;
    overflow: hidden;
    padding: 38px 42px;
    margin-bottom: 22px;
    color: #ffffff;
    border-radius: 24px;
    background: linear-gradient(118deg, #12233f 0%, #17458a 58%, #2563eb 100%);
    box-shadow: 0 18px 42px rgba(24, 58, 112, 0.16);
}
.hero::after {
    content: "";
    position: absolute;
    width: 270px;
    height: 270px;
    right: -70px;
    top: -135px;
    border: 1px solid rgba(255,255,255,.16);
    border-radius: 50%;
    box-shadow: 0 0 0 30px rgba(255,255,255,.04),
                0 0 0 62px rgba(255,255,255,.025);
    pointer-events: none;
}
/* Explicit high-contrast typography inside the blue hero.
   !important prevents Streamlit's global paragraph/text rules from overriding it. */
.stApp .hero .hero-kicker {
    color: #dbeafe !important;
    text-transform: uppercase;
    letter-spacing: 2px;
    font-size: 11px;
    font-weight: 800;
    margin-bottom: 11px;
}
.stApp .hero .hero-title {
    color: #ffffff !important;
    font-family: 'Manrope', sans-serif;
    font-size: clamp(30px, 4vw, 44px);
    font-weight: 800;
    line-height: 1.15;
    margin: 0 0 12px 0;
}
.stApp .hero p.hero-desc,
.stApp .hero .hero-desc {
    max-width: 720px;
    color: #f8fbff !important;
    -webkit-text-fill-color: #f8fbff !important;
    opacity: 1 !important;
    font-size: 15px;
    font-weight: 500;
    line-height: 1.7;
    margin: 0;
    text-shadow: 0 1px 2px rgba(7, 23, 48, .20);
}
.stApp .hero .hero-chip {
    display: inline-block;
    margin-top: 20px;
    padding: 8px 13px;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    opacity: 1 !important;
    font-size: 11px;
    font-weight: 800;
    border: 1px solid rgba(255,255,255,.38);
    border-radius: 30px;
    background: rgba(255,255,255,.14);
}

/* Notice */
.info-strip {
    padding: 14px 18px;
    margin: 14px 0 22px 0;
    color: #244675;
    font-size: 13px;
    line-height: 1.6;
    background: #eaf2ff;
    border: 1px solid #d6e5ff;
    border-radius: 13px;
}

/* Remove the extra outer frame around the whole form. */
.stApp [data-testid="stForm"] {
    border: 0 !important;
    padding: 0 !important;
    background: transparent !important;
}

/* Form sections: style only the three intended section containers.
   Avoid styling every nested Streamlit wrapper, which caused double borders. */
.st-key-basic-section,
.st-key-resolution-section,
.st-key-storage-section {
    background: #ffffff !important;
    border: 1px solid #e1e8f2 !important;
    border-radius: 18px !important;
    padding: 22px 24px 18px 24px !important;
    box-shadow: 0 5px 18px rgba(26, 48, 82, 0.035) !important;
}
.section-heading {
    color: #17243b;
    font-family: 'Manrope', sans-serif;
    font-size: 19px;
    font-weight: 800;
    margin: 0 0 5px 0;
}
.section-subtitle {
    color: #5f6f86;
    font-size: 12px;
    margin: 0 0 16px 0;
}

/* Form controls: consistent sizing, background, and contrast */
.stSelectbox label, .stNumberInput label,
.stTextInput label, .stSlider label,
[data-testid="stWidgetLabel"] p {
    color: #26364d !important;
    font-size: 13px !important;
    font-weight: 700 !important;
}

/* Keep every field in each grid column on the same full-width baseline */
.st-key-basic-section [data-testid="stVerticalBlock"],
.st-key-resolution-section [data-testid="stVerticalBlock"],
.st-key-storage-section [data-testid="stVerticalBlock"] {
    min-width: 0 !important;
}
.st-key-basic-section [data-testid="stColumn"],
.st-key-resolution-section [data-testid="stColumn"],
.st-key-storage-section [data-testid="stColumn"] {
    min-width: 0 !important;
}
.st-key-basic-section [data-testid="stSelectbox"],
.st-key-basic-section [data-testid="stNumberInput"],
.st-key-resolution-section [data-testid="stSelectbox"],
.st-key-resolution-section [data-testid="stNumberInput"],
.st-key-storage-section [data-testid="stSelectbox"],
.st-key-storage-section [data-testid="stNumberInput"] {
    width: 100% !important;
}

/* Streamlit selectbox: consistent light field with dark readable text */
.stApp [data-testid="stSelectbox"] div[data-baseweb="select"],
.stApp [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
.stApp div[data-baseweb="select"] > div {
    background: #ffffff !important;
    border-color: #cbd5e1 !important;
    box-shadow: none !important;
}
.stApp [data-testid="stSelectbox"] div[data-baseweb="select"] span,
.stApp [data-testid="stSelectbox"] div[data-baseweb="select"] input,
.stApp [data-testid="stSelectbox"] div[data-baseweb="select"] div,
.stApp [data-testid="stSelectbox"] div[data-baseweb="select"] svg {
    color: #17243b !important;
    fill: #17243b !important;
    -webkit-text-fill-color: #17243b !important;
    opacity: 1 !important;
}
.stApp div[data-baseweb="select"] > div {
    min-height: 46px !important;
    background: #ffffff !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 10px !important;
    box-shadow: none !important;
}
.stApp div[data-baseweb="select"] span,
.stApp div[data-baseweb="select"] input,
.stApp div[data-baseweb="select"] div {
    color: #17243b !important;
    opacity: 1 !important;
}

/* Dropdown menu */
.stApp div[role="listbox"],
.stApp div[role="option"],
.stApp li[role="option"] {
    color: #17243b !important;
    background: #ffffff !important;
}
.stApp div[role="option"]:hover,
.stApp li[role="option"]:hover {
    color: #123b78 !important;
    background: #eaf2ff !important;
}

/* Number input: force the input and stepper into one full-width horizontal control */
.stApp [data-testid="stNumberInput"] {
    width: 100% !important;
}
.stApp [data-testid="stNumberInput"] > div {
    width: 100% !important;
    min-width: 0 !important;
}
.stApp [data-testid="stNumberInput"] div[data-baseweb="input"] {
    width: 100% !important;
    min-width: 0 !important;
    flex: 1 1 auto !important;
    background: transparent !important;
    border: 0 !important;
    box-shadow: none !important;
}
.stApp [data-testid="stNumberInput"] div[data-baseweb="input"] > div {
    width: 100% !important;
    min-width: 0 !important;
    background: #ffffff !important;
    border: 0 !important;
    box-shadow: none !important;
}
.stApp [data-testid="stNumberInput"] input {
    box-sizing: border-box !important;
    width: 100% !important;
    min-width: 0 !important;
    min-height: 44px !important;
    height: 44px !important;
    padding: 0 13px !important;
    color: #17243b !important;
    -webkit-text-fill-color: #17243b !important;
    background: #ffffff !important;
    border: 0 !important;
    border-radius: 0 !important;
    box-shadow: none !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 14px !important;
}
.stApp [data-testid="stNumberInput"] button {
    flex: 0 0 40px !important;
    width: 40px !important;
    min-width: 40px !important;
    min-height: 44px !important;
    height: 44px !important;
    padding: 0 !important;
    color: #24334a !important;
    background: #f1f5fb !important;
    border: 0 !important;
    border-left: 1px solid #d8e0eb !important;
    border-radius: 0 !important;
    box-shadow: none !important;
}
.stApp [data-testid="stNumberInput"] button:hover {
    color: #1d4ed8 !important;
    background: #e6efff !important;
}
.stApp div[data-testid="stNumberInput"] input::placeholder {
    color: #718096 !important;
    opacity: 1 !important;
}
.stApp div[data-testid="stNumberInput"] > div:focus-within {
    border-color: #2563eb !important;
    box-shadow: 0 0 0 3px rgba(37,99,235,.13) !important;
}
.stApp div[data-baseweb="select"] > div:focus-within,
.stApp div[data-testid="stNumberInput"] input:focus {
    border-color: #2563eb !important;
    box-shadow: 0 0 0 3px rgba(37,99,235,.13) !important;
}

/* Expander and table readability */
div[data-testid="stExpander"] {
    background: #ffffff !important;
    border: 1px solid #dce5f1 !important;
    border-radius: 12px !important;
}
div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] summary p,
div[data-testid="stExpander"] summary span {
    color: #183153 !important;
    font-weight: 700 !important;
}
div[data-testid="stDataFrame"] {
    color: #17243b !important;
}
div[data-testid="stDataFrame"] * {
    color: #17243b;
}
.stAlert p, .stAlert span {
    color: #24334a !important;
}

/* Buttons */
.stButton > button,
div[data-testid="stFormSubmitButton"] > button {
    min-height: 49px;
    padding: 0 24px;
    color: #ffffff !important;
    font-weight: 800 !important;
    background: linear-gradient(100deg, #1d4ed8, #3478ee) !important;
    border: 0 !important;
    border-radius: 11px !important;
    box-shadow: 0 7px 16px rgba(37,99,235,.20);
    transition: all .2s ease;
}
.stButton > button *,
div[data-testid="stFormSubmitButton"] > button *,
.stButton > button p,
div[data-testid="stFormSubmitButton"] > button p {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    opacity: 1 !important;
}
.stButton > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    background: linear-gradient(100deg, #1e40af, #2563eb) !important;
    transform: translateY(-1px);
    box-shadow: 0 10px 20px rgba(37,99,235,.25);
}

/* Prediction result */
.result-card {
    padding: 28px 32px;
    margin: 12px 0 20px 0;
    color: #ffffff;
    background: linear-gradient(118deg, #102747, #1e4f96);
    border-radius: 20px;
    box-shadow: 0 12px 28px rgba(20,55,105,.17);
}
.result-label {
    color: #c6dcff;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}
.result-value {
    color: #ffffff;
    font-family: 'Manrope', sans-serif;
    font-size: clamp(30px, 4vw, 43px);
    font-weight: 800;
    margin: 8px 0;
}
.result-note {
    color: #dceaff;
    font-size: 12px;
    line-height: 1.6;
}
.metric-card {
    min-height: 96px;
    padding: 17px 18px;
    background: #ffffff;
    border: 1px solid var(--line);
    border-radius: 15px;
}
.metric-label {
    color: #5d6d84;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: .5px;
    margin-bottom: 8px;
}
.metric-value {
    color: #17243b;
    font-size: 17px;
    font-weight: 800;
    overflow-wrap: anywhere;
}
.result-heading {
    color: #17243b;
    font-family: 'Manrope', sans-serif;
    font-size: 23px;
    font-weight: 800;
    margin: 24px 0 12px 0;
}
.small-note {
    color: #52637b;
    font-size: 12px;
    line-height: 1.6;
}
.footer-note {
    padding-top: 23px;
    margin-top: 30px;
    color: #607089;
    font-size: 11px;
    line-height: 1.8;
    text-align: center;
    border-top: 1px solid #e2e8f0;
}

@media (max-width: 700px) {
    .block-container { padding: 1rem 1rem 2rem 1rem; }
    .hero { padding: 27px 23px; border-radius: 18px; }
    .result-card { padding: 23px; }
}

/* ===== PERBAIKAN: paksa semua dropdown berwarna putih ===== */
.stApp [data-testid="stSelectbox"] div:not([data-testid="stWidgetLabel"]):not([data-testid="stWidgetLabel"] *) {
    background-color: #ffffff !important;
    color: #17243b !important;
    -webkit-text-fill-color: #17243b !important;
}
.stApp [data-testid="stSelectbox"] input,
.stApp [data-testid="stSelectbox"] button {
    background-color: transparent !important;
    color: #17243b !important;
    -webkit-text-fill-color: #17243b !important;
}
.stApp [data-testid="stSelectbox"] svg {
    color: #17243b !important;
    fill: #17243b !important;
}

/* Daftar pilihan yang muncul saat dropdown dibuka */
[data-testid="stSelectboxVirtualDropdown"],
[data-testid="stSelectboxVirtualDropdown"] div,
[data-baseweb="popover"] div,
[data-baseweb="popover"] ul,
[role="listbox"], [role="listbox"] div,
[role="option"] {
    background-color: #ffffff !important;
    color: #17243b !important;
    -webkit-text-fill-color: #17243b !important;
}
[role="option"]:hover, [role="option"]:hover div {
    background-color: #eaf2ff !important;
}

/* ===== Expander dan tabel spesifikasi berwarna terang ===== */
.stApp [data-testid="stExpander"] { margin-top: 14px; border: 0 !important; background: transparent !important; }
.stApp [data-testid="stExpander"] details {
    background: #ffffff !important;
    border: 1px solid #dce5f1 !important;
    border-radius: 12px !important;
    overflow: hidden;
}
.stApp [data-testid="stExpander"] summary { background: #ffffff !important; }
.stApp [data-testid="stExpander"] summary:hover { background: #eaf2ff !important; }
.stApp [data-testid="stExpander"] summary svg { color: #183153 !important; fill: #183153 !important; }
.stApp table.spec-table { width: 100%; margin: 0; border-collapse: collapse; font-size: 13px; }
.stApp table.spec-table tr { background: #ffffff !important; }
.stApp table.spec-table tr:nth-child(even) { background: #f5f8fd !important; }
.stApp table.spec-table th, .stApp table.spec-table td {
    padding: 9px 14px;
    border: 0 !important;
    border-bottom: 1px solid #e3eaf4 !important;
    color: #17243b !important;
    text-align: left;
}
.stApp table.spec-table th { width: 40%; font-weight: 700; color: #52637b !important; }
.stApp [data-testid="stExpander"] summary,
.stApp [data-testid="stExpander"] details > div { border-color: #e3eaf4 !important; }
.stApp table.spec-table, .stApp table.spec-table tr { border: 0 !important; }
</style>
""", unsafe_allow_html=True)

# =========================================================
# HEADER
# =========================================================
st.markdown("""
<div class="hero">
    <div class="hero-kicker">Machine Learning Application · Level 3</div>
    <div class="hero-title">Laptop Price Intelligence</div>
    <p class="hero-desc">
        Sistem estimasi harga laptop berdasarkan spesifikasi perangkat
        menggunakan model Machine Learning Linear Regression.
    </p>
    <div class="hero-chip">LINEAR REGRESSION &nbsp; • &nbsp; PRICE ESTIMATION</div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="info-strip">
    <b>Informasi:</b> Hasil prediksi merupakan estimasi berdasarkan pola pada dataset
    pelatihan, bukan harga pasar terkini atau penawaran resmi toko.
</div>
""", unsafe_allow_html=True)

# =========================================================
# LOAD MODEL
# =========================================================
if not MODEL_PATH.exists():
    st.error(
        "File model tidak ditemukan. Letakkan "
        "'model_prediksi_harga_laptop.joblib' di folder yang sama dengan app.py."
    )
    st.stop()

@st.cache_resource
def load_model(path):
    return joblib.load(path)

try:
    model = load_model(str(MODEL_PATH))
except Exception as error:
    st.error("Model belum berhasil dimuat.")
    st.code(str(error))
    st.info(
        "Pastikan versi Scikit-learn, Joblib, dan NumPy pada komputer sesuai "
        "dengan lingkungan saat model disimpan."
    )
    st.stop()

# =========================================================
# INPUT FORM
# =========================================================
with st.form("laptop_form"):
    # Bagian 1
    with st.container(border=False, key="basic-section"):
        st.markdown("""
        <div class="section-heading">01 &nbsp; Identitas dan spesifikasi dasar</div>
        <div class="section-subtitle">Tentukan merek, kategori, dan komponen utama laptop.</div>
        """, unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)

        with c1:
            company = st.selectbox(
                "Merek laptop",
                ["Acer", "Apple", "Asus", "Dell", "HP", "Lenovo", "MSI",
                 "Toshiba", "Samsung", "Other"]
            )
            laptop_type = st.selectbox(
                "Tipe laptop",
                ["Notebook", "Ultrabook", "Gaming", "2 in 1 Convertible",
                 "Workstation", "Netbook"]
            )
            inches = st.number_input(
                "Ukuran layar (inci)",
                min_value=10.0, max_value=20.0,
                value=15.6, step=0.1, format="%.1f"
            )

        with c2:
            ram = st.selectbox("RAM (GB)", [2, 4, 6, 8, 12, 16, 24, 32, 64], index=3)
            weight = st.number_input(
                "Berat laptop (kg)",
                min_value=0.5, max_value=6.0,
                value=1.8, step=0.05, format="%.2f"
            )
            opsys = st.selectbox(
                "Sistem operasi",
                ["Windows 10", "Windows 11", "No OS", "macOS", "Linux",
                 "Chrome OS", "Android", "Other"]
            )

        with c3:
            cpu_brand = st.selectbox(
                "Kategori CPU",
                ["Intel Core i3", "Intel Core i5", "Intel Core i7",
                 "Intel Core i9", "Intel Pentium", "Intel Celeron",
                 "Intel Core M", "AMD", "Other"]
            )
            gpu_brand = st.selectbox("Merek GPU", ["Intel", "Nvidia", "AMD", "Other"])
            touchscreen = st.selectbox("Touchscreen", ["Tidak", "Ya"])
            ips = st.selectbox("Panel IPS", ["Tidak", "Ya"])

    # Bagian 2
    with st.container(border=False, key="resolution-section"):
        st.markdown("""
        <div class="section-heading">02 &nbsp; Resolusi layar</div>
        <div class="section-subtitle">Masukkan resolusi horizontal dan vertikal layar.</div>
        """, unsafe_allow_html=True)

        r1, r2 = st.columns(2)
        with r1:
            x_res = st.selectbox(
                "Resolusi horizontal (X_res)",
                [1366, 1600, 1920, 2160, 2256, 2304, 2560, 2736, 2880, 3200, 3840],
                index=2
            )
        with r2:
            y_res = st.selectbox(
                "Resolusi vertikal (Y_res)",
                [768, 900, 1080, 1200, 1440, 1504, 1600, 1800, 2160],
                index=3
            )

    # Bagian 3
    with st.container(border=False, key="storage-section"):
        st.markdown("""
        <div class="section-heading">03 &nbsp; Kapasitas penyimpanan</div>
        <div class="section-subtitle">Atur kapasitas SSD, HDD, dan Flash Storage.</div>
        """, unsafe_allow_html=True)

        s1, s2, s3 = st.columns(3)
        with s1:
            ssd = st.selectbox(
                "SSD (GB)", [0, 8, 16, 32, 64, 128, 256, 512, 1000, 2000], index=6
            )
        with s2:
            hdd = st.selectbox("HDD (GB)", [0, 128, 256, 500, 1000, 2000], index=0)
        with s3:
            flash_storage = st.selectbox(
                "Flash Storage (GB)", [0, 8, 16, 32, 64, 128, 256, 512], index=0
            )

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    submitted = st.form_submit_button(
        "Hitung Estimasi Harga  →",
        type="primary",
        use_container_width=True
    )

# =========================================================
# PREDICTION
# =========================================================
if submitted:
    if inches <= 0:
        st.error("Ukuran layar harus lebih besar dari 0.")
        st.stop()

    ppi = float(np.sqrt(x_res**2 + y_res**2) / inches)

    # Nama kolom dan struktur fitur dipertahankan sesuai model awal.
    input_data = pd.DataFrame([{
        "Company": company,
        "TypeName": laptop_type,
        "Inches": float(inches),
        "Ram": int(ram),
        "OpSys": opsys,
        "Weight": float(weight),
        "Touchscreen": 1 if touchscreen == "Ya" else 0,
        "IPS": 1 if ips == "Ya" else 0,
        "X_res": int(x_res),
        "Y_res": int(y_res),
        "PPI": ppi,
        "Cpu_Brand": cpu_brand,
        "Gpu_Brand": gpu_brand,
        "SSD": float(ssd),
        "HDD": float(hdd),
        "Flash_Storage": float(flash_storage)
    }])

    try:
        prediction = float(model.predict(input_data)[0])

        st.markdown('<div class="result-heading">Hasil analisis</div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="result-card">
            <div class="result-label">Estimasi harga laptop</div>
            <div class="result-value">₹ {prediction:,.2f}</div>
            <div class="result-note">
                Prediksi dihasilkan oleh model Linear Regression berdasarkan spesifikasi input.
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="result-heading">Ringkasan spesifikasi</div>', unsafe_allow_html=True)

        metrics = [
            ("MEREK", company),
            ("PROSESOR", cpu_brand),
            ("RAM", f"{ram} GB"),
            ("PENYIMPANAN SSD", f"{ssd} GB")
        ]

        metric_columns = st.columns(4)
        for col, (label, value) in zip(metric_columns, metrics):
            with col:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                </div>
                """, unsafe_allow_html=True)

        with st.expander("Lihat seluruh spesifikasi yang dikirim ke model"):
            rows = "".join(
                f"<tr><th>{name}</th><td>{value}</td></tr>"
                for name, value in input_data.round(2).to_dict("records")[0].items()
            )
            st.markdown(
                f'<table class="spec-table"><tbody>{rows}</tbody></table>',
                unsafe_allow_html=True
            )

        st.markdown("""
        <p class="small-note">
            Nilai prediksi ditampilkan mengikuti satuan pada kolom <b>Price</b>
            dalam dataset. Mata uang diasumsikan Rupee India (INR) berdasarkan pola nilai pada dataset.
        </p>
        """, unsafe_allow_html=True)

    except Exception as error:
        st.error(f"Prediksi gagal dijalankan: {error}")
        st.write(
            "Pastikan struktur fitur pada aplikasi sama dengan fitur saat model dilatih."
        )

# =========================================================
# FOOTER
# =========================================================
st.markdown("""
<div class="footer-note">
    <b>LAPTOP PRICE INTELLIGENCE</b> &nbsp; • &nbsp; MACHINE LEARNING PROJECT<br>
    Linear Regression · Data Modelling & Evaluation
</div>
""", unsafe_allow_html=True)