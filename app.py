"""
=============================================================================
  Streamlit App — Spatial-Based Health Risk Prediction System
  Sistem Prediksi Risiko Kesehatan Wilayah DKI Jakarta
  XGBoost + K-Means Clustering
=============================================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Health Risk Prediction — DKI Jakarta",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
    /* ── Global ── */
    .main .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    /* ── Header ── */
    .main-header {
        background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, .25);
        border: 1px solid rgba(255, 255, 255, .08);
    }
    .main-header h1 {
        color: #ffffff;
        font-size: 2rem;
        font-weight: 700;
        margin: 0 0 .4rem;
    }
    .main-header p {
        color: rgba(255, 255, 255, .75);
        font-size: 1.05rem;
        margin: 0;
    }

    /* ── Metric cards ── */
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        padding: 1.3rem 1.5rem;
        border-radius: 14px;
        border: 1px solid rgba(255, 255, 255, .06);
        box-shadow: 0 4px 20px rgba(0, 0, 0, .15);
        text-align: center;
    }
    .metric-card .metric-value {
        font-size: 2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #00d2ff, #3a7bd5);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: .3rem 0;
    }
    .metric-card .metric-label {
        color: rgba(255, 255, 255, .55);
        font-size: .85rem;
        text-transform: uppercase;
        letter-spacing: .08em;
    }

    /* ── Risk badges ── */
    .risk-badge {
        display: inline-block;
        padding: .6rem 1.6rem;
        border-radius: 50px;
        font-weight: 700;
        font-size: 1.15rem;
        text-align: center;
    }
    .risk-high   { background: linear-gradient(135deg, #ff416c, #ff4b2b); color: #fff; }
    .risk-medium { background: linear-gradient(135deg, #f7971e, #ffd200); color: #1a1a2e; }
    .risk-low    { background: linear-gradient(135deg, #11998e, #38ef7d); color: #1a1a2e; }

    /* ── Prediction result card ── */
    .prediction-card {
        background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
        padding: 2rem;
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, .1);
        box-shadow: 0 8px 32px rgba(0, 0, 0, .3);
        margin: 1rem 0;
    }
    .prediction-card h3 {
        color: #fff;
        margin-top: 0;
    }

    /* ── Section headers ── */
    .section-header {
        background: linear-gradient(90deg, rgba(58, 123, 213, .15), transparent);
        padding: .8rem 1.2rem;
        border-left: 4px solid #3a7bd5;
        border-radius: 0 8px 8px 0;
        margin: 1.5rem 0 1rem;
    }
    .section-header h2 {
        color: #e0e0e0;
        font-size: 1.3rem;
        margin: 0;
    }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
    }
    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #ffffff;
    }

    /* ── Recommendation cards ── */
    .reco-card {
        background: rgba(255, 255, 255, .04);
        border: 1px solid rgba(255, 255, 255, .08);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin: .5rem 0;
    }
    .reco-card p { margin: 0; color: rgba(255, 255, 255, .85); }
</style>
""",
    unsafe_allow_html=True,
)


# ═══════════════════════════════════════════════════════════════════════════════
#  LOAD MODELS & DATA
# ═══════════════════════════════════════════════════════════════════════════════
@st.cache_resource
def load_models():
    base = os.path.dirname(os.path.abspath(__file__))
    model = joblib.load(os.path.join(base, "model_xgboost_health.pkl"))
    scaler = joblib.load(os.path.join(base, "scaler_health.pkl"))
    kmeans = joblib.load(os.path.join(base, "kmeans_model.pkl"))
    mapping = joblib.load(os.path.join(base, "cluster_mapping.pkl"))
    return model, scaler, kmeans, mapping


@st.cache_data
def load_data():
    base = os.path.dirname(os.path.abspath(__file__))
    df = pd.read_csv(os.path.join(base, "data_labeled.csv"))
    return df


try:
    model, scaler, kmeans, cluster_mapping = load_models()
    df = load_data()
    models_loaded = True
except Exception as e:
    models_loaded = False
    error_msg = str(e)

# ═══════════════════════════════════════════════════════════════════════════════
#  HEADER
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown(
    """
<div class="main-header">
    <h1>🏥 Spatial-Based Health Risk Prediction System</h1>
    <p>Sistem Prediksi Risiko Kesehatan Wilayah DKI Jakarta — XGBoost &amp; K-Means Clustering</p>
</div>
""",
    unsafe_allow_html=True,
)

if not models_loaded:
    st.error(
        f"⚠️ Model belum tersedia. Jalankan `python train_model.py` terlebih dahulu.\n\nError: {error_msg}"
    )
    st.stop()

# ═══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR — INPUT PREDIKSI
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🎯 Prediksi Risiko Wilayah")
    st.markdown("---")

    st.markdown("### 📊 Parameter Input")

    jumlah_penduduk = st.number_input(
        "👥 Jumlah Penduduk (jiwa)",
        min_value=0,
        max_value=500_000,
        value=50_000,
        step=1_000,
        help="Total jumlah penduduk WNI + WNA di wilayah",
    )

    kepadatan = st.number_input(
        "🏙️ Kepadatan Penduduk (jiwa/km²)",
        min_value=0,
        max_value=200_000,
        value=20_000,
        step=500,
        help="Kepadatan penduduk per kilometer persegi",
    )

    pm25 = st.slider(
        "🌫️ Kualitas Udara PM 2.5 (µg/m³)",
        min_value=0.0,
        max_value=200.0,
        value=50.0,
        step=0.5,
        help="Konsentrasi partikulat PM 2.5 di udara",
    )

    hujan = st.slider(
        "🌧️ Kemungkinan Curah Hujan",
        min_value=0.0,
        max_value=1.0,
        value=0.3,
        step=0.01,
        help="Probabilitas hujan (0 = tidak hujan, 1 = pasti hujan)",
    )

    air_layak = st.slider(
        "💧 Akses Air Layak (%)",
        min_value=0.0,
        max_value=100.0,
        value=99.0,
        step=0.1,
        help="Persentase penduduk dengan akses air layak minum",
    )

    st.markdown("---")

    predict_btn = st.button(
        "🔍  Prediksi Risiko",
        use_container_width=True,
        type="primary",
    )

    # ── Prediksi ──
    if predict_btn:
        input_array = np.array([[jumlah_penduduk, kepadatan, pm25, hujan, air_layak]])
        input_scaled = scaler.transform(input_array)
        prediction = model.predict(input_scaled)[0]
        risk_label = cluster_mapping.get(int(prediction), "Unknown")

        st.session_state["prediction_result"] = {
            "cluster": int(prediction),
            "label": risk_label,
            "inputs": {
                "Jumlah Penduduk": f"{jumlah_penduduk:,}",
                "Kepadatan": f"{kepadatan:,} jiwa/km²",
                "PM 2.5": f"{pm25} µg/m³",
                "Curah Hujan": f"{hujan:.2f}",
                "Air Layak": f"{air_layak}%",
            },
        }

# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN CONTENT
# ═══════════════════════════════════════════════════════════════════════════════

# ── Prediction Result ────────────────────────────────────────────────────────
if "prediction_result" in st.session_state:
    result = st.session_state["prediction_result"]
    label = result["label"]

    badge_class = {
        "Tinggi": "risk-high",
        "Sedang": "risk-medium",
        "Rendah": "risk-low",
    }.get(label, "risk-low")

    emoji = {"Tinggi": "🔴", "Sedang": "🟡", "Rendah": "🟢"}.get(label, "⚪")

    st.markdown(
        f"""
    <div class="prediction-card">
        <h3>📋 Hasil Analisis Risiko Spasial</h3>
        <div style="text-align:center; margin:1.5rem 0;">
            <span class="risk-badge {badge_class}">{emoji} Risiko {label}</span>
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    # Input summary columns
    cols = st.columns(5)
    inputs = result["inputs"]
    icons = ["👥", "🏙️", "🌫️", "🌧️", "💧"]
    for i, (key, val) in enumerate(inputs.items()):
        with cols[i]:
            st.markdown(
                f"""
            <div class="metric-card">
                <div class="metric-label">{icons[i]} {key}</div>
                <div class="metric-value" style="font-size:1.2rem;">{val}</div>
            </div>
            """,
                unsafe_allow_html=True,
            )

    # Recommendations
    st.markdown("")
    if label == "Tinggi":
        st.error(
            "⚠️ **ZONA RISIKO TINGGI** — Wilayah ini memerlukan perhatian khusus!"
        )
        reco = [
            "🏥 Tingkatkan pengawasan sanitasi dan kesehatan masyarakat",
            "😷 Anjurkan penggunaan masker dan pemeriksaan rutin ISPA",
            "💧 Periksa kualitas sumber air minum secara berkala",
            "🌳 Dorong program penghijauan untuk memperbaiki kualitas udara",
            "📊 Lakukan surveilans epidemiologi lebih intensif",
        ]
    elif label == "Sedang":
        st.warning("⚡ **ZONA RISIKO SEDANG** — Pemantauan berkala diperlukan.")
        reco = [
            "📋 Lakukan monitoring rutin terhadap indikator kesehatan",
            "🚰 Pastikan sistem penyediaan air bersih berfungsi optimal",
            "🏗️ Perhatikan kepadatan bangunan dan ventilasi",
            "📢 Sosialisasikan pola hidup bersih dan sehat (PHBS)",
        ]
    else:
        st.success("✅ **ZONA AMAN** — Risiko kesehatan rendah.")
        reco = [
            "👍 Pertahankan kualitas lingkungan saat ini",
            "🔄 Lanjutkan program pemantauan rutin",
            "📈 Tingkatkan cakupan air bersih jika belum 100%",
        ]

    with st.expander("📝 Rekomendasi Kesehatan", expanded=True):
        for r in reco:
            st.markdown(
                f'<div class="reco-card"><p>{r}</p></div>', unsafe_allow_html=True
            )

    st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════════
#  OVERVIEW METRICS
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown(
    '<div class="section-header"><h2>📊 Ringkasan Dataset</h2></div>',
    unsafe_allow_html=True,
)

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.markdown(
        f"""
    <div class="metric-card">
        <div class="metric-label">Total Wilayah</div>
        <div class="metric-value">{df['kelurahan'].nunique()}</div>
    </div>""",
        unsafe_allow_html=True,
    )

with col2:
    st.markdown(
        f"""
    <div class="metric-card">
        <div class="metric-label">Periode Data</div>
        <div class="metric-value">{int(df['periode_data'].min())}–{int(df['periode_data'].max())}</div>
    </div>""",
        unsafe_allow_html=True,
    )

with col3:
    n_high = (df["label_risiko"] == "Tinggi").sum()
    st.markdown(
        f"""
    <div class="metric-card">
        <div class="metric-label">🔴 Risiko Tinggi</div>
        <div class="metric-value" style="background:linear-gradient(135deg,#ff416c,#ff4b2b);-webkit-background-clip:text;">{n_high}</div>
    </div>""",
        unsafe_allow_html=True,
    )

with col4:
    n_med = (df["label_risiko"] == "Sedang").sum()
    st.markdown(
        f"""
    <div class="metric-card">
        <div class="metric-label">🟡 Risiko Sedang</div>
        <div class="metric-value" style="background:linear-gradient(135deg,#f7971e,#ffd200);-webkit-background-clip:text;">{n_med}</div>
    </div>""",
        unsafe_allow_html=True,
    )

with col5:
    n_low = (df["label_risiko"] == "Rendah").sum()
    st.markdown(
        f"""
    <div class="metric-card">
        <div class="metric-label">🟢 Risiko Rendah</div>
        <div class="metric-value" style="background:linear-gradient(135deg,#11998e,#38ef7d);-webkit-background-clip:text;">{n_low}</div>
    </div>""",
        unsafe_allow_html=True,
    )

# ═══════════════════════════════════════════════════════════════════════════════
#  VISUALISASI
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("")

tab1, tab2, tab3, tab4 = st.tabs(
    ["🗺️ Distribusi Risiko", "📈 Clustering", "🎯 Feature Importance", "📋 Data"]
)

# ── Tab 1: Distribusi Risiko ─────────────────────────────────────────────────
with tab1:
    st.markdown(
        '<div class="section-header"><h2>Distribusi Risiko per Kota/Kabupaten</h2></div>',
        unsafe_allow_html=True,
    )

    color_map = {"Tinggi": "#ff4b2b", "Sedang": "#ffd200", "Rendah": "#38ef7d"}

    # ── Filter by year
    years = sorted(df["periode_data"].unique())
    selected_year = st.selectbox("Pilih Tahun", years, index=len(years) - 1)
    df_year = df[df["periode_data"] == selected_year]

    col_a, col_b = st.columns(2)

    with col_a:
        # Stacked bar: risk per kota
        risk_counts = (
            df_year.groupby(["kota_kabupaten", "label_risiko"])
            .size()
            .reset_index(name="count")
        )
        fig_bar = px.bar(
            risk_counts,
            x="kota_kabupaten",
            y="count",
            color="label_risiko",
            color_discrete_map=color_map,
            title=f"Distribusi Tingkat Risiko — {selected_year}",
            labels={
                "kota_kabupaten": "Kota/Kabupaten",
                "count": "Jumlah Kelurahan",
                "label_risiko": "Risiko",
            },
            barmode="stack",
        )
        fig_bar.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e0e0e0"),
            height=450,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_b:
        # Pie chart
        risk_total = df_year["label_risiko"].value_counts().reset_index()
        risk_total.columns = ["label_risiko", "count"]
        fig_pie = px.pie(
            risk_total,
            values="count",
            names="label_risiko",
            color="label_risiko",
            color_discrete_map=color_map,
            title=f"Proporsi Risiko Keseluruhan — {selected_year}",
            hole=0.45,
        )
        fig_pie.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e0e0e0"),
            height=450,
        )
        fig_pie.update_traces(
            textposition="inside", textinfo="percent+label"
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    # ── Box plot: kepadatan per risiko
    fig_box = px.box(
        df_year,
        x="label_risiko",
        y="jumlah_kepadatan",
        color="label_risiko",
        color_discrete_map=color_map,
        title="Distribusi Kepadatan Penduduk per Tingkat Risiko",
        labels={
            "label_risiko": "Tingkat Risiko",
            "jumlah_kepadatan": "Kepadatan (jiwa/km²)",
        },
        category_orders={"label_risiko": ["Rendah", "Sedang", "Tinggi"]},
    )
    fig_box.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e0e0e0"),
        showlegend=False,
        height=400,
    )
    st.plotly_chart(fig_box, use_container_width=True)

# ── Tab 2: Clustering Scatter ────────────────────────────────────────────────
with tab2:
    st.markdown(
        '<div class="section-header"><h2>Visualisasi Hasil Clustering (K-Means)</h2></div>',
        unsafe_allow_html=True,
    )

    col_x_opt, col_y_opt = st.columns(2)
    cluster_features = [
        "jumlah_kepadatan",
        "kualitas_udara_pm_2.5",
        "kemungkinan_hujan",
        "persen_air_layak",
        "jumlah_penduduk_wni_wna",
    ]

    with col_x_opt:
        x_feat = st.selectbox("Sumbu X", cluster_features, index=0)
    with col_y_opt:
        y_feat = st.selectbox("Sumbu Y", cluster_features, index=1)

    fig_scatter = px.scatter(
        df,
        x=x_feat,
        y=y_feat,
        color="label_risiko",
        color_discrete_map=color_map,
        hover_data=["kelurahan", "kecamatan", "kota_kabupaten", "periode_data"],
        title=f"Scatter Plot: {x_feat} vs {y_feat}",
        labels={"label_risiko": "Tingkat Risiko"},
        opacity=0.7,
    )
    fig_scatter.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e0e0e0"),
        height=550,
    )
    fig_scatter.update_traces(marker=dict(size=8, line=dict(width=0.5, color="#222")))
    st.plotly_chart(fig_scatter, use_container_width=True)

    # ── Heatmap: rata-rata fitur per cluster
    st.markdown(
        '<div class="section-header"><h2>Rata-rata Fitur per Cluster</h2></div>',
        unsafe_allow_html=True,
    )

    avg_features = (
        df.groupby("label_risiko")[
            [
                "jumlah_kepadatan",
                "kualitas_udara_pm_2.5",
                "kemungkinan_hujan",
                "persen_air_layak",
            ]
        ]
        .mean()
        .round(2)
    )
    avg_features = avg_features.reindex(["Rendah", "Sedang", "Tinggi"])

    fig_heat = go.Figure(
        data=go.Heatmap(
            z=avg_features.values,
            x=avg_features.columns.tolist(),
            y=avg_features.index.tolist(),
            colorscale="Viridis",
            text=avg_features.values.round(1),
            texttemplate="%{text}",
            textfont={"size": 12},
        )
    )
    fig_heat.update_layout(
        title="Heatmap Rata-rata Fitur per Tingkat Risiko",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e0e0e0"),
        height=350,
    )
    st.plotly_chart(fig_heat, use_container_width=True)

# ── Tab 3: Feature Importance ────────────────────────────────────────────────
with tab3:
    st.markdown(
        '<div class="section-header"><h2>XGBoost Feature Importance</h2></div>',
        unsafe_allow_html=True,
    )

    feature_cols = [
        "jumlah_penduduk_wni_wna",
        "jumlah_kepadatan",
        "kualitas_udara_pm_2.5",
        "kemungkinan_hujan",
        "persen_air_layak",
    ]
    importances = model.feature_importances_
    fi_df = pd.DataFrame(
        {"Feature": feature_cols, "Importance": importances}
    ).sort_values("Importance", ascending=True)

    fig_fi = px.bar(
        fi_df,
        x="Importance",
        y="Feature",
        orientation="h",
        title="Feature Importance — XGBoost Classifier",
        color="Importance",
        color_continuous_scale="Viridis",
    )
    fig_fi.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e0e0e0"),
        height=400,
        showlegend=False,
    )
    st.plotly_chart(fig_fi, use_container_width=True)

    # Explanation
    st.markdown(
        """
    > **Interpretasi**: Semakin tinggi nilai importance, semakin besar pengaruh fitur tersebut
    > terhadap keputusan model dalam mengklasifikasikan tingkat risiko kesehatan suatu wilayah.
    """
    )

    # Model performance
    st.markdown(
        '<div class="section-header"><h2>Performa Model</h2></div>',
        unsafe_allow_html=True,
    )

    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, classification_report

    X_all = df[feature_cols].values
    y_all = df["cluster_risiko"].values
    X_scaled_all = scaler.transform(X_all)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_scaled_all, y_all, test_size=0.2, random_state=42, stratify=y_all
    )
    y_pred = model.predict(X_te)
    acc = accuracy_score(y_te, y_pred)

    perf_col1, perf_col2 = st.columns(2)
    with perf_col1:
        st.markdown(
            f"""
        <div class="metric-card">
            <div class="metric-label">Akurasi Model</div>
            <div class="metric-value">{acc * 100:.1f}%</div>
        </div>""",
            unsafe_allow_html=True,
        )

    with perf_col2:
        st.markdown(
            f"""
        <div class="metric-card">
            <div class="metric-label">Total Training Data</div>
            <div class="metric-value">{len(X_tr)}</div>
        </div>""",
            unsafe_allow_html=True,
        )

    # Classification report as table
    target_names = [
        cluster_mapping.get(i, f"Cluster {i}") for i in range(len(cluster_mapping))
    ]
    report = classification_report(y_te, y_pred, target_names=target_names, output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(
        report_df.style.format("{:.2f}").background_gradient(cmap="viridis"),
        use_container_width=True,
    )

# ── Tab 4: Data Table ────────────────────────────────────────────────────────
with tab4:
    st.markdown(
        '<div class="section-header"><h2>Data Lengkap + Label Risiko</h2></div>',
        unsafe_allow_html=True,
    )

    # Filters
    fcol1, fcol2, fcol3 = st.columns(3)
    with fcol1:
        filter_year = st.multiselect(
            "Filter Tahun",
            options=sorted(df["periode_data"].unique()),
            default=sorted(df["periode_data"].unique()),
        )
    with fcol2:
        filter_kota = st.multiselect(
            "Filter Kota/Kabupaten",
            options=sorted(df["kota_kabupaten"].unique()),
            default=sorted(df["kota_kabupaten"].unique()),
        )
    with fcol3:
        filter_risk = st.multiselect(
            "Filter Risiko",
            options=["Rendah", "Sedang", "Tinggi"],
            default=["Rendah", "Sedang", "Tinggi"],
        )

    df_filtered = df[
        (df["periode_data"].isin(filter_year))
        & (df["kota_kabupaten"].isin(filter_kota))
        & (df["label_risiko"].isin(filter_risk))
    ]

    display_cols = [
        "periode_data",
        "kota_kabupaten",
        "kecamatan",
        "kelurahan",
        "jumlah_penduduk_wni_wna",
        "jumlah_kepadatan",
        "kualitas_udara_pm_2.5",
        "kemungkinan_hujan",
        "persen_air_layak",
        "label_risiko",
    ]

    st.dataframe(
        df_filtered[display_cols].style.apply(
            lambda col: [
                "color: #ff4b2b"
                if v == "Tinggi"
                else ("color: #ffd200" if v == "Sedang" else "color: #38ef7d")
                for v in col
            ],
            subset=["label_risiko"],
            axis=0,
        ),
        use_container_width=True,
        height=500,
    )

    st.caption(f"Menampilkan {len(df_filtered)} dari {len(df)} data")

# ═══════════════════════════════════════════════════════════════════════════════
#  FOOTER
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown(
    """
<div style="text-align:center; padding:1rem; color:rgba(255,255,255,.4); font-size:.85rem;">
    Spatial-Based Health Risk Prediction System — DKI Jakarta<br>
    Machine Learning Final Project &bull; BINUS University &bull; 2024/2025
</div>
""",
    unsafe_allow_html=True,
)
