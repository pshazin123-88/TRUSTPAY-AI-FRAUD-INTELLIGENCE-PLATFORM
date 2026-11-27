import json
from datetime import datetime
from pathlib import Path
from io import BytesIO

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# TRUSTPAY AI — local research demonstration
ROOT = Path.home() / "TRUSTPAY_AI"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)
HISTORY_FILE = REPORTS / "transaction_history.csv"

st.set_page_config(
    page_title="TRUSTPAY AI | Fraud Intelligence",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- Theme -----------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {
 background: radial-gradient(circle at 8% 0%,rgba(35,105,255,.15),transparent 28%),
             radial-gradient(circle at 95% 5%,rgba(0,210,175,.10),transparent 25%),#080d18;
 color:#edf3ff;
}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#101b30,#0a1221);border-right:1px solid #243650;}
[data-testid="stHeader"] {background:rgba(8,13,24,.72);}
h1,h2,h3 {font-family:'Space Grotesk',sans-serif!important;letter-spacing:-.4px;}
.hero {
 padding:28px 30px;border:1px solid rgba(115,160,230,.25);border-radius:22px;
 background:linear-gradient(115deg,rgba(24,49,88,.98),rgba(14,30,53,.92) 60%,rgba(8,83,79,.62));
 box-shadow:0 18px 55px rgba(0,0,0,.22);margin-bottom:22px;
}
.eyebrow {color:#6ee7d2;text-transform:uppercase;font-size:11px;font-weight:700;letter-spacing:2px;}
.hero-title {font-family:'Space Grotesk';font-size:clamp(28px,4vw,43px);font-weight:700;line-height:1.12;margin:8px 0;color:#f7faff;}
.hero-sub {color:#b8c9e5;font-size:14px;max-width:780px;}
.metric-card {background:linear-gradient(145deg,rgba(23,39,64,.98),rgba(12,23,41,.98));border:1px solid rgba(130,160,205,.19);padding:18px;border-radius:17px;min-height:116px;}
.metric-label {color:#9db0ce;font-size:11px;font-weight:700;letter-spacing:.8px;}
.metric-value {color:#f4f8ff;font-family:'Space Grotesk';font-size:29px;font-weight:700;margin-top:8px;}
.metric-note {color:#6ee7d2;font-size:11px;margin-top:3px;}
.kicker {color:#70e3d0;font-size:11px;letter-spacing:1.6px;font-weight:700;text-transform:uppercase;}
.panel {background:rgba(16,27,45,.78);border:1px solid rgba(130,160,205,.16);border-radius:18px;padding:18px 20px;}
.small-muted {color:#9aacc7;font-size:12px;}
div[data-testid="stMetric"] {background:rgba(18,31,51,.78);border:1px solid rgba(130,160,205,.17);padding:13px 15px;border-radius:14px;}
.stButton>button[kind="primary"],.stFormSubmitButton>button {border:0;border-radius:11px;background:linear-gradient(90deg,#2878ff,#11bfa6);color:white;font-weight:700;}
.stDownloadButton>button {border-radius:10px;}
[data-testid="stDataFrame"] {border:1px solid rgba(130,160,205,.18);border-radius:12px;}
.stTabs [data-baseweb="tab"] {background:rgba(24,38,60,.65);border-radius:9px 9px 0 0;}
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

# ----------------------------- Model -----------------------------
@st.cache_resource
def load_artifacts():
    model_path = MODELS / "trustpay_final_baseline_model.pkl"
    prep_path = MODELS / "trustpay_final_preprocessor.pkl"
    if not model_path.exists() or not prep_path.exists():
        raise FileNotFoundError(
            "Expected trustpay_final_baseline_model.pkl and "
            "trustpay_final_preprocessor.pkl inside TRUSTPAY_AI/models."
        )
    model = joblib.load(model_path)
    preprocessor = joblib.load(prep_path)
    threshold = 0.3306170798471567
    config_path = REPORTS / "best_model_configuration.json"
    if config_path.exists():
        with open(config_path, encoding="utf-8") as f:
            threshold = float(json.load(f).get("classification_threshold", threshold))
    return model, preprocessor, threshold

try:
    model, preprocessor, threshold = load_artifacts()
except Exception as exc:
    st.error(f"Could not load model artifacts: {exc}")
    st.stop()

# ----------------------------- Data helpers -----------------------------
def load_history():
    if HISTORY_FILE.exists():
        try:
            return pd.read_csv(HISTORY_FILE)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()

def save_record(record):
    existing = load_history()
    pd.concat([existing, pd.DataFrame([record])], ignore_index=True).to_csv(HISTORY_FILE, index=False)


def build_pdf_report(data):
    """Create a local PDF summary with charts from the selected demo records."""
    try:
        import matplotlib.pyplot as plt
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import inch
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
        )
    except ImportError as exc:
        raise RuntimeError(
            "PDF export needs reportlab and matplotlib. Install them with: "
            "pip install reportlab matplotlib"
        ) from exc

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4, rightMargin=38, leftMargin=38, topMargin=38, bottomMargin=38
    )
    styles = getSampleStyleSheet()
    story = [
        Paragraph("TRUSTPAY AI — Fraud Analytics Report", styles["Title"]),
        Paragraph("Local research demonstration · Synthetic-data prototype", styles["Normal"]),
        Spacer(1, 12),
    ]

    n = len(data)
    fraud_n = int((data["Model Classification"] == "Fraud").sum()) if n else 0
    legit_n = int((data["Model Classification"] == "Legitimate").sum()) if n else 0
    mean_prob = pd.to_numeric(data.get("Fraud Probability (%)"), errors="coerce").mean() if n else 0
    summary = [
        ["Metric", "Value"],
        ["Records included", str(n)],
        ["Fraud-classified", str(fraud_n)],
        ["Legitimate-classified", str(legit_n)],
        ["Mean model-estimated probability", f"{mean_prob:.2f}%" if pd.notna(mean_prob) else "N/A"],
        ["Generated", datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
    ]
    table = Table(summary, colWidths=[3.2 * inch, 2.5 * inch])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17345a")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f3f7fc")),
        ("PADDING", (0, 0), (-1, -1), 7),
    ]))
    story += [table, Spacer(1, 16)]

    if n:
        # Classification chart
        fig, ax = plt.subplots(figsize=(6.5, 2.8))
        ax.bar(["Fraud-classified", "Legitimate-classified"], [fraud_n, legit_n],
               color=["#f06b7d", "#35c7a6"])
        ax.set_ylabel("Number of records")
        ax.set_title("Classification breakdown")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        chart_buffer = BytesIO()
        fig.savefig(chart_buffer, format="png", dpi=150)
        plt.close(fig)
        chart_buffer.seek(0)
        story += [Paragraph("Classification breakdown", styles["Heading2"]),
                  RLImage(chart_buffer, width=6.1 * inch, height=2.6 * inch), Spacer(1, 10)]

        # Probability distribution chart
        probs = pd.to_numeric(data["Fraud Probability (%)"], errors="coerce").dropna()
        if len(probs):
            fig, ax = plt.subplots(figsize=(6.5, 2.8))
            ax.hist(probs, bins=min(12, max(4, len(probs))), color="#28a9dc", edgecolor="white")
            ax.set_xlabel("Model-estimated fraud probability (%)")
            ax.set_ylabel("Number of records")
            ax.set_title("Probability distribution")
            ax.grid(axis="y", alpha=0.25)
            fig.tight_layout()
            chart_buffer2 = BytesIO()
            fig.savefig(chart_buffer2, format="png", dpi=150)
            plt.close(fig)
            chart_buffer2.seek(0)
            story += [Paragraph("Probability distribution", styles["Heading2"]),
                      RLImage(chart_buffer2, width=6.1 * inch, height=2.6 * inch), Spacer(1, 10)]

        story.append(Paragraph("Recent records", styles["Heading2"]))
        cols = ["Transaction ID", "Amount (₹)", "Payment Channel",
                "Fraud Probability (%)", "Model Classification"]
        available = [c for c in cols if c in data.columns]
        rows = [available]
        for _, row in data[available].tail(12).iterrows():
            rows.append([str(row[c]) for c in available])
        detail_table = Table(rows, repeatRows=1)
        detail_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17345a")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
            ("FONTSIZE", (0, 0), (-1, -1), 7),
            ("PADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(detail_table)

    story += [Spacer(1, 12), Paragraph(
        "Important: This report summarizes only records entered into this local demonstration. "
        "Predictions are experimental, based on a synthetic-data research model, and are not "
        "verified fraud findings or payment decisions.", styles["Italic"]
    )]
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()

def metric_card(label, value, note):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )

def chart_theme(chart):
    return chart.configure(
        background="transparent",
        view=alt.ViewConfig(strokeOpacity=0),
        axis=alt.Axis(
            labelColor="#aebed5",
            titleColor="#cbd8eb",
            gridColor="#26364d",
            domainColor="#40516a",
            tickColor="#40516a",
            labelFont="DM Sans",
            titleFont="DM Sans",
        ),
        legend=alt.Legend(labelColor="#cbd8eb", titleColor="#cbd8eb"),
        title=alt.TitleConfig(color="#edf3ff", font="Space Grotesk"),
    )

history = load_history()
total = len(history)
fraud_total = int((history["Model Classification"] == "Fraud").sum()) if total and "Model Classification" in history else 0
legit_total = int((history["Model Classification"] == "Legitimate").sum()) if total and "Model Classification" in history else 0
avg_prob = float(history["Fraud Probability (%)"].mean()) if total and "Fraud Probability (%)" in history else 0.0

# ----------------------------- Navigation -----------------------------
with st.sidebar:
    st.markdown("## 💳 TRUSTPAY AI")
    st.caption("FRAUD INTELLIGENCE PLATFORM")
    st.markdown("---")
    page = st.radio(
        "NAVIGATION",
        ["Overview", "Analyze Transaction", "Fraud Analytics", "Transaction History", "About & Model"],
    )
    st.markdown("---")
    st.markdown("**SYSTEM STATUS**")
    st.markdown("🟢 Model artifacts loaded")
    st.markdown("🔵 Research demonstration")
    st.caption("Synthetic-data prototype · Not connected to a payment network")
    st.markdown("---")
    st.caption("TRUSTPAY AI · Research build")

st.markdown("""
<div class="hero">
 <div class="eyebrow">Intelligent payment security · Research prototype</div>
 <div class="hero-title">See risk before it becomes a problem.</div>
 <div class="hero-sub">Explore transaction patterns with a machine-learning baseline and review an experimental fraud-risk signal in one workspace.</div>
</div>
""", unsafe_allow_html=True)

# ----------------------------- Overview -----------------------------
if page == "Overview":
    st.markdown('<div class="kicker">Live workspace</div>', unsafe_allow_html=True)
    st.subheader("Your fraud-monitoring overview")
    c1,c2,c3,c4 = st.columns(4)
    with c1: metric_card("TRANSACTIONS ANALYZED",f"{total:,}","Saved in this local demo")
    with c2: metric_card("FRAUD FLAGS",f"{fraud_total:,}","Model classifications")
    with c3: metric_card("LEGITIMATE FLAGS",f"{legit_total:,}","Model classifications")
    with c4: metric_card("AVG. FRAUD PROBABILITY",f"{avg_prob:.1f}%","Across saved analyses")

    st.write("")
    left,right = st.columns([1.25,1])
    with left:
        st.markdown('<div class="panel">',unsafe_allow_html=True)
        st.markdown("### Transaction activity")
        if total and "Analysis Time" in history:
            dated = history.copy()
            dated["Analysis Time"] = pd.to_datetime(dated["Analysis Time"],errors="coerce")
            daily = dated.dropna(subset=["Analysis Time"]).set_index("Analysis Time").resample("D").size().rename("Transactions").reset_index()
            if len(daily):
                line = alt.Chart(daily).mark_line(point=alt.OverlayMarkDef(filled=True,size=65),strokeWidth=3,color="#39c6e8").encode(
                    x=alt.X("Analysis Time:T",title="Analysis date",axis=alt.Axis(format="%b %d")),
                    y=alt.Y("Transactions:Q",title="Transactions",scale=alt.Scale(zero=True)),
                    tooltip=[alt.Tooltip("Analysis Time:T",title="Date"),alt.Tooltip("Transactions:Q")]
                ).properties(height=260)
                st.altair_chart(chart_theme(line),use_container_width=True)
            else: st.info("No dated activity available yet.")
        else: st.info("Analyze your first transaction to start building local activity history.")
        st.markdown("</div>",unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel">',unsafe_allow_html=True)
        st.markdown("### Classification mix")
        if total:
            mix = pd.DataFrame({"Classification":["Fraud-classified","Legitimate-classified"],"Transactions":[fraud_total,legit_total]})
            bars = alt.Chart(mix).mark_bar(cornerRadiusTopLeft=7,cornerRadiusTopRight=7).encode(
                x=alt.X("Classification:N",title=None,axis=alt.Axis(labelAngle=0,labelLimit=120)),
                y=alt.Y("Transactions:Q",title="Transactions",scale=alt.Scale(zero=True)),
                color=alt.Color("Classification:N",scale=alt.Scale(domain=["Fraud-classified","Legitimate-classified"],range=["#f06b7d","#35c7a6"]),legend=None),
                tooltip=["Classification","Transactions"]
            ).properties(height=260)
            st.altair_chart(chart_theme(bars),use_container_width=True)
        else: st.info("Classification analytics will appear after your first analysis.")
        st.markdown("</div>",unsafe_allow_html=True)

    st.write("")
    st.markdown("### Recent activity")
    if total: st.dataframe(history.tail(8).iloc[::-1],use_container_width=True,hide_index=True)
    else: st.caption("No transactions analyzed yet.")

# ----------------------------- Analyze -----------------------------
elif page == "Analyze Transaction":
    st.markdown('<div class="kicker">Risk assessment</div>',unsafe_allow_html=True)
    st.subheader("Analyze a transaction")
    st.caption("Enter transaction characteristics. The model returns an experimental probability estimate.")
    with st.form("transaction_form"):
        st.markdown("#### 💸 Payment details")
        a,b,c = st.columns(3)
        with a:
            amount = st.number_input("Transaction amount (₹)",min_value=0.0,value=1500.0,step=100.0)
            avg_amount = st.number_input("Average amount in last 30 days (₹)",min_value=0.0,value=1000.0,step=100.0)
            deviation = st.number_input("Amount deviation ratio",min_value=0.0,value=0.5,step=0.1)
            channel = st.selectbox("Payment channel",["Online","QR","UPI"])
        with b:
            merchant = st.selectbox("Merchant category",["Entertainment","Food","Grocery","Healthcare","Other","Shopping","Travel","Utilities"])
            device_age = st.number_input("Device age (days)",min_value=0,value=180)
            new_device = st.selectbox("New device?",[0,1],format_func=lambda x:"Yes" if x else "No")
            network = st.selectbox("Network quality",["Good","Normal","Poor"])
        with c:
            count_1h = st.number_input("Transactions in last hour",min_value=0,value=2)
            count_24h = st.number_input("Transactions in last 24 hours",min_value=0,value=5)
            distance = st.number_input("Distance from usual location (km)",min_value=0.0,value=2.0)
            pin_fails = st.number_input("Failed PIN attempts (24 hours)",min_value=0,value=0)
        st.markdown("#### 👤 Customer & timing")
        d,e,f = st.columns(3)
        with d: tenure = st.number_input("Customer tenure (days)",min_value=0,value=365)
        with e: txn_date = st.date_input("Transaction date",value=datetime.now().date())
        with f: txn_time = st.time_input("Transaction time",value=datetime.now().time().replace(second=0,microsecond=0))
        submitted = st.form_submit_button("⚡ Analyze transaction",type="primary",use_container_width=True)

    if submitted:
        dt = datetime.combine(txn_date,txn_time)
        hour,day,month = dt.hour,dt.weekday(),dt.month
        # Feature definitions from the user's Notebook 02
        night = int(0 <= hour < 5)
        weekend = int(day >= 5)
        log_amount = np.log1p(amount)
        log_avg = np.log1p(avg_amount)
        velocity = count_1h / (count_24h + 1)
        input_df = pd.DataFrame([{
            "transaction_amount":amount,"avg_amount_30d":avg_amount,
            "amount_deviation_ratio":deviation,"device_age_days":device_age,
            "is_new_device":new_device,"txn_count_1h":count_1h,
            "txn_count_24h":count_24h,"distance_from_usual_km":distance,
            "failed_pin_attempts_24h":pin_fails,"customer_tenure_days":tenure,
            "transaction_hour":hour,"transaction_day":day,"transaction_month":month,
            "is_weekend":weekend,"is_night_transaction":night,
            "log_transaction_amount":log_amount,"log_avg_amount_30d":log_avg,
            "transaction_velocity_ratio":velocity,"merchant_category":merchant,
            "payment_channel":channel,"network_quality":network
        }])
        try:
            transformed = preprocessor.transform(input_df)
            probability = float(model.predict_proba(transformed)[0,1])
            classification = "Fraud" if probability >= threshold else "Legitimate"
            pct = probability*100
            band = "Low" if pct < 30 else ("Medium" if pct < 70 else "High")
            txn_id = "TP-" + datetime.now().strftime("%y%m%d%H%M%S%f")
            record = {
                "Transaction ID":txn_id,"Analysis Time":datetime.now().isoformat(timespec="seconds"),
                "Amount (₹)":round(float(amount),2),"Merchant Category":merchant,
                "Payment Channel":channel,"Fraud Probability (%)":round(pct,2),
                "Risk Level (Demo)":band,"Model Classification":classification,
                "Network Quality":network,"New Device":"Yes" if new_device else "No"
            }
            save_record(record)
            st.session_state["last_result"] = (record,input_df)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

    if st.session_state.get("last_result"):
        record,input_df = st.session_state["last_result"]
        st.markdown("---")
        st.markdown('<div class="kicker">Model output</div>',unsafe_allow_html=True)
        st.subheader("Transaction assessment")
        x,y,z = st.columns(3)
        with x: metric_card("FRAUD PROBABILITY",f'{record["Fraud Probability (%)"]:.2f}%',"Model-estimated probability")
        with y: metric_card("DEMO RISK BAND",record["Risk Level (Demo)"],"Illustrative score band")
        with z: metric_card("MODEL CLASSIFICATION",record["Model Classification"],f"Threshold: {threshold:.3f}")
        st.progress(record["Fraud Probability (%)"]/100)
        if record["Model Classification"] == "Fraud":
            st.warning("The model classified this sample as fraud. This is a research prediction, not a verified fraud finding.")
        else:
            st.success("The model classified this sample as legitimate. This is not a guarantee that the transaction is safe.")
        with st.expander("View engineered model inputs"):
            st.dataframe(input_df.T.rename(columns={0:"Value"}),use_container_width=True)
        with st.expander("How to interpret this result"):
            st.write("The probability is a model estimate. Classification uses the validation-selected threshold. Low/Medium/High are separate illustrative score bands, not calibrated operational risk ratings.")

# ----------------------------- Fraud Analytics -----------------------------
elif page == "Fraud Analytics":
    st.markdown('<div class="kicker">Risk intelligence</div>',unsafe_allow_html=True)
    st.subheader("Fraud analytics")
    st.caption("Filter, inspect and export records entered into this local demonstration.")
    if not total:
        st.info("No saved analyses yet. Analyze a few sample transactions first.")
    else:
        filtered = history.copy()

        # Interactive filters
        st.markdown("### Filter analytics")
        f1, f2, f3 = st.columns(3)
        with f1:
            channel_options = ["All"] + sorted(filtered["Payment Channel"].dropna().astype(str).unique().tolist())
            chosen_channel = st.selectbox("Payment channel", channel_options, key="analytics_channel")
        with f2:
            merchant_options = ["All"] + sorted(filtered["Merchant Category"].dropna().astype(str).unique().tolist())
            chosen_merchant = st.selectbox("Merchant category", merchant_options, key="analytics_merchant")
        with f3:
            class_options = ["All"] + sorted(filtered["Model Classification"].dropna().astype(str).unique().tolist())
            chosen_class = st.selectbox("Model classification", class_options, key="analytics_class")

        if chosen_channel != "All":
            filtered = filtered[filtered["Payment Channel"].astype(str) == chosen_channel]
        if chosen_merchant != "All":
            filtered = filtered[filtered["Merchant Category"].astype(str) == chosen_merchant]
        if chosen_class != "All":
            filtered = filtered[filtered["Model Classification"].astype(str) == chosen_class]

        filtered = filtered.copy()
        filtered_count = len(filtered)
        filtered_fraud = int((filtered["Model Classification"] == "Fraud").sum()) if filtered_count else 0
        filtered_legit = int((filtered["Model Classification"] == "Legitimate").sum()) if filtered_count else 0
        filtered_probs = pd.to_numeric(filtered.get("Fraud Probability (%)"), errors="coerce").dropna() if filtered_count else pd.Series(dtype=float)

        a,b,c,d = st.columns(4)
        a.metric("Filtered records",f"{filtered_count:,}")
        b.metric("Fraud-classified",f"{filtered_fraud:,}")
        c.metric("Legitimate-classified",f"{filtered_legit:,}")
        d.metric("Mean model probability",f"{filtered_probs.mean():.1f}%" if len(filtered_probs) else "—")

        left,right = st.columns(2)
        with left:
            st.markdown('<div class="panel">',unsafe_allow_html=True)
            st.markdown("### Probability distribution")
            if len(filtered_probs):
                hist_df = pd.DataFrame({"Probability":filtered_probs})
                hist_chart = alt.Chart(hist_df).mark_bar(color="#38bdf8",opacity=.9).encode(
                    x=alt.X("Probability:Q",bin=alt.Bin(maxbins=12),title="Model-estimated fraud probability (%)"),
                    y=alt.Y("count():Q",title="Number of analyses"),
                    tooltip=[alt.Tooltip("count():Q",title="Analyses")]
                ).properties(height=280)
                st.altair_chart(chart_theme(hist_chart),use_container_width=True)
            else:
                st.info("No probability values match these filters.")
            st.markdown("</div>",unsafe_allow_html=True)
        with right:
            st.markdown('<div class="panel">',unsafe_allow_html=True)
            st.markdown("### Demo risk-band breakdown")
            if filtered_count and "Risk Level (Demo)" in filtered:
                risk_order = ["Low","Medium","High"]
                risk_counts = filtered["Risk Level (Demo)"].value_counts().reindex(risk_order,fill_value=0).rename_axis("Risk band").reset_index(name="Transactions")
                risk_chart = alt.Chart(risk_counts).mark_bar(cornerRadiusTopLeft=7,cornerRadiusTopRight=7).encode(
                    x=alt.X("Risk band:N",sort=risk_order,title=None,axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Transactions:Q",title="Transactions"),
                    color=alt.Color("Risk band:N",scale=alt.Scale(domain=risk_order,range=["#35c7a6","#f5bd55","#f06b7d"]),legend=None),
                    tooltip=["Risk band","Transactions"]
                ).properties(height=280)
                st.altair_chart(chart_theme(risk_chart),use_container_width=True)
            else:
                st.info("No risk-band values match these filters.")
            st.markdown("</div>",unsafe_allow_html=True)

        st.write("")
        st.markdown("### Breakdown by payment channel")
        if filtered_count:
            channel_counts = filtered.groupby(["Payment Channel","Model Classification"]).size().reset_index(name="Transactions")
            channel_chart = alt.Chart(channel_counts).mark_bar(cornerRadius=4).encode(
                x=alt.X("Payment Channel:N",title="Payment channel"),
                y=alt.Y("Transactions:Q",title="Number of analyses"),
                color=alt.Color("Model Classification:N",scale=alt.Scale(domain=["Fraud","Legitimate"],range=["#f06b7d","#35c7a6"])),
                tooltip=["Payment Channel","Model Classification","Transactions"]
            ).properties(height=300)
            st.altair_chart(chart_theme(channel_chart),use_container_width=True)
        else:
            st.info("No records match the selected filters.")

        # Transaction drill-down
        st.markdown("---")
        st.markdown("### Transaction drill-down")
        if filtered_count and "Transaction ID" in filtered:
            ids = filtered["Transaction ID"].astype(str).tolist()
            selected_id = st.selectbox("Choose a transaction", ids, key="drilldown_transaction")
            selected_rows = filtered[filtered["Transaction ID"].astype(str) == selected_id]
            if not selected_rows.empty:
                selected = selected_rows.iloc[-1]
                u,v,w = st.columns(3)
                u.metric("Amount", f'₹{float(selected.get("Amount (₹)", 0)):,.2f}')
                v.metric("Fraud probability", f'{float(selected.get("Fraud Probability (%)", 0)):.2f}%')
                w.metric("Model classification", str(selected.get("Model Classification", "N/A")))
                details = pd.DataFrame({
                    "Field": list(selected.index),
                    "Value": [str(value) for value in selected.values]
                })
                st.dataframe(details, use_container_width=True, hide_index=True)
        else:
            st.info("No transactions are available for drill-down with the current filters.")

        # Filtered CSV and PDF reports
        st.markdown("---")
        st.markdown("### Export filtered report")
        dl1,dl2 = st.columns(2)
        with dl1:
            st.download_button(
                "⬇️ Download filtered CSV",
                filtered.to_csv(index=False).encode("utf-8"),
                "trustpay_filtered_analytics.csv",
                "text/csv",
                use_container_width=True,
            )
        with dl2:
            try:
                pdf_bytes = build_pdf_report(filtered)
                st.download_button(
                    "📄 Download PDF analytics report",
                    pdf_bytes,
                    "trustpay_fraud_analytics_report.pdf",
                    "application/pdf",
                    use_container_width=True,
                    type="primary",
                )
            except Exception as exc:
                st.warning(str(exc))

        st.caption("These summaries describe only records entered into this local demo. They are not population-level fraud statistics or evidence of model effectiveness.")

# ----------------------------- History -----------------------------
elif page == "Transaction History":
    st.markdown('<div class="kicker">Audit trail</div>',unsafe_allow_html=True)
    st.subheader("Transaction history")
    st.caption("Records are stored locally in TRUSTPAY_AI/reports/transaction_history.csv.")
    if total:
        p,q,r = st.columns(3)
        p.metric("Total records",f"{total:,}")
        q.metric("Fraud-classified",f"{fraud_total:,}")
        r.metric("Legitimate-classified",f"{legit_total:,}")

        # Quick filters for the full history page
        h1,h2 = st.columns(2)
        with h1:
            history_class = st.selectbox("Filter by classification",["All","Fraud","Legitimate"],key="history_class")
        with h2:
            history_channel = st.selectbox("Filter by channel",["All"]+sorted(history["Payment Channel"].dropna().astype(str).unique().tolist()),key="history_channel")
        shown = history.copy()
        if history_class != "All":
            shown = shown[shown["Model Classification"] == history_class]
        if history_channel != "All":
            shown = shown[shown["Payment Channel"].astype(str) == history_channel]

        st.dataframe(shown.iloc[::-1],use_container_width=True,hide_index=True)
        st.download_button("⬇️ Download transaction history (CSV)",shown.to_csv(index=False).encode("utf-8"),"trustpay_transaction_history.csv","text/csv",type="primary")
        st.markdown("### Inspect a transaction")
        ids = shown["Transaction ID"].astype(str).tolist() if "Transaction ID" in shown else []
        if ids:
            inspect_id = st.selectbox("Transaction ID",ids,key="history_drilldown")
            row = shown[shown["Transaction ID"].astype(str) == inspect_id].iloc[-1]
            st.json({str(k): (v.item() if hasattr(v,"item") else str(v)) for k,v in row.to_dict().items()})
    else:
        st.info("No records yet. Go to Analyze Transaction to create your first record.")

# ----------------------------- About -----------------------------
elif page == "About & Model":
    st.markdown('<div class="kicker">Transparency center</div>',unsafe_allow_html=True)
    st.subheader("About TRUSTPAY AI")
    st.write("TRUSTPAY AI is an educational research prototype for exploring machine-learning approaches to transaction fraud detection. It uses a trained Logistic Regression baseline and the saved preprocessing pipeline.")
    st.markdown("### Held-out synthetic test-set evaluation")
    evaluation = pd.DataFrame([["ROC-AUC",.5130],["PR-AUC",.0342],["Precision",.0176],["Recall",.8507],["F1-score",.0344]],columns=["Metric","Value"])
    st.dataframe(evaluation,use_container_width=True,hide_index=True)
    st.warning("The model has weak discrimination and low precision. It was evaluated on synthetic data, is not production-ready, is not connected to Paytm or any payment provider, and must not be used to approve, block, or investigate real transactions.")
    st.markdown("### Model details")
    st.write(f"- Primary model: Logistic Regression baseline\n- Classification threshold: {threshold:.6f}\n- Numerical features: 18\n- Categorical features: 3\n- Transformed features: 32\n- Preprocessing: saved fitted pipeline")
    st.markdown("### Responsible AI")
    st.write("Similar false-positive rates across tested activity segments do not, by themselves, establish fairness. The current model's low precision and weak discrimination require substantial improvement before any real-world consideration.")

st.markdown("---")
st.markdown('<div style="text-align:center;color:#91a5c4;font-size:11px;padding:8px 0 18px">TRUSTPAY AI · Research demonstration only · Synthetic data · Not a payment decision system</div>',unsafe_allow_html=True)
