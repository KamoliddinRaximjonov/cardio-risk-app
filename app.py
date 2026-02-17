"""
app.py — Yurak Kasalligi Xavfi Prognozi (Cardio)
Streamlit veb-ilovasi | Muallif: Kamoliddin Raximjonov

Ishga tushirish:
    streamlit run app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import os, joblib

# ── Sahifa sozlamalari ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="Yurak Kasalligi Xavfi",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

from data_processing import load_and_prepare, prepare_single_input
from model import train_model, evaluate_model, predict_single, get_feature_importance, save_artifacts, load_artifacts
from database import get_db

# ── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
body { font-family: 'Segoe UI', sans-serif; }

.result-box {
    border-radius: 16px;
    padding: 28px 32px;
    text-align: center;
    margin: 10px 0;
}
.result-safe {
    background: linear-gradient(135deg, #e8f5e9, #c8e6c9);
    border: 2px solid #43a047;
}
.result-medium {
    background: linear-gradient(135deg, #fff8e1, #ffe082);
    border: 2px solid #fb8c00;
}
.result-danger {
    background: linear-gradient(135deg, #fce4ec, #f8bbd0);
    border: 2px solid #e53935;
}
.result-title { font-size: 1.5rem; font-weight: 800; margin-bottom: 6px; }
.result-prob  { font-size: 2.8rem; font-weight: 900; margin: 4px 0; }
.result-msg   { font-size: 0.95rem; color: #555; margin-top: 6px; }

.metric-row {
    display: flex; gap: 12px; margin-bottom: 12px;
}
.metric-box {
    flex: 1;
    background: #f8f9fa;
    border-radius: 12px;
    padding: 14px;
    text-align: center;
    border: 1px solid #e0e0e0;
}
.metric-box .val  { font-size: 1.6rem; font-weight: 800; color: #1a1a2e; }
.metric-box .lbl  { font-size: 0.72rem; color: #888; text-transform: uppercase; letter-spacing: 0.8px; }

div[data-testid="stSidebar"] { background: #1a1a2e; }
div[data-testid="stSidebar"] * { color: #e0e0e0 !important; }
div[data-testid="stSidebar"] .stSlider > div > div { background: #e53935 !important; }

.stButton > button {
    background: linear-gradient(135deg, #e53935, #b71c1c) !important;
    color: white !important; border: none !important;
    border-radius: 12px !important; font-weight: 700 !important;
    font-size: 1.05rem !important; padding: 0.7rem 0 !important;
    width: 100%; margin-top: 10px;
    transition: all 0.2s;
}
.stButton > button:hover { opacity: 0.88 !important; transform: translateY(-1px); }

h1 { color: #1a1a2e !important; }
</style>
""", unsafe_allow_html=True)


# ── Model yuklash / o'qitish (bir marta) ────────────────────────────────────
@st.cache_resource(show_spinner="⏳ Model o'qitilmoqda (bir marta)...")
def init():
    df, X_train, X_test, y_train, y_test, scaler, features = load_and_prepare()

    # Agar saqlangan model bo'lsa — yukla, aks holda o'qit
    if os.path.exists('cardio_model.pkl') and os.path.exists('cardio_scaler.pkl'):
        model, scaler = load_artifacts()
    else:
        model = train_model(X_train, y_train)
        save_artifacts(model, scaler)

    metrics = evaluate_model(model, X_test, y_test)
    fi_df   = get_feature_importance(model, features)
    return df, model, scaler, features, metrics, fi_df

df, model, scaler, features, metrics, fi_df = init()
db = get_db()


# ── SIDEBAR — foydalanuvchi kiritmalari ─────────────────────────────────────
with st.sidebar:
    st.markdown("## ❤️ Ma'lumot Kiriting")
    st.markdown("---")

    age = st.slider("🎂 Yosh", 1, 150, 50)

    gender = st.radio(
        "👤 Jins",
        options=[1, 2],
        format_func=lambda x: "👩 Ayol" if x == 1 else "👨 Erkak",
        horizontal=True
    )

    st.markdown("---")
    st.markdown("**📏 Jismoniy Ko'rsatkichlar**")
    height = st.slider("Bo'y (sm)", 100, 220, 168)
    weight = st.slider("Vazn (kg)", 30.0, 200.0, 70.0, step=0.5)
    bmi_val = round(weight / ((height / 100) ** 2), 1)
    st.info(f"📊 BMI: **{bmi_val}**")

    st.markdown("---")
    st.markdown("**🩺 Tibbiy Ko'rsatkichlar**")
    ap_hi = st.slider("Qon bosimi (yuqori, mm Hg)", 60, 250, 120)
    ap_lo = st.slider("Qon bosimi (pastki, mm Hg)", 40, 180, 80)

    cholesterol = st.selectbox(
        "Xolesterol",
        [1, 2, 3],
        format_func=lambda x: {1: "Normal (1)", 2: "Yuqori (2)", 3: "Juda yuqori (3)"}[x]
    )
    gluc = st.selectbox(
        "Qand (Glukoza)",
        [1, 2, 3],
        format_func=lambda x: {1: "Normal (1)", 2: "Yuqori (2)", 3: "Juda yuqori (3)"}[x]
    )

    st.markdown("---")
    st.markdown("**🚬 Turmush Tarzi**")
    smoke  = st.toggle("Chekish", value=False)
    alco   = st.toggle("Alkogol", value=False)
    active = st.toggle("Jismoniy faollik", value=True)

    st.markdown("---")
    predict_btn = st.button("🔍 Xavfni Aniqlash", use_container_width=True)


# ── ASOSIY QISM ─────────────────────────────────────────────────────────────
st.title("❤️ Yurak Kasalligi Xavfi Prognozi")
st.caption("70,000 ta real bemor ma'lumotlari asosida o'qitilgan Random Forest modeli")
st.markdown("---")

user_input = {
    'age_years':   age,
    'gender':      gender,
    'height':      height,
    'weight':      weight,
    'bmi':         bmi_val,
    'ap_hi':       ap_hi,
    'ap_lo':       ap_lo,
    'cholesterol': cholesterol,
    'gluc':        gluc,
    'smoke':       int(smoke),
    'alco':        int(alco),
    'active':      int(active),
}

# ── BASHORAT QILINDI ────────────────────────────────────────────────────────
if predict_btn:
    with st.spinner("Tahlil qilinmoqda..."):
        X_inp  = prepare_single_input(user_input.copy(), scaler)
        result = predict_single(model, X_inp)
        db.save(user_input, result)

    prob  = result['probability']
    pred  = result['prediction']
    level = result['risk_level']

    # Natija box
    if prob < 30:
        box_cls = "result-safe"
        emoji   = "✅"
        msg     = "Yurak kasalligi xavfi past. Sog'lom turmush tarzini davom eting."
    elif prob < 60:
        box_cls = "result-medium"
        emoji   = "⚠️"
        msg     = "O'rta xavf mavjud. Muntazam tibbiy ko'rikdan o'ting."
    else:
        box_cls = "result-danger"
        emoji   = "🚨"
        msg     = "Yuqori xavf! Zudlik bilan kardiologga murojaat qiling."

    col_res, col_charts = st.columns([1, 2])

    with col_res:
        st.markdown(f"""
        <div class="result-box {box_cls}">
            <div class="result-title">{emoji} {level}</div>
            <div class="result-prob">{prob:.1f}%</div>
            <div style="font-size:0.85rem; color:#666;">Xavf Ehtimolligi</div>
            <div class="result-msg">{msg}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("**Kiritilgan ma'lumotlar:**")
        labels = {
            'age_years': 'Yosh', 'gender': 'Jins', 'height': 'Bo\'y (sm)',
            'weight': 'Vazn (kg)', 'bmi': 'BMI', 'ap_hi': 'Qon bosimi (yuqori)',
            'ap_lo': 'Qon bosimi (pastki)', 'cholesterol': 'Xolesterol',
            'gluc': 'Glukoza', 'smoke': 'Chekish', 'alco': 'Alkogol',
            'active': 'Faollik'
        }
        rows = []
        for k, v in user_input.items():
            rows.append({'Ko\'rsatkich': labels.get(k, k), 'Qiymat': v})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with col_charts:
        # ── Gauge grafigi ──────────────────────────────────────────────────
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))

        # Gauge
        ax = axes[0]
        ax.axis('off')
        theta = np.linspace(np.pi, 0, 300)
        for i, (start, end, color) in enumerate([
            (np.pi,       np.pi*2/3, '#4CAF50'),
            (np.pi*2/3,   np.pi*1/3, '#FF9800'),
            (np.pi*1/3,   0,         '#F44336'),
        ]):
            t = np.linspace(start, end, 100)
            ax.fill_between(np.cos(t), np.sin(t), 0.6*np.cos(t), 0.6*np.sin(t),
                            color=color, alpha=0.85)

        angle = np.pi * (1 - prob / 100)
        ax.annotate('', xy=(0.72*np.cos(angle), 0.72*np.sin(angle)),
                    xytext=(0, 0),
                    arrowprops=dict(arrowstyle='->', color='#1a1a2e', lw=3))
        circle = plt.Circle((0, 0), 0.09, color='white', zorder=5)
        ax.add_patch(circle)

        color_text = '#4CAF50' if prob < 30 else '#FF9800' if prob < 60 else '#F44336'
        ax.text(0, -0.25, f'{prob:.1f}%', ha='center', va='center',
                fontsize=22, fontweight='bold', color=color_text)
        ax.text(0, -0.48, 'Xavf Ehtimolligi', ha='center', va='center',
                fontsize=9, color='gray')
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-0.65, 1.1)
        ax.set_title('Xavf Darajasi', fontsize=11, fontweight='bold', pad=8)

        # Feature importance (top 8)
        ax2 = axes[1]
        top = fi_df.head(8)
        colors_bar = ['#e53935' if i < 3 else '#1976d2' if i < 6 else '#78909c'
                      for i in range(len(top))]
        bars = ax2.barh(top['feature'][::-1], top['importance'][::-1],
                        color=colors_bar[::-1], alpha=0.85, edgecolor='white')
        ax2.set_xlabel("Ahamiyat", fontsize=9)
        ax2.set_title("Muhim Ko'rsatkichlar (Top 8)", fontsize=11, fontweight='bold', pad=8)
        for bar in bars:
            ax2.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                     f'{bar.get_width():.3f}', va='center', fontsize=7.5)
        ax2.spines[['top','right']].set_visible(False)

        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

else:
    # ── Boshlang'ich holat: model metrika + dataset ko'rinishi ──────────────
    st.markdown("### 📊 Model Ko'rsatkichlari")

    cm   = metrics['conf_matrix']
    acc  = metrics['accuracy']
    auc  = metrics['roc_auc']
    rep  = metrics['report']
    prec = rep.get('weighted avg', {}).get('precision', 0)
    rec  = rep.get('weighted avg', {}).get('recall', 0)
    f1   = rep.get('weighted avg', {}).get('f1-score', 0)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🎯 Accuracy",   f"{acc:.3f}")
    c2.metric("📈 ROC-AUC",    f"{auc:.3f}")
    c3.metric("⚖️ F1-Score",   f"{f1:.3f}")
    c4.metric("📋 Precision",  f"{prec:.3f}")

    st.markdown("---")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("#### Feature Ahamiyati (Top 10)")
        fig1, ax1 = plt.subplots(figsize=(6, 4.5))
        top10 = fi_df.head(10)
        colors_list = ['#e53935','#e53935','#e53935',
                       '#1976d2','#1976d2','#1976d2',
                       '#78909c','#78909c','#78909c','#78909c']
        ax1.barh(top10['feature'][::-1], top10['importance'][::-1],
                 color=colors_list[::-1], alpha=0.85, edgecolor='white')
        ax1.set_xlabel("Ahamiyat (Importance)", fontsize=9)
        ax1.set_title("Qaysi ko'rsatkich muhimroq?", fontsize=10, fontweight='bold')
        ax1.spines[['top','right']].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig1, use_container_width=True)
        plt.close(fig1)

    with col_b:
        st.markdown("#### ROC Egri Chizig'i")
        fig2, ax2 = plt.subplots(figsize=(6, 4.5))
        ax2.plot(metrics['fpr'], metrics['tpr'],
                 color='#e53935', lw=2.5,
                 label=f"Random Forest (AUC = {auc:.3f})")
        ax2.plot([0,1],[0,1],'k--', lw=1.2, alpha=0.5, label='Random (0.5)')
        ax2.fill_between(metrics['fpr'], metrics['tpr'], alpha=0.08, color='#e53935')
        ax2.set_xlabel("False Positive Rate", fontsize=9)
        ax2.set_ylabel("True Positive Rate", fontsize=9)
        ax2.set_title("ROC Curve", fontsize=10, fontweight='bold')
        ax2.legend(fontsize=9)
        ax2.spines[['top','right']].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig2, use_container_width=True)
        plt.close(fig2)

    st.markdown("---")
    st.info("👈 **Chap paneldan ma'lumotlaringizni kiriting va 'Xavfni Aniqlash' tugmasini bosing.**")

    # ── Oxirgi bashoratlar ─────────────────────────────────────────────────
    stats = db.stats()
    if stats.get('total', 0):
        st.markdown("### 🗃️ Oxirgi Bashoratlar")
        sc1, sc2, sc3 = st.columns(3)
        sc1.metric("Jami",    int(stats.get('total', 0)))
        sc2.metric("Xavfli ❤️",  int(stats.get('positive', 0)))
        sc3.metric("Xavfsiz ✅", int(stats.get('negative', 0)))

        hist = db.history(limit=10)
        if hist:
            df_h = pd.DataFrame(hist)
            show_cols = ['created_at','age','height','weight','bmi',
                         'ap_hi','ap_lo','prediction','probability','risk_level']
            show_cols = [c for c in show_cols if c in df_h.columns]

            def color_row(row):
                if row.get('prediction') == 1:
                    return ['background-color:rgba(229,57,53,0.10)']*len(row)
                return ['background-color:rgba(67,160,71,0.08)']*len(row)

            st.dataframe(
                df_h[show_cols].style.apply(color_row, axis=1),
                use_container_width=True, hide_index=True
            )

# ── Footer ──────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "❤️ **Yurak Kasalligi Xavfi Prognozi** | "
    "Muallif: **Kamoliddin Raximjonov** | "
    "AI & Machine Learning | "
    f"DB: {db.backend} | "
    "_Ushbu dastur tibbiy maslahat emas._"
)
