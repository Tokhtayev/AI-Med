import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# ─── Sahifa sozlamalari ───────────────────────────────────────────
st.set_page_config(
    page_title="Universal Kasallik Bashorat Tizimi",
    page_icon="🏥",
    layout="wide"
)

# ─── CSS uslub ───────────────────────────────────────────────────
st.markdown("""
    <style>
    .main-title {
        font-size: 2.5rem;
        font-weight: bold;
        color: #0E6BA8;
        text-align: center;
        padding: 1rem 0;
    }
    .sub-title {
        font-size: 1.1rem;
        color: #64748B;
        text-align: center;
        margin-bottom: 2rem;
    }
    .gender-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# ─── Sarlavha ─────────────────────────────────────────────────────
st.markdown('<div class="main-title">🏥 Universal Kasallik Bashorat Tizimi</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Sun\'iy Intellekt asosida Diabet va Yurak Kasalligi Diagnostikasi — Erkak va Ayollar uchun</div>', unsafe_allow_html=True)
st.markdown("---")

# ─── Ma'lumot yuklash ─────────────────────────────────────────────
@st.cache_data
def load_diabetes():
    return pd.read_csv("data/diabetes.csv")

@st.cache_data
def load_heart():
    df = pd.read_csv("data/heart.csv")
    return df

diabetes_df = load_diabetes()
heart_df = load_heart()

# ─── Yon panel (Sidebar) ──────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/color/96/heart-with-pulse.png", width=80)
st.sidebar.title("⚙️ Boshqaruv paneli")
st.sidebar.markdown("---")

# Kasallik tanlash
kasallik = st.sidebar.radio("🦠 Kasallikni tanlang:", [
    "🩸 Diabet",
    "❤️ Yurak Kasalligi"
])

st.sidebar.markdown("---")

sahifa = st.sidebar.radio("📌 Sahifani tanlang:", [
    "🏠 Bosh sahifa",
    "📊 Ma'lumotlar tahlili",
    "📈 Vizualizatsiya",
    "🤖 Model o'qitish",
    "🔮 Bashorat qilish"
])

# Joriy dataset
if kasallik == "🩸 Diabet":
    df = diabetes_df
    kasallik_nomi = "Diabet"
    target_col = "Outcome"
    kasallik_icon = "🩸"
else:
    df = heart_df
    kasallik_nomi = "Yurak Kasalligi"
    target_col = "target"
    kasallik_icon = "❤️"

# ═══════════════════════════════════════════════════════════════════
# 🏠 BOSH SAHIFA
# ═══════════════════════════════════════════════════════════════════
if sahifa == "🏠 Bosh sahifa":

    # Kasallik badge
    if kasallik == "🩸 Diabet":
        st.info(f"📌 Tanlangan: **Diabet Bashorat Tizimi** — Asosan ayollar uchun (Pima Indians dataset)")
    else:
        st.info(f"📌 Tanlangan: **Yurak Kasalligi Bashorat Tizimi** — Ham erkak, ham ayollar uchun (Cleveland dataset)")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("👥 Bemorlar soni", f"{len(df)}")
    with col2:
        st.metric("📋 Xususiyatlar", f"{df.shape[1] - 1}")
    with col3:
        kasal = df[target_col].sum()
        st.metric(f"🔴 {kasallik_nomi}", f"{kasal} ({round(kasal/len(df)*100)}%)")
    with col4:
        soghlom = len(df) - kasal
        st.metric("🟢 Sog'lom", f"{soghlom} ({round(soghlom/len(df)*100)}%)")

    # Jins taqsimoti (faqat yurak uchun)
    if kasallik == "❤️ Yurak Kasalligi":
        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            erkak = df[df['sex'] == 1].shape[0]
            ayol = df[df['sex'] == 0].shape[0]
            st.metric("👨 Erkaklar", f"{erkak} ({round(erkak/len(df)*100)}%)")
        with col2:
            st.metric("👩 Ayollar", f"{ayol} ({round(ayol/len(df)*100)}%)")

    st.markdown("---")
    st.subheader("📖 Loyiha haqida")

    if kasallik == "🩸 Diabet":
        st.info("""
        **Diabet Bashorat Tizimi** — Pima Indians datasetidan foydalanib,
        bemorning 8 ta tibbiy ko'rsatkichi asosida diabet kasalligini erta aniqlaydi.
        
        ⚠️ **Cheklov:** Bu dataset faqat **21+ yoshdagi ayollar** uchun mo'ljallangan.
        
        **Dataset:** Pima Indians Diabetes (1988)
        **Bemorlar:** 768 ta ayol
        """)
    else:
        st.success("""
        **Yurak Kasalligi Bashorat Tizimi** — Cleveland Heart Disease datasetidan foydalanib,
        bemorning 13 ta tibbiy ko'rsatkichi asosida yurak kasalligini erta aniqlaydi.
        
        ✅ **Universal:** Bu dataset ham **erkaklar**, ham **ayollar** uchun ishlaydi!
        
        **Dataset:** Cleveland Heart Disease (UCI)
        **Bemorlar:** 303 ta bemor (erkak va ayollar)
        """)

    st.subheader("📁 Dataset namunasi")
    st.dataframe(df.head(10), use_container_width=True)

    if kasallik == "❤️ Yurak Kasalligi":
        st.subheader("📘 Ustunlar izohi")
        izoh = pd.DataFrame({
            'Ustun': ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
                      'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'],
            'Ma\'no': [
                'Yosh', 'Jins (1=Erkak, 0=Ayol)', 'Ko\'krak og\'rig\'i turi (0-3)',
                'Tinch holat qon bosimi', 'Xolesterin darajasi', 'Qon shakari > 120 mg/dl',
                'EKG natijasi', 'Maksimal yurak urishi', 'Jismoniy faollikdan angina',
                'ST depressiyasi', 'ST slope', 'Rangli tomirlar soni', 'Thal turi',
                'Natija (1=Kasallik, 0=Sog\'lom)'
            ]
        })
        st.dataframe(izoh, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════
# 📊 MA'LUMOTLAR TAHLILI
# ═══════════════════════════════════════════════════════════════════
elif sahifa == "📊 Ma'lumotlar tahlili":
    st.header(f"📊 {kasallik_nomi} — Ma'lumotlar Tahlili")

    tab1, tab2, tab3 = st.tabs(["📋 Umumiy", "🔍 Statistika", "🧹 Tozalash"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"**Qatorlar soni:** {df.shape[0]}")
            st.write(f"**Ustunlar soni:** {df.shape[1]}")
        with col2:
            st.write(f"**Bo'sh qiymatlar:** {df.isnull().sum().sum()}")
            st.write(f"**Takroriy qatorlar:** {df.duplicated().sum()}")
        st.dataframe(df.head(20), use_container_width=True)

    with tab2:
        st.subheader("Statistik tavsif")
        st.dataframe(df.describe().round(2), use_container_width=True)

        if kasallik == "❤️ Yurak Kasalligi":
            st.subheader("Jins bo'yicha taqsimot")
            jins_df = df.groupby(['sex', target_col]).size().reset_index(name='Soni')
            jins_df['Jins'] = jins_df['sex'].map({1: 'Erkak', 0: 'Ayol'})
            jins_df['Holat'] = jins_df[target_col].map({1: 'Kasallik', 0: "Sog'lom"})
            st.dataframe(jins_df[['Jins', 'Holat', 'Soni']], use_container_width=True)

    with tab3:
        st.subheader("Ma'lumotlarni tozalash")
        if kasallik == "🩸 Diabet":
            st.warning("0 qiymatlar tibbiy jihatdan noto'g'ri — ularni median bilan almashtiramiz")
            if st.button("🧹 Tozalash"):
                df_clean = df.copy()
                cols_to_fix = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
                for col in cols_to_fix:
                    df_clean[col] = df_clean[col].replace(0, df_clean[col].median())
                st.success("✅ Tozalash muvaffaqiyatli!")
                st.dataframe(df_clean.describe().round(2), use_container_width=True)
        else:
            st.success("✅ Heart Disease dataset tozalashni talab qilmaydi — sifatli ma'lumotlar!")
            st.dataframe(df.isnull().sum().rename("Bo'sh qiymatlar"), use_container_width=True)

# ═══════════════════════════════════════════════════════════════════
# 📈 VIZUALIZATSIYA
# ═══════════════════════════════════════════════════════════════════
elif sahifa == "📈 Vizualizatsiya":
    st.header(f"📈 {kasallik_nomi} — Vizualizatsiya")

    viz_options = ["Natija taqsimoti (Pie chart)", "Xususiyatlar gistogrammasi", "Korrelyatsiya matritsasi"]
    if kasallik == "❤️ Yurak Kasalligi":
        viz_options.append("👨👩 Jins taqqoslama")

    viz_tur = st.selectbox("Grafik turini tanlang:", viz_options)

    label0 = "Sog'lom"
    label1 = kasallik_nomi

    if viz_tur == "Natija taqsimoti (Pie chart)":
        fig, ax = plt.subplots(figsize=(6, 5))
        sizes = df[target_col].value_counts()
        colors = ['#27AE60', '#E74C3C']
        ax.pie(sizes, labels=[label0, label1], colors=colors,
               autopct='%1.1f%%', startangle=90, textprops={'fontsize': 13})
        ax.set_title(f"{kasallik_nomi} — Bemorlar taqsimoti", fontsize=15, fontweight='bold')
        st.pyplot(fig)

    elif viz_tur == "Xususiyatlar gistogrammasi":
        ustun = st.selectbox("Ustunni tanlang:", [c for c in df.columns if c != target_col])
        fig, ax = plt.subplots(figsize=(8, 4))
        df[df[target_col] == 0][ustun].hist(ax=ax, alpha=0.7, color='#27AE60', label=label0, bins=20)
        df[df[target_col] == 1][ustun].hist(ax=ax, alpha=0.7, color='#E74C3C', label=label1, bins=20)
        ax.set_xlabel(ustun, fontsize=12)
        ax.set_ylabel("Soni", fontsize=12)
        ax.set_title(f"{ustun} taqsimoti", fontsize=14, fontweight='bold')
        ax.legend()
        st.pyplot(fig)

    elif viz_tur == "Korrelyatsiya matritsasi":
        fig, ax = plt.subplots(figsize=(10, 8))
        corr = df.corr()
        mask = np.zeros_like(corr)
        mask[np.triu_indices_from(mask)] = True
        sns.heatmap(corr.round(2), annot=True, fmt='.2f', cmap='coolwarm',
                    ax=ax, mask=mask, linewidths=0.5)
        ax.set_title(f"{kasallik_nomi} — Korrelyatsiya Matritsasi", fontsize=14, fontweight='bold')
        st.pyplot(fig)

    elif viz_tur == "👨👩 Jins taqqoslama":
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Jins bo'yicha kasallik
        jins_kasal = df.groupby('sex')[target_col].mean() * 100
        colors = ['#FF69B4', '#4169E1']
        axes[0].bar(['Ayol', 'Erkak'], jins_kasal.values, color=colors, alpha=0.8)
        axes[0].set_ylabel('Kasallik foizi (%)', fontsize=12)
        axes[0].set_title('Jins bo\'yicha kasallik foizi', fontsize=13, fontweight='bold')
        for i, v in enumerate(jins_kasal.values):
            axes[0].text(i, v + 1, f'{v:.1f}%', ha='center', fontsize=12, fontweight='bold')

        # Jins bo'yicha yosh taqsimoti
        df[df['sex'] == 1]['age'].hist(ax=axes[1], alpha=0.7, color='#4169E1', label='Erkak', bins=15)
        df[df['sex'] == 0]['age'].hist(ax=axes[1], alpha=0.7, color='#FF69B4', label='Ayol', bins=15)
        axes[1].set_xlabel('Yosh', fontsize=12)
        axes[1].set_ylabel('Soni', fontsize=12)
        axes[1].set_title('Jins bo\'yicha yosh taqsimoti', fontsize=13, fontweight='bold')
        axes[1].legend()

        st.pyplot(fig)

# ═══════════════════════════════════════════════════════════════════
# 🤖 MODEL O'QITISH
# ═══════════════════════════════════════════════════════════════════
elif sahifa == "🤖 Model o'qitish":
    st.header(f"🤖 {kasallik_nomi} — Model O'qitish")

    col1, col2 = st.columns(2)
    with col1:
        test_size = st.slider("Test ulushi (%)", 10, 40, 20) / 100
        model_nomi = st.selectbox("Model tanlang:", [
            "Logistik Regressiya",
            "K-NN (K=5)",
            "Random Forest",
            "Decision Tree"
        ])
    with col2:
        st.info(f"""
        **Tanlangan sozlamalar:**
        - Kasallik: {kasallik_nomi}
        - Train: {round((1-test_size)*100)}% ({round((1-test_size)*len(df))} ta)
        - Test: {round(test_size*100)}% ({round(test_size*len(df))} ta)
        - Model: {model_nomi}
        """)

    if st.button("🚀 Modelni o'qitish", type="primary"):
        df_clean = df.copy()

        if kasallik == "🩸 Diabet":
            cols_to_fix = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
            for col in cols_to_fix:
                df_clean[col] = df_clean[col].replace(0, df_clean[col].median())

        X = df_clean.drop(target_col, axis=1)
        y = df_clean[target_col]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )

        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_test_sc = scaler.transform(X_test)

        if model_nomi == "Logistik Regressiya":
            model = LogisticRegression(random_state=42)
        elif model_nomi == "K-NN (K=5)":
            model = KNeighborsClassifier(n_neighbors=5)
        elif model_nomi == "Random Forest":
            model = RandomForestClassifier(n_estimators=100, random_state=42)
        else:
            model = DecisionTreeClassifier(max_depth=5, random_state=42)

        with st.spinner("Model o'qitilmoqda..."):
            model.fit(X_train_sc, y_train)
            y_pred = model.predict(X_test_sc)

        os.makedirs('models', exist_ok=True)
        prefix = "diabet" if kasallik == "🩸 Diabet" else "yurak"
        joblib.dump(model, f'models/{prefix}_model.pkl')
        joblib.dump(scaler, f'models/{prefix}_scaler.pkl')

        acc = accuracy_score(y_test, y_pred)
        st.success(f"✅ {kasallik_nomi} modeli muvaffaqiyatli o'qitildi!")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("🎯 Aniqlik", f"{round(acc*100, 1)}%")
        with col2:
            st.metric("📊 Train hajmi", f"{len(X_train)}")
        with col3:
            st.metric("🧪 Test hajmi", f"{len(X_test)}")

        # Confusion Matrix
        st.subheader("Confusion Matrix")
        fig, ax = plt.subplots(figsize=(5, 4))
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=["Sog'lom", kasallik_nomi],
                    yticklabels=["Sog'lom", kasallik_nomi])
        ax.set_xlabel('Bashorat', fontsize=12)
        ax.set_ylabel('Haqiqiy', fontsize=12)
        ax.set_title('Confusion Matrix', fontsize=13, fontweight='bold')
        st.pyplot(fig)

        # Feature importance (faqat Random Forest uchun)
        if model_nomi == "Random Forest":
            st.subheader("🌟 Xususiyat ahamiyati")
            importances = pd.Series(model.feature_importances_, index=X.columns)
            importances = importances.sort_values(ascending=True)
            fig, ax = plt.subplots(figsize=(8, 5))
            importances.plot(kind='barh', ax=ax, color='#0E6BA8', alpha=0.8)
            ax.set_title("Qaysi xususiyat muhimroq?", fontsize=13, fontweight='bold')
            ax.set_xlabel("Ahamiyat darajasi", fontsize=11)
            st.pyplot(fig)

# ═══════════════════════════════════════════════════════════════════
# 🔮 BASHORAT QILISH
# ═══════════════════════════════════════════════════════════════════
elif sahifa == "🔮 Bashorat qilish":
    st.header(f"🔮 {kasallik_nomi} — Yangi Bemor Bashorati")
    st.info("👇 Bemor ma'lumotlarini kiriting va natijani ko'ring")

    if kasallik == "🩸 Diabet":
        col1, col2 = st.columns(2)
        with col1:
            pregnancies = st.number_input("🤱 Homiladorlik soni", 0, 20, 1)
            glucose = st.slider("🩸 Glyukoza (mg/dL)", 0, 200, 110)
            blood_pressure = st.slider("💉 Qon bosimi (mmHg)", 0, 130, 70)
            skin_thickness = st.slider("📏 Teri qalinligi (mm)", 0, 100, 20)
        with col2:
            insulin = st.slider("💊 Insulin (μU/mL)", 0, 850, 80)
            bmi = st.slider("⚖️ BMI indeksi", 10.0, 70.0, 25.0)
            dpf = st.slider("🧬 Diabet funksiyasi", 0.0, 2.5, 0.5)
            age = st.number_input("👤 Yosh", 21, 120, 30)
        input_data = np.array([[pregnancies, glucose, blood_pressure,
                                skin_thickness, insulin, bmi, dpf, age]])
        prefix = "diabet"

    else:
        st.markdown("### 👤 Bemor ma'lumotlari")
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.slider("👤 Yosh", 20, 80, 50)
            sex = st.radio("⚧ Jins", ["👨 Erkak", "👩 Ayol"])
            sex_val = 1 if sex == "👨 Erkak" else 0
            cp = st.selectbox("💔 Ko'krak og'rig'i turi", [
                "0 — Tipik angina",
                "1 — Atipik angina",
                "2 — Angina bo'lmagan og'riq",
                "3 — Asimptomatik"
            ])
            cp_val = int(cp[0])
            trestbps = st.slider("💉 Qon bosimi (mmHg)", 90, 200, 130)
            chol = st.slider("🧪 Xolesterin (mg/dl)", 100, 600, 240)
        with col2:
            fbs = st.radio("🍬 Qon shakari > 120 mg/dl?", ["Yo'q", "Ha"])
            fbs_val = 1 if fbs == "Ha" else 0
            restecg = st.selectbox("📊 EKG natijasi", [
                "0 — Normal",
                "1 — ST-T anormallik",
                "2 — Chapga gipertrofiya"
            ])
            restecg_val = int(restecg[0])
            thalach = st.slider("💓 Maks yurak urishi", 70, 210, 150)
            exang = st.radio("🏃 Jismoniy faollikdan angina?", ["Yo'q", "Ha"])
            exang_val = 1 if exang == "Ha" else 0
        with col3:
            oldpeak = st.slider("📉 ST depressiyasi", 0.0, 6.5, 1.0)
            slope = st.selectbox("📈 ST slope", [
                "0 — Ko'tariluvchi",
                "1 — Tekis",
                "2 — Pasayuvchi"
            ])
            slope_val = int(slope[0])
            ca = st.selectbox("🔬 Rangli tomirlar soni", ["0", "1", "2", "3"])
            ca_val = int(ca)
            thal = st.selectbox("🧬 Thal turi", [
                "0 — Normal",
                "1 — Qattiq nuqson",
                "2 — Teskari nuqson",
                "3 — Boshqa"
            ])
            thal_val = int(thal[0])
        input_data = np.array([[age, sex_val, cp_val, trestbps, chol, fbs_val,
                                restecg_val, thalach, exang_val, oldpeak,
                                slope_val, ca_val, thal_val]])
        prefix = "yurak"

    st.markdown("---")

    if st.button("🔮 Bashorat qilish", type="primary"):
        try:
            model = joblib.load(f'models/{prefix}_model.pkl')
            scaler = joblib.load(f'models/{prefix}_scaler.pkl')

            input_scaled = scaler.transform(input_data)
            prediction = model.predict(input_scaled)[0]
            probability = model.predict_proba(input_scaled)[0]

            if prediction == 1:
                st.error(f"""
                ## ⚠️ Natija: {kasallik_nomi.upper()} XAVFI ANIQLANDI
                **{kasallik_nomi} ehtimoli: {round(probability[1]*100, 1)}%**
                
                Iltimos, shifokorga murojaat qiling!
                """)
            else:
                st.success(f"""
                ## ✅ Natija: SOG'LOM
                **Sog'lom ehtimoli: {round(probability[0]*100, 1)}%**
                
                Sog'liqni saqlashda davom eting!
                """)

            fig, ax = plt.subplots(figsize=(6, 3))
            colors = ['#27AE60', '#E74C3C']
            bars = ax.barh(["Sog'lom", kasallik_nomi],
                           [probability[0]*100, probability[1]*100],
                           color=colors, height=0.5)
            ax.set_xlim(0, 100)
            ax.set_xlabel('Ehtimollik (%)', fontsize=11)
            ax.set_title('Bashorat ehtimolligi', fontsize=13, fontweight='bold')
            for bar, val in zip(bars, [probability[0]*100, probability[1]*100]):
                ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                       f'{val:.1f}%', va='center', fontsize=12, fontweight='bold')
            st.pyplot(fig)

        except FileNotFoundError:
            st.warning(f"⚠️ Avval '🤖 Model o'qitish' sahifasida {kasallik_nomi} modelini o'qiting!")

# ─── Footer ───────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#64748B;'>"
    "🏥 Universal Kasallik Bashorat Tizimi | Sun'iy Intellektga Kirish | 2026 | "
    "Ham Erkaklar, Ham Ayollar uchun ✅</p>",
    unsafe_allow_html=True
)
