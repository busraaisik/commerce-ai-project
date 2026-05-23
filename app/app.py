import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# =====================================
# CHART THEME
# =====================================

sns.set_style("darkgrid")

plt.rcParams.update({

    "figure.facecolor": "#111827",
    "axes.facecolor": "#111827",

    "axes.edgecolor": "white",

    "axes.labelcolor": "white",

    "xtick.color": "white",

    "ytick.color": "white",

    "text.color": "white",

    "axes.titlecolor": "white",

    "grid.color": "#374151",

    "font.size": 12

})

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(

    page_title="Steam AI",

    layout="wide"

)

# =====================================
# CUSTOM CSS
# =====================================

st.markdown("""

<style>

/* MAIN */

.stApp {

    background:
    linear-gradient(
        135deg,
        #0f172a,
        #111827,
        #1e293b
    );

    color: white;

}

/* SIDEBAR */

section[data-testid="stSidebar"] {

    background:
    rgba(17, 24, 39, 0.95);

}

/* METRIC CARDS */

[data-testid="metric-container"] {

    background:
    rgba(255,255,255,0.05);

    border:
    1px solid rgba(255,255,255,0.08);

    backdrop-filter:
    blur(12px);

    border-radius: 20px;

    padding: 25px;

    box-shadow:
    0 8px 32px rgba(0,0,0,0.35);

}

/* BUTTON */

.stButton>button {

    width: 100%;
    height: 55px;

    background:
    linear-gradient(
        90deg,
        #7F5AF0,
        #00F5D4
    );

    color: white;

    border: none;

    border-radius: 14px;

    padding: 14px;

    font-size: 17px;

    font-weight: 600;

}

/* HEADERS */

h1 {

    font-size: 48px;

    font-weight: 800;

}

h2 {

    color: #00F5D4;

}

</style>

""", unsafe_allow_html=True)

# =====================================
# LOAD DATA
# =====================================

@st.cache_data
def load_data():

    return pd.read_csv(
        "data/ecommerce_clean.csv"
    )

df = load_data()

# =====================================
# LOAD MODELS
# =====================================

clf_model = joblib.load(
    "models/final_model.joblib"
)

clf_scaler = joblib.load(
    "models/scaler.joblib"
)

clf_columns = joblib.load(
    "models/model_columns.joblib"
)

sales_model = joblib.load(
    "models/sales_model.joblib"
)

sales_scaler = joblib.load(
    "models/sales_scaler.joblib"
)

sales_columns = joblib.load(
    "models/sales_columns.joblib"
)

# =====================================
# TITLE
# =====================================

st.title(
    "🎮 Commerce AI: Yapay Zeka Tahmin Sistemi"
)

st.markdown(
    "AI destekli müşteri davranışı ve satış tahmin platformu"
)

st.markdown("---")

# =====================================
# SIDEBAR
# =====================================

page = st.sidebar.radio(

    "📌 Menü",

    [

        "🏠 Ana Sayfa",

        "🤖 Yapay Zeka Analizi",

    ]

)

st.sidebar.markdown("---")

st.sidebar.header(
    "⚙️ Kullanıcı Girdileri"
)

age = st.sidebar.slider(
    "Yaş",
    18,
    70,
    30
)

gender = st.sidebar.selectbox(
    "Cinsiyet",
    ["Male", "Female", "Other"]
)

city = st.sidebar.selectbox(
    "Şehir",
    sorted(df['City'].unique())
)

product_category = st.sidebar.selectbox(
    "Ürün Kategorisi",
    sorted(df['Product_Category'].unique())
)

payment_method = st.sidebar.selectbox(
    "Ödeme Yöntemi",
    sorted(df['Payment_Method'].unique())
)

device_type = st.sidebar.selectbox(
    "Cihaz Türü",
    sorted(df['Device_Type'].unique())
)

quantity = st.sidebar.slider(
    "Ürün Miktarı",
    1,
    10,
    2
)

discount_rate = st.sidebar.slider(
    "İndirim Oranı (%)",
    0,
    100,
    10
) / 100

session_duration = st.sidebar.slider(
    "Oturum Süresi",
    1,
    120,
    20
)

pages_viewed = st.sidebar.slider(
    "Görüntülenen Sayfa",
    1,
    30,
    5
)

customer_rating = st.sidebar.slider(
    "Müşteri Puanı",
    1,
    5,
    4
)

cluster_map = {

    "Premium Customer": 0,

    "Discount Hunter": 1,

    "Regular Customer": 2,

    "High Engagement Customer": 3

}

cluster_label = st.sidebar.selectbox(

    "Müşteri Segmenti",

    list(cluster_map.keys())

)

cluster = cluster_map[
    cluster_label
]

# =====================================
# FEATURE ENGINEERING
# =====================================

time_per_page = (
    session_duration / pages_viewed
)

engagement_score = (
    session_duration * pages_viewed
)

# =====================================
# CLASSIFICATION INPUT
# =====================================

input_data = {

    "Age": age,

    "Session_Duration_Minutes": session_duration,

    "Pages_Viewed": pages_viewed,

    "Customer_Rating": customer_rating,

    "Discount_Rate": discount_rate,

    "Time_Per_Page": time_per_page,

    "Cluster": cluster

}

for col in clf_columns:

    if col.startswith("Gender_"):

        input_data[col] = int(
            col == f"Gender_{gender}"
        )

    elif col.startswith("City_"):

        input_data[col] = int(
            col == f"City_{city}"
        )

    elif col.startswith("Product_Category_"):

        input_data[col] = int(
            col == f"Product_Category_{product_category}"
        )

    elif col.startswith("Payment_Method_"):

        input_data[col] = int(
            col == f"Payment_Method_{payment_method}"
        )

    elif col.startswith("Device_Type_"):

        input_data[col] = int(
            col == f"Device_Type_{device_type}"
        )

input_df = pd.DataFrame([
    input_data
])

for col in clf_columns:

    if col not in input_df.columns:

        input_df[col] = 0

input_df = input_df[
    clf_columns
]

input_scaled = clf_scaler.transform(
    input_df
)

# =====================================
# SALES INPUT
# =====================================

sales_input = {

    "Age": age,

    "Quantity": quantity,

    "Discount_Amount": discount_rate * 100,

    "Session_Duration_Minutes": session_duration,

    "Pages_Viewed": pages_viewed,

    "Customer_Rating": customer_rating,

    "Discount_Rate": discount_rate,

    "Time_Per_Page": time_per_page,

    "Engagement_Score": engagement_score,

    "Cluster": cluster

}

for col in sales_columns:

    if col.startswith("Gender_"):

        sales_input[col] = int(
            col == f"Gender_{gender}"
        )

    elif col.startswith("City_"):

        sales_input[col] = int(
            col == f"City_{city}"
        )

    elif col.startswith("Product_Category_"):

        sales_input[col] = int(
            col == f"Product_Category_{product_category}"
        )

    elif col.startswith("Payment_Method_"):

        sales_input[col] = int(
            col == f"Payment_Method_{payment_method}"
        )

    elif col.startswith("Device_Type_"):

        sales_input[col] = int(
            col == f"Device_Type_{device_type}"
        )

sales_input_df = pd.DataFrame([
    sales_input
])

for col in sales_columns:

    if col not in sales_input_df.columns:

        sales_input_df[col] = 0

sales_input_df = sales_input_df[
    sales_columns
]

sales_scaled = sales_scaler.transform(
    sales_input_df
)

# =====================================
# HOME PAGE
# =====================================

if page == "🏠 Ana Sayfa":

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "💰 Toplam Satış",
        f"${df['Total_Amount'].sum():,.0f}"
    )

    col2.metric(
        "👥 Müşteri",
        df['Customer_ID'].nunique()
    )

    col3.metric(
        "🛒 Ortalama Sipariş",
        f"${df['Total_Amount'].mean():.2f}"
    )

    col4.metric(
        "⭐ Ortalama Puan",
        round(df['Customer_Rating'].mean(),2)
    )

    st.markdown("---")

    st.header(
        "🛒 E-Ticaret Müşteri Davranışı Analizi"
    )

    st.write("""

    Bu proje müşteri davranışlarını analiz eder,
    yüksek harcama potansiyeline sahip kullanıcıları tahmin eder
    ve yapay zeka destekli satış öngörüleri sunar.

    """)

    st.markdown("---")

    st.subheader(
        "📌 Proje Amaçları"
    )

    st.write("""

    - Müşteri davranışı analizi
    - Satın alma tahmini
    - Satış tahmini
    - Müşteri segmentasyonu
    - Yapay zeka destekli öneri sistemi

    """)

    st.markdown("---")

    st.subheader(
        "🤖 Kullanılan Modeller"
    )

    st.write("""

    - Logistic Regression
    - Random Forest
    - K-Means Clustering
    - Sales Prediction Models

    """)

# =====================================
# AI ANALYSIS PAGE
# =====================================

if page == "🤖 Yapay Zeka Analizi":

    analyze_button = st.button(

        "🚀 Analizi Başlat",

        key="main_analysis_button",

    )

    if analyze_button:

        probability = clf_model.predict_proba(
            input_scaled
        )[0][1]

        predicted_sales = sales_model.predict(
            sales_scaled
        )[0]

        st.header(
            "🧠 Yapay Zeka Tahmin Sonuçları"
        )

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Yüksek Harcama Olasılığı",
                f"{probability*100:.2f}%"
            )

            st.progress(
                float(probability)
            )

        with col2:

            st.metric(
                "Tahmini Satışlar",
                f"{predicted_sales:,.2f} dolar"
            )

        st.markdown("---")

        st.header(
            "🧠 Müşteri Segmenti Analizi"
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            if probability > 0.75:

                customer_type = (
                    "Premium Müşteri"
                )

            elif probability > 0.45:

                customer_type = (
                    "Normal Müşteri"
                )

            else:

                customer_type = (
                    "Riskli Müşteri"
                )

            st.metric(
                "Müşteri Türü",
                customer_type
            )

        with col2:

            spending_score = int(
                probability * 100
            )

            st.metric(
                "Harcama Puanı",
                f"{spending_score}/100"
            )

        with col3:

            if engagement_score > 500:

                engagement_level = (
                    "Yüksek"
                )

            elif engagement_score > 200:

                engagement_level = (
                    "Orta"
                )

            else:

                engagement_level = (
                    "Düşük"
                )

            st.metric(
                "Etkileşim Düzeyi",
                engagement_level
            )

        # =====================================
        # AI INSIGHTS
        # =====================================

        st.markdown("---")

        st.header(
            "🧠 Akıllı Yapay Zeka İçgörüleri"
        )

        # SATIN ALMA ANALİZİ

        if probability >= 0.80:

            st.success(
                "🟢 Müşteri yüksek satın alma potansiyeli gösteriyor. Premium müşteri davranışı sergiliyor."
            )

        elif probability >= 0.50:

            st.info(
                "🔵 Müşteri orta seviyede satın alma eğilimi gösteriyor. Kampanya ve öneriler dönüşümü artırabilir."
            )

        else:

            st.warning(
                "🟠 Müşterinin satın alma ihtimali düşük görünüyor. Etkileşim stratejileri güçlendirilmeli."
            )

        # ETKİLEŞİM ANALİZİ

        if engagement_score > 500:

            st.success(
                "🟢 Kullanıcının platform etkileşimi oldukça yüksek."
            )

        elif engagement_score > 200:

            st.info(
                "🔵 Kullanıcının etkileşim seviyesi orta düzeyde."
            )

        else:

            st.error(
                "🔴 Kullanıcının platform etkileşimi düşük seviyede."
            )

        # İNDİRİM ANALİZİ

        if discount_rate > 0.40:

            st.warning(
                "🟠 Müşteri indirim odaklı davranış gösteriyor."
            )

        else:

            st.info(
                "🔵 Müşteri fiyat yerine ürün ilgisine göre hareket ediyor."
            )

        # KATEGORİ ANALİZİ

        if product_category == "Electronics":

            st.success(
                "🟢 Elektronik kategorisi yüksek gelir potansiyeline sahip."
            )

        elif product_category == "Fashion":

            st.info(
                "🔵 Moda kategorisinde kullanıcı ilgisi dengeli görünüyor."
            )

        else:

            st.info(
                f"🔵 {product_category} kategorisi standart müşteri davranışı gösteriyor."
            )

        # SATIŞ ANALİZİ

        if predicted_sales > 3000:

            st.success(
                "🟢 Tahmini satış değeri oldukça yüksek görünüyor."
            )

        elif predicted_sales > 1000:

            st.info(
                "🔵 Tahmini satış değeri orta seviyede."
            )

        else:

            st.warning(
                "🟠 Tahmini satış değeri düşük seviyede."
            )

        # GENEL AI SONUCU

        st.markdown("---")

        if probability >= 0.75 and engagement_score >= 300:

            st.success(
                "🚀 Sistem sonucu: Kullanıcı yüksek dönüşüm potansiyeline sahip güçlü müşteri profili oluşturuyor."
            )

        elif probability >= 0.45:

            st.info(
                "📊 Sistem sonucu: Kullanıcı belirli kampanyalar ile satın alma davranışına yönlendirilebilir."
            )

        else:

            st.error(
                "⚠️ Sistem sonucu: Kullanıcı davranışı düşük dönüşüm riskine işaret ediyor."
            )

# =====================================
# VISUAL ANALYTICS PAGE
# =====================================



st.caption(
    "Steam AI • Yapay Zeka Destekli Tahmin Sistemi"
)