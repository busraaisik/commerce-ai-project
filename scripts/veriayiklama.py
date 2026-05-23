# %% ==============================
# 📦 Kütüphaneler
# ==============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# %% ==============================
# 📂 Veri Setini Okuma
# ==============================
df = pd.read_csv(
    r"C:\Users\Büşra\OneDrive\Masaüstü\Yapay Zeka\ecommerce_customer_behavior_dataset_v2.csv",
    sep=";",
    encoding="latin1",
    low_memory=False
)

# %% ==============================
# 🧹 Kolon İsimleri
# ==============================
df.columns = df.columns.str.strip()
df.columns = df.columns.str.replace(" ", "_")

# %% ==============================
# 🔢 Tip Dönüşümleri
# ==============================
numeric_cols = [
    "Age",
    "Unit_Price",
    "Quantity",
    "Discount_Amount",
    "Total_Amount",
    "Customer_Rating"
]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")

# %% ==============================
# 💸 Eksik Değer İşlemleri
# ==============================
df["Discount_Amount"] = df["Discount_Amount"].fillna(0)

df["Unit_Price"] = df.groupby("Product_Category")["Unit_Price"].transform(
    lambda x: x.fillna(x.mean())
)

df["Total_Amount"] = df["Total_Amount"].fillna(
    df["Unit_Price"] * df["Quantity"] - df["Discount_Amount"]
)

# %% ==============================
# 🚫 Mantıksız Kayıtlar
# ==============================
df = df[df["Total_Amount"] >= 0]

# %% ==============================
# 📊 Eksik Değer Kontrolü
# ==============================
print("Eksik değerler (temizleme öncesi):")
print(df.isnull().sum())

# %% ==============================
# 🗑️ Kalan Eksikleri Sil
# ==============================
df = df.dropna()

# %% ==============================
# 💾 Temiz Veri Kaydı
# ==============================
df.to_csv("ecommerce_clean.csv", index=False)

print("\nTemizlenmiş veri başarıyla kaydedildi.")

# %% ==============================
# 👀 Hızlı Kontroller
# ==============================
print("\nVeri boyutu:", df.shape)
print("\nİlk 5 satır:")
print(df.head())