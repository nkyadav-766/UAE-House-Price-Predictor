# ============================================================
#  UAE Property Price Analysis - Streamlit Web App
#  How to run:  streamlit run app.py
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from math import radians, sin, cos, sqrt, atan2
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── Page config ─────────────────────────────────────────────
st.set_page_config(page_title="UAE Property Prices", page_icon="🏙️", layout="wide")
st.title("🏙️ UAE Property Price Analysis")

# ── 1. Upload the CSV file ───────────────────────────────────
st.sidebar.header("📂 Upload Your Data")
uploaded_file = st.sidebar.file_uploader("Upload UAE-Prop-Final.csv", type="csv")

if uploaded_file is None:
    st.info("👈 Please upload your CSV file from the sidebar to get started.")
    st.stop()

# ── 2. Load & clean data ─────────────────────────────────────
@st.cache_data
def load_data(file):
    df = pd.read_csv(file)

    # ✅ FIX: Clean Area column safely — works whether it's text or already a number
    df['Area'] = pd.to_numeric(
        df['Area'].astype(str).str.replace(',', '').str.strip(),
        errors='coerce'
    )

    # --- Distance from city center ---
    city_centers = df.groupby('City')[['Latitude', 'Longitude']].mean()
    df = df.merge(city_centers, on='City', suffixes=('', '_center'))

    def haversine(lat1, lon1, lat2, lon2):
        R = 6371
        lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
        dlat, dlon = lat2 - lat1, lon2 - lon1
        a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
        return R * 2 * atan2(sqrt(a), sqrt(1 - a))

    df['Distance_from_City_Center'] = df.apply(
        lambda row: haversine(
            row['Latitude'], row['Longitude'],
            row['Latitude_center'], row['Longitude_center']
        ), axis=1
    )

    # --- New features ---
    df['Price_per_Sqft'] = df['Price'] / df['Area']
    df['City_avg_price']  = df['City'].map(df.groupby('City')['Price'].mean())
    df['TotalRooms']      = df['Bedrooms'] + df['Bathrooms']

    return df

df = load_data(uploaded_file)

st.success(f"✅ Data loaded! {df.shape[0]:,} rows × {df.shape[1]} columns")

# ── 3. Navigation tabs ───────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview",
    "📈 Charts",
    "🏘️ City & District",
    "🔍 Data Explorer",
    "🤖 Price Predictor"
])

# ============================================================
#  TAB 1 – OVERVIEW
# ============================================================
with tab1:
    st.subheader("Quick Summary")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Properties", f"{len(df):,}")
    col2.metric("Avg Price (AED)",  f"{df['Price'].mean():,.0f}")
    col3.metric("Avg Area (sqft)",  f"{df['Area'].mean():,.0f}")
    col4.metric("Cities",           df['City'].nunique())

    st.markdown("---")
    st.subheader("Sample of the Data")
    st.dataframe(df.sample(5), use_container_width=True)

    st.subheader("Missing Values")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if missing.empty:
        st.success("No missing values found 🎉")
    else:
        st.dataframe(missing.rename("Missing Count"))

    st.subheader("Basic Statistics")
    st.dataframe(df.describe(), use_container_width=True)


# ============================================================
#  TAB 2 – CHARTS
# ============================================================
with tab2:
    st.subheader("Price, Area & Price-per-Sqft Distributions")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    sns.histplot(df["Price"],          kde=True, ax=axes[0]).set_title("Price Distribution")
    sns.histplot(df["Area"],           kde=True, ax=axes[1]).set_title("Area Distribution")
    sns.histplot(df["Price_per_Sqft"], kde=True, ax=axes[2]).set_title("Price per Sqft Distribution")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")
    st.subheader("Price vs Area & Property Type")
    fig, axes = plt.subplots(2, 2, figsize=(18, 10))
    sns.scatterplot(x="Area", y="Price",          data=df, ax=axes[0, 0]).set_title("Price vs Area")
    sns.scatterplot(x="Area", y="Price_per_Sqft", data=df, ax=axes[0, 1]).set_title("Price per Sqft vs Area")
    sns.boxplot(x="City",   y="Price", data=df, ax=axes[1, 0]).set_title("Price by City")
    sns.boxplot(x="B_type", y="Price", data=df, ax=axes[1, 1]).set_title("Price by Property Type")
    for ax in axes[1]:
        ax.tick_params(axis='x', rotation=45)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")
    st.subheader("Avg Price per Sqft by Property Type & City")
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(x='B_type', y='Price_per_Sqft', hue='City', data=df, ax=ax)
    ax.set_title("Avg Price per Sqft by Property Type and City")
    ax.tick_params(axis='x', rotation=45)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")
    st.subheader("Bedrooms & Bathrooms Distribution")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.countplot(x="Bedrooms",  data=df, ax=axes[0]).set_title("Bedrooms Distribution")
    sns.countplot(x="Bathrooms", data=df, ax=axes[1]).set_title("Bathrooms Distribution")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


# ============================================================
#  TAB 3 – CITY & DISTRICT
# ============================================================
with tab3:
    st.subheader("Total Price by City")
    city_price = df.groupby('City')['Price'].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.barplot(x=city_price.index, y=city_price.values, ax=ax)
    ax.set_title("Total Price by City")
    ax.tick_params(axis='x', rotation=45)
    st.pyplot(fig)
    plt.close()

    st.markdown("---")
    st.subheader("Highest Property Price by City")
    max_city = df.groupby('City')['Price'].max().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.barplot(x=max_city.index, y=max_city.values, ax=ax)
    ax.set_title("Highest Property Price per City")
    ax.tick_params(axis='x', rotation=45)
    st.pyplot(fig)
    plt.close()

    st.markdown("---")
    st.subheader("Top 10 Districts by Total Price")
    top10 = df.groupby("District")["Price"].sum().sort_values(ascending=False).head(10)
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.barplot(x=top10.index, y=top10.values, ax=ax)
    ax.set_title("Top 10 Districts by Total Price")
    ax.tick_params(axis='x', rotation=45)
    st.pyplot(fig)
    plt.close()

    st.markdown("---")
    st.subheader("Property Type Distribution by City")
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.countplot(x='City', hue='B_type', data=df, ax=ax)
    ax.set_title("Property Type Distribution by City")
    ax.tick_params(axis='x', rotation=45)
    st.pyplot(fig)
    plt.close()


# ============================================================
#  TAB 4 – DATA EXPLORER
# ============================================================
with tab4:
    st.subheader("🔍 Filter & Explore Data")

    cities = st.multiselect("Select Cities",         options=sorted(df['City'].unique()),   default=sorted(df['City'].unique()))
    btypes = st.multiselect("Select Property Types", options=sorted(df['B_type'].unique()), default=sorted(df['B_type'].unique()))
    min_p, max_p = st.slider(
        "Price Range (AED)",
        int(df['Price'].min()), int(df['Price'].max()),
        (int(df['Price'].min()), int(df['Price'].max()))
    )

    filtered = df[
        df['City'].isin(cities) &
        df['B_type'].isin(btypes) &
        df['Price'].between(min_p, max_p)
    ]

    st.write(f"Showing **{len(filtered):,}** properties")
    st.dataframe(filtered, use_container_width=True)


# ============================================================
#  TAB 5 – PRICE PREDICTOR
# ============================================================
with tab5:
    st.subheader("🤖 Predict Property Price")

    @st.cache_resource
    def train_model(_df):
        df2 = _df.copy()

        le = LabelEncoder()
        for col in ['B_type', 'City', 'District']:
            df2[col] = le.fit_transform(df2[col])

        drop_cols = [c for c in ['Price', 'Name'] if c in df2.columns]
        X = df2.drop(columns=drop_cols).select_dtypes(include=[np.number])
        y = df2['Price']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=20)
        model = RandomForestRegressor(n_estimators=100, random_state=20)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        metrics = {
            "MAE":      mean_absolute_error(y_test, y_pred),
            "MSE":      mean_squared_error(y_test, y_pred),
            "R² Score": r2_score(y_test, y_pred),
        }
        return model, metrics, list(X.columns)

    with st.spinner("Training the model… ⏳"):
        model, metrics, feature_cols = train_model(df)

    st.subheader("Model Performance on Test Data")
    m1, m2, m3 = st.columns(3)
    m1.metric("MAE (AED)",  f"{metrics['MAE']:,.0f}")
    m2.metric("MSE",        f"{metrics['MSE']:,.0f}")
    m3.metric("R² Score",   f"{metrics['R² Score']:.3f}")

    st.markdown("---")
    st.subheader("Enter Property Details to Get a Price Estimate")

    col_a, col_b = st.columns(2)
    with col_a:
        city_input  = st.selectbox("City",          sorted(df['City'].unique()))
        btype_input = st.selectbox("Property Type", sorted(df['B_type'].unique()))
        dist_input  = st.selectbox("District",      sorted(df['District'].unique()))
        beds_input  = st.number_input("Bedrooms",  min_value=0, max_value=20, value=2)
    with col_b:
        baths_input = st.number_input("Bathrooms", min_value=0, max_value=20, value=2)
        area_input  = st.number_input("Area (sqft)", min_value=100.0, value=1000.0, step=50.0)
        lat_input   = st.number_input("Latitude",  value=float(df['Latitude'].mean()),  format="%.6f")
        lon_input   = st.number_input("Longitude", value=float(df['Longitude'].mean()), format="%.6f")

    if st.button("🔮 Predict Price"):
        city_enc  = LabelEncoder().fit(df['City']).transform([city_input])[0]
        btype_enc = LabelEncoder().fit(df['B_type']).transform([btype_input])[0]
        dist_enc  = LabelEncoder().fit(df['District']).transform([dist_input])[0]

        city_avg        = df[df['City'] == city_input]['Price'].mean()
        city_lat_center = df[df['City'] == city_input]['Latitude'].mean()
        city_lon_center = df[df['City'] == city_input]['Longitude'].mean()

        def haversine(lat1, lon1, lat2, lon2):
            R = 6371
            lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
            dlat, dlon = lat2 - lat1, lon2 - lon1
            a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
            return R * 2 * atan2(sqrt(a), sqrt(1 - a))

        dist_center    = haversine(lat_input, lon_input, city_lat_center, city_lon_center)
        price_per_sqft = city_avg / area_input
        total_rooms    = beds_input + baths_input

        sample = {col: 0 for col in feature_cols}
        for k, v in {
            'B_type': btype_enc, 'City': city_enc, 'District': dist_enc,
            'Latitude': lat_input, 'Longitude': lon_input,
            'Area': area_input, 'Bedrooms': beds_input, 'Bathrooms': baths_input,
            'Latitude_center': city_lat_center, 'Longitude_center': city_lon_center,
            'Distance_from_City_Center': dist_center,
            'Price_per_Sqft': price_per_sqft,
            'City_avg_price': city_avg,
            'TotalRooms': total_rooms,
        }.items():
            if k in sample:
                sample[k] = v

        predicted_price = model.predict(pd.DataFrame([sample]))[0]
        st.success(f"🏠 Estimated Property Price: **AED {predicted_price:,.0f}**")