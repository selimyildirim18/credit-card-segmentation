import os
import streamlit as st
import joblib
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

st.set_page_config(page_title="Credit Card Segmentation")
st.title("Credit Card Customer Segmentation")
st.write("Enter customer financial data to predict their credit card segment.")

REPO = "selimyildirim18/credit-card-clustering"

@st.cache_resource
def load_data():
    try:
        model_path = hf_hub_download(repo_id=REPO, filename="kmeans_model.pkl")
        scaler_path = hf_hub_download(repo_id=REPO, filename="scaler.pkl")
        features_path = hf_hub_download(repo_id=REPO, filename="features.pkl")
        csv_path = hf_hub_download(repo_id=REPO, filename="cc_clustered.csv")

        kmeans = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        features = joblib.load(features_path)
        data = pd.read_csv(csv_path)

        return kmeans, scaler, features, data
    except Exception as e:
        st.error(f"Model yuklenemedi: {e}")
        return None, None, None, None

with st.spinner("Loading model and data..."):
    kmeans, scaler, features, data = load_data()

SEG_DESC = {
    "Cluster 1": "Moderate Balance, Active Buyer",
    "Cluster 2": "Low Balance, Low Spender",
    "Cluster 3": "High Balance, Moderate Spender",
    "Cluster 4": "Very High Balance, High Spender",
    "Cluster 5": "Low Balance, Power Shopper"
}

if data is not None:
    tab1, tab2, tab3 = st.tabs(["Predict Segment", "Cluster Profiles", "Data Explorer"])

    with tab1:
        st.subheader("Enter Customer Data")

        col1, col2, col3 = st.columns(3)
        with col1:
            bal = st.number_input("Balance ($)", 0.0, 20000.0, 800.0, 100.0)
        with col2:
            purch = st.number_input("Purchases ($)", 0.0, 50000.0, 1000.0, 100.0)
        with col3:
            lim = st.number_input("Credit Limit ($)", 0.0, 30000.0, 5000.0, 500.0)

        if st.button("Predict Segment"):
            in_df = pd.DataFrame([[bal, purch, lim]], columns=features)
            in_scaled = scaler.transform(in_df)
            c_id = kmeans.predict(in_scaled)[0]
            c_name = f"Cluster {c_id + 1}"
            desc = SEG_DESC.get(c_name, c_name)

            st.divider()
            st.success(f"**{desc}**")

            c_avg = data[data["CREDIT_CARD_SEGMENT_NAME"] == c_name][features].mean()
            cmp_df = pd.DataFrame({
                "Feature": features,
                "Your Values": [bal, purch, lim],
                "Cluster Average": c_avg.values.round(2)
            })
            st.subheader("Your Values vs Cluster Average")
            st.dataframe(cmp_df, use_container_width=True)

    with tab2:
        st.subheader("Cluster Profiles")

        profile = data.groupby("CREDIT_CARD_SEGMENT_NAME")[features].mean().round(2).sort_index()
        profile["Description"] = profile.index.map(SEG_DESC)
        profile["Size"] = data["CREDIT_CARD_SEGMENT_NAME"].value_counts().sort_index()
        st.dataframe(profile, use_container_width=True)

        st.subheader("Cluster Sizes")
        size_df = data["CREDIT_CARD_SEGMENT_NAME"].value_counts().sort_index().reset_index()
        size_df.columns = ["Cluster", "Count"]
        st.bar_chart(size_df.set_index("Cluster"))

        for feat in features:
            st.subheader(f"{feat} by Cluster")
            feat_df = profile[[feat]].reset_index()
            st.bar_chart(feat_df.set_index("CREDIT_CARD_SEGMENT_NAME"))

    with tab3:
        st.subheader("Filter by Segment")
        segments = sorted(data["CREDIT_CARD_SEGMENT_NAME"].unique().tolist())
        sel = st.multiselect("Select Segments", segments, default=segments)

        filtered = data[data["CREDIT_CARD_SEGMENT_NAME"].isin(sel)]
        st.dataframe(
            filtered[["CREDIT_CARD_SEGMENT_NAME"] + features].reset_index(drop=True),
            use_container_width=True
        )

        csv_out = filtered.to_csv(index=False).encode("utf-8")
        st.download_button("Download Filtered Data", csv_out, "filtered_segments.csv", "text/csv")
