import streamlit as st
from src.model import load_artifact, predict_segment

SEGMENT_NAMES = {
    0: "Target / Young High Spenders",
    1: "Budget-Conscious",
    2: "VIP / High Income & High Spend",
    3: "Careful / High Income & Low Spend",
    4: "Standard / Middle Tier",
}

st.set_page_config(page_title="Customer Segmentation (K-Means)", page_icon="🛍️")
st.title("🛍️ Customer Segmentation (K-Means)")

artifact = load_artifact()
if artifact:
    st.success(f"Loaded trained artifact (`kmeans_model.joblib`) — Silhouette: {artifact['metrics']['silhouette']:.3f}")
else:
    st.warning("Demo Mode: Training on-the-fly with synthetic customer data.")

age = st.slider("Age", 18, 70, 32)
income = st.slider("Annual Income (k$)", 15, 140, 75)
spending = st.slider("Spending Score (1-100)", 1, 100, 80)

if st.button("Assign Segment"):
    seg = predict_segment(age, income, spending, artifact)
    st.metric("Assigned Cluster", f"Cluster {seg} — {SEGMENT_NAMES.get(seg, 'Segment')}")
