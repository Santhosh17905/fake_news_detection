import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from src.predict import predict_news
from src.utils import init_db, save_history, fetch_history, extract_from_url

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="wide"
)

init_db()

# -------------------------------
# CUSTOM CSS (PREMIUM UI)
# -------------------------------
st.markdown("""
<style>
body {
    background-color: #f5f7fa;
}
.main {
    background-color: #f5f7fa;
}
h1, h2, h3 {
    color: #333333;
}
.stButton>button {
    background: linear-gradient(90deg, #4CAF50, #2E7D32);
    color: white;
    border-radius: 12px;
    height: 3em;
    width: 100%;
    font-size: 16px;
}
.stTextArea textarea {
    border-radius: 10px;
}
.card {
    background-color: white;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.1);
}
</style>
""", unsafe_allow_html=True)

# -------------------------------
# SIDEBAR
# -------------------------------
st.sidebar.title("🚀 Navigation")
page = st.sidebar.radio(
    "Go to",
    ["🏠 Home", "🔍 Predict", "📂 Batch", "📊 Dashboard", "📜 History"]
)

# -------------------------------
# HOME PAGE
# -------------------------------
if page == "🏠 Home":

    st.markdown("""
    <h1 style='text-align:center;'>📰 Fake News Detection System</h1>
    <p style='text-align:center;'>AI-powered system to detect misinformation instantly</p>
    """, unsafe_allow_html=True)

    st.markdown("---")

    col1, col2, col3 = st.columns(3)
    col1.metric("📄 Dataset", "40K+ News")
    col2.metric("🤖 Accuracy", "95%+")
    col3.metric("⚡ Speed", "<1 sec")

    st.markdown("---")

    st.subheader("🚀 Features")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("""
        **🔍 Smart Detection**
        - NLP-based classification  
        - Fake vs Real prediction  
        - Confidence score  
        
        **🌐 URL Analysis**
        - Paste news link  
        - Auto extract content  
        """)

    with c2:
        st.markdown("""
        **📊 Dashboard**
        - Interactive charts  
        - Prediction insights  

        **🧠 AI Models**
        - Logistic Regression  
        - BERT (Advanced)  
        """)

    st.success("👉 Use sidebar to start predicting")

# -------------------------------
# PREDICT PAGE
# -------------------------------
elif page == "🔍 Predict":

    st.title("🔍 Live Prediction")

    col1, col2 = st.columns(2)

    with col1:
        text_input = st.text_area("📝 Enter News Text")

    with col2:
        url_input = st.text_input("🌐 Or Enter News URL")

    if st.button("🚀 Analyze News"):

        if url_input:
            text_input = extract_from_url(url_input)

        if text_input:
            pred, prob = predict_news(text_input)
            label = "REAL" if pred == 1 else "FAKE"

            # Gauge Chart
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                title={'text': label},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "green" if pred==1 else "red"}
                }
            ))

            st.plotly_chart(fig, use_container_width=True)

            st.success(f"Prediction: {label}")
            st.info(f"Confidence: {round(prob*100,2)}%")

            save_history(text_input, label, prob)

        else:
            st.warning("⚠️ Please enter text or URL")

# -------------------------------
# BATCH PREDICTION
# -------------------------------
elif page == "📂 Batch":

    st.title("📂 Batch Prediction")

    file = st.file_uploader("Upload CSV with 'text' column")

    if file:
        df = pd.read_csv(file)

        if "text" in df.columns:
            df["prediction"] = df["text"].apply(lambda x: "REAL" if predict_news(x)[0]==1 else "FAKE")
            st.dataframe(df)

            csv = df.to_csv(index=False).encode('utf-8')
            st.download_button("📥 Download Results", csv, "results.csv")

        else:
            st.error("CSV must contain 'text' column")

# -------------------------------
# DASHBOARD
# -------------------------------
elif page == "📊 Dashboard":

    st.title("📊 Analytics Dashboard")

    data = fetch_history()
    df = pd.DataFrame(data, columns=["ID","Text","Prediction","Probability","Date"])

    if not df.empty:

        col1, col2 = st.columns(2)

        with col1:
            fig = px.histogram(df, x="Prediction", color="Prediction", title="Prediction Distribution")
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig2 = px.line(df, x="Date", y="Probability", title="Confidence Over Time")
            st.plotly_chart(fig2, use_container_width=True)

    else:
        st.warning("No data available")

# -------------------------------
# HISTORY
# -------------------------------
elif page == "📜 History":

    st.title("📜 Prediction History")

    data = fetch_history()
    df = pd.DataFrame(data, columns=["ID","Text","Prediction","Probability","Date"])

    if not df.empty:
        st.dataframe(df, use_container_width=True)
    else:
        st.info("No history yet")