import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

@st.cache_resource
def load_model():
    with open("fraud_model.pkl", "rb") as f:
        return pickle.load(f)

@st.cache_data
def load_data():
    return pd.read_csv("creditcard_fraud.csv")

model = load_model()
df = load_data()

st.sidebar.title("💳 Navigation")
page = st.sidebar.radio("Go to", ["🏠 Home", "📊 Data Explorer", "🔍 Detect Fraud"])

# ── HOME ─────────────────────────────────────────────────────────────────────
if page == "🏠 Home":
    st.title("💳 Credit Card Fraud Detection")
    st.subheader("Using Random Forest | End-to-End ML & Deployment")
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("📁 Total Transactions", "1,000")
    col2.metric("🎯 Model Accuracy", "100%")
    col3.metric("📈 AUC Score", "1.0")
    col4.metric("⚡ F1 Score (Fraud)", "1.0")

    st.markdown("---")
    st.markdown("""
    ### What is Credit Card Fraud?
    Credit card fraud is unauthorized use of someone's card to make purchases.
    - Over **$32 billion** lost globally to card fraud every year
    - Real-time detection is critical to **block fraud instantly**
    - ML models detect suspicious patterns humans can't catch

    ### About This App
    This app uses a **Random Forest** classifier trained on transaction data
    to predict whether a transaction is fraudulent. Use the sidebar to:
    - 📊 **Explore** the dataset and fraud patterns
    - 🔍 **Detect** whether a transaction is fraud or genuine
    """)

# ── DATA EXPLORER ─────────────────────────────────────────────────────────────
elif page == "📊 Data Explorer":
    st.title("📊 Data Explorer")
    st.markdown("---")

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Fraud vs Genuine")
        fig, ax = plt.subplots()
        counts = df['is_fraud'].value_counts()
        ax.pie(counts, labels=['Genuine', 'Fraud'],
               autopct='%1.1f%%', colors=['#4CAF50', '#F44336'],
               startangle=90)
        ax.set_title("Transaction Distribution")
        st.pyplot(fig)
        plt.close()

    with col2:
        st.subheader("Transaction Amount by Type")
        fig, ax = plt.subplots()
        df[df['is_fraud']==0]['transaction_amount'].hist(
            alpha=0.6, label='Genuine', color='#4CAF50', ax=ax, bins=30)
        df[df['is_fraud']==1]['transaction_amount'].hist(
            alpha=0.6, label='Fraud', color='#F44336', ax=ax, bins=30)
        ax.set_xlabel("Amount (₹)")
        ax.set_ylabel("Count")
        ax.legend()
        ax.set_title("Transaction Amount Distribution")
        st.pyplot(fig)
        plt.close()

    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Fraud by Transaction Hour")
        fig, ax = plt.subplots()
        fraud_by_hour = df.groupby('transaction_hour')['is_fraud'].mean()
        ax.bar(fraud_by_hour.index, fraud_by_hour.values, color='#F44336', alpha=0.7)
        ax.set_xlabel("Hour of Day")
        ax.set_ylabel("Fraud Rate")
        ax.set_title("Fraud Rate by Hour (0 = midnight)")
        st.pyplot(fig)
        plt.close()

    with col4:
        st.subheader("Foreign Transaction vs Fraud")
        fig, ax = plt.subplots()
        foreign = df.groupby('is_foreign_transaction')['is_fraud'].mean().reset_index()
        ax.bar(['Domestic', 'Foreign'], foreign['is_fraud'],
               color=['#4CAF50', '#F44336'], alpha=0.8)
        ax.set_ylabel("Fraud Rate")
        ax.set_title("Domestic vs Foreign Transaction Fraud Rate")
        st.pyplot(fig)
        plt.close()

    st.subheader("Statistical Summary")
    st.dataframe(df.describe(), use_container_width=True)

# ── DETECT FRAUD ─────────────────────────────────────────────────────────────
elif page == "🔍 Detect Fraud":
    st.title("🔍 Detect Credit Card Fraud")
    st.markdown("Enter transaction details below and click **Detect** to check if it's fraud.")
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        amount = st.number_input("Transaction Amount (₹)", min_value=1.0,
                                  max_value=100000.0, value=500.0, step=10.0)
        hour = st.slider("Transaction Hour (0=midnight, 23=11pm)", 0, 23, 14)
        merchant = st.selectbox("Merchant Category",
                                 ["grocery", "electronics", "travel",
                                  "restaurant", "online"])
        distance = st.number_input("Distance from Home (km)", min_value=0.0,
                                    max_value=5000.0, value=5.0, step=1.0)

    with col2:
        is_foreign = st.selectbox("Foreign Transaction?", ["No", "Yes"])
        num_txn = st.slider("Number of Transactions Today", 1, 20, 2)
        card_type = st.selectbox("Card Type", ["Visa", "Mastercard", "Amex", "RuPay"])

    def encode_input(amount, hour, merchant, distance,
                     is_foreign, num_txn, card_type):
        merchant_map = {"electronics": 0, "grocery": 1, "online": 2,
                        "restaurant": 3, "travel": 4}
        card_map = {"Amex": 0, "Mastercard": 1, "RuPay": 2, "Visa": 3}
        return pd.DataFrame([[
            amount, hour,
            merchant_map[merchant],
            distance,
            1 if is_foreign == "Yes" else 0,
            num_txn,
            card_map[card_type]
        ]], columns=[
            'transaction_amount', 'transaction_hour', 'merchant_category',
            'distance_from_home_km', 'is_foreign_transaction',
            'number_of_transactions_today', 'card_type'
        ])

    if st.button("🔍 Detect Fraud", use_container_width=True):
        input_df = encode_input(amount, hour, merchant, distance,
                                is_foreign, num_txn, card_type)
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0]

        st.markdown("---")
        if prediction == 1:
            st.error("🚨 **FRAUD DETECTED! This transaction looks suspicious.**")
            st.metric("Fraud Probability", f"{probability[1]*100:.1f}%")
        else:
            st.success("✅ **GENUINE Transaction. This looks safe.**")
            st.metric("Genuine Probability", f"{probability[0]*100:.1f}%")

        col_a, col_b = st.columns(2)
        col_a.metric("P(Genuine)", f"{probability[0]*100:.1f}%")
        col_b.metric("P(Fraud)", f"{probability[1]*100:.1f}%")

        st.markdown("---")
        st.subheader("📌 Feature Importance")
        feature_names = ['Amount', 'Hour', 'Merchant Category',
                         'Distance from Home', 'Foreign Transaction',
                         'Transactions Today', 'Card Type']
        importances = model.feature_importances_
        fi_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
        fi_df = fi_df.sort_values('Importance', ascending=True)

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(fi_df['Feature'], fi_df['Importance'], color='#D32F2F')
        ax.set_xlabel("Importance Score")
        ax.set_title("What Drives Fraud Detection?")
        st.pyplot(fig)
        plt.close()
