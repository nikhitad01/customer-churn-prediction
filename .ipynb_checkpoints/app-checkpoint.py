import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import shap
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score

st.set_page_config(
    page_title="Churn Prediction App",
    page_icon="📊",
    layout="wide"
)

# ── Load model artifacts ──────────────────────────────────────
@st.cache_resource
def load_model():
    model    = joblib.load('churn_model.pkl')
    scaler   = joblib.load('scaler.pkl')
    features = joblib.load('feature_columns.pkl')
    return model, scaler, features

model, scaler, feature_columns = load_model()

# ── Feature engineering function ─────────────────────────────
def engineer_features(df):
    df = df.copy()

    # Fill missing values
    for col in df.select_dtypes(include=np.number).columns:
        df[col] = df[col].fillna(df[col].median())
    for col in df.select_dtypes(include=['object', 'str']).columns:
        df[col] = df[col].fillna(df[col].mode()[0])

    # Encode categorical columns
    le = LabelEncoder()
    for col in df.select_dtypes(include=['object', 'str']).columns:
        df[col] = le.fit_transform(df[col].astype(str))

    # Engineer new features
    df['spend_per_order']    = df['CashbackAmount'] / (df['OrderCount'] + 1)
    df['engagement_score']   = (df['DaySinceLastOrder'].max() - df['DaySinceLastOrder']) / (df['DaySinceLastOrder'].max() + 1)
    df['loyalty_index']      = df['Tenure'] * df['SatisfactionScore']
    df['device_app_ratio']   = df['NumberOfDeviceRegistered'] / (df['NumberOfAddress'] + 1)
    df['recency_x_complain'] = df['DaySinceLastOrder'] * df['Complain']
    df['high_spender']       = (df['CashbackAmount'] > df['CashbackAmount'].quantile(0.75)).astype(int)
    df['low_satisfaction']   = (df['SatisfactionScore'] <= 2).astype(int)
    df['coupon_order_ratio'] = df['CouponUsed'] / (df['OrderCount'] + 1)
    df['hike_x_cashback']    = df['OrderAmountHikeFromlastYear'] * df['CashbackAmount']
    df['tenure_group']       = pd.cut(
        df['Tenure'], bins=[-1, 6, 12, 24, 100], labels=[0, 1, 2, 3]
    ).astype(int)

    return df

# ── Sidebar ───────────────────────────────────────────────────
st.sidebar.title("📊 Churn App")
page = st.sidebar.radio("Navigate", ["🏠 Dashboard", "📂 Upload & Predict"])
st.sidebar.markdown("---")
st.sidebar.markdown("**Model:** XGBoost")
st.sidebar.markdown("**Dataset:** E-Commerce")
st.sidebar.markdown("**Features:** 28")

SEG_ORDER  = ['Low Risk', 'Medium Risk', 'High Risk']
SEG_COLORS = ['#2ecc71', '#f39c12', '#e74c3c']

# ══════════════════════════════════════════════════════════════
# PAGE 1 — DASHBOARD
# ══════════════════════════════════════════════════════════════
if page == "🏠 Dashboard":
    st.title("📊 Customer Churn Dashboard")
    st.markdown("Segment-level analysis from your trained XGBoost model")
    st.markdown("---")

    try:
        df = pd.read_csv('churn_predictions.csv')

        # KPI row
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Customers",       f"{len(df):,}")
        c2.metric("Actual Churned",        f"{int(df['actual_churn'].sum()):,}",
                                           f"{df['actual_churn'].mean()*100:.1f}%")
        c3.metric("Predicted Churned",     f"{int(df['predicted_churn'].sum()):,}")
        c4.metric("Avg Churn Probability", f"{df['churn_probability'].mean()*100:.1f}%")
        c5.metric("Revenue at Risk",       f"₹{df['revenue_at_risk'].sum():,.0f}")

        st.markdown("---")
        st.subheader("📦 Risk Segment Overview")
        c1, c2, c3 = st.columns(3)

        with c1:
            counts = df['risk_segment'].value_counts().reindex(SEG_ORDER).fillna(0)
            fig, ax = plt.subplots(figsize=(5, 4))
            bars = ax.bar(counts.index, counts.values, color=SEG_COLORS, edgecolor='black', linewidth=0.5)
            for bar, v in zip(bars, counts.values):
                ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1, str(int(v)), ha='center', fontweight='bold')
            ax.set_title('Customers by Segment', fontweight='bold')
            ax.set_ylabel('Count')
            plt.xticks(rotation=15)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        with c2:
            rev = df.groupby('risk_segment', observed=True)['revenue_at_risk'].sum().reindex(SEG_ORDER).fillna(0)
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.bar(rev.index, rev.values, color=SEG_COLORS, edgecolor='black', linewidth=0.5)
            ax.set_title('Revenue at Risk', fontweight='bold')
            ax.set_ylabel('Revenue (INR)')
            plt.xticks(rotation=15)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        with c3:
            prob = df.groupby('risk_segment', observed=True)['churn_probability'].mean().reindex(SEG_ORDER).fillna(0)
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.bar(prob.index, prob.values*100, color=SEG_COLORS, edgecolor='black', linewidth=0.5)
            ax.set_title('Avg Churn Probability %', fontweight='bold')
            ax.set_ylabel('%')
            plt.xticks(rotation=15)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        st.markdown("---")
        st.subheader("📈 Distribution")
        c1, c2 = st.columns(2)

        with c1:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.hist(df['churn_probability'], bins=30, color='steelblue', edgecolor='black', alpha=0.8)
            ax.axvline(0.4, color='#2ecc71', linestyle='--', linewidth=2, label='0.4')
            ax.axvline(0.7, color='#e74c3c', linestyle='--', linewidth=2, label='0.7')
            ax.set_title('Churn Probability Distribution', fontweight='bold')
            ax.set_xlabel('Probability')
            ax.set_ylabel('Count')
            ax.legend()
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        with c2:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.hist(df[df['actual_churn']==0]['churn_probability'], bins=20,
                    alpha=0.6, color='#2ecc71', edgecolor='black', label='Not Churned')
            ax.hist(df[df['actual_churn']==1]['churn_probability'], bins=20,
                    alpha=0.6, color='#e74c3c', edgecolor='black', label='Churned')
            ax.set_title('Actual Churn vs Predicted Prob', fontweight='bold')
            ax.set_xlabel('Probability')
            ax.set_ylabel('Count')
            ax.legend()
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        st.markdown("---")
        st.subheader("📋 Segment Summary Table")
        summary = df.groupby('risk_segment', observed=True).agg(
            Customers        =('churn_probability','count'),
            Avg_Churn_Prob   =('churn_probability','mean'),
            Actual_Churned   =('actual_churn','sum'),
            Predicted_Churned=('predicted_churn','sum'),
            Revenue_at_Risk  =('revenue_at_risk','sum')
        ).reindex(SEG_ORDER).reset_index()
        summary['Avg_Churn_Prob']  = summary['Avg_Churn_Prob'].apply(lambda x: f"{x*100:.1f}%")
        summary['Revenue_at_Risk'] = summary['Revenue_at_Risk'].apply(lambda x: f"₹{x:,.2f}")
        summary.columns = ['Segment','Customers','Avg Churn %','Actual Churned','Predicted Churned','Revenue at Risk']
        st.dataframe(summary, use_container_width=True, hide_index=True)

        # ── SHAP Section ──────────────────────────────────────
        st.markdown("---")
        st.subheader("🔍 SHAP Feature Importance")
        st.markdown("Explains **why** customers are predicted to churn — powered by SHAP values")

        with st.spinner("Calculating SHAP values... this may take a few seconds"):
            try:
                # Get feature data from predictions CSV
                feat_data = df[feature_columns].copy()

                # Use a sample of max 200 rows for speed
                sample_size = min(200, len(feat_data))
                feat_sample = feat_data.sample(sample_size, random_state=42).reset_index(drop=True)

                # Compute SHAP values
                explainer   = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(feat_sample.values)

                # ── Plot 1: Bar chart — global feature importance
                st.markdown("**Top features driving churn (global)**")
                shap.summary_plot(
                    shap_values, feat_sample,
                    feature_names=feature_columns,
                    plot_type='bar',
                    show=False
                )
                plt.title('Feature Importance (Mean |SHAP|)', fontweight='bold', fontsize=13)
                plt.tight_layout()
                st.pyplot(plt.gcf())
                plt.close()

                # ── Plot 2: Beeswarm — direction of impact
                st.markdown("**How each feature affects churn (direction + magnitude)**")
                shap.summary_plot(
                    shap_values, feat_sample,
                    feature_names=feature_columns,
                    show=False
                )
                plt.title('SHAP Beeswarm — Feature Impact on Churn', fontweight='bold', fontsize=13)
                plt.tight_layout()
                st.pyplot(plt.gcf())
                plt.close()

                # ── Plot 3: Waterfall for single high-risk customer
                st.markdown("**Why is this specific customer at high risk?**")
                churn_probs = df['churn_probability'].values
                high_risk_candidates = np.where(churn_probs > 0.7)[0]

                if len(high_risk_candidates) > 0:
                    idx = high_risk_candidates[0]
                    # Make sure idx is within sample range
                    idx = min(idx, sample_size - 1)
                    shap.waterfall_plot(
                        shap.Explanation(
                            values=shap_values[idx],
                            base_values=explainer.expected_value,
                            data=feat_sample.iloc[idx].values,
                            feature_names=feature_columns
                        ),
                        show=False
                    )
                    plt.title(f'Waterfall — High Risk Customer (Churn Prob: {churn_probs[idx]*100:.1f}%)',
                              fontweight='bold', fontsize=12)
                    plt.tight_layout()
                    st.pyplot(plt.gcf())
                    plt.close()
                    st.caption("🔴 Red bars push toward churn · 🔵 Blue bars push away from churn")
                else:
                    st.info("No high-risk customers (>70%) found in current predictions.")

            except Exception as e:
                st.warning(f"⚠️ SHAP plots could not be generated: {str(e)}")

    except FileNotFoundError:
        st.error("❌ churn_predictions.csv not found. Run all 22 Jupyter cells first.")

# ══════════════════════════════════════════════════════════════
# PAGE 2 — UPLOAD & PREDICT
# ══════════════════════════════════════════════════════════════
elif page == "📂 Upload & Predict":
    st.title("📂 Upload CSV & Get Predictions")
    st.markdown("Upload customer data — model predicts churn instantly for every row.")
    st.markdown("---")

    with st.expander("ℹ️ What columns does my CSV need?"):
        st.markdown("""
**Required columns:**
`CustomerID, Tenure, PreferredLoginDevice, CityTier, WarehouseToHome,
PreferredPaymentMode, Gender, HourSpendOnApp, NumberOfDeviceRegistered,
PreferedOrderCat, SatisfactionScore, MaritalStatus, NumberOfAddress,
Complain, OrderAmountHikeFromlastYear, CouponUsed, OrderCount,
DaySinceLastOrder, CashbackAmount`

- `Churn` column is **optional** — include it to see accuracy vs actual
- Use `test_customers.csv` from your project folder to test
        """)

    uploaded_file = st.file_uploader("📁 Upload your CSV file", type=['csv'])

    if uploaded_file is not None:
        try:
            raw_df = pd.read_csv(uploaded_file)
            st.success(f"✅ File uploaded! {len(raw_df):,} customers found.")

            st.subheader("📄 Raw Data Preview")
            st.dataframe(raw_df.head(5), use_container_width=True)
            st.markdown("---")

            # Store metadata
            has_churn    = 'Churn' in raw_df.columns
            has_id       = 'CustomerID' in raw_df.columns
            customer_ids = raw_df['CustomerID'].values if has_id else np.arange(1, len(raw_df)+1)
            actual_churn = raw_df['Churn'].values if has_churn else None

            # Drop non-feature columns before processing
            drop_cols  = [c for c in ['CustomerID','Churn'] if c in raw_df.columns]
            predict_df = raw_df.drop(columns=drop_cols).copy()

            # Engineer features
            predict_df = engineer_features(predict_df)

            # Align to model feature columns
            for col in feature_columns:
                if col not in predict_df.columns:
                    predict_df[col] = 0
            predict_df = predict_df[feature_columns]

            # Scale and predict
            X_scaled     = scaler.transform(predict_df)
            churn_prob   = model.predict_proba(X_scaled)[:, 1]
            churn_pred   = (churn_prob >= 0.5).astype(int)
            risk_labels  = pd.cut(churn_prob, bins=[0,0.4,0.7,1.0],
                                  labels=['Low Risk','Medium Risk','High Risk'])
            risk_segment = np.array(risk_labels)

            # Build results dataframe
            results = pd.DataFrame({
                'CustomerID'       : customer_ids,
                'Churn_Probability': (churn_prob * 100).round(2),
                'Predicted_Churn'  : churn_pred,
                'Risk_Segment'     : risk_segment,
            })
            if has_churn:
                results['Actual_Churn'] = actual_churn
                results['Correct']      = (results['Predicted_Churn'] == results['Actual_Churn'])

            # KPI cards
            st.subheader("🎯 Prediction Summary")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Customers",    f"{len(results):,}")
            c2.metric("Predicted Churners", f"{int(churn_pred.sum()):,}",
                                            f"{churn_pred.mean()*100:.1f}%")
            c3.metric("Avg Churn Prob",     f"{churn_prob.mean()*100:.1f}%")
            c4.metric("High Risk",          f"{int((risk_segment == 'High Risk').sum()):,}")

            if has_churn:
                acc = accuracy_score(actual_churn, churn_pred)
                f1  = f1_score(actual_churn, churn_pred, zero_division=0)
                ca, cb = st.columns(2)
                ca.success(f"✅ Accuracy: **{acc*100:.2f}%**")
                cb.success(f"✅ F1-Score: **{f1*100:.2f}%**")

            st.markdown("---")

            # Charts
            c1, c2 = st.columns(2)

            with c1:
                seg_series = pd.Series(risk_segment)
                seg_counts = seg_series.value_counts().reindex(SEG_ORDER).fillna(0)
                fig, ax = plt.subplots(figsize=(5, 4))
                bars = ax.bar(seg_counts.index, seg_counts.values,
                              color=SEG_COLORS, edgecolor='black', linewidth=0.5)
                for bar, v in zip(bars, seg_counts.values):
                    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
                            str(int(v)), ha='center', fontweight='bold')
                ax.set_title('Customers by Risk Segment', fontweight='bold')
                ax.set_ylabel('Count')
                plt.xticks(rotation=15)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

            with c2:
                fig, ax = plt.subplots(figsize=(5, 4))
                ax.hist(churn_prob, bins=20, color='steelblue', edgecolor='black', alpha=0.8)
                ax.axvline(0.4, color='#2ecc71', linestyle='--', linewidth=2, label='Low/Med (0.4)')
                ax.axvline(0.7, color='#e74c3c', linestyle='--', linewidth=2, label='Med/High (0.7)')
                ax.set_title('Churn Probability Distribution', fontweight='bold')
                ax.set_xlabel('Probability')
                ax.set_ylabel('Count')
                ax.legend()
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

            st.markdown("---")

            # ── SHAP for uploaded file ─────────────────────────
            st.subheader("🔍 SHAP Explainability")
            st.markdown("Understand **why** these customers are predicted to churn")

            with st.spinner("Calculating SHAP values..."):
                try:
                    explainer   = shap.TreeExplainer(model)
                    shap_values = explainer.shap_values(predict_df.values)

                    # Bar chart
                    st.markdown("**Top churn drivers in uploaded data**")
                    shap.summary_plot(
                        shap_values, predict_df,
                        feature_names=feature_columns,
                        plot_type='bar',
                        show=False
                    )
                    plt.title('Feature Importance (Mean |SHAP|)', fontweight='bold', fontsize=13)
                    plt.tight_layout()
                    st.pyplot(plt.gcf())
                    plt.close()

                    # Waterfall for highest risk customer in upload
                    high_risk_idx = np.argmax(churn_prob)
                    st.markdown(f"**Highest risk customer explanation** — Churn Probability: {churn_prob[high_risk_idx]*100:.1f}%")
                    shap.waterfall_plot(
                        shap.Explanation(
                            values=shap_values[high_risk_idx],
                            base_values=explainer.expected_value,
                            data=predict_df.iloc[high_risk_idx].values,
                            feature_names=feature_columns
                        ),
                        show=False
                    )
                    plt.title('Why is this customer at highest risk?', fontweight='bold', fontsize=12)
                    plt.tight_layout()
                    st.pyplot(plt.gcf())
                    plt.close()
                    st.caption("🔴 Red = pushes toward churn · 🔵 Blue = pushes away from churn")

                except Exception as e:
                    st.warning(f"⚠️ SHAP could not be generated: {str(e)}")

            st.markdown("---")

            # Full results table with color coding
            st.subheader("📋 Full Prediction Table")

            def color_risk(val):
                color_map = {
                    'High Risk'  : 'background-color: #ffe0e0',
                    'Medium Risk': 'background-color: #fff3cd',
                    'Low Risk'   : 'background-color: #d4edda',
                }
                return color_map.get(val, '')

            display = results.copy()
            display['Churn_Probability'] = display['Churn_Probability'].apply(lambda x: f"{x:.2f}%")
            styled = display.style.map(color_risk, subset=['Risk_Segment'])
            st.dataframe(styled, use_container_width=True, hide_index=True)
            st.caption("🟢 Low Risk  |  🟡 Medium Risk  |  🔴 High Risk")

            st.markdown("---")

            # Download button
            st.subheader("⬇️ Download Results")
            csv_bytes = results.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Predictions as CSV",
                data=csv_bytes,
                file_name='churn_predictions_new.csv',
                mime='text/csv'
            )

        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
            st.code(str(e))

    else:
        st.info("👆 Upload a CSV file above to get predictions")
        st.subheader("📌 Sample CSV Format")
        sample = pd.DataFrame({
            'CustomerID'                 : [1, 2, 3],
            'Tenure'                     : [10, 2, 25],
            'PreferredLoginDevice'        : ['Mobile Phone','Computer','Mobile Phone'],
            'CityTier'                   : [1, 2, 3],
            'WarehouseToHome'             : [10, 25, 15],
            'PreferredPaymentMode'        : ['UPI','Credit Card','Debit Card'],
            'Gender'                     : ['Male','Female','Male'],
            'HourSpendOnApp'              : [3, 2, 4],
            'NumberOfDeviceRegistered'    : [4, 2, 3],
            'PreferedOrderCat'            : ['Mobile','Fashion','Grocery'],
            'SatisfactionScore'           : [3, 1, 5],
            'MaritalStatus'              : ['Single','Married','Divorced'],
            'NumberOfAddress'             : [3, 2, 5],
            'Complain'                   : [0, 1, 0],
            'OrderAmountHikeFromlastYear' : [15, 20, 13],
            'CouponUsed'                  : [2, 5, 1],
            'OrderCount'                  : [3, 2, 8],
            'DaySinceLastOrder'           : [5, 20, 2],
            'CashbackAmount'              : [200.0, 150.0, 320.0],
            'Churn'                       : [0, 1, 0],
        })
        st.dataframe(sample, use_container_width=True, hide_index=True)

st.markdown("---")
st.markdown(
    "<center>Built with XGBoost · Streamlit · SHAP · Optuna</center>",
    unsafe_allow_html=True
)