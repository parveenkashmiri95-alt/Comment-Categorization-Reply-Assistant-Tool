# src/app_streamlit.py
import streamlit as st
import pandas as pd
from predict import predict_single
from reply_templates import templates

st.set_page_config(page_title="Comment Categorizer", layout="wide")
st.title("Comment Categorizer & Reply Assistant (Basic)")

uploaded = st.file_uploader("Upload CSV (columns: id,comment)", type=["csv"])
if uploaded:
    df = pd.read_csv(uploaded)
else:
    df = pd.read_csv("../data/sample_comments.csv")

if st.button("Run Classification"):
    preds = [predict_single(str(c)) for c in df['comment'].fillna("")]
    df['pred_label'] = [p['label'] for p in preds]
    df['confidence'] = [p['confidence'] for p in preds]
    st.success("Classification complete!")

st.sidebar.header("Filters")
cats = list(df['pred_label'].dropna().unique()) if 'pred_label' in df.columns else []
selected = st.sidebar.multiselect("Select categories", options=cats, default=cats)
min_conf = st.sidebar.slider("Min confidence", 0.0, 1.0, 0.0, 0.01)

if 'pred_label' in df.columns:
    df_filtered = df[df['pred_label'].isin(selected) & (df['confidence'] >= min_conf)]
else:
    df_filtered = df

st.write("Category distribution")
if 'pred_label' in df.columns:
    st.bar_chart(df['pred_label'].value_counts())

st.dataframe(df_filtered)

# Reply assistant
st.header("Reply Assistant")
if 'pred_label' in df_filtered.columns and len(df_filtered) > 0:
    idx = st.number_input("Pick row index (shown in leftmost column)", min_value=int(df_filtered.index.min()), max_value=int(df_filtered.index.max()), value=int(df_filtered.index.min()))
    row = df_filtered.loc[idx]
    st.markdown(f"**Comment:** {row['comment']}")
    st.markdown(f"**Predicted label:** {row['pred_label']} (confidence {row['confidence']:.2f})")
    suggestions = templates.get(row['pred_label'], ["No template available."])
    reply = st.text_area("Suggested reply (editable)", value=suggestions[0])
    if st.button("Copy reply (simulate)"):
        st.success("Reply is ready to copy. Edit and post from your platform.")
else:
    st.write("Run classification and filter to use the reply assistant.")
