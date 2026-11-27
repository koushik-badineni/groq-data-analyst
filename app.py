
import os
import json
import pandas as pd
import streamlit as st
from groq import Groq

st.set_page_config(
    page_title="AI CSV Data Analyst",
    page_icon="📊",
    layout="wide"
)


# Get Groq API key
def get_api_key():
    key = os.getenv("GROQ_API_KEY")
    if key:
        return key

    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return None


# Calculate dataset statistics
def get_dataset_profile(df):

    numeric_df = df.select_dtypes(include="number")

    profile = {
        "rows": len(df),
        "columns": len(df.columns),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "column_information": {},
        "numeric_summary": {},
        "missing_values": {},
        "correlations": {}
    }

    for column in df.columns:
        profile["column_information"][column] = {
            "data_type": str(df[column].dtype),
            "missing": int(df[column].isna().sum()),
            "unique": int(df[column].nunique())
        }

    if not numeric_df.empty:

        summary = numeric_df.describe().round(3)

        profile["numeric_summary"] = json.loads(
            summary.to_json()
        )

        missing = df.isna().sum()
        profile["missing_values"] = {
            str(k): int(v)
            for k, v in missing.items()
            if v > 0
        }

        if numeric_df.shape[1] >= 2:
            corr = numeric_df.corr().round(3)

            profile["correlations"] = json.loads(
                corr.to_json()
            )

    return profile


# Build AI prompt
def build_prompt(profile, preview, question):

    return f"""
You are an expert data analyst.

Analyse the dataset using the statistics calculated
by Pandas across the complete dataset.

DATASET PROFILE:
{json.dumps(profile, indent=2)}

FIRST FIVE ROWS:
{preview}

USER QUESTION:
{question}

Instructions:
1. Give accurate observations.
2. Explain important patterns.
3. Use actual statistics from the dataset.
4. Explain correlations carefully.
5. Do not claim correlation proves causation.
6. Give practical recommendations.
7. Never invent missing information.

Format your answer with clear headings and bullet points.
"""


# Groq analysis
def analyze_data(client, model, df, question):

    profile = get_dataset_profile(df)

    preview = df.head(5).to_csv(index=False)

    prompt = build_prompt(
        profile,
        preview,
        question
    )

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "You are an expert data analyst."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2
    )

    return response.choices[0].message.content


# ---------------- SIDEBAR ----------------

st.sidebar.title("⚙️ Settings")

model = st.sidebar.selectbox(
    "Groq model",
    [
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b"
    ]
)

st.sidebar.info(
    "Your CSV is analysed with Pandas. "
    "A compact dataset profile and a small preview "
    "are sent to Groq when you ask a question."
)


# ---------------- MAIN APPLICATION ----------------

st.title("📊 AI CSV Data Analyst")

st.caption(
    "Upload a CSV, explore its statistics, "
    "and ask questions in plain English using Groq."
)

api_key = get_api_key()

if not api_key:
    st.error("Groq API key not found. Check your secrets.toml.")
    st.stop()

client = Groq(api_key=api_key)


# ---------------- FILE UPLOAD ----------------

uploaded_file = st.file_uploader(
    "Upload your CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Unable to read CSV: {e}")
        st.stop()

    if df.empty:
        st.warning("The uploaded CSV has no data.")
        st.stop()

    # Dataset overview
    st.subheader("Dataset overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Rows", f"{len(df):,}")
    col2.metric("Columns", f"{len(df.columns):,}")
    col3.metric(
        "Missing cells",
        f"{df.isna().sum().sum():,}"
    )
    col4.metric(
        "Duplicate rows",
        f"{df.duplicated().sum():,}"
    )

    # Preview
    with st.expander("Preview data", expanded=True):
        st.dataframe(
            df.head(20),
            use_container_width=True
        )

    # Column information
    with st.expander("Column information"):

        column_info = pd.DataFrame({
            "Column": df.columns,
            "Data type": df.dtypes.astype(str).values,
            "Missing values": df.isna().sum().values,
            "Unique values": df.nunique().values
        })

        st.dataframe(
            column_info,
            use_container_width=True
        )

    # Numeric summary and missing values
    left, right = st.columns(2)

    numeric_df = df.select_dtypes(include="number")

    with left:

        st.subheader("Numeric summary")

        if not numeric_df.empty:
            st.dataframe(
                numeric_df.describe().round(3),
                use_container_width=True
            )
        else:
            st.info("No numeric columns found.")

    with right:

        st.subheader("Missing values")

        missing = df.isna().sum()
        missing = missing[missing > 0]

        if not missing.empty:
            st.bar_chart(missing)
        else:
            st.success("No missing values found.")

    # Numeric distribution
    st.subheader("Numeric column distribution")

    if not numeric_df.empty:

        selected_column = st.selectbox(
            "Choose a numeric column",
            numeric_df.columns
        )

        values = numeric_df[selected_column].dropna()

        if not values.empty:

            counts, edges = pd.cut(
                values,
                bins=min(20, max(1, values.nunique())),
                include_lowest=True,
                retbins=False
            ).value_counts(sort=False), None

            distribution = counts.rename("Count").to_frame()
            distribution.index = distribution.index.astype(str)

            st.bar_chart(distribution)

        else:
            st.info("No values available for this column.")

    # AI Data Analyst
    st.divider()

    st.subheader("🤖 Ask the AI Data Analyst")

    st.write(
        "Ask a question about the uploaded dataset. "
        "The app uses statistics calculated across all rows, "
        "not just the preview."
    )

    question = st.text_area(
        "Your question",
        placeholder="Does attendance affect student performance?"
    )

    if st.button("Analyse with Groq", type="primary"):

        if question.strip():

            try:

                with st.spinner("Analysing your dataset..."):

                    result = analyze_data(
                        client,
                        model,
                        df,
                        question
                    )

                st.subheader("📌 Analysis")
                st.markdown(result)

            except Exception as e:
                st.error(f"Analysis failed: {e}")

        else:
            st.warning("Please enter a question.")

    st.caption(
        "Privacy note: Your dataset profile and first five rows "
        "are sent to Groq for processing. Do not upload confidential "
        "or personally identifiable information unless authorised."
    )
