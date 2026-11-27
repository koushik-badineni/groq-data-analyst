import pandas as pd
from groq import Groq
import streamlit as st
from groq import Groq

import streamlit as st
from groq import Groq

client = Groq(api_key=st.secrets["GROQ_API_KEY"])
)
def load_csv_as_text(filepath, max_rows=30):
    df = pd.read_csv(filepath)
    sample = df.head(max_rows)

    return sample.to_csv(index=False)


def build_analysis_prompt(csv_text, task_description):

    return f"""
    You are an expert data analyst.

    Analyse the following dataset and respond to the task below.

    Dataset (first few rows):
    {csv_text}

    Task:
    {task_description}

    Provide:
    1. Important observations
    2. Key insights
    3. Patterns in the data
    4. Recommendations
    """


def analyze_data(file_path, task_description, max_rows=30):

    csv_text = load_csv_as_text(file_path, max_rows)

    prompt = build_analysis_prompt(csv_text, task_description)

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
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
        temperature=0.3
    )

    return response.choices[0].message.content