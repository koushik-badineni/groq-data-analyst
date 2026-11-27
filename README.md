# AI CSV Data Analyst (Groq + Streamlit)

A Streamlit app that accepts a CSV, explores it with Pandas, and answers natural-language questions using the Groq API.

## Run locally

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Create `.streamlit/secrets.toml`:

   ```toml
   GROQ_API_KEY = "your_groq_api_key_here"
   ```

3. Start the app:

   ```bash
   streamlit run app.py
   ```

## Deploy on Streamlit Community Cloud

1. Push `app.py` and `requirements.txt` to a GitHub repository.
2. Go to https://share.streamlit.io and create an app from that repository.
3. Set the main file path to `app.py`.
4. In Advanced settings / Secrets, add:

   ```toml
   GROQ_API_KEY = "your_groq_api_key_here"
   ```

5. Deploy.

Never commit your API key or `.streamlit/secrets.toml` to GitHub.

## Data handling

Pandas computes statistics over all uploaded rows. On an AI question, the app sends the aggregate profile and a five-row preview to Groq. Avoid uploading sensitive or confidential datasets.
