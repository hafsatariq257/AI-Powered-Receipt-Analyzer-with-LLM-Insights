import streamlit as st
import pandas as pd
import base64
import json
import re
from PIL import Image
from groq import Groq

# -----------------------------
# Step 0: Connect Groq API
# -----------------------------
# This check prevents the StreamlitSecretNotFoundError
if "GROQ_API_KEY" in st.secrets:
    GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
else:
    st.error("Missing API Key! Please create a .streamlit/secrets.toml file.")
    st.stop()

client = Groq(api_key=GROQ_API_KEY)

# Streamlit page config
st.set_page_config(page_title="AI Grocery Receipt Analyzer", layout="wide")
st.title("🧾 AI-Powered Grocery Receipt Analyzer")

# Helper function to encode image for Groq
def encode_image(uploaded_file):
    return base64.b64encode(uploaded_file.getvalue()).decode('utf-8')

# -----------------------------
# Step 1: Upload Receipt Image
# -----------------------------
uploaded_file = st.file_uploader("Upload Receipt Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    # Display the image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Receipt", width=400)

    with st.spinner("Groq is analyzing your receipt..."):
        base64_image = encode_image(uploaded_file)

        # ---------- Groq OCR & Data Extraction ----------
        # We ask Groq to return JSON so we don't have to use RegEx
        try:
            chat_completion = client.chat.completions.create(
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Extract items and prices from this receipt. Return ONLY a JSON list: [{'item': 'name', 'price': 0.00}]."},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                            },
                        ],
                    }
                ],
                model="llama-3.2-11b-vision-preview",
            )
            
            # Parse the response
            raw_content = chat_completion.choices[0].message.content
            # Remove markdown code blocks if present
            clean_json = re.search(r'\[.*\]', raw_content, re.DOTALL).group()
            items = json.loads(clean_json)
        except Exception as e:
            st.error(f"Error processing image: {e}")
            items = []

    if items:
        df = pd.DataFrame(items)

        # ---------- Expense Categorization ----------
        def categorize(item):
            item = item.lower()
            if any(x in item for x in ["milk", "cheese", "dairy"]): return "Dairy"
            elif any(x in item for x in ["bread", "cake", "bakery"]): return "Bakery"
            elif any(x in item for x in ["chicken", "beef", "meat"]): return "Meat"
            elif any(x in item for x in ["chips", "snack"]): return "Snacks"
            else: return "Other"

        df["category"] = df["item"].apply(categorize)

        # ---------- Spending Analysis ----------
        category_totals = df.groupby("category")["price"].sum()
        overall_total = df["price"].sum()

        st.subheader("📝 Structured Data")
        st.dataframe(df)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("📊 Spending Summary")
            st.metric("Total Spent", f"${overall_total:.2f}")
        with col2:
            st.subheader("📊 Category Totals")
            st.bar_chart(category_totals)

        # ---------- Mini Chatbot ----------
        st.subheader("💬 Ask Questions")
        user_question = st.text_input("How can I help with your budget?")
        if user_question:
            q = user_question.lower()
            if "total" in q:
                st.write(f"💰 Total is ${overall_total:.2f}.")
            elif "dairy" in q:
                st.write(f"🧾 Dairy total: ${category_totals.get('Dairy', 0):.2f}.")
            else:
                st.write("I'm tracking your spending. Ask me about your totals!")
    else:
        st.warning("No items found. Please try a clearer image.")