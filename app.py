%%writefile app.py
import re
import subprocess
import time
import urllib.request
from typing import Optional

import pandas as pd
import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

st.set_page_config(
    page_title="Delhi Hotel Assistant",
    page_icon="🏨",
    layout="wide",
)

st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at top left, #1c1333 0%, #090b12 55%, #05060a 100%);
            color: #f3f4f6;
        }
        .glass-card {
            background: rgba(20, 24, 38, 0.72);
            border: 1px solid rgba(139, 92, 246, 0.35);
            border-radius: 14px;
            padding: 16px 20px;
            backdrop-filter: blur(10px);
            margin-bottom: 14px;
        }
        .neon-title {
            background: linear-gradient(90deg, #a855f7, #38bdf8);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-weight: 700;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def ensure_ollama_running() -> bool:
    try:
        urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=1)
        return True
    except Exception:
        subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(15):
            try:
                urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=1)
                return True
            except Exception:
                time.sleep(1)
        return False


def preprocess_hotels_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["price_num"] = (
        df["Price"]
        .astype(str)
        .str.replace(r"[^\d.]", "", regex=True)
        .pipe(pd.to_numeric, errors="coerce")
        .fillna(0)
        .astype(int)
    )
    df["rating_num"] = pd.to_numeric(df["Rating"], errors="coerce").fillna(0.0)
    df["Location_clean"] = df["Location"].astype(str).str.strip().str.lower()
    return df


@st.cache_data
def load_hotels_df_from_path(csv_path: str) -> pd.DataFrame:
    return preprocess_hotels_df(pd.read_csv(csv_path))


@st.cache_data
def load_hotels_df_from_bytes(file_bytes: bytes) -> pd.DataFrame:
    import io
    return preprocess_hotels_df(pd.read_csv(io.BytesIO(file_bytes)))


def extract_filters_heuristically(question: str, df: pd.DataFrame) -> dict:
    question_low = question.lower()
    max_price: Optional[int] = None
    min_price: Optional[int] = None
    price_matches = re.findall(r"(\d{3,6})", question_low)
    if price_matches:
        val = int(price_matches[0])
        if any(k in question_low for k in ("se kam", "under", "less than", "below")):
            max_price = val
        elif any(k in question_low for k in ("se zyada", "above", "more than", "greater than")):
            min_price = val
        else:
            max_price = val

    location: Optional[str] = None
    for loc in df["Location_clean"].unique():
        if loc in question_low:
            location = loc
            break

    min_rating: Optional[float] = None
    if any(k in question_low for k in ("high rating", "achhi rating", "best rating")):
        min_rating = 4.0

    sort_by_price: Optional[str] = None
    if any(k in question_low for k in ("cheapest", "sasta", "kam price")):
        sort_by_price = "asc"
    elif any(k in question_low for k in ("expensive", "mehanga", "luxury")):
        sort_by_price = "desc"

    return {
        "location": location,
        "max_price": max_price,
        "min_price": min_price,
        "min_rating": min_rating,
        "sort_by_price": sort_by_price,
    }


def numerical_metadata_retriever(
    df: pd.DataFrame,
    location: Optional[str] = None,
    max_price: Optional[int] = None,
    min_price: Optional[int] = None,
    min_rating: Optional[float] = None,
    sort_by_price: Optional[str] = None,
) -> tuple[str, pd.DataFrame]:
    filtered_df = df.copy()
    if location:
        filtered_df = filtered_df[
            filtered_df["Location_clean"].str.contains(location.lower(), na=False)
        ]
    if max_price is not None:
        filtered_df = filtered_df[filtered_df["price_num"] <= max_price]
    if min_price is not None:
        filtered_df = filtered_df[filtered_df["price_num"] >= min_price]
    if min_rating is not None:
        filtered_df = filtered_df[filtered_df["rating_num"] >= min_rating]

    if sort_by_price == "asc":
        filtered_df = filtered_df.sort_values(by="price_num", ascending=True)
    elif sort_by_price == "desc":
        filtered_df = filtered_df.sort_values(by="price_num", ascending=False)
    else:
        filtered_df = filtered_df.sort_values(by="rating_num", ascending=False)

    if filtered_df.empty:
        return "No matching hotels found in the database.", filtered_df

    context_lines = [
        f"Hotel Name: {row['Hotel Name']} | Location: {row['Location']} | "
        f"Rating: {row['rating_num']}/5 | Price: INR {row['price_num']}"
        for _, row in filtered_df.iterrows()
    ]
    return "\n".join(context_lines), filtered_df


@st.cache_resource
def get_chain(model_name: str):
    llm = ChatOllama(model=model_name, temperature=0, num_ctx=2048, reasoning=False)
    ans_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a strict Delhi hotel assistant. Answer the user question ONLY using "
            "the retrieved hotel data below.\n"
            "Present your recommendations in a Markdown Table: Hotel Name | Rating | Location | Price.\n"
            "Only list the hotels matching criteria. Do not invent any hotels.",
        ),
        ("human", "RETRIEVED HOTEL DATA:\n{context}\n\nQuestion: {question}"),
    ])
    return ans_prompt | llm


with st.sidebar:
    st.markdown("### ⚙️ Controls")
    uploaded_csv = st.file_uploader("Upload Hotel CSV", type=["csv"])
    csv_path = st.text_input("Fallback CSV Path", value="/content/delhi - delhi.csv")
    model_name = st.text_input("Ollama Model", value="qwen3:1.7b")
    server_ok = ensure_ollama_running()
    st.caption("Ollama Status: " + ("🟢 Online" if server_ok else "🔴 Offline"))

st.markdown('<h1 class="neon-title">🏨 Delhi Hotel Assistant</h1>', unsafe_allow_html=True)
st.markdown(
    '<div class="glass-card">Sidebar se apni CSV upload karo ya default dataset ke sath hotels search karo.</div>',
    unsafe_allow_html=True,
)

try:
    if uploaded_csv is not None:
        df = load_hotels_df_from_bytes(uploaded_csv.getvalue())
        st.caption(f"Loaded uploaded file: `{uploaded_csv.name}` ({len(df)} rows)")
    else:
        df = load_hotels_df_from_path(csv_path)
        st.caption(f"Loaded fallback CSV: `{csv_path}` ({len(df)} rows)")
except Exception as e:
    st.error(f"CSV load nahi ho paayi: {e}")
    st.stop()

c1, c2, c3 = st.columns(3)
sample_q = None
if c1.button("3000 se kam price wale hotels"):
    sample_q = "3000 se kam price wale hotel btao?"
if c2.button("Aerocity best hotels"):
    sample_q = "Aerocity mein best rating wale hotels kaunsa hain?"
if c3.button("Sabse mehenge hotels"):
    sample_q = "Sabse expensive luxury hotels upar se neeche dikhao."

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "table" in msg and msg["table"] is not None and not msg["table"].empty:
            st.dataframe(msg["table"], width="stretch", hide_index=True)

prompt_input = st.chat_input("Apna hotel question likho (e.g., Mahipalpur mein 2500 se kam)...")
question = prompt_input or sample_q

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    filters = extract_filters_heuristically(question, df)
    context, filtered_df = numerical_metadata_retriever(df, **filters)

    with st.chat_message("assistant"):
        if filtered_df.empty:
            reply = "Sorry, no hotels found matching your budget/criteria in our database."
            st.markdown(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply, "table": None})
        else:
            with st.spinner("Filtering & generating response..."):
                chain = get_chain(model_name)
                reply = chain.invoke({"context": context, "question": question}).content
            st.markdown(reply)
            display_cols = [
                c
                for c in ["Hotel Name", "Rating", "Location", "Price"]
                if c in filtered_df.columns
            ]
            table_df = filtered_df[display_cols]
            st.dataframe(table_df, width="stretch", hide_index=True)
            st.session_state.messages.append(
                {"role": "assistant", "content": reply, "table": table_df}
            )
