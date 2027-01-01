# iss me LLL Evaluter nhi hai jo ki information ko dubara serch kare un meese sahi information nikale
# yesimple python base regex serch karta hai

%%writefile app.py
import re
import pandas as pd
import streamlit as st
from transformers import pipeline
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# ------------------ Page Config & Dark Theme ------------------
st.set_page_config(page_title="Hotel AI (CRAG + Memory)", page_icon="🏨", layout="wide")
st.markdown("""
<style>
    .stApp { background-color: #0b0e14; color: #e2e8f0; }
    .stChatMessage { background-color: #151923; border: 1px solid #262c3d; border-radius: 12px; padding: 10px; }
    h1, h2, h3 { color: #a855f7 !important; }
    .stButton>button { background: linear-gradient(90deg, #7c3aed, #2563eb); color: white; border: none; border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

st.title("🏨 Hotel AI Assistant (CRAG + Memory)")
st.caption("Dynamic out-of-data check (koi bhi city/rating/price jo CSV mein na ho -> seedha 'Data nahi hai').")

# ------------------ Cached Models ------------------
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

@st.cache_resource
def load_llm():
    return pipeline(
        "text-generation",
        model="Qwen/Qwen2.5-0.5B-Instruct",
        max_new_tokens=220,
        temperature=0.1,
    )

# ------------------ Helpers ------------------
def build_vectorstore(df: pd.DataFrame, embeddings):
    docs = []
    for idx, row in df.iterrows():
        content = "\n".join([f"{col}: {row[col]}" for col in df.columns])
        docs.append(Document(page_content=content, metadata={"row": int(idx)}))
    return FAISS.from_documents(docs, embeddings), docs

def extract_price(text: str):
    m = re.search(r"Price:\s*([\d,]+)", text)
    return int(m.group(1).replace(",", "")) if m else None

def extract_rating(text: str):
    m = re.search(r"Rating:\s*([\d.]+)", text)
    return float(m.group(1)) if m else 0.0

def extract_max_price(query: str):
    m = re.search(r"(\d[\d,]*)\s*(?:se kam|under|below|less than|tk|tak|budget|<)", query.lower())
    return int(m.group(1).replace(",", "")) if m else None

def extract_target_rating(query: str):
    m = re.search(r"(\d(?:\.\d)?)\s*(?:ki\s*)?(?:rating|star)", query.lower())
    return float(m.group(1)) if m else None

def extract_top_n(query: str):
    m = re.search(r"top\s*(\d+)", query.lower())
    return int(m.group(1)) if m else None

def dedupe_docs(docs):
    seen, unique = set(), []
    for d in docs:
        key = d.metadata.get("row", d.page_content)
        if key not in seen:
            seen.add(key)
            unique.append(d)
    return unique

def find_missing_location_in_csv(query: str, all_docs):
    """Bina kisi hardcoded list ke check karta hai ki user ne jo jagah maangi hai woh CSV mein hai ya nahi."""
    q = query.lower()
    full_text = " ".join(d.page_content.lower() for d in all_docs)

    # Pattern: "<city> ke/mein/me/ka/ki" ya "in/near <city>"
    ignore_words = {
        "hotel", "hotels", "price", "rating", "star", "wale", "wala", "btao", "batao",
        "muje", "mujhe", "sare", "saare", "list", "top", "best", "sabse", "pass",
        "paas", "kam", "zyada", "zyaada", "acche", "acha", "budget", "under", "below",
        "iski", "iss", "uska", "uski", "unka", "isme", "usme", "yahan", "wahan", "data",
        "mile", "dikhao", "chahiye", "hai", "hain", "kya", "kitni", "kitna", "kaun"
    }

    candidates = []
    # e.g., "mumbai ke hotel", "london mein hotel", "mubai ka"
    for m in re.finditer(r"\b([a-z]{3,})\s+(?:ke|mein|me|ka|ki|m)\b", q):
        candidates.append(m.group(1))
    # e.g., "hotels in paris", "near tokyo"
    for m in re.finditer(r"\b(?:in|at|near)\s+([a-z]{3,})\b", q):
        candidates.append(m.group(1))

    for word in candidates:
        if word in ignore_words:
            continue
        if word not in full_text:
            return word
    return None

def format_hotels(docs, title: str):
    cards = [f"```text\n{d.page_content}\n```" for d in docs]
    return f"**{title} ({len(docs)} hotels mile):**\n\n" + "\n".join(cards)

# ------------------ Sidebar & Session Memory ------------------
with st.sidebar:
    st.header("📂 Upload Data")
    uploaded_file = st.file_uploader("Apni CSV file upload karo", type=["csv"])
    if st.button("🗑️ Clear Chat Memory"):
        st.session_state.messages = []
        st.session_state.last_docs = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "all_docs" not in st.session_state:
    st.session_state.all_docs = []
if "last_docs" not in st.session_state:
    st.session_state.last_docs = []

if uploaded_file is not None:
    file_id = f"{uploaded_file.name}_{uploaded_file.size}"
    if st.session_state.get("current_file") != file_id:
        with st.spinner("CSV index ho raha hai..."):
            df = pd.read_csv(uploaded_file)
            vs, all_docs = build_vectorstore(df, load_embeddings())
            st.session_state.vectorstore = vs
            st.session_state.all_docs = all_docs
            st.session_state.current_file = file_id
            st.session_state.df = df
            st.session_state.last_docs = []
            st.success(f"✅ {len(df)} hotels index ho gaye!")

    with st.expander("📊 Uploaded Data Preview"):
        st.dataframe(st.session_state.df.head(10), use_container_width=True)
else:
    st.info("👈 Shuru karne ke liye sidebar se apni CSV file upload karo.")
    st.stop()

# ------------------ Show Chat History ------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ------------------ Chat Input (CRAG + Dynamic Out-of-Data Check) ------------------
if query := st.chat_input("Example: 2000 se kam price wale / 4.3 ki rating wale top 3 / airport ke pass wale"):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("CRAG search chal raha hai..."):
            all_docs = st.session_state.all_docs
            q_lower = query.lower()
            top_n = extract_top_n(q_lower)
            max_price = extract_max_price(q_lower)
            target_rating = extract_target_rating(q_lower)

            # 1. Dynamic Missing Location/Word Check (No hardcoded city list!)
            missing_word = find_missing_location_in_csv(q_lower, all_docs)
            if missing_word:
                answer = f"❌ Uploaded CSV mein **{missing_word.title()}** ka data nahi hai."

            else:
                matched = all_docs
                applied_filters = []

                # 2. Exact Price Filter
                if max_price is not None:
                    matched = [
                        d for d in matched
                        if (p := extract_price(d.page_content)) is not None and p <= max_price
                    ]
                    applied_filters.append(f"₹{max_price:,} se kam")

                # 3. Exact Rating Filter (e.g. "5.0 ki rating wale" ya "4.4 ki rating wale")
                if target_rating is not None:
                    matched = [
                        d for d in matched
                        if extract_rating(d.page_content) >= target_rating
                    ]
                    applied_filters.append(f"{target_rating}+ Rating")

                # 4. If any numeric filter or top_n was asked
                if applied_filters or top_n is not None:
                    matched = dedupe_docs(matched)
                    if not matched:
                        answer = f"❌ Uploaded CSV mein **{' | '.join(applied_filters)}** ke hisaab se koi data nahi mila."
                    else:
                        if top_n is not None:
                            matched = sorted(matched, key=lambda d: extract_rating(d.page_content), reverse=True)[:top_n]
                            applied_filters.append(f"Top {top_n}")
                        st.session_state.last_docs = matched
                        answer = format_hotels(matched, " | ".join(applied_filters))

                # 5. Follow-up ya general question (with strict FAISS score check)
                else:
                    follow_up_words = ["iski", "iss ki", "uska", "uski", "rating", "location", "price", "distance"]
                    is_followup = any(w in q_lower for w in follow_up_words) and bool(st.session_state.last_docs)

                    results_with_score = st.session_state.vectorstore.similarity_search_with_score(query, k=4)
                    best_score = results_with_score[0][1] if results_with_score else 999
                    retrieved_docs = [doc for doc, _ in results_with_score]

                    if not is_followup and best_score > 1.25:
                        answer = "❌ Uploaded CSV mein is query se match karta hua koi data nahi hai."
                    else:
                        context_docs = dedupe_docs(
                            (st.session_state.last_docs[:2] + retrieved_docs[:2]) if is_followup else retrieved_docs[:4]
                        )
                        if not is_followup:
                            st.session_state.last_docs = context_docs

                        context = "\n\n".join(d.page_content for d in context_docs)
                        history_text = "\n".join(
                            [f"{m['role'].title()}: {m['content']}" for m in st.session_state.messages[-5:-1]]
                        )
                        llm = load_llm()
                        messages = [
                            {
                                "role": "system",
                                "content": (
                                    "You are a helpful hotel assistant. Answer ONLY using Hotels Data and Previous Conversation. "
                                    "If the requested data is not present, say 'Uploaded CSV mein iska data nahi hai.' "
                                    "Reply concisely in Hinglish."
                                ),
                            },
                            {
                                "role": "user",
                                "content": (
                                    f"Previous Conversation:\n{history_text}\n\n"
                                    f"Hotels Data:\n{context}\n\n"
                                    f"Question: {query}"
                                ),
                            },
                        ]
                        prompt = llm.tokenizer.apply_chat_template(
                            messages, tokenize=False, add_generation_prompt=True
                        )
                        answer = llm(prompt, return_full_text=False)[0]["generated_text"].strip()

            st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
