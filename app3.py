#Evalution LLM mode + meemory

%%writefile app.py
import re
import pandas as pd
import streamlit as st
from transformers import pipeline
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# ------------------ Page Config & Dark Theme ------------------
st.set_page_config(page_title="Hotel AI (CRAG + LLM Judge)", page_icon="🏨", layout="wide")
st.markdown("""
<style>
    .stApp { background-color: #0b0e14; color: #e2e8f0; }
    .stChatMessage { background-color: #151923; border: 1px solid #262c3d; border-radius: 12px; padding: 10px; }
    h1, h2, h3 { color: #a855f7 !important; }
    .stButton>button { background: linear-gradient(90deg, #7c3aed, #2563eb); color: white; border: none; border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

st.title("🏨 Hotel AI Assistant (CRAG + LLM Evaluator)")
st.caption("Exact location/price/rating filter + optional LLM-as-a-Judge evaluator + chat memory.")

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

def filter_by_exact_location(docs, query: str, df: pd.DataFrame):
    """CSV ke Location column ke unique values se exact match karta hai (e.g. Aerocity vs Mahipalpur)."""
    q = query.lower()
    loc_col = next((c for c in df.columns if "location" in c.lower()), None)
    if not loc_col:
        return docs, None

    for loc in df[loc_col].dropna().unique():
        loc_clean = str(loc).lower().replace("in ", "").strip()
        if loc_clean and re.search(rf"\b{re.escape(loc_clean)}\b", q):
            matched = [d for d in docs if loc_clean in d.page_content.lower()]
            return matched, loc_clean.title()
    return docs, None

def find_missing_location_in_csv(query: str, all_docs):
    """Bina hardcoded city list ke check karta hai ki user ki mangi hui city CSV mein hai ya nahi."""
    q = query.lower()
    full_text = " ".join(d.page_content.lower() for d in all_docs)
    ignore_words = {
        "hotel", "hotels", "price", "rating", "star", "wale", "wala", "btao", "batao",
        "muje", "mujhe", "sare", "saare", "list", "top", "best", "sabse", "pass",
        "paas", "kam", "zyada", "zyaada", "acche", "acha", "budget", "under", "below",
        "iski", "iss", "uska", "uski", "unka", "isme", "usme", "yahan", "wahan", "data",
        "mile", "dikhao", "chahiye", "hai", "hain", "kya", "kitni", "kitna", "kaun",
        "mojudh", "rare", "rice"
    }
    candidates = []
    for m in re.finditer(r"\b([a-z]{3,})\s+(?:ke|mein|me|ka|ki|m)\b", q):
        candidates.append(m.group(1))
    for m in re.finditer(r"\b(?:in|at|near)\s+([a-z]{3,})\b", q):
        candidates.append(m.group(1))
    for word in candidates:
        if word in ignore_words:
            continue
        if word not in full_text:
            return word
    return None

def llm_evaluate_doc(llm, query: str, doc_text: str) -> tuple[bool, str]:
    """LLM-as-a-Judge: strictly check karta hai ki hotel doc query ko satisfy karta hai ya nahi."""
    eval_messages = [
        {
            "role": "system",
            "content": (
                "You are a strict relevance judge. "
                "Decide if the Hotel Data directly matches the User Query (including city, location, price, and rating). "
                "Reply with ONLY one word: YES or NO."
            ),
        },
        {
            "role": "user",
            "content": f"User Query: {query}\n\nHotel Data:\n{doc_text}\n\nDoes this hotel match? (YES/NO):",
        },
    ]
    prompt = llm.tokenizer.apply_chat_template(
        eval_messages, tokenize=False, add_generation_prompt=True
    )
    verdict = llm(prompt, return_full_text=False, max_new_tokens=5)[0]["generated_text"].strip().upper()
    is_relevant = verdict.startswith("YES")
    return is_relevant, verdict

def format_hotels(docs, title: str):
    cards = [f"```text\n{d.page_content}\n```" for d in docs]
    return f"**{title} ({len(docs)} hotels mile):**\n\n" + "\n".join(cards)

# ------------------ Sidebar & Session Memory ------------------
with st.sidebar:
    st.header("📂 Upload Data")
    uploaded_file = st.file_uploader("Apni CSV file upload karo", type=["csv"])
    st.divider()
    use_llm_judge = st.toggle("🤖 Enable LLM Evaluator (LLM-as-a-Judge)", value=True)
    st.caption("ON: Qwen khud har retrieved hotel ko YES/NO judge karega.\nOFF: Sirf fast Python rule-based filter chalega.")
    st.divider()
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
        if msg.get("eval_logs"):
            with st.expander("🔍 Evaluator Log"):
                for log in msg["eval_logs"]:
                    st.write(log)

# ------------------ Chat Input ------------------
if query := st.chat_input("Example: Aerocity ke sare hotel btao / 2000 se kam price wale / Mumbai ke hotel"):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        eval_logs = []
        with st.spinner("Evaluating & searching..."):
            all_docs = st.session_state.all_docs
            q_lower = query.lower()
            top_n = extract_top_n(q_lower)
            max_price = extract_max_price(q_lower)
            target_rating = extract_target_rating(q_lower)

            # Step 1: Dynamic Missing Location/Word Check
            missing_word = find_missing_location_in_csv(q_lower, all_docs)
            if missing_word:
                answer = f"❌ Uploaded CSV mein **{missing_word.title()}** ka data nahi hai."
                eval_logs.append(f"Rule Check: '{missing_word}' CSV mein nahi mila -> Rejected.")

            else:
                matched = all_docs
                applied_filters = []

                # Step 1.5: Exact Location Filter (e.g. Aerocity -> sirf Aerocity, Mahipalpur nahi!)
                loc_matched, found_loc = filter_by_exact_location(matched, q_lower, st.session_state.df)
                if found_loc:
                    matched = loc_matched
                    applied_filters.append(f"Location: {found_loc}")

                # Step 2: Exact Numeric Filters (Price & Rating)
                if max_price is not None:
                    matched = [
                        d for d in matched
                        if (p := extract_price(d.page_content)) is not None and p <= max_price
                    ]
                    applied_filters.append(f"₹{max_price:,} se kam")

                if target_rating is not None:
                    matched = [
                        d for d in matched
                        if extract_rating(d.page_content) >= target_rating
                    ]
                    applied_filters.append(f"{target_rating}+ Rating")

                if applied_filters or top_n is not None:
                    matched = dedupe_docs(matched)
                    if not matched:
                        answer = f"❌ Uploaded CSV mein **{' | '.join(applied_filters)}** ke hisaab se koi data nahi mila."
                        eval_logs.append("Exact Filter: 0 matching hotels.")
                    else:
                        if top_n is not None:
                            matched = sorted(matched, key=lambda d: extract_rating(d.page_content), reverse=True)[:top_n]
                            applied_filters.append(f"Top {top_n}")
                        st.session_state.last_docs = matched
                        answer = format_hotels(matched, " | ".join(applied_filters))
                        eval_logs.append(f"Rule Check: {len(matched)} hotels passed exact filter.")

                # Step 3: Semantic Retrieval + Optional LLM-as-a-Judge Evaluator
                else:
                    follow_up_words = ["iski", "iss ki", "uska", "uski", "rating", "location", "price", "distance"]
                    is_followup = any(w in q_lower for w in follow_up_words) and bool(st.session_state.last_docs)

                    results_with_score = st.session_state.vectorstore.similarity_search_with_score(query, k=4)
                    best_score = results_with_score[0][1] if results_with_score else 999
                    retrieved_docs = [doc for doc, _ in results_with_score]

                    if not is_followup and best_score > 1.25:
                        answer = "❌ Uploaded CSV mein is query se match karta hua koi data nahi hai."
                        eval_logs.append(f"FAISS Score Check: best_score={best_score:.2f} > 1.25 -> Rejected.")
                    else:
                        candidate_docs = dedupe_docs(
                            (st.session_state.last_docs[:2] + retrieved_docs[:2]) if is_followup else retrieved_docs[:4]
                        )

                        # --- LLM-as-a-Judge Step ---
                        if use_llm_judge and not is_followup:
                            llm = load_llm()
                            judged_docs = []
                            for d in candidate_docs:
                                hotel_line = d.page_content.splitlines()[0]
                                ok, verdict = llm_evaluate_doc(llm, query, d.page_content)
                                eval_logs.append(f"LLM Judge [{verdict}] -> {hotel_line}")
                                if ok:
                                    judged_docs.append(d)
                            context_docs = judged_docs
                        else:
                            context_docs = candidate_docs
                            eval_logs.append("LLM Judge skipped (Follow-up or Toggle OFF).")

                        if not context_docs:
                            answer = "❌ **LLM Evaluator** ne saare retrieved hotels ko reject kar diya — is query se match karta hua exact data CSV mein nahi mila."
                        else:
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
            if eval_logs:
                with st.expander("🔍 Evaluator Log"):
                    for log in eval_logs:
                        st.write(log)
            st.session_state.messages.append({"role": "assistant", "content": answer, "eval_logs": eval_logs})
