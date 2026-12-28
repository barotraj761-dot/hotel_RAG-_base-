!pip install -q gradio
import gradio as gr
import pandas as pd
import pymupdf
import requests

def run_rag(file, question):
    if file is None or not question.strip():
        return "File upload karo aur sawal likho."
    name = file.name.lower()
    docs = []
    if name.endswith(".pdf"):
        pdf = pymupdf.open(file.name)
        docs = [p.get_text() for p in pdf if p.get_text().strip()]
    elif name.endswith(".csv"):
        df = pd.read_csv(file.name)
        docs = ["\n".join(f"{c}: {v}" for c, v in row.items()) for _, row in df.iterrows()]
    elif name.endswith((".xlsx", ".xls")):
        df = pd.read_excel(file.name)
        docs = ["\n".join(f"{c}: {v}" for c, v in row.items()) for _, row in df.iterrows()]

    keywords = [w for w in question.lower().split() if len(w) > 2]
    scored = sorted(
        [(sum(1 for k in keywords if k in d.lower()), d) for d in docs],
        key=lambda x: x[0], reverse=True
    )
    context = "\n\n---\n\n".join(d for s, d in scored[:5] if s > 0)
    if not context:
        return "Is sawal se match karta hua data nahi mila."

    prompt = f"Answer ONLY using the data below:\n\n{context}\n\nQuestion: {question}\nAnswer:"
    res = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": "qwen3:0.6b", "prompt": prompt, "stream": False, "think": False},
        timeout=300
    )
    return res.json()["response"]

demo = gr.Interface(
    fn=run_rag,
    inputs=[gr.File(label="PDF / CSV / Excel upload"), gr.Textbox(label="Apna sawal likho")],
    outputs=gr.Textbox(label="Model Answer"),
    title="Qwen3 Local RAG Studio"
)
demo.launch(inline=True)
