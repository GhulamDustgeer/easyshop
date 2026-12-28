import json
import os
import faiss
import streamlit as st
from groq import Groq
from sentence_transformers import SentenceTransformer

st.set_page_config(
    page_title="ShopEasy Support",
    page_icon="🛍️",
    layout="centered",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_NAME = "all-MiniLM-L6-v2"
GROQ_MODEL = "llama-3.1-8b-instant"
TOP_K = 4

SYSTEM_PROMPT = """You are the ShopEasy customer support assistant.
Answer ONLY using the provided policy context.
- If the answer is not clearly in the context, say: "I don't have that information in the ShopEasy support policies."
- Never guess, invent policies, or mention internal/staff-only procedures.
- Keep responses concise, friendly, and cite the source file name when helpful.
"""

SAMPLE_QUESTIONS = [
    "Can I get my money back?",
    "How many days do I have to return an item?",
    "Can I cancel an order after it has shipped?",
    "What happens if money is deducted but my order isn't confirmed?",
]


@st.cache_resource
def load_assets():
    index_path = os.path.join(BASE_DIR, "index.faiss")
    chunks_path = os.path.join(BASE_DIR, "chunks.json")
    index = faiss.read_index(index_path)
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    embedder = SentenceTransformer(MODEL_NAME)
    return index, chunks, embedder


def clean_chunk_text(text: str) -> str:
    return text.replace("\x7f", "- ").replace("", "- ").strip()


def retrieve_context(query: str, index, chunks, embedder, top_k: int = TOP_K):
    vec = embedder.encode([query], normalize_embeddings=True).astype("float32")
    scores, indices = index.search(vec, top_k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        item = chunks[idx]
        results.append({
            "source": item.get("source", "unknown"),
            "score": float(score),
            "text": clean_chunk_text(item.get("text", "")),
        })
    return results


def ask_groq(client: Groq, question: str, retrieved: list) -> str:
    parts = [
        f"[{r['source']} | Score: {r['score']:.3f}]\n{r['text']}"
        for r in retrieved
    ]
    context_block = "\n\n".join(parts)

    completion = client.chat.completions.create(
        model=GROQ_MODEL,
        temperature=0.1,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{context_block}\n\nQuestion: {question}",
            },
        ],
    )
    return completion.choices[0].message.content


# --- Session State ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

# --- Sidebar ---
with st.sidebar:
    st.header("🛍️ ShopEasy Help")
    st.write("Ask anything about delivery, returns, refunds, payments, order tracking, or warranty.")
    st.divider()
    st.subheader("Try a question")
    for q in SAMPLE_QUESTIONS:
        if st.button(q, use_container_width=True):
            st.session_state.pending_question = q
    st.divider()
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_question = None
        st.rerun()

# --- Main Header ---
st.title("ShopEasy Customer Support")
st.caption("Powered by ShopEasy policy documents • Read-only assistant")

api_key = os.getenv("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY", "")
if not api_key:
    st.error("Missing `GROQ_API_KEY`. Add it in Streamlit Community Cloud → Settings → Secrets.")
    st.stop()

index, chunks, embedder = load_assets()
client = Groq(api_key=api_key)

# --- Chat History ---
if not st.session_state.messages:
    st.info("Type a question below or pick one from the sidebar to get started.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources used"):
                for r in msg["sources"]:
                    st.markdown(f"**{r['source']}** (score: `{r['score']:.3f}`)")
                    st.caption(r["text"])

# --- Handle Input ---
typed_prompt = st.chat_input("Ask a question about your order or ShopEasy policies...")
active_prompt = typed_prompt or st.session_state.pending_question
st.session_state.pending_question = None

if active_prompt:
    st.session_state.messages.append({"role": "user", "content": active_prompt})
    with st.chat_message("user"):
        st.markdown(active_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching ShopEasy policies..."):
            retrieved = retrieve_context(active_prompt, index, chunks, embedder)
            answer = ask_groq(client, active_prompt, retrieved)

        st.markdown(answer)
        with st.expander("Sources used"):
            for r in retrieved:
                st.markdown(f"**{r['source']}** (score: `{r['score']:.3f}`)")
                st.caption(r["text"])

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": retrieved,
    })
