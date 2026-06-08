import streamlit as st
from hybrid_search import hybrid_search

# ==================================
# PAGE CONFIG
# ==================================
st.set_page_config(
    page_title="Chatbot Fiqih AI",
    page_icon="📚",
    layout="wide"
)

# ==================================
# CUSTOM CSS
# ==================================
st.markdown("""
<style>

.stApp{
    background: #0f172a;
}

.main-title{
    text-align:center;
    font-size:52px;
    font-weight:800;
    background: linear-gradient(
        90deg,
        #3b82f6,
        #06b6d4
    );
    -webkit-background-clip:text;
    -webkit-text-fill-color:transparent;
    margin-bottom:10px;
}

.sub-title{
    text-align:center;
    color:#94a3b8;
    font-size:18px;
    margin-bottom:30px;
}

.result-card{
    background:#1e293b;
    border:1px solid #334155;
    border-radius:20px;
    padding:24px;
    margin-top:15px;
    margin-bottom:20px;

    box-shadow:
    0 8px 20px rgba(0,0,0,0.25);
}

.question-badge{
    display:inline-block;
    background:#2563eb;
    color:white;
    padding:8px 15px;
    border-radius:10px;
    font-weight:600;
    margin-bottom:15px;
}

.question-text{
    font-size:18px;
    font-weight:600;
    color:white;
    margin-top:10px;
}

.answer-box{
    margin-top:15px;
    background:#0f172a;
    border-left:5px solid #10b981;
    padding:18px;
    border-radius:12px;
    color:#e2e8f0;
    line-height:1.8;
}

.reference-box{
    margin-top:15px;
    background:#111827;
    border-left:5px solid #f59e0b;
    padding:15px;
    border-radius:12px;
    color:#cbd5e1;
}

.stats-card{
    background:#1e293b;
    padding:15px;
    border-radius:15px;
    text-align:center;
    margin-bottom:10px;
}

.footer{
    text-align:center;
    color:#64748b;
    margin-top:50px;
    margin-bottom:20px;
}

</style>
""", unsafe_allow_html=True)

# ==================================
# HEADER
# ==================================
st.markdown(
    """
    <div class="main-title">
        📚 Chatbot Fiqih AI
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="sub-title">
        Sistem Tanya Jawab Fiqih Berbasis Hybrid TF-IDF + SBERT
    </div>
    """,
    unsafe_allow_html=True
)

# ==================================
# SIDEBAR
# ==================================
with st.sidebar:

    st.title("📖 Tentang")

    st.write("""
Chatbot ini membantu menjawab pertanyaan fiqih
berdasarkan basis pengetahuan yang berasal dari
kitab-kitab fiqih yang telah dikurasi.
""")

    st.markdown("---")


    st.markdown("""
<div class="stats-card">
<h3>⚙️ Metode</h3>
<p>Hybrid Retrieval</p>
<p>TF-IDF + SBERT</p>
</div>
""", unsafe_allow_html=True)

    st.markdown("---")

    if st.button("🗑 Hapus Riwayat Chat"):
        st.session_state.messages = []
        st.rerun()

# ==================================
# SESSION STATE
# ==================================
if "messages" not in st.session_state:
    st.session_state.messages = []

# ==================================
# TAMPILKAN HISTORY
# ==================================
for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):
        st.markdown(
            msg["content"],
            unsafe_allow_html=True
        )

# ==================================
# CHAT INPUT
# ==================================
prompt = st.chat_input(
    "Tanyakan sesuatu tentang fiqih..."
)

# ==================================
# PROCESS
# ==================================
if prompt:

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        with st.spinner(
            "🔍 Mencari jawaban dalam basis pengetahuan..."
        ):

            result = hybrid_search(prompt)

        if result["status"] == "not_found":

            bot_response = """
❌ Maaf, pertanyaan yang Anda masukkan tidak ditemukan dalam basis pengetahuan fiqih.
"""

            st.error(bot_response)

        else:

            st.success(
                f"Ditemukan {len(result['results'])} jawaban paling relevan"
            )

            bot_response = ""

            for i, item in enumerate(
                result["results"],
                start=1
            ):

                html = f"""
<div class="result-card">

<div class="question-badge">
📌 Pertanyaan Relevan {i}
</div>

<div class="question-text">
{item['matched_question']}
</div>

<div class="answer-box">
<b>✅ Jawaban</b><br><br>
{item['answer']}
</div>

<div class="reference-box">
<b>📚 Referensi</b><br><br>
{item['reference']}
</div>

</div>
"""

                st.markdown(
                    html,
                    unsafe_allow_html=True
                )

                bot_response += f"""
### 📌 Pertanyaan Relevan {i}

{item['matched_question']}

**Jawaban**

{item['answer']}

**Referensi**

{item['reference']}

---
"""

    st.session_state.messages.append({
        "role": "assistant",
        "content": bot_response
    })

# ==================================
# FOOTER
# ==================================
st.markdown(
    """
<div class="footer">
Chatbot Fiqih AI • Hybrid TF-IDF + SBERT
</div>
""",
    unsafe_allow_html=True
)