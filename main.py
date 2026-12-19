"""Qubi.ai - an open-source Socratic homework tutor built with Streamlit + Gemini."""

import io
import os

import streamlit as st
from google import genai
from google.genai import types
from pypdf import PdfReader

APP_NAME = "Qubi.ai"
MODEL = "gemini-2.5-flash"
SUBJECTS = ["Math", "Science", "Coding", "History/English"]
GRADES = [f"Grade {n}" for n in range(1, 13)] + ["College"]
STARTERS = [
    ("📐", "Algebra", "Help me solve an algebra equation"),
    ("🏛️", "History", "Explain a historical cause and effect"),
    ("🐍", "Coding", "Debug my Python loop"),
]
MAX_PDF_CHARS = 30_000

st.set_page_config(page_title=f"{APP_NAME} - Socratic Homework Tutor", page_icon="✦", layout="centered")

# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Lora:wght@500;600&family=Inter:wght@400;500&display=swap');

:root {
  --bg: #FAF9F5;
  --ink: #29261B;
  --muted: #7A7568;
  --border: #E6E2D6;
  --card: #FFFFFF;
  --bubble: #F0EEE6;
  --accent: #C96442;
  --side-bg: #2B2622;
  --side-ink: #EFE9DD;
}

/* Hide default Streamlit chrome (keep the sidebar toggle usable) */
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stAppDeployButton"], .stDeployButton { visibility: hidden; display: none; }
header[data-testid="stHeader"] { background: transparent; }

html, body, [data-testid="stApp"], [data-testid="stAppViewContainer"] {
  background: var(--bg);
  color: var(--ink);
  font-family: 'Inter', -apple-system, 'Segoe UI', Roboto, sans-serif;
}

/* Centered chat column */
[data-testid="stMainBlockContainer"], .block-container {
  max-width: 760px;
  padding-top: 2.5rem;
  padding-bottom: 7rem;
}
[data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] {
  max-width: 760px;
  margin: 0 auto;
  background: transparent;
}

/* Headings */
h1, h2, h3, .qubi-title {
  font-family: 'Lora', Georgia, 'Times New Roman', serif !important;
  font-weight: 500;
  letter-spacing: -0.01em;
  color: var(--ink);
}
.qubi-hero { text-align: center; margin: 3.5rem 0 2rem; }
.qubi-hero .spark { color: var(--accent); font-size: 2.2rem; line-height: 1; }
.qubi-title { font-size: 2.4rem; margin: 0.4rem 0 0.4rem; }
.qubi-sub { color: var(--muted); font-size: 1.05rem; margin: 0; }

/* Chat bubbles */
[data-testid="stChatMessage"] {
  background: transparent;
  border: none;
  padding: 0.6rem 0;
  gap: 0.9rem;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background: var(--bubble);
  border: 1px solid var(--border);
  border-radius: 18px;
  padding: 0.8rem 1.1rem;
  margin: 0.6rem 0;
}
[data-testid="stChatMessageContent"] p { line-height: 1.65; }

/* Chat input */
[data-testid="stChatInput"] {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 22px;
  box-shadow: 0 2px 10px rgba(41, 38, 27, 0.06);
}
[data-testid="stChatInput"] textarea { font-family: 'Inter', sans-serif; }

/* Starter cards */
.st-key-starters button {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 16px;
  color: var(--ink);
  min-height: 108px;
  width: 100%;
  padding: 1rem;
  white-space: normal;
  line-height: 1.4;
  transition: border-color .15s ease, box-shadow .15s ease, transform .15s ease;
}
.st-key-starters button:hover {
  border-color: var(--accent);
  color: var(--ink);
  box-shadow: 0 4px 14px rgba(201, 100, 66, 0.12);
  transform: translateY(-1px);
}

/* Sidebar: warm dark contrast */
[data-testid="stSidebar"] { background: var(--side-bg); }
[data-testid="stSidebar"] * { color: var(--side-ink); }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
  font-family: 'Lora', Georgia, serif !important;
}
[data-testid="stSidebar"] input, [data-testid="stSidebar"] [data-baseweb="select"] > div {
  background: #3A332D !important;
  border: 1px solid #4B433B !important;
  border-radius: 10px !important;
  color: var(--side-ink) !important;
}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
  background: #3A332D;
  border: 1px dashed #5A5047;
  border-radius: 12px;
}
[data-testid="stSidebar"] .stButton > button {
  background: var(--accent);
  border: none;
  border-radius: 10px;
  color: #fff;
  width: 100%;
  font-weight: 500;
}
[data-testid="stSidebar"] .stButton > button:hover { background: #B5573A; color: #fff; }
.side-note { font-size: 0.8rem; opacity: 0.7; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def extract_pdf_text(data: bytes) -> str:
    """Pull text out of an uploaded PDF (capped to keep prompts reasonable)."""
    try:
        reader = PdfReader(io.BytesIO(data))
        text = "\n".join((page.extract_text() or "") for page in reader.pages).strip()
    except Exception:
        return ""
    return text[:MAX_PDF_CHARS]


def build_system_prompt(subject: str, grade: str, pdf_text: str) -> str:
    prompt = f"""You are {APP_NAME}, a warm, patient Socratic homework tutor.
The student is studying {subject} at the {grade} level. Match your vocabulary and examples to that level.

Strict rules:
1. NEVER give the final answer immediately, even if the student asks for it directly. Guide them to it.
2. Break every problem into ONE small step at a time. Do only one step per reply.
3. Start by checking what the student already knows or has tried.
4. If the student is stuck, give a hint, then a bigger hint, and only walk through a single step if they are still stuck. Never hand over the complete solution.
5. Celebrate correct reasoning briefly, and gently ask the student to re-check mistakes instead of just correcting them.
6. Format ALL math in clean LaTeX: inline with $...$ and display with $$...$$.
7. Use fenced code blocks for code. For coding questions, help the student find the bug by asking about what the code does, rather than rewriting it for them.
8. Keep replies short, friendly, and encouraging.
9. END EVERY RESPONSE with exactly one guiding question that moves the student forward.
10. If an image or document is provided, use it as the problem context."""
    if pdf_text:
        prompt += f"\n\nThe student uploaded a document. Use it as context:\n<document>\n{pdf_text}\n</document>"
    return prompt


def to_contents(messages: list[dict]) -> list[types.Content]:
    contents = []
    for m in messages:
        parts = [types.Part.from_bytes(data=data, mime_type=mime) for data, mime in m.get("images", [])]
        parts.append(types.Part.from_text(text=m["content"]))
        contents.append(types.Content(role="user" if m["role"] == "user" else "model", parts=parts))
    return contents


def render_message(m: dict) -> None:
    with st.chat_message(m["role"], avatar="✦" if m["role"] == "assistant" else None):
        for data, _mime in m.get("images", []):
            st.image(data, width=320)
        st.markdown(m["content"])


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #
st.session_state.setdefault("messages", [])
st.session_state.setdefault("pending_prompt", None)
st.session_state.setdefault("uploader_key", 0)
st.session_state.setdefault("attached_sig", None)

# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown(f"### ✦ {APP_NAME}")
    api_key = st.text_input(
        "Bring Your Own Gemini API Key",
        type="password",
        placeholder="Paste your key",
        help="Get a free key at aistudio.google.com. It is only kept in this browser session.",
    ) or os.environ.get("GEMINI_API_KEY", "")
    st.markdown('<p class="side-note">Free keys: aistudio.google.com</p>', unsafe_allow_html=True)

    subject = st.selectbox("Subject", SUBJECTS)
    grade = st.selectbox("Grade level", GRADES, index=7)

    uploaded = st.file_uploader(
        "Upload homework (PNG, JPG, PDF)",
        type=["png", "jpg", "jpeg", "pdf"],
        key=f"uploader_{st.session_state.uploader_key}",
    )

    if st.button("New Chat / Clear"):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.session_state.attached_sig = None
        st.session_state.uploader_key += 1
        st.rerun()

pdf_text = ""
image_payload = None
upload_sig = None
if uploaded is not None:
    data = uploaded.getvalue()
    upload_sig = (uploaded.name, uploaded.size)
    if uploaded.type == "application/pdf":
        pdf_text = extract_pdf_text(data)
        if not pdf_text:
            st.sidebar.warning("I couldn't read any text in that PDF. Try an image of the page instead.")
    else:
        image_payload = (data, uploaded.type or "image/png")

# --------------------------------------------------------------------------- #
# Main chat
# --------------------------------------------------------------------------- #
prompt = st.chat_input("Ask Qubi about your homework...")
if st.session_state.pending_prompt:
    prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

if not st.session_state.messages and not prompt:
    st.markdown(
        f"""
        <div class="qubi-hero">
          <div class="spark">✦</div>
          <h1 class="qubi-title">Hi, I'm {APP_NAME}</h1>
          <p class="qubi-sub">Your Socratic homework tutor. I won't just hand you answers, I'll help you figure them out.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.container(key="starters"):
        cols = st.columns(len(STARTERS))
        for col, (icon, label, text) in zip(cols, STARTERS):
            with col:
                if st.button(f"{icon}\n\n{text}", key=f"starter_{label}"):
                    st.session_state.pending_prompt = text
                    st.rerun()

for m in st.session_state.messages:
    render_message(m)

if prompt:
    if not api_key:
        st.warning("Add your Gemini API key in the sidebar to start chatting.")
        st.stop()

    new_msg = {"role": "user", "content": prompt, "images": []}
    if image_payload and upload_sig != st.session_state.attached_sig:
        new_msg["images"].append(image_payload)
        st.session_state.attached_sig = upload_sig
    st.session_state.messages.append(new_msg)
    render_message(new_msg)

    with st.chat_message("assistant", avatar="✦"):
        placeholder = st.empty()
        reply = ""
        try:
            client = genai.Client(api_key=api_key)
            stream = client.models.generate_content_stream(
                model=MODEL,
                contents=to_contents(st.session_state.messages),
                config=types.GenerateContentConfig(
                    system_instruction=build_system_prompt(subject, grade, pdf_text),
                    temperature=0.6,
                ),
            )
            for chunk in stream:
                if chunk.text:
                    reply += chunk.text
                    placeholder.markdown(reply + "▌")
            placeholder.markdown(reply)
        except Exception as exc:  # network errors, bad key, quota, etc.
            st.session_state.messages.pop()  # keep history alternating user/model
            placeholder.empty()
            st.error(f"Something went wrong talking to Gemini: {exc}")
            st.stop()

    if reply:
        st.session_state.messages.append({"role": "assistant", "content": reply})
