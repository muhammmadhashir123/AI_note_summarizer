import io
import re
import sqlite3
import hashlib
import secrets
import html

import streamlit as st
import fitz
import docx
from transformers import pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

DB_PATH = "users.db"
MODEL_NAME = "facebook/bart-large-cnn"

# ---------- Database and account functions ----------
def get_connection():
    return sqlite3.connect(DB_PATH)

def create_database():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS summaries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                document_name TEXT NOT NULL,
                original_text TEXT NOT NULL,
                summary_text TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
        """)

def hash_password(password, salt=None):
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt.encode("utf-8"), 310000
    ).hex()
    return salt + ":" + digest

def verify_password(password, stored):
    try:
        salt, old_digest = stored.split(":", 1)
        new_digest = hash_password(password, salt).split(":", 1)[1]
        return secrets.compare_digest(new_digest, old_digest)
    except (ValueError, AttributeError):
        return False

def register_user(username, password):
    try:
        with get_connection() as conn:
            conn.execute(
                "INSERT INTO users(username, password_hash) VALUES (?, ?)",
                (username, hash_password(password))
            )
        return True
    except sqlite3.IntegrityError:
        return False

def authenticate_user(username, password):
    with get_connection() as conn:
        row = conn.execute(
            "SELECT id, password_hash FROM users WHERE username = ?",
            (username,)
        ).fetchone()
    if row and verify_password(password, row[1]):
        return row[0]
    return None

def save_summary(user_id, document_name, original_text, summary_text):
    with get_connection() as conn:
        conn.execute(
            """INSERT INTO summaries
               (user_id, document_name, original_text, summary_text)
               VALUES (?, ?, ?, ?)""",
            (user_id, document_name, original_text, summary_text)
        )

def get_saved_summaries(user_id):
    with get_connection() as conn:
        return conn.execute(
            """SELECT id, document_name, summary_text, created_at
               FROM summaries WHERE user_id = ?
               ORDER BY id DESC""",
            (user_id,)
        ).fetchall()

# ---------- Document and NLP functions ----------
def extract_text(uploaded_file):
    name = uploaded_file.name.lower()
    data = uploaded_file.getvalue()

    if name.endswith(".pdf"):
        with fitz.open(stream=data, filetype="pdf") as pdf:
            text = "\n".join(page.get_text() for page in pdf)
    elif name.endswith(".docx"):
        document = docx.Document(io.BytesIO(data))
        text = "\n".join(p.text for p in document.paragraphs)
    elif name.endswith(".txt"):
        text = data.decode("utf-8-sig", errors="replace")
    else:
        raise ValueError("Unsupported file. Please use PDF, DOCX or TXT.")

    if not text.strip():
        raise ValueError(
            "No readable text was found. This may be an empty or scanned PDF."
        )
    return text

def clean_text(text):
    return re.sub(r"\s+", " ", text).strip()

def extract_key_points(text, number=5):
    sentences = [
        s.strip() for s in re.split(r"(?<=[.!?])\s+", text)
        if len(s.split()) > 5
    ]
    if not sentences:
        return []
    if len(sentences) <= number:
        return sentences
    try:
        matrix = TfidfVectorizer(stop_words="english").fit_transform(sentences)
        scores = matrix.sum(axis=1).A1
        indices = scores.argsort()[::-1][:number]
        return [sentences[i] for i in sorted(indices)]
    except ValueError:
        return sentences[:number]

def extract_keywords(text, number=10):
    try:
        vectorizer = TfidfVectorizer(stop_words="english", max_features=1000)
        matrix = vectorizer.fit_transform([text])
        words = vectorizer.get_feature_names_out()
        scores = matrix.toarray()[0]
        ranked = sorted(zip(words, scores), key=lambda item: item[1], reverse=True)
        return [word for word, score in ranked[:number]]
    except ValueError:
        return []

@st.cache_resource
def load_model():
    return pipeline("summarization", model=MODEL_NAME)

def make_summary(text, length):
    limits = {
        "Short": (60, 15),
        "Medium": (100, 30),
        "Long": (150, 50)
    }
    requested_max, requested_min = limits[length]
    model = load_model()
    token_ids = model.tokenizer.encode(text, add_special_tokens=False)
    chunks = [
        model.tokenizer.decode(token_ids[i:i + 800], skip_special_tokens=True)
        for i in range(0, len(token_ids), 800)
    ]
    summaries = []
    for chunk in chunks:
        input_len = len(model.tokenizer.encode(chunk, add_special_tokens=False))
        min_len = min(requested_min, max(5, input_len // 3))
        max_len = min(requested_max, max(min_len + 5, input_len - 1))
        result = model(
            chunk,
            max_length=max_len,
            min_length=min_len,
            do_sample=False,
            truncation=True
        )
        summaries.append(result[0]["summary_text"].strip())
    return " ".join(summaries)

def build_report(summary, points, keywords, summary_style="Paragraph"):
    """Create one text report used by all three download formats."""
    lines = [
        "AI NOTE SUMMARIZER — NOTES SUMMARY",
        "",
        "GENERATED SUMMARY:"
    ]

    if summary_style == "Bullet points":
        summary_sentences = [
            item.strip()
            for item in re.split(r"(?<=[.!?])\s+", summary)
            if item.strip()
        ]
        lines.extend([f"- {item}" for item in summary_sentences])
    else:
        lines.append(summary)

    lines.extend(["", "IMPORTANT KEY POINTS:"])
    lines.extend([f"{i}. {point}" for i, point in enumerate(points, 1)])
    lines.extend(["", "IMPORTANT KEYWORDS:"])
    lines.extend([f"- {word}" for word in keywords])
    return "\n".join(lines)


def export_docx(report):
    """Export headings, numbered points and bullets to a Word document."""
    document = docx.Document()
    document.add_heading("AI Note Summarizer — Notes Summary", 0)

    section_headings = {
        "GENERATED SUMMARY:",
        "IMPORTANT KEY POINTS:",
        "IMPORTANT KEYWORDS:"
    }

    for line in report.splitlines():
        if line in section_headings:
            document.add_heading(line.rstrip(":"), level=2)
        elif line.startswith("- "):
            document.add_paragraph(line[2:], style="List Bullet")
        elif re.match(r"^\d+\.\s", line):
            item = re.sub(r"^\d+\.\s", "", line)
            document.add_paragraph(item, style="List Number")
        elif line.strip() and not line.startswith("AI NOTE SUMMARIZER"):
            document.add_paragraph(line)

    output = io.BytesIO()
    document.save(output)
    return output.getvalue()


def export_pdf(report):
    """Export the report to PDF while preserving bullet and numbered lists."""
    output = io.BytesIO()
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("<b>AI Note Summarizer — Notes Summary</b>", styles["Title"]))
    story.append(Spacer(1, 12))

    section_headings = {
        "GENERATED SUMMARY:",
        "IMPORTANT KEY POINTS:",
        "IMPORTANT KEYWORDS:"
    }

    for line in report.splitlines():
        if line in section_headings:
            story.append(Paragraph(
                f"<b>{html.escape(line.rstrip(':'))}</b>",
                styles["Heading2"]
            ))
            story.append(Spacer(1, 6))
        elif line.startswith("- "):
            item = html.escape(line[2:])
            story.append(Paragraph(f"&bull; {item}", styles["BodyText"]))
            story.append(Spacer(1, 4))
        elif re.match(r"^\d+\.\s", line):
            item = re.sub(r"^\d+\.\s", "", line)
            story.append(Paragraph(f"&bull; {html.escape(item)}", styles["BodyText"]))
            story.append(Spacer(1, 4))
        elif line.strip() and not line.startswith("AI NOTE SUMMARIZER"):
            story.append(Paragraph(html.escape(line), styles["BodyText"]))
            story.append(Spacer(1, 6))

    SimpleDocTemplate(output).build(story)
    return output.getvalue()


# ---------- Streamlit interface ----------
st.set_page_config(page_title="AI Note Summarizer", page_icon="📝", layout="wide")
create_database()

try:
    with open("style.css", encoding="utf-8") as css_file:
        st.markdown(f"<style>{css_file.read()}</style>", unsafe_allow_html=True)
except FileNotFoundError:
    pass

if "user_id" not in st.session_state:
    st.session_state.user_id = None
if "username" not in st.session_state:
    st.session_state.username = None

if st.session_state.user_id is None:
    st.title("🔐 AI Note Summarizer")
    st.write("Create an account or log in to use your private notes workspace.")
    choice = st.radio("Choose an option", ["Login", "Sign up"], horizontal=True)
    username = st.text_input("Username").strip()
    password = st.text_input("Password", type="password")

    if choice == "Sign up":
        if st.button("Create account"):
            if not username or not password:
                st.warning("Enter both a username and password.")
            elif len(password) < 8:
                st.warning("Use a password with at least 8 characters.")
            elif register_user(username, password):
                st.success("Account created. Select Login to sign in.")
            else:
                st.error("That username is already registered.")
    else:
        if st.button("Login"):
            user_id = authenticate_user(username, password)
            if user_id is not None:
                st.session_state.user_id = user_id
                st.session_state.username = username
                st.rerun()
            else:
                st.error("Incorrect username or password.")
    st.stop()

with st.sidebar:
    st.write("Logged in as:", st.session_state.username)
    if st.button("Logout"):
        for key in ["user_id", "username", "summary", "points", "keywords",
                    "original_text", "document_name"]:
            st.session_state.pop(key, None)
        st.rerun()

st.title("✨ AI Note Summarizer")
st.caption("Upload your notes, generate a summary, and save your work.")
tab_create, tab_history = st.tabs(["Create summary", "My saved summaries"])

with tab_create:
    uploaded_file = st.file_uploader(
        "Upload PDF, Word or TXT file", type=["pdf", "docx", "txt"]
    )
    pasted_text = st.text_area(
        "Or paste your notes here", height=160,
        placeholder="Paste lecture notes here..."
    )

    if uploaded_file is not None:
        try:
            preview = extract_text(uploaded_file)
            with st.expander("Preview extracted document text"):
                st.text_area("Document preview", preview, height=220, disabled=True)
        except Exception as error:
            preview = ""
            st.error(str(error))
    else:
        preview = pasted_text

    col1, col2 = st.columns(2)
    with col1:
        summary_length = st.selectbox("Summary length", ["Short", "Medium", "Long"])
    with col2:
        summary_style = st.selectbox("Summary display style", ["Paragraph", "Bullet points"])

    if st.button("🚀 Generate summary", type="primary"):
        source_text = preview
        if not source_text or not source_text.strip():
            st.warning("Upload a readable document or paste your notes first.")
        else:
            try:
                cleaned = clean_text(source_text)
                with st.spinner("Loading AI model and preparing your summary..."):
                    summary = make_summary(cleaned, summary_length)
                    points = extract_key_points(cleaned)
                    keywords = extract_keywords(cleaned)
                st.session_state.summary = summary
                st.session_state.original_text = cleaned
                st.session_state.document_name = (
                    uploaded_file.name if uploaded_file is not None else "Pasted Notes"
                )
                st.session_state.points = points
                st.session_state.keywords = keywords
                st.session_state.summary_style = summary_style
                st.success("Summary generated successfully.")
            except Exception as error:
                st.error(f"Could not generate the summary: {error}")

    if "summary" in st.session_state:
        st.subheader("📝 Generated summary")
        if st.session_state.get("summary_style") == "Bullet points":
            for sentence in re.split(r"(?<=[.!?])\s+", st.session_state.summary):
                if sentence.strip():
                    st.markdown(f"- {sentence.strip()}")
        else:
            st.write(st.session_state.summary)

        st.subheader("💡 Important key points")
        for index, point in enumerate(st.session_state.points, 1):
            st.write(f"{index}. {point}")

        st.subheader("🔑 Important keywords")
        st.write(", ".join(st.session_state.keywords) or "No keywords found.")

        if st.button("💾 Save summary"):
            save_summary(
                st.session_state.user_id,
                st.session_state.document_name,
                st.session_state.original_text,
                st.session_state.summary
            )
            st.success("Saved to your account.")

        report = build_report(
            st.session_state.summary,
            st.session_state.points,
            st.session_state.keywords,
            st.session_state.get("summary_style", "Paragraph")
        )
        st.subheader("Download your summary")
        st.download_button(
            "Download TXT",
            report,
            "AI_Note_Summarizer_Summary.txt",
            "text/plain"
        )
        st.download_button(
            "Download DOCX", export_docx(report), "AI_Note_Summarizer_Summary.docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        )
        st.download_button(
            "Download PDF", export_pdf(report), "AI_Note_Summarizer_Summary.pdf",
            "application/pdf"
        )

with tab_history:
    st.subheader("Your saved summaries")
    saved = get_saved_summaries(st.session_state.user_id)
    if not saved:
        st.info("You have not saved any summaries yet.")
    else:
        for row in saved:
            with st.expander(f"{row[1]} — {row[3]}"):
                st.write(row[2])
