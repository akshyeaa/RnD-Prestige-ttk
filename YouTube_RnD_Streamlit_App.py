import os
import streamlit as st
from dotenv import load_dotenv
from datetime import datetime
from io import BytesIO

from googleapiclient.discovery import build
from youtube_transcript_api import YouTubeTranscriptApi

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

from reportlab.platypus import SimpleDocTemplate, Paragraph
from reportlab.lib.styles import getSampleStyleSheet

# ================= ENV =================
load_dotenv()
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="Product R&D Intelligence",
    page_icon="🔧",
    layout="wide"
)

# ================= HEADER =================
st.markdown("""
<style>
.main-title {font-size:34px;font-weight:700;margin-bottom:0px;}
.subtitle {color:#666;margin-top:0px;margin-bottom:20px;}
.smallbox {border:1px solid #ddd; border-radius:8px; padding:10px; margin-bottom:6px; background:#fafafa; font-size:14px;}
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='main-title'>🔧 Product R&D Intelligence System</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>AI system to convert YouTube customer feedback into actionable R&D insights</div>", unsafe_allow_html=True)

# ================= INPUT =================
with st.container():
    col1, col2 = st.columns([3,1])
    with col1:
        product_name = st.text_input("Enter product name", placeholder="Prestige Pressure Cooker, Wet Grinder, Mixer Grinder...")
    with col2:
        max_videos = st.slider("Videos to analyze", 3, 10, 5)

analyze_btn = st.button("🔍 Analyze Product", use_container_width=True)

# ================= FUNCTIONS =================
def search_youtube(product_name, api_key, max_results=15):
    youtube = build("youtube", "v3", developerKey=api_key)

    request = youtube.search().list(
        q=f"{product_name} review honest",
        part="snippet",
        type="video",
        maxResults=max_results,
        relevanceLanguage="en",
        videoDuration="medium"
    )

    response = request.execute()

    videos = []
    for item in response["items"]:
        videos.append({
            "video_id": item["id"]["videoId"],
            "title": item["snippet"]["title"],
            "channel": item["snippet"]["channelTitle"]
        })

    return videos


def get_comments(video_id, api_key, max_comments=200):
    youtube = build("youtube", "v3", developerKey=api_key)

    comments = []
    next_page = None

    while len(comments) < max_comments:
        request = youtube.commentThreads().list(
            part="snippet",
            videoId=video_id,
            maxResults=100,
            pageToken=next_page,
            textFormat="plainText"
        )

        response = request.execute()

        for item in response["items"]:
            text = item["snippet"]["topLevelComment"]["snippet"]["textDisplay"]
            comments.append(text)

        next_page = response.get("nextPageToken")
        if not next_page:
            break

    return comments


def get_transcript_if_available(video_id):
    try:
        api = YouTubeTranscriptApi()
        transcript = api.fetch(video_id)
        full_text = " ".join([t["text"] for t in transcript])

        if len(full_text.split()) > 100:
            return full_text
    except:
        return None


def collect_product_feedback(videos, api_key, max_videos=5):
    all_texts = []
    used_videos = []

    for video in videos[:max_videos]:
        vid = video["video_id"]

        transcript = get_transcript_if_available(vid)
        if transcript:
            all_texts.append(transcript)

        try:
            comments = get_comments(vid, api_key)

            for c in comments:
                if len(c.split()) > 10:
                    all_texts.append(c)

            used_videos.append(video)

        except:
            continue

    return all_texts, used_videos

# ================= PDF EXPORT =================
def generate_pdf(report_text, product_name):
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer)
    styles = getSampleStyleSheet()

    story = []
    for line in report_text.split("\n"):
        story.append(Paragraph(line, styles["BodyText"]))

    doc.build(story)
    buffer.seek(0)
    return buffer

# ================= ANALYSIS =================
if analyze_btn and product_name:

    with st.spinner("Searching videos and collecting feedback..."):
        videos = search_youtube(product_name, api_key=YOUTUBE_API_KEY)
        texts, used_videos = collect_product_feedback(videos, api_key=YOUTUBE_API_KEY, max_videos=max_videos)

    if len(texts) == 0:
        st.error("No usable comments found. Try a different product name.")
        st.stop()

    # ================= VECTOR DB =================
    with st.spinner("Building knowledge base..."):
        documents = [Document(page_content=t) for t in texts]

        splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
        chunks = splitter.split_documents(documents)

        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        db = FAISS.from_documents(chunks, embeddings)
        retriever = db.as_retriever(search_kwargs={"k": 10})

    # ================= LLM =================
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.2
    )

    # ================= PROMPT =================
    prompt = ChatPromptTemplate.from_template("""
You are an AI Product Reliability, Design & R&D Analyst.

Generate a formal Product Reliability & Improvement Report with an introduction section, detailed issue analysis, engineering actions and an R&D roadmap.

Context:
{context}

Follow this structure:

Product Reliability & Improvement Report
Product: <Product Name>
Date: <Today>

Introduction:
Explain the purpose of this report and how customer feedback was analyzed to guide R&D decisions.

Then provide:
1. Critical Issues
2. Medium Priority Issues
3. Low Priority Issues
4. Overall R&D Action Plan
5. Strategic Observations

For every issue include:
- Issue description
- Frequency
- Severity
- Consequence
- Root cause
- Engineering actions
- Testing plan
- Manufacturing actions

Generate a professional engineering document.
""")

    chain = (
        {"context": RunnableLambda(lambda x: retriever.invoke(x["question"]))}
        | prompt
        | llm
        | StrOutputParser()
    )

    # ================= RUN ANALYSIS =================
    with st.spinner("Generating R&D reliability report..."):
        result = chain.invoke({
            "question": f"Analyze product reliability issues and improvement opportunities for {product_name}"
        })

    # ================= DISPLAY REPORT =================
    st.subheader("Product Reliability & Improvement Report")

    header_text = f"Product Reliability & Improvement Report\nProduct: {product_name}\nDate: {datetime.now().strftime('%Y-%m-%d')}\n"
    full_report = header_text + "\n" + result

    st.markdown("---")
    st.markdown(full_report)

    # ================= PRINT / EXPORT =================
    pdf_buffer = generate_pdf(full_report, product_name)

    st.download_button(
        label="Download Report as PDF",
        data=pdf_buffer,
        file_name=f"{product_name}_R&D_Report.pdf",
        mime="application/pdf"
    )

    # ================= VIDEOS SECTION (SMALL, BELOW, NOT FOR PRINT) =================
    with st.expander("📺 Videos Analyzed (for reference only)"):
        for v in used_videos:
            st.markdown(f"<div class='smallbox'><b>{v['title']}</b><br/><i>{v['channel']}</i></div>", unsafe_allow_html=True)

    # ================= FOOTER =================
    st.markdown("---")
    st.caption("Built for R&D & Innovation teams | YouTube + Groq + LangChain | Export-ready reports")
