import os
import shutil
from urllib.parse import urljoin
import requests
import streamlit as st
from bs4 import BeautifulSoup
from duckduckgo_search import DDGS
from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.google_genai import GoogleGenAI

# 1. Page Configuration
st.set_page_config(page_title="EverySpec Knowledge Agent", page_icon="✈️", layout="centered")
st.title("✈️ EverySpec Cross-Standard Research Agent")
st.write("Specify a topic, standard code, or direct EverySpec URL(s). The agent discovers, downloads, and synthesizes across multiple handbooks.")

# 2. Configure LlamaIndex Engines
if "GOOGLE_API_KEY" in os.environ:
    Settings.llm = GoogleGenAI(model="gemini-2.5-flash")
else:
    st.error("Please configure your GOOGLE_API_KEY in the Streamlit secrets.")
    st.stop()

Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

DOWNLOAD_DIR = "./data"

def discover_everyspec_urls(query):
    """Finds EverySpec document URLs via direct input or DuckDuckGo API."""
    # Allow comma-separated direct URLs as a reliable override
    if "everyspec.com" in query.lower() and "http" in query.lower():
        return [u.strip() for u in query.split(",") if "everyspec.com" in u.lower()]

    detected_urls = []
    search_query = f"site:everyspec.com {query}"
    
    try:
        results = DDGS().text(search_query, max_results=10)
        for r in results:
            href = r.get("href", "")
            if "everyspec.com" in href and any(
                p in href.lower() for p in ["/mil-std/", "/mil-hdbk/", "/ms-specs/", "/mil-specs/", "/dod/", "/nasa/"]
            ):
                if href not in detected_urls:
                    detected_urls.append(href)
    except Exception as e:
        st.warning(f"Search engine rate-limited or unavailable: {e}")

    return detected_urls[:4]

def download_pdf_from_page(page_url):
    """Scrapes an EverySpec landing page and downloads the PDF."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Referer": "https://everyspec.com/"
    }
    try:
        response = requests.get(page_url, headers=headers, timeout=15)
        if response.status_code != 200:
            return None

        soup = BeautifulSoup(response.text, "html.parser")
        pdf_link = None
        for link in soup.find_all("a", href=True):
            href = link["href"]
            if "download.php" in href or href.lower().endswith(".pdf"):
                pdf_link = urljoin(page_url, href)
                break

        if not pdf_link:
            return None

        filename = pdf_link.split("spec=")[-1] if "spec=" in pdf_link else pdf_link.split("/")[-1]
        if not filename.lower().endswith(".pdf"):
            filename += ".pdf"
        local_filepath = os.path.join(DOWNLOAD_DIR, filename)

        if not os.path.exists(local_filepath):
            file_response = requests.get(pdf_link, headers=headers, stream=True, timeout=30)
            if file_response.status_code == 200:
                with open(local_filepath, "wb") as f:
                    for chunk in file_response.iter_content(chunk_size=8192):
                        f.write(chunk)
        return filename if os.path.exists(local_filepath) else None
    except Exception:
        return None

@st.cache_resource(show_spinner="Discovering standards, downloading PDFs, and building vector index...")
def build_multi_document_agent(search_term):
    if os.path.exists(DOWNLOAD_DIR):
        shutil.rmtree(DOWNLOAD_DIR)
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)

    target_urls = discover_everyspec_urls(search_term)
    if not target_urls:
        return None, [], []

    downloaded_files = []
    for url in target_urls:
        fname = download_pdf_from_page(url)
        if fname and fname not in downloaded_files:
            downloaded_files.append(fname)

    if not downloaded_files:
        return None, [], target_urls

    reader = SimpleDirectoryReader(input_dir=DOWNLOAD_DIR, required_exts=[".pdf"])
    all_documents = reader.load_data()

    index = VectorStoreIndex.from_documents(all_documents)
    chat_engine = index.as_chat_engine(chat_mode="condense_plus_context")

    return chat_engine, downloaded_files, target_urls

# 3. User Input
user_input = st.text_input(
    "Enter a standard code, engineering topic, or comma-separated EverySpec URLs:",
    placeholder="e.g., MIL-M-8856, structural integrity, or https://everyspec.com/..."
)

if user_input:
    chat_engine, files_loaded, found_urls = build_multi_document_agent(user_input)

    if chat_engine:
        st.success(f"Research Agent Active! Synthesizing across {len(files_loaded)} document(s):")
        for f in files_loaded:
            st.markdown(f"📄 **`{f}`**")
        st.divider()

        if "messages" not in st.session_state:
            st.session_state.messages = []

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.write(message["content"])

        if user_query := st.chat_input("Ask a cross-document analysis question..."):
            with st.chat_message("user"):
                st.write(user_query)
            st.session_state.messages.append({"role": "user", "content": user_query})

            with st.chat_message("assistant"):
                with st.spinner("Analyzing combined handbooks..."):
                    response = chat_engine.chat(user_query)
                    st.write(str(response))
            st.session_state.messages.append({"role": "assistant", "content": str(response)})
    else:
        if found_urls:
            st.warning(f"Found pages ({', '.join(found_urls)}), but EverySpec blocked the automated PDF download.")
        else:
            st.error(f"No matching EverySpec pages returned for '{user_input}'. If cloud search is rate-limited, paste 1–4 comma-separated EverySpec page URLs directly above.")
