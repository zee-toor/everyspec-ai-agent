import os
import re
import shutil
from urllib.parse import urljoin
import requests
import streamlit as st
from bs4 import BeautifulSoup
from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.google_genai import GoogleGenAI

# 1. Page Configuration
st.set_page_config(page_title="EverySpec Knowledge Agent", page_icon="✈️", layout="centered")
st.title("✈️ EverySpec Cross-Standard Research Agent")
st.write("Enter a military standard number (e.g., `8856`, `1530`, `1763`) or a topic keyword. The agent crawls EverySpec's index directly, downloads matching PDFs, and synthesizes across them.")

# 2. Configure LlamaIndex Engines
if "GOOGLE_API_KEY" in os.environ:
    Settings.llm = GoogleGenAI(model="gemini-2.5-flash")
else:
    st.error("Please configure your GOOGLE_API_KEY in Streamlit Secrets.")
    st.stop()

Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

DOWNLOAD_DIR = "./data"

def get_session():
    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/pdf,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    })
    return session

def crawl_everyspec_directly(query):
    """Finds matching EverySpec specification pages by crawling EverySpec's static directory tree directly."""
    if "everyspec.com" in query.lower() and "http" in query.lower():
        return [u.strip() for u in query.split(",") if "everyspec.com" in u.lower()]

    session = get_session()
    q_clean = query.strip().lower()
    # Extract tokens (e.g., 'mil-m-8856' -> ['mil', 'm', '8856'])
    tokens = [t for t in re.split(r"[\s\-_]+", q_clean) if len(t) >= 2]
    num_tokens = [t for t in tokens if any(c.isdigit() for c in t)]

    root_categories = [
        "https://everyspec.com/MIL-SPECS/",
        "https://everyspec.com/MIL-STD/",
        "https://everyspec.com/MIL-HDBK/",
        "https://everyspec.com/MS-Specs/",
    ]

    candidate_subpages = []
    matched_doc_pages = []

    # Step A: Check root category indexes and select relevant letter/number ranges
    for cat_url in root_categories:
        try:
            resp = session.get(cat_url, timeout=12)
            if resp.status_code != 200:
                continue
            soup = BeautifulSoup(resp.text, "html.parser")
            for a in soup.find_all("a", href=True):
                href = a["href"]
                text = (a.get_text() + " " + href).lower()
                full_url = urljoin(cat_url, href)

                if not full_url.startswith("https://everyspec.com/"):
                    continue

                # Direct document match on root page
                if any(t in text for t in (num_tokens or tokens)) and full_url.count("/") >= 5:
                    if full_url not in matched_doc_pages:
                        matched_doc_pages.append(full_url)
                # Subdirectory range page (e.g., MIL-SPECS-MIL-M/ or MIL-STD-1500-1799/)
                elif full_url.startswith(cat_url) and full_url != cat_url:
                    if full_url not in candidate_subpages:
                        candidate_subpages.append(full_url)
        except Exception:
            continue

    # Prioritize subdirectories whose URL matches letter or number prefix of query
    def subpage_priority(url):
        u_low = url.lower()
        score = 0
        for t in tokens:
            if t in u_low:
                score += 10
        # Match first letter after MIL- (e.g., 'm' in mil-m-8856 -> MIL-SPECS-MIL-M)
        m = re.search(r"mil-([a-z])-", q_clean)
        if m and f"mil-{m.group(1)}" in u_low:
            score += 8
        return score

    candidate_subpages.sort(key=subpage_priority, reverse=True)

    # Step B: Crawl top matching subdirectories for document pages
    for sub_url in candidate_subpages[:12]:
        if len(matched_doc_pages) >= 4:
            break
        try:
            resp = session.get(sub_url, timeout=12)
            if resp.status_code != 200:
                continue
            soup = BeautifulSoup(resp.text, "html.parser")
            for a in soup.find_all("a", href=True):
                href = a["href"]
                full_url = urljoin(sub_url, href)
                if not full_url.startswith(sub_url) or full_url == sub_url:
                    continue
                searchable = (a.get_text() + " " + href).lower()
                # Match all tokens for topic queries, or numeric code for standard queries
                if num_tokens:
                    is_match = all(nt in searchable for nt in num_tokens)
                else:
                    is_match = all(t in searchable for t in tokens)

                if is_match and full_url not in matched_doc_pages:
                    matched_doc_pages.append(full_url)
                    if len(matched_doc_pages) >= 4:
                        break
        except Exception:
            continue

    return matched_doc_pages[:4]

def download_pdf_from_page(page_url):
    """Visits landing page to set cookies, then downloads the PDF using Referer header."""
    session = get_session()
    try:
        resp = session.get(page_url, timeout=15)
        if resp.status_code != 200:
            return None, f"HTTP {resp.status_code}"

        soup = BeautifulSoup(resp.text, "html.parser")
        pdf_link = None
        for link in soup.find_all("a", href=True):
            href = link["href"]
            if "download.php" in href or href.lower().endswith(".pdf"):
                pdf_link = urljoin(page_url, href)
                break

        if not pdf_link:
            return None, "No PDF link on page"

        session.headers.update({"Referer": page_url})
        file_resp = session.get(pdf_link, stream=True, timeout=30)
        if file_resp.status_code != 200:
            return None, f"Download HTTP {file_resp.status_code}"

        filename = pdf_link.split("spec=")[-1] if "spec=" in pdf_link else pdf_link.split("/")[-1]
        filename = filename.split("&")[0]
        if not filename.lower().endswith(".pdf"):
            filename += ".pdf"

        local_filepath = os.path.join(DOWNLOAD_DIR, filename)
        with open(local_filepath, "wb") as f:
            for chunk in file_resp.iter_content(chunk_size=8192):
                f.write(chunk)

        if os.path.getsize(local_filepath) < 1024:
            os.remove(local_filepath)
            return None, "File empty or blocked"

        return filename, "OK"
    except Exception as e:
        return None, str(e)

@st.cache_resource(show_spinner="Crawling EverySpec directories, downloading PDFs, and building index...")
def build_multi_document_agent(search_term):
    if os.path.exists(DOWNLOAD_DIR):
        shutil.rmtree(DOWNLOAD_DIR)
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)

    target_urls = crawl_everyspec_directly(search_term)
    if not target_urls:
        return None, [], []

    downloaded_files = []
    diagnostics = []
    for url in target_urls:
        fname, status = download_pdf_from_page(url)
        diagnostics.append((url, status))
        if fname and fname not in downloaded_files:
            downloaded_files.append(fname)

    if not downloaded_files:
        return None, [], diagnostics

    reader = SimpleDirectoryReader(input_dir=DOWNLOAD_DIR, required_exts=[".pdf"])
    all_documents = reader.load_data()

    index = VectorStoreIndex.from_documents(all_documents)
    chat_engine = index.as_chat_engine(chat_mode="condense_plus_context")

    return chat_engine, downloaded_files, diagnostics

# 3. User Input
user_input = st.text_input(
    "Enter a standard number (e.g., MIL-M-8856, 1763) or topic:",
    placeholder="e.g., MIL-M-8856"
)

if user_input:
    chat_engine, files_loaded, diagnostics = build_multi_document_agent(user_input)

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
        st.error(f"Could not load documents for '{user_input}'.")
        if diagnostics:
            with st.expander("View Diagnostic Log"):
                for url, status in diagnostics:
                    st.write(f"- `{url}` → **{status}**")
