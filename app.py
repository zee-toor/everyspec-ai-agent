import os
import streamlit as st
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, quote_plus
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Settings
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import shutil

# 1. Page Configuration
st.set_page_config(page_title="EverySpec Engineering Agent", page_icon="✈️", layout="centered")
st.title("✈️ EverySpec Dynamic Engineering Agent")
st.write("Enter a military standard (e.g., 'MIL-STD-1530', 'MIL-M-8856B') or a direct EverySpec page URL.")

# 2. Configure LlamaIndex Engines securely via Environment Secrets
if "GOOGLE_API_KEY" in os.environ:
    Settings.llm = GoogleGenAI(model="gemini-2.5-flash")
else:
    st.error("Please configure your GOOGLE_API_KEY in the Streamlit secrets.")
    st.stop()

Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

# Directory setup
DOWNLOAD_DIR = "./data"

def search_everyspec(query):
    """Searches EverySpec for the given query and returns a list of relevant document page URLs."""
    # If the user pasted a direct URL instead of a search term, return it immediately
    if query.startswith("http://") or query.startswith("https://"):
        return [query]

    search_url = f"https://everyspec.com/search.php?q={quote_plus(query)}"
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
    
    pages = []
    try:
        response = requests.get(search_url, headers=headers)
        if response.status_code != 200: return pages
        
        soup = BeautifulSoup(response.text, 'html.parser')
        
        for link in soup.find_all('a', href=True):
            href = link['href']
            href_lower = href.lower()
            
            # Expanded structural filter to ensure mil-specs matching doesn't drop active files
            if any(path in href_lower for path in ["/mil-std/", "/mil-hdbk/", "/ms-specs/", "/mil-specs/"]):
                full_url = urljoin("https://everyspec.com", href)
                if full_url not in pages:
                    pages.append(full_url)
    except Exception as e:
        st.error(f"Search pipeline error: {e}")
    return pages[:3]

def download_pdf_from_page(page_url):
    """Scrapes an individual EverySpec page, extracts the PDF download link, and returns the downloaded file path."""
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
    try:
        response = requests.get(page_url, headers=headers)
        soup = BeautifulSoup(response.text, 'html.parser')
        
        pdf_link = None
        for link in soup.find_all('a', href=True):
            href = link['href']
            if "download.php" in href or href.endswith('.pdf'):
                pdf_link = urljoin(page_url, href)
                break
                
        if not pdf_link: return None
        
        filename = pdf_link.split("spec=")[-1] if "spec=" in pdf_link else pdf_link.split("/")[-1]
        if not filename.endswith(".pdf"): filename += ".pdf"
        local_filepath = os.path.join(DOWNLOAD_DIR, filename)
        
        if not os.path.exists(local_filepath):
            file_response = requests.get(pdf_link, headers=headers, stream=True)
            if file_response.status_code == 200:
                with open(local_filepath, 'wb') as f:
                    for chunk in file_response.iter_content(chunk_size=8192):
                        f.write(chunk)
        return filename
    except Exception:
        return None

@st.cache_resource(show_spinner="Searching EverySpec database, downloading handbooks, and optimizing vector indexes...")
def build_agent_for_topic(search_query):
    """Orchestrates search, bulk downloads, and indexing for an arbitrary topic string."""
    if os.path.exists(DOWNLOAD_DIR):
        shutil.rmtree(DOWNLOAD_DIR)
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    
    document_urls = search_everyspec(search_query)
    if not document_urls:
        return None, []
        
    downloaded_files = []
    for url in document_urls:
        fname = download_pdf_from_page(url)
        if fname:
            downloaded_files.append(fname)
            
    if not downloaded_files:
        return None, []
        
    reader = SimpleDirectoryReader(input_dir=DOWNLOAD_DIR, required_exts=[".pdf"])
    pdf_documents = reader.load_data()
    index = VectorStoreIndex.from_documents(pdf_documents)
    chat_engine = index.as_chat_engine(chat_mode="condense_plus_context")
    
    return chat_engine, downloaded_files

# 3. User Input Section
user_target = st.text_input("What standard, topic, or EverySpec URL would you like to explore?", placeholder="e.g., MIL-M-8856B, Flutter Testing, or paste a direct link")

if user_target:
    chat_engine, files_found = build_agent_for_topic(user_target)
    
    if chat_engine:
        st.success(f"Successfully configured research engine! Loaded {len(files_found)} source standard(s):")
        for f in files_found:
            st.markdown(f"📄 **`{f}`**")
            
        st.divider()
        
        if "messages" not in st.session_state:
            st.session_state.messages = []

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.write(message["content"])

        if user_query := st.chat_input("Ask a question about these loaded handbooks..."):
            with st.chat_message("user"):
                st.write(user_query)
            st.session_state.messages.append({"role": "user", "content": user_query})

            with st.chat_message("assistant"):
                with st.spinner("Analyzing technical references..."):
                    response = chat_engine.chat(user_query)
                    st.write(str(response))
            st.session_state.messages.append({"role": "assistant", "content": str(response)})
    else:
        st.warning(f"Could not find any clear, open-access matching standards on EverySpec for '{user_target}'. Try refining your technical keyword or paste the direct page link.")