import os
import streamlit as st
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Settings
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import shutil
import re

# 1. Page Configuration
st.set_page_config(page_title="EverySpec Knowledge Agent", page_icon="✈️", layout="centered")
st.title("✈️ EverySpec Cross-Standard Research Agent")
st.write("Specify a topic or standard code. The agent will discover, download, and synthesize information across multiple relevant handbooks simultaneously.")

# 2. Configure LlamaIndex Engines securely via Environment Secrets
if "GOOGLE_API_KEY" in os.environ:
    Settings.llm = GoogleGenAI(model="gemini-2.5-flash")
else:
    st.error("Please configure your GOOGLE_API_KEY in the Streamlit secrets.")
    st.stop()

Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

DOWNLOAD_DIR = "./data"

def discover_everyspec_urls(query):
    """Uses a lightweight DuckDuckGo HTML search request to find relevant EverySpec URLs without JavaScript bottlenecks."""
    search_query = f"site:everyspec.com {query}"
    url = "https://html.duckduckgo.com/html/"
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    }
    payload = {'q': search_query}
    
    detected_urls = []
    try:
        response = requests.post(url, data=payload, headers=headers)
        if response.status_code != 200:
            return detected_urls
            
        soup = BeautifulSoup(response.text, 'html.parser')
        # Scrape outbound result links from DuckDuckGo's static HTML view
        for link in soup.find_all('a', href=True):
            href = link['href']
            # Look for direct paths to specs or handbooks
            if "everyspec.com" in href and any(p in href.lower() for p in ["/mil-std/", "/mil-hdbk/", "/ms-specs/", "/mil-specs/"]):
                # Clean up nested tracking links if present
                clean_url = href.split("&rut=")[0] if "&rut=" in href else href
                if clean_url not in detected_urls:
                    detected_urls.append(clean_url)
    except Exception as e:
        st.warning(f"Discovery phase bypass: {e}")
        
    return detected_urls[:4]  # Gather up to 4 top relevant documents for cross-referencing

def download_pdf_from_page(page_url):
    """Scrapes a given EverySpec page and downloads the underlying PDF asset."""
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
    try:
        response = requests.get(page_url, headers=headers)
        if response.status_code != 200: return None
        soup = BeautifulSoup(response.text, 'html.parser')
        
        pdf_link = None
        for link in soup.find_all('a', href=True):
            href = link['href']
            if "download.php" in href or href.lower().endswith('.pdf'):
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

@st.cache_resource(show_spinner="Searching search indices, downloading related handbooks, and indexing vector space...")
def build_multi_document_agent(search_term):
    """Discovers multiple documents, downloads them into a single workspace, and chunks them into a unified vector model."""
    if os.path.exists(DOWNLOAD_DIR):
        shutil.rmtree(DOWNLOAD_DIR)
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    
    # Run the automated search discovery step
    target_urls = discover_everyspec_urls(search_term)
    if not target_urls:
        return None, []
        
    downloaded_files = []
    for url in target_urls:
        fname = download_pdf_from_page(url)
        if fname and fname not in downloaded_files:
            downloaded_files.append(fname)
            
    if not downloaded_files:
        return None, []
        
    # Ingest ALL downloaded documents into the exact same vector store index
    reader = SimpleDirectoryReader(input_dir=DOWNLOAD_DIR, required_exts=[".pdf"])
    all_documents = reader.load_data()
    
    index = VectorStoreIndex.from_documents(all_documents)
    # The context engine will now fetch matching chunks from ANY of the loaded documents
    chat_engine = index.as_chat_engine(chat_mode="condense_plus_context")
    
    return chat_engine, downloaded_files

# 3. User Input
user_input = st.text_input(
    "Enter a military standard code or engineering topic area:", 
    placeholder="e.g., MIL-M-8856, Flutter Testing, Store Aerodynamic Qualification"
)

if user_input:
    chat_engine, files_loaded = build_multi_document_agent(user_input)
    
    if chat_engine:
        st.success(f"🚀 Research Agent Active! Synthesizing across {len(files_loaded)} discovered document(s):")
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
                with st.spinner("Analyzing all combined handbooks..."):
                    response = chat_engine.chat(user_query)
                    st.write(str(response))
            st.session_state.messages.append({"role": "assistant", "content": str(response)})
    else:
        st.error(f"Could not discover or download any documentation matching '{user_input}'. Try modifying the standard or keyword designation.")