import os
import streamlit as st
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Settings
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import shutil

# 1. Page Configuration
st.set_page_config(page_title="EverySpec AI Agent", page_icon="✈️", layout="centered")
st.title("✈️ EverySpec Engineering Knowledge Agent")
st.write("""
This agent builds a specialized vector database and chat interface for any military specification or handbook.
""")

# User Guidance Box
st.info("""
💡 **How to use:** Because EverySpec protects its search bar behind a Google JavaScript script, searching by raw keywords directly inside the app can be unstable. 
For a **100% success rate**, simply search for your document on Google (e.g., *'MIL-M-8856B EverySpec'*), copy the page URL, and paste it below!
""")

# 2. Configure LlamaIndex Engines securely via Environment Secrets
if "GOOGLE_API_KEY" in os.environ:
    Settings.llm = GoogleGenAI(model="gemini-2.5-flash")
else:
    st.error("Please configure your GOOGLE_API_KEY in the Streamlit secrets.")
    st.stop()

Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

DOWNLOAD_DIR = "./data"

def download_pdf_from_page(page_url):
    """Scrapes an individual EverySpec page, extracts the PDF download link, and returns the downloaded file path."""
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
    try:
        response = requests.get(page_url, headers=headers)
        if response.status_code != 200:
            st.error(f"Could not connect to EverySpec page (Status code: {response.status_code})")
            return None
            
        soup = BeautifulSoup(response.text, 'html.parser')
        
        pdf_link = None
        for link in soup.find_all('a', href=True):
            href = link['href']
            # Target EverySpec's underlying download system
            if "download.php" in href or href.lower().endswith('.pdf'):
                pdf_link = urljoin(page_url, href)
                break
                
        if not pdf_link: 
            return None
        
        # Isolate clean filename from download query parameter strings
        filename = pdf_link.split("spec=")[-1] if "spec=" in pdf_link else pdf_link.split("/")[-1]
        if not filename.endswith(".pdf"): 
            filename += ".pdf"
        local_filepath = os.path.join(DOWNLOAD_DIR, filename)
        
        if not os.path.exists(local_filepath):
            file_response = requests.get(pdf_link, headers=headers, stream=True)
            if file_response.status_code == 200:
                with open(local_filepath, 'wb') as f:
                    for chunk in file_response.iter_content(chunk_size=8192):
                        f.write(chunk)
        return filename
    except Exception as e:
        st.error(f"Parsing error: {e}")
        return None

@st.cache_resource(show_spinner="Extracting PDF from EverySpec and generating structural vector indexes...")
def build_agent_from_url(page_url):
    """Cleans workspace, ingests the scraped PDF target, and configurations the chat loop."""
    if os.path.exists(DOWNLOAD_DIR):
        shutil.rmtree(DOWNLOAD_DIR)
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    
    filename = download_pdf_from_page(page_url)
    if not filename:
        return None, None
        
    reader = SimpleDirectoryReader(input_dir=DOWNLOAD_DIR, required_exts=[".pdf"])
    pdf_documents = reader.load_data()
    index = VectorStoreIndex.from_documents(pdf_documents)
    chat_engine = index.as_chat_engine(chat_mode="condense_plus_context")
    
    return chat_engine, filename

# 3. User Input
user_url = st.text_input(
    "Paste the EverySpec Document Page URL:", 
    placeholder="e.g., https://everyspec.com/MIL-SPECS/MIL-SPECS-MIL-M/MIL-M-8856B_21725/"
)

if user_url:
    if not (user_url.startswith("http://") or user_url.startswith("https://")):
        st.warning("Please enter a valid web link starting with http:// or https://")
    else:
        chat_engine, loaded_file = build_agent_from_url(user_url)
        
        if chat_engine:
            st.success(f"Successfully configured research engine! Loaded document:")
            st.markdown(f"📄 **`{loaded_file}`**")
            st.divider()
            
            # Setup chat state
            if "messages" not in st.session_state:
                st.session_state.messages = []

            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.write(message["content"])

            if user_query := st.chat_input("Ask a question about this loaded standard..."):
                with st.chat_message("user"):
                    st.write(user_query)
                st.session_state.messages.append({"role": "user", "content": user_query})

                with st.chat_message("assistant"):
                    with st.spinner("Analyzing data tables and requirements..."):
                        response = chat_engine.chat(user_query)
                        st.write(str(response))
                st.session_state.messages.append({"role": "assistant", "content": str(response)})
        else:
            st.error("Failed to extract a valid PDF download from that link. Double-check that it is an open-access EverySpec landing page.")