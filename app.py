import os
import streamlit as st
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Settings
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# 1. Page Configuration & Title
st.set_page_config(page_title="EverySpec AI Agent", page_icon="✈️", layout="centered")
st.title("✈️ EverySpec Engineering Document Agent")
st.write("Automatically downloads handbooks from EverySpec and answers complex engineering questions.")

# 2. Securely get the API Key from Deployment Environment
if "GOOGLE_API_KEY" in os.environ:
    Settings.llm = GoogleGenAI(model="gemini-2.5-flash")
else:
    st.error("Please configure your GOOGLE_API_KEY in the environment secrets.")
    st.stop()

Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

# 3. Cache the processing step so the app doesn't re-download on every click
@st.cache_resource(show_spinner="Downloading and indexing document from EverySpec...")
def initialize_agent(page_url):
    download_dir = "./data"
    os.makedirs(download_dir, exist_ok=True)
    headers = {'User-Agent': 'Mozilla/5.0'}
    
    try:
        response = requests.get(page_url, headers=headers)
        soup = BeautifulSoup(response.text, 'html.parser')
        
        pdf_link = None
        for link in soup.find_all('a', href=True):
            href = link['href']
            if "download.php" in href or href.endswith('.pdf'):
                pdf_link = urljoin(page_url, href)
                break
                
        if not pdf_link:
            return None
            
        filename = pdf_link.split("spec=")[-1] if "spec=" in pdf_link else pdf_link.split("/")[-1]
        if not filename.endswith(".pdf"): filename += ".pdf"
        local_filepath = os.path.join(download_dir, filename)
        
        if not os.path.exists(local_filepath):
            file_response = requests.get(pdf_link, headers=headers, stream=True)
            if file_response.status_code == 200:
                with open(local_filepath, 'wb') as f:
                    for chunk in file_response.iter_content(chunk_size=8192):
                        f.write(chunk)
                        
        reader = SimpleDirectoryReader(input_dir=download_dir, required_exts=[".pdf"])
        pdf_documents = reader.load_data()
        index = VectorStoreIndex.from_documents(pdf_documents)
        return index.as_chat_engine(chat_mode="condense_plus_context")
    except Exception as e:
        st.error(f"Error during initialization: {e}")
        return None

# 4. User Input for the Document Target URL
target_page = st.text_input(
    "EverySpec Document Page URL:", 
    value="https://everyspec.com/MIL-HDBK/MIL-HDBK-1500-1799/MIL_HDBK_1763_1775/"
)

if target_page:
    chat_engine = initialize_agent(target_page)
    
    if chat_engine:
        st.success("AI Agent is ready to consult on this document!")
        
        # Initialize rolling conversation history
        if "messages" not in st.session_state:
            st.session_state.messages = []

        # Display older messages on screen refresh
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.write(message["content"])

        # Handle New User Prompt
        if user_query := st.chat_input("Ask a question about this handbook..."):
            with st.chat_message("user"):
                st.write(user_query)
            st.session_state.messages.append({"role": "user", "content": user_query})

            # Generate Agent Response
            with st.chat_message("assistant"):
                with st.spinner("Analyzing document references..."):
                    response = chat_engine.chat(user_query)
                    st.write(str(response))
            st.session_state.messages.append({"role": "assistant", "content": str(response)})
    else:
        st.error("Could not load or parse the PDF document from the provided link.")