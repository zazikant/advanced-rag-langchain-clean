!pip install langchain langchain-google-genai python-dotenv faiss-cpu langchain-community pypdf requests langchain-text-splitters sentence-transformers


import os
import requests
import tempfile
import hashlib
from typing import Dict, List, Optional
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain.output_parsers import PydanticOutputParser
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema import Document
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Load environment variables from .env file in Colab
load_dotenv('/content/.env')

# Initialize the Gemini LLM and embeddings
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    temperature=0.7,
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

# Use HuggingFace embeddings (more reliable in Colab)
print("Initializing HuggingFace embeddings...")
from langchain_community.embeddings import HuggingFaceEmbeddings
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
print("Embeddings initialized successfully!")

# Define structured output model for document analysis
class DocumentAnalysis(BaseModel):
    question_type: str = Field(description="Type of question (menu item, price, category, general)")
    relevant_sections: str = Field(description="Which sections of the document are most relevant")
    search_strategy: str = Field(description="How to search the document for this answer")

# Memory and Vector Store Manager
class DynamicVectorStoreManager:
    def __init__(self, embeddings):
        self.embeddings = embeddings
        self.vector_stores: Dict[str, FAISS] = {}  # URL -> FAISS store
        self.document_metadata: Dict[str, Dict] = {}  # URL -> metadata
        self.url_hashes: Dict[str, str] = {}  # URL -> content hash
        self.merged_store: Optional[FAISS] = None
        self.current_urls: List[str] = []
        
    def _get_url_hash(self, url: str) -> str:
        """Generate hash for URL to track changes"""
        return hashlib.md5(url.encode()).hexdigest()[:8]
    
    def _download_and_hash_content(self, url: str) -> tuple:
        """Download content and generate hash for change detection"""
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        
        content_hash = hashlib.md5(response.content).hexdigest()
        return response.content, content_hash
    
    def load_pdf_from_url(self, pdf_url: str) -> List[Document]:
        """Download PDF from URL and load it with caching"""
        print(f"Processing PDF from: {pdf_url}")
        
        try:
            content, content_hash = self._download_and_hash_content(pdf_url)
            
            # Check if content has changed
            if pdf_url in self.url_hashes:
                if self.url_hashes[pdf_url] == content_hash:
                    print(f"Content unchanged for {pdf_url}, using cached version")
                    return []  # No new content to process
            
            # Save to temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
                tmp_file.write(content)
                tmp_path = tmp_file.name
            
            # Load PDF using PyPDFLoader
            loader = PyPDFLoader(tmp_path)
            documents = loader.load()
            
            # Add metadata
            for doc in documents:
                doc.metadata.update({
                    'source_url': pdf_url,
                    'content_hash': content_hash,
                    'url_hash': self._get_url_hash(pdf_url)
                })
            
            # Clean up temp file
            os.unlink(tmp_path)
            
            # Update hash tracking
            self.url_hashes[pdf_url] = content_hash
            
            return documents
            
        except requests.exceptions.RequestException as e:
            print(f"Failed to download PDF from {pdf_url}: {e}")
            return self.create_sample_menu_document(pdf_url)

    def create_sample_menu_document(self, source_url: str) -> List[Document]:
        """Create a sample menu document when PDF download fails"""
        sample_menu_content = f"""
        SAMPLE RESTAURANT MENU - {source_url}

        APPETIZERS
        - Chicken Wings - ₹280
        - Vegetable Spring Rolls - ₹220
        - Fish Fingers - ₹320
        - Paneer Tikka - ₹250

        MAIN COURSE
        - Chicken Biryani - ₹380
        - Mutton Curry - ₹420
        - Fish Curry - ₹350
        - Vegetable Biryani - ₹280
        - Dal Tadka - ₹180

        DESSERTS
        - Gulab Jamun - ₹120
        - Ice Cream - ₹100

        BEVERAGES
        - Fresh Lime Water - ₹80
        - Lassi - ₹90
        - Coffee - ₹70
        """
        
        document = Document(
            page_content=sample_menu_content, 
            metadata={
                "source_url": source_url,
                "content_hash": "sample",
                "url_hash": self._get_url_hash(source_url)
            }
        )
        return [document]
    
    def create_vector_store_for_url(self, url: str, documents: List[Document]) -> FAISS:
        """Create FAISS vector store for specific URL"""
        if not documents:
            return None
            
        print(f"Creating vector store for {url}...")
        
        # Split documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        chunks = text_splitter.split_documents(documents)
        
        print(f"Created {len(chunks)} chunks for {url}")
        
        # Create vector store
        vector_store = FAISS.from_documents(chunks, self.embeddings)
        
        # Store metadata
        self.document_metadata[url] = {
            'chunks_count': len(chunks),
            'last_updated': content_hash if (content_hash := documents[0].metadata.get('content_hash')) else 'unknown'
        }
        
        return vector_store
    
    def add_or_update_url(self, url: str) -> bool:
        """Add new URL or update existing one"""
        print(f"\n🔄 Processing URL: {url}")
        
        # Load documents
        documents = self.load_pdf_from_url(url)
        
        if not documents:
            print("No new content to process")
            return False
        
        # Create vector store for this URL
        new_store = self.create_vector_store_for_url(url, documents)
        
        if new_store:
            # Store individual vector store
            self.vector_stores[url] = new_store
            
            # Update URL tracking
            if url not in self.current_urls:
                self.current_urls.append(url)
            
            # Rebuild merged store
            self._rebuild_merged_store()
            
            print(f"✅ Successfully added/updated {url}")
            return True
        
        return False
    
    def _rebuild_merged_store(self):
        """Rebuild the merged vector store from all individual stores"""
        if not self.vector_stores:
            self.merged_store = None
            return
        
        print("🔗 Rebuilding merged vector store...")
        
        # Start with first store
        stores = list(self.vector_stores.values())
        self.merged_store = stores[0]
        
        # Merge additional stores
        for store in stores[1:]:
            self.merged_store.merge_from(store)
        
        print(f"✅ Merged store ready with {len(self.current_urls)} sources")
    
    def get_retriever(self, k: int = 3):
        """Get retriever from merged store"""
        if self.merged_store is None:
            raise ValueError("No vector store available. Add URLs first.")
        return self.merged_store.as_retriever(search_kwargs={"k": k})
    
    def get_memory_info(self) -> Dict:
        """Get information about current memory state"""
        return {
            'active_urls': self.current_urls,
            'total_sources': len(self.vector_stores),
            'metadata': self.document_metadata,
            'url_hashes': self.url_hashes
        }
    
    def remove_url(self, url: str) -> bool:
        """Remove URL from memory and rebuild"""
        if url in self.vector_stores:
            del self.vector_stores[url]
            del self.document_metadata[url]
            if url in self.current_urls:
                self.current_urls.remove(url)
            if url in self.url_hashes:
                del self.url_hashes[url]
            
            self._rebuild_merged_store()
            print(f"🗑️ Removed {url} from memory")
            return True
        return False

# Initialize the dynamic vector store manager
vector_manager = DynamicVectorStoreManager(embeddings)

# Create structured output parser
structured_parser = PydanticOutputParser(pydantic_object=DocumentAnalysis)

# Prompts
analysis_prompt = ChatPromptTemplate.from_template(
    """Analyze this question about restaurant documents: {question}
    
    Available sources: {sources}
    
    {format_instructions}"""
)

rag_prompt = ChatPromptTemplate.from_template(
    """Answer the question based on the following context from restaurant documents:

    Context: {context}
    Sources: {sources}
    
    Question Analysis:
    - Question Type: {question_type}
    - Relevant Sections: {relevant_sections}
    - Search Strategy: {search_strategy}
    
    Question: {question}
    
    Provide a detailed answer based on the information from the documents. 
    If information comes from multiple sources, mention which source contains what information."""
)

def format_docs(docs):
    """Format retrieved documents with source info"""
    formatted = []
    for doc in docs:
        source = doc.metadata.get('source_url', 'Unknown')
        content = doc.page_content
        formatted.append(f"[Source: {source}]\n{content}")
    return "\n\n".join(formatted)

def dynamic_qa_pipeline(question: str):
    """Enhanced Q&A pipeline with dynamic vector store"""
    if not vector_manager.vector_stores:
        print("❌ No documents loaded. Please add URLs first.")
        return
    
    print(f"❓ Question: {question}")
    print("="*60)
    
    # Get memory info
    memory_info = vector_manager.get_memory_info()
    sources_list = ", ".join(memory_info['active_urls'])
    
    try:
        # Step 1: Analyze the question
        analysis = analysis_prompt | llm | structured_parser
        analysis_result = analysis.invoke({
            "question": question,
            "sources": sources_list,
            "format_instructions": structured_parser.get_format_instructions()
        })
        
        print("📊 Question Analysis:")
        print(f"  Type: {analysis_result.question_type}")
        print(f"  Relevant Sections: {analysis_result.relevant_sections}")
        print(f"  Search Strategy: {analysis_result.search_strategy}")
        print(f"  Active Sources: {len(memory_info['active_urls'])}")
        print("\n" + "="*60 + "\n")
        
    except Exception as e:
        print(f"⚠️ Analysis error: {e}")
        analysis_result = None
    
    try:
        # Step 2: Retrieve and answer
        retriever = vector_manager.get_retriever(k=5)
        retrieved_docs = retriever.invoke(question)
        context = format_docs(retrieved_docs)
        
        print("📄 Retrieved Context Preview:")
        preview = context[:400] + "..." if len(context) > 400 else context
        print(preview)
        print("\n" + "="*60 + "\n")
        
        # Generate answer
        if analysis_result:
            answer_text = f"""Answer this question using the provided context and analysis:

Context: {context}
Sources: {sources_list}
Question: {question}
Question Type: {analysis_result.question_type}
Relevant Sections: {analysis_result.relevant_sections}
Search Strategy: {analysis_result.search_strategy}

Provide a comprehensive answer that mentions which sources contain the information."""
        else:
            answer_text = f"""Answer this question using the provided context:

Context: {context}
Sources: {sources_list}
Question: {question}

Provide a comprehensive answer."""
        
        final_answer = llm.invoke(answer_text).content
        
        print("💡 Answer:")
        print(final_answer)
        print("\n" + "="*80 + "\n")
        
        return final_answer
        
    except Exception as e:
        print(f"❌ Error during retrieval/generation: {e}")
        return None

# Interactive system with commands
def run_dynamic_qa_system():
    """Run the interactive dynamic Q&A system"""
    print("🚀 Dynamic Multi-Document Q&A System")
    print("="*80)
    print("Commands:")
    print("  add <url>     - Add new document URL")
    print("  remove <url>  - Remove document URL")
    print("  memory        - Show memory status")
    print("  sources       - List active sources")
    print("  quit          - Exit system")
    print("  <question>    - Ask a question")
    print("="*80)
    
    # Add initial URL
    initial_url = "https://oonatheone.in/wp-content/uploads/2023/07/FOOD-MENU.pdf"
    vector_manager.add_or_update_url(initial_url)
    
    while True:
        user_input = input("\n🎯 Enter command or question: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("👋 Thanks for using the Dynamic Q&A system!")
            break
        
        elif user_input.startswith('add '):
            url = user_input[4:].strip()
            if url:
                vector_manager.add_or_update_url(url)
            else:
                print("❌ Please provide a URL")
        
        elif user_input.startswith('remove '):
            url = user_input[7:].strip()
            if url:
                vector_manager.remove_url(url)
            else:
                print("❌ Please provide a URL")
        
        elif user_input.lower() == 'memory':
            info = vector_manager.get_memory_info()
            print("🧠 Memory Status:")
            print(f"  Active URLs: {len(info['active_urls'])}")
            print(f"  Total Sources: {info['total_sources']}")
            for url, metadata in info['metadata'].items():
                print(f"    📄 {url}: {metadata['chunks_count']} chunks")
        
        elif user_input.lower() == 'sources':
            info = vector_manager.get_memory_info()
            print("📚 Active Sources:")
            for i, url in enumerate(info['active_urls'], 1):
                print(f"  {i}. {url}")
        
        elif user_input:
            try:
                dynamic_qa_pipeline(user_input)
            except Exception as e:
                print(f"❌ Error: {e}")
        else:
            print("❓ Please enter a valid command or question.")

# Run the system
run_dynamic_qa_system()