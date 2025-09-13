import chromadb
import chromadb.utils.embedding_functions as embedding_functions
from langchain.text_splitter import RecursiveCharacterTextSplitter
import logging
import os
from dotenv import load_dotenv

load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ChromaDB client
client = chromadb.PersistentClient(path="./chroma_db")

# OpenAI embedding function
openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key=os.getenv("OPENAI_API_KEY"),
    model_name="text-embedding-3-small",
    dimensions=1024
)

def load_pulsar_stats_docs():
    """Load and upload Pulsar stats documentation to ChromaDB"""
    
    doc_file = "/Users/soumaiti/Projects/self/pulsar-site/docs/administration-stats.md"
    
    if not os.path.exists(doc_file):
        logger.error(f"Documentation file not found: {doc_file}")
        return
    
    # Delete and recreate collection
    try:
        client.delete_collection("pulsar_stats")
    except:
        pass
    
    collection = client.create_collection(
        name="pulsar_stats",
        embedding_function=openai_ef # type: ignore
    )
    
    # Process document (existing logic)
    with open(doc_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    doc_metadata = {
        "source": doc_file,
        "type": "pulsar_stats_doc",
        "filename": "administration-stats.md"
    }
    
    # Split document
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=40,
        separators=["\n\n", "\n", "|", " ", ""]
    )
    
    chunks = text_splitter.split_text(content)
    
    texts = []
    metadatas = []
    ids = []
    
    for i, chunk in enumerate(chunks):
        texts.append(chunk)
        chunk_metadata = doc_metadata.copy()
        chunk_metadata["chunk_id"] = i # type: ignore
        metadatas.append(chunk_metadata)
        ids.append(f"stats_chunk_{i}")
    
    # Add to ChromaDB
    collection.add(
        documents=texts,
        metadatas=metadatas,
        ids=ids
    )
    
    logger.info(f"Successfully uploaded {len(texts)} chunks to ChromaDB")


if __name__ == "__main__":
    load_pulsar_stats_docs()