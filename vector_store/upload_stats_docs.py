from pinecone import Pinecone, ServerlessSpec
from langchain_openai import OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_pinecone import PineconeVectorStore as PineconeVectorStore

import logging
import os
import glob

from dotenv import load_dotenv

load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

pinecone_key = os.getenv("PINECONE_API_KEY")
pc = Pinecone(api_key=pinecone_key)

index_name = "pulsar-stats-index"

if index_name not in [i["name"] for i in pc.list_indexes()]:
    pc.create_index(index_name, dimension=1024, metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

# Use embeddings that match your index dimensions (1024)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small", dimensions=1024)

def load_pulsar_stats_docs():
    """Load and upload Pulsar stats documentation to Pinecone"""
    
    doc_file = "/Users/soumaiti/Projects/self/pulsar-site/docs/administration-stats.md"
    
    if not os.path.exists(doc_file):
        logger.error(f"Documentation file not found: {doc_file}")
        return
    
    logger.info(f"Processing file: {doc_file}")
    
    # Read the document
    try:
        with open(doc_file, 'r', encoding='utf-8') as f:
            content = f.read()
            
        # Create document with metadata
        doc_metadata = {
            "source": doc_file,
            "type": "pulsar_stats_doc",
            "filename": "administration-stats.md"
        }
        
        logger.info(f"Loaded document with {len(content)} characters")
        
    except Exception as e:
        logger.error(f"Error reading file {doc_file}: {e}")
        return
    
    # Split document into chunks - very small chunks for table-structured content
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=40,
        separators=["\n\n", "\n", "|", " ", ""]
    )
    
    chunks = text_splitter.split_text(content)
    
    # Prepare texts and metadata
    texts = []
    metadatas = []
    
    for i, chunk in enumerate(chunks):
        texts.append(chunk)
        chunk_metadata = doc_metadata.copy()
        chunk_metadata["chunk_id"] = i # type: ignore
        metadatas.append(chunk_metadata)
    
    logger.info(f"Created {len(texts)} text chunks from document")
    
    # Upload to Pinecone
    try:
        vector_store = PineconeVectorStore(
            index_name=index_name,
            embedding=embeddings
        )
        
        vector_store.add_texts(texts=texts, metadatas=metadatas)
        logger.info(f"Successfully uploaded {len(texts)} chunks to Pinecone index '{index_name}'")
        
    except Exception as e:
        logger.error(f"Error uploading to Pinecone: {e}")
        raise

if __name__ == "__main__":
    load_pulsar_stats_docs()
