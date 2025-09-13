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

index_name = "sn-mcp-tools-index"

if index_name not in [i["name"] for i in pc.list_indexes()]:
    pc.create_index(index_name, dimension=1024, metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

# Use embeddings that match your index dimensions (1024)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small", dimensions=1024)

def load_sn_mcp_tools():
    """Load and upload SN MCP tools documentation to Pinecone"""
    
    docs_folder = "/Users/soumaiti/Projects/self/streamnative-mcp-server/docs/tools"
    
    if not os.path.exists(docs_folder):
        logger.error(f"Documentation folder not found: {docs_folder}")
        return
    
    # Find all markdown files starting with 'pulsar_'
    pattern = os.path.join(docs_folder, "pulsar_*.md")
    md_files = glob.glob(pattern)
    
    if not md_files:
        logger.warning(f"No pulsar_*.md files found in {docs_folder}")
        return
    
    logger.info(f"Found {len(md_files)} pulsar tool documentation files")
    
    # Read and process documents
    documents = []
    for file_path in md_files:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                
            # Extract tool name from first line (#### tool_name)
            lines = content.split('\n')
            tool_name = None
            for line in lines:
                if line.strip().startswith('#### '):
                    tool_name = line.strip().replace('#### ', '')
                    break
            
            if not tool_name:
                logger.warning(f"Could not extract tool name from {file_path}")
                continue
            
            # Create document with metadata
            doc_metadata = {
                "source": file_path,
                "tool_name": tool_name,
                "type": "sn_mcp_tool"
            }
            
            documents.append({
                "content": content,
                "metadata": doc_metadata
            })
            
        except Exception as e:
            logger.error(f"Error reading file {file_path}: {e}")
    
    if not documents:
        logger.error("No documents loaded successfully")
        return
    
    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )
    
    texts = []
    metadatas = []
    
    for doc in documents:
        chunks = text_splitter.split_text(doc["content"])
        for i, chunk in enumerate(chunks):
            texts.append(chunk)
            chunk_metadata = doc["metadata"].copy()
            chunk_metadata["chunk_id"] = i
            metadatas.append(chunk_metadata)
    
    logger.info(f"Created {len(texts)} text chunks from {len(documents)} documents")
    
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
    load_sn_mcp_tools()
