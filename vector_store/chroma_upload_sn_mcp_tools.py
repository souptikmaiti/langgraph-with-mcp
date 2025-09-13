import chromadb
import chromadb.utils.embedding_functions as embedding_functions
from langchain.text_splitter import RecursiveCharacterTextSplitter
import logging
import os
import glob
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

def load_sn_mcp_tools():
    """Load and upload SN MCP tools documentation to ChromaDB"""
    
    docs_folder = "/Users/soumaiti/Projects/self/streamnative-mcp-server/docs/tools"
    
    if not os.path.exists(docs_folder):
        logger.error(f"Documentation folder not found: {docs_folder}")
        return
    
    # Delete and recreate collection
    try:
        client.delete_collection("sn_mcp_tools")
    except:
        pass
    
    collection = client.create_collection(
        name="sn_mcp_tools",
        embedding_function=openai_ef # type: ignore
    )
    
    # Process documents (existing logic)
    pattern = os.path.join(docs_folder, "pulsar_*.md")
    md_files = glob.glob(pattern)
    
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
    
    # Split documents
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )
    
    texts = []
    metadatas = []
    ids = []
    
    for doc in documents:
        chunks = text_splitter.split_text(doc["content"])
        for i, chunk in enumerate(chunks):
            texts.append(chunk)
            chunk_metadata = doc["metadata"].copy()
            chunk_metadata["chunk_id"] = i
            metadatas.append(chunk_metadata)
            ids.append(f"{doc['metadata']['tool_name']}_{i}")
    
    # Add to ChromaDB
    collection.add(
        documents=texts,
        metadatas=metadatas,
        ids=ids
    )
    
    logger.info(f"Successfully uploaded {len(texts)} chunks to ChromaDB")

if __name__ == "__main__":
    load_sn_mcp_tools()