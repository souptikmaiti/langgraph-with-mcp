from pathlib import Path
from dotenv import load_dotenv
import chromadb
import chromadb.utils.embedding_functions as embedding_functions
import os

# Load .env from project root
env_path = Path(__file__).parent.parent / '.env'
load_dotenv(env_path)

# ChromaDB client with persistent storage
client = chromadb.PersistentClient(path="./chroma_db")

# OpenAI embedding function
openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key=os.getenv("OPENAI_API_KEY"),
    model_name="text-embedding-3-small",
    dimensions=1024
)

# Get or create collections
sn_collection = client.get_or_create_collection(
    name="sn_mcp_tools",
    embedding_function=openai_ef # type: ignore
)

stats_collection = client.get_or_create_collection(
    name="pulsar_stats", 
    embedding_function=openai_ef # type: ignore
)

async def retrieve_docs(query: str, k: int = 10) -> list:
    """Retrieve relevant Apache Pulsar help docs."""
    results = sn_collection.query(
        query_texts=[query],
        n_results=k
    )
    
    docs = []
    for i in range(len(results['documents'][0])): # type: ignore
        docs.append({
            "page_content": results['documents'][0][i], # type: ignore
            "metadata": results['metadatas'][0][i] # type: ignore
        })
    return docs

async def retrieve_stats_docs(query: str, k: int = 10) -> list:
    """Retrieve relevant Apache Pulsar stats docs."""
    results = stats_collection.query(
        query_texts=[query],
        n_results=k
    )
    
    docs = []
    for i in range(len(results['documents'][0])): # type: ignore
        docs.append({
            "page_content": results['documents'][0][i], # type: ignore
            "metadata": results['metadatas'][0][i] # type: ignore
        })
    return docs