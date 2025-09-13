from pathlib import Path
from dotenv import load_dotenv
from pinecone import Pinecone
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
import os

# Load .env from project root
env_path = Path(__file__).parent.parent / '.env'
load_dotenv(env_path)

# Pinecone client
pinecone_key = os.getenv("PINECONE_API_KEY")
pc = Pinecone(api_key=pinecone_key)

# Docs index name
sn_index_name = "sn-mcp-tools-index"
stats_index_name = "pulsar-stats-index"

# Embeddings
embeddings = OpenAIEmbeddings(model="text-embedding-3-small", dimensions=1024)

# Docs vector store
vector_store_sn = PineconeVectorStore(pc.Index(sn_index_name), embeddings, text_key="text")
vector_store_stats = PineconeVectorStore(pc.Index(stats_index_name), embeddings, text_key="text")


async def retrieve_docs(query: str, k: int = 10) -> list:
    """Retrieve relevant Apache Pulsar help docs."""
    docs = vector_store_sn.similarity_search(query, k=k)
    return [{"page_content": doc.page_content, "metadata": doc.metadata} for doc in docs]

async def retrieve_stats_docs(query: str, k: int = 10) -> list:
    """Retrieve relevant Apache Pulsar stats docs."""
    docs = vector_store_stats.similarity_search(query, k=k)
    return [{"page_content": doc.page_content, "metadata": doc.metadata} for doc in docs]
