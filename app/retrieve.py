import os

import psycopg2
from app.options import EMBEDDING_MODEL, OLLAMA_HOST, RETRIEVE_LIMIT
from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.postgres import PGVectorStore

# Load .env from parent directory
load_dotenv(dotenv_path='.env')

# Database connection
host = 'postgres'
database = os.getenv("POSTGRES_DB")
user = os.getenv("POSTGRES_USER")
password = os.getenv("POSTGRES_PASSWORD")
table_name = os.getenv("POSTGRES_TABLE") or "rag_vectors"
port = 5432

conn = psycopg2.connect(database=database, user=user, password=password, host=host, port=port)

# Initialize Ollama embedding model
embed_model = OllamaEmbedding(
    model_name=EMBEDDING_MODEL,
    base_url=OLLAMA_HOST
)

# Create vector store
vector_store = PGVectorStore.from_params(
    database=database,
    host=host,
    password=password,
    port=port,
    user=user,
    table_name=table_name,
    embed_dim=768,
)

# Create index
index = VectorStoreIndex.from_vector_store(
    vector_store=vector_store,
    embed_model=embed_model
)
print (password)
# Create retriever
query_engine = index.as_retriever(similarity_top_k=RETRIEVE_LIMIT)

# Test retrieval
response = query_engine.retrieve("valkyria chronicles")
print (password,table_name,user,os.getenv("POSTGRES_TABLE"))
# Print results
for node in response:
    print(f"Text: {node.text[:100]}...")
    print(f"Score: {node.score}")
    print(f"Metadata: {node.metadata}")
    print("---")
