import os

"""
Configuration file for model names and settings
All models are loaded from Ollama container
"""

EMBEDDING_MODEL = "nomic-embed-text"
GENERATION_MODEL = "qwen3:0.6b"
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://ollama:11434")

# Agent configuration
AGENT_TEMPERATURE = 0.7
AGENT_MAX_TOKENS = 500

# Data directories configuration
DATA_DIR = os.getenv("DATA_DIR", "/app/data")

# Retrieval configuration
RETRIEVE_LIMIT = int(os.getenv("RETRIEVE_LIMIT", "3"))

# Document directories (inside DATA_DIR)
SOURCE_DOCS_DIR = os.path.join(DATA_DIR, "source_docs")
PROCESSED_DOCS_DIR = os.path.join(DATA_DIR, "processed_docs")
