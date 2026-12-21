import os
import json
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    PayloadSchemaType
)

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL")
groq_client = Groq(api_key=GROQ_API_KEY)
client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY
)

print("QDRANT Cloud Connected")

COLLECTION_NAME = "rag_eval"
EMBEDDING_SIZE = 384

if client.collection_exists(COLLECTION_NAME):
    print(f"Deleting existing collection: {COLLECTION_NAME}")
    client.delete_collection(COLLECTION_NAME)

client.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(
        size=EMBEDDING_SIZE,
        distance=Distance.COSINE
    )
)

print(f"Created Collection: {COLLECTION_NAME}")

client.create_payload_index(
    collection_name=COLLECTION_NAME,
    field_name="category",
    field_schema=PayloadSchemaType.KEYWORD
)

knowledge_path = Path(__file__).parent / "knowledge.json"
with open(
    "knowledge.json",
    "r",
    encoding="utf-8"
) as f:
    documents = json.load(f)

print(f"Loaded {len(documents)} knowledge documents")

print("Loading embedding model....")
model = SentenceTransformer("all-MiniLM-L6-v2")
print("Embedding Model ready!!")

texts=[document["text"] for document in documents]

embeddings = model.encode(texts)

print(f"Generated {len(embeddings)} embeddings")

print(f"Embedding size: {len(embeddings[0])}")

points = []

for i in range(len(documents)):
    point = PointStruct(
        id=i + 1,
        vector=embeddings[i].tolist(),
        payload=documents[i]
    )
    points.append(point)

client.upsert(
    collection_name=COLLECTION_NAME,
    points=points
)

print(f"uploaded {len(points)} documents to Qdrant!!")

def search(query, top_k=3):
    query_vector = model.encode(query).tolist()

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        with_payload=True
    ).points

    return results