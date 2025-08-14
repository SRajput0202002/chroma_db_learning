import os
import chromadb
from sentence_transformers import SentenceTransformer
from PyPDF2 import PdfReader

# ------------------------------
# Step 1: Load embedding model
# ------------------------------
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# ------------------------------
# Step 2: Create Persistent Chroma Client
# ------------------------------
PERSIST_DIR = "./chroma_store"
client = chromadb.PersistentClient(path=PERSIST_DIR)

# ------------------------------
# Step 3: Create collection with cosine similarity
# ------------------------------
collection = client.get_or_create_collection(
    name="pdf_chunks",
    metadata={"hnsw:space": "cosine"}  # Set similarity metric
)

# ------------------------------
# Step 4: Load PDF and split into chunks
# ------------------------------
pdf_path = "./doc/ncert_chap_1.pdf"  # change to your PDF
reader = PdfReader(pdf_path)

text = ""
for page in reader.pages:
    text += page.extract_text() + "\n"

# Simple chunking (you can use LangChain's text splitter for better)
chunk_size = 300
chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

# ------------------------------
# Step 5: Embed and store in ChromaDB
# ------------------------------
for idx, chunk in enumerate(chunks):
    emb = embedding_model.encode(chunk).tolist()
    collection.add(
        ids=[str(idx)],
        documents=[chunk],
        embeddings=[emb]
    )

print(f"Inserted {len(chunks)} chunks into ChromaDB.")

# ------------------------------
# Step 6: Query runtime with parameters
# ------------------------------
query = input("Enter your query: ")
query_embedding = embedding_model.encode(query).tolist()

# Try different top_k values
top_k = 10
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=top_k
)

# ------------------------------
# Step 7: Optional — Filter by score threshold (simulate top_p)
# ------------------------------
# threshold = 0.75  # Adjust as needed
# filtered_results = []
# for doc, score in zip(results['documents'][0], results['distances'][0]):
#     similarity = 1 - score  # cosine distance → similarity
#     if similarity >= threshold:
#         filtered_results.append((doc, similarity))

# print("\nTop relevant chunks:")
# for doc, sim in filtered_results:
#     print(f"[Score: {sim:.2f}] {doc}\n")

print("\nRaw results:")
for doc, dist in zip(results['documents'][0], results['distances'][0]):
    similarity = 1 - dist
    print(f"[Sim: {similarity:.2f}] {doc[:300]}...\n")