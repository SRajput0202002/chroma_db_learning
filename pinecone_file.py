import os
import time
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone.vectorstores import PineconeVectorStore
from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

def main():
    load_dotenv()
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise ValueError("Set the PINECONE_API_KEY environment variable")
    
    # Initialize Pinecone client (no environment necessary)
    pc = Pinecone(api_key=api_key)

    index_name = "demo-index"
    existing = [i["name"] for i in pc.list_indexes()]
    if index_name not in existing:
        pc.create_index(
            name=index_name,
            dimension=384,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )
        # Wait until index is ready
        while not pc.describe_index(index_name).status["ready"]:
            time.sleep(1)

    idx = pc.Index(index_name)

    # Create embedding model (ensure langchain-huggingface is installed)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    vector_store = PineconeVectorStore(index=idx, embedding=embeddings)

    # Sample documents
    docs = [
        Document(page_content="LangChain simplifies LLM workflows.", metadata={"source": "demo"}),
        Document(page_content="Pinecone is a scalable vector database.", metadata={"source": "demo"}),
    ]

    # Chunk docs if needed
    splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=0)
    chunked = []
    for d in docs:
        chunked.extend(splitter.split_documents([d]))

    vector_store.add_documents(documents=chunked)

    # Debug: show index stats
    stats = pc.describe_index(index_name).stats
    print("Index stats:", stats)

    # Perform similarity search
    query = "Which tool helps with LLM-based workflows?"
    results = vector_store.similarity_search(query, k=1)

    print("Top results:")
    if not results:
        print("  No results found. Check if documents were added correctly.")
    for r in results:
        print("-", r.page_content)

if __name__ == "__main__":
    main()
