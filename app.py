import chromadb
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceBgeEmbeddings

client = chromadb.HttpClient(host="localhost", port=8000)

loader =  PyPDFLoader("doc/ncert_chap_1.pdf")
documents =  loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(documents)

embedding_function = HuggingFaceBgeEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectorstore = Chroma(
    client=client,
    collection_name="pdf_collection",
    embedding_function=embedding_function
)

if vectorstore._collection.count() == 0:
    vectorstore.add_documents(chunks)
    print(f"Added {len(chunks)} chunks to chroma collection")
else:
    print(f"collection already has {vectorstore._collection.count()} documents ")

while True:
    query = input(" Enter your query here (or exit to quit)")
    if query.lower() == "exit":
        break

    results = vectorstore.similarity_search(query, k=3)
    print("Rsults:\n")

    for i, res in enumerate(results, 1):
        print(f"{i}. {res.page_content[:200]}...")