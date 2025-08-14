from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

# 1. Create embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# 2. Sample documents
docs = [
    Document(page_content="Apple is a technology company based in Cupertino."),
    Document(page_content="Bananas are a great source of potassium."),
    Document(page_content="Apple makes iPhones and MacBooks."),
    Document(page_content="The Eiffel Tower is located in Paris."),
    Document(page_content="Apple is also the name of a popular fruit."),
    Document(page_content="Paris is the capital of France."),
    Document(page_content="Apple is a red color fruit."),
    Document(page_content="Bananas are a great source of potassium."),
    Document(page_content="Apple is rich in iron."),
    Document(page_content="The Eiffel Tower is very tall"),
    Document(page_content="Apple is very sweet in taste."),
    Document(page_content="Paris is very popular because of eiffel tower"),
]

# 3. Create Chroma VectorDB
vectordb = Chroma.from_documents(docs, embeddings, persist_directory="./chroma_mmr_demo")

# 4. Search with MMR enabled
query = input("enter you query :\n")
results = vectordb.max_marginal_relevance_search(
    query=query,
    k=5,      # total number of results to return
    fetch_k=8 # number of initial most relevant docs before MMR filtering
)

# 5. Show results
print("\n🔍 MMR Search Results:")
for idx, doc in enumerate(results, start=1):
    print(f"{idx}. {doc.page_content}")
