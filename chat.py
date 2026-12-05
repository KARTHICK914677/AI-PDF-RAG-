from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama


# STEP 1: Load environment variables
load_dotenv()


# STEP 2: Load the same embedding model
print("Loading HuggingFace embeddings...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)


# STEP 3: Connect to existing ChromaDB
print("Connecting to ChromaDB...")

vector_store = Chroma(
    persist_directory="./chroma_db",
    collection_name="pdf_knowledge",
    embedding_function=embeddings
)


# STEP 4: Create retriever
retriever = vector_store.as_retriever(
    search_kwargs={"k": 4}
)


# STEP 5: Load local LLM
print("Loading Ollama LLM...")

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)


# STEP 6: RAG function
def ask_question(question):

    print("\nSearching PDF documents...")

    # Retrieve relevant chunks
    retrieved_docs = retriever.invoke(question)

    if not retrieved_docs:
        print("No relevant information found.")
        return

    # Prepare context
    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    # Create prompt
    prompt = f"""
You are a helpful AI PDF assistant.

Answer the question using ONLY the context below.

If the answer is not available in the context,
say: "The answer is not available in the PDF."

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    # Generate answer
    response = llm.invoke(prompt)

    print("\nAI ANSWER:")
    print(response.content)

    # Display source pages
    print("\nSOURCE PAGES:")

    for doc in retrieved_docs:
        print(
            "Page:",
            doc.metadata.get("page", "Unknown")
        )


# STEP 7: Chat loop
print("\n================================")
print("AI PDF RAG CHATBOT")
print("================================")
print("Ask questions about your PDF.")
print("Type 'exit' to stop.")

while True:

    question = input("\nYou: ").strip()

    if question.lower() in ["exit", "quit"]:
        print("Chatbot stopped.")
        break

    if not question:
        print("Please enter a question.")
        continue

    ask_question(question)
