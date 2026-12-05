import os
import chromadb

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma


# STEP 1: PDF file location
PDF_PATH = "documents/sample.pdf"

if not os.path.exists(PDF_PATH):
    raise FileNotFoundError("PDF file not found!")

print("PDF found successfully!")


# STEP 2: Read PDF
print("Reading PDF...")

reader = PdfReader(PDF_PATH)

documents = []

for page_number, page in enumerate(reader.pages, start=1):

    text = page.extract_text() or ""

    if text.strip():

        document = Document(
            page_content=text,
            metadata={
                "source": PDF_PATH,
                "page": page_number
            }
        )

        documents.append(document)

if not documents:
    raise ValueError("No readable text found in PDF!")

print("Total pages with text:", len(documents))


# STEP 3: Create text chunks
print("Creating text chunks...")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150
)

chunks = text_splitter.split_documents(documents)

print("Total chunks created:", len(chunks))


# STEP 4: Load HuggingFace embedding model
print("Loading HuggingFace embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

print("HuggingFace model loaded successfully!")


# STEP 5: Connect to ChromaDB
print("Connecting to ChromaDB...")

client = chromadb.PersistentClient(
    path="./chroma_db"
)

# Delete old collection for fresh ingestion
try:
    client.delete_collection("pdf_knowledge")
    print("Old collection deleted.")
except Exception:
    pass


# STEP 6: Create vector store
vector_store = Chroma(
    client=client,
    collection_name="pdf_knowledge",
    embedding_function=embeddings
)


# STEP 7: Store documents
print("Creating embeddings and storing documents...")

vector_store.add_documents(chunks)


# STEP 8: Verify storage
collection = client.get_collection("pdf_knowledge")

print("\n================================")
print("PDF INGESTION COMPLETED!")
print("================================")
print("Total chunks stored:", collection.count())
print("Database location: ./chroma_db")
print("Embedding model: all-MiniLM-L6-v2")
