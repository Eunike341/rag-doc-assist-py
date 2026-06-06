from dotenv import load_dotenv

load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma


# --- Load the Document ---
print("Loading document...")
loader = PyPDFLoader("Special mathematic rules.pdf")
raw_documents = loader.load()
print(f"Successfully loaded {len(raw_documents)} raw page(s).")


# --- Chunk the Text ---
print("\nChunking text...")

# Initialize the splitter with your parameters
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,      # The maximum number of characters per chunk
    chunk_overlap=20,    # The number of characters to repeat from the previous chunk
    length_function=len,  # Use standard Python string length calculation
)

# Pass your loaded raw documents into the splitter
# This handles extracting the 'page_content' from every single page automatically
chunked_documents = text_splitter.split_documents(raw_documents)

# Print out the results to inspect your chunks
print(f"Created {len(chunked_documents)} smaller text chunks.")

# Inspect the first couple of chunks to see how they look
for i, chunk in enumerate(chunked_documents[:2]):
    print(f"\n--- CHUNK {i+1} ---")
    print(f"Character Count: {len(chunk.page_content)}")
    print(f"Metadata: {chunk.metadata}")
    print("Content Preview:")
    print(chunk.page_content[:100]) # Show just the first 100 characters
    print("----------------")


# --- Initialize the Gemini Embedding Model ---
print("\nInitializing Gemini Embedding Model...")
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")

# --- Populate the Vector Database ---
print("Creating Chroma vector database and embedding chunks (this might take a moment)...")

# This automatically embeds your text and saves it locally
vector_store = Chroma.from_documents(
    documents=chunked_documents,
    embedding=embeddings,
    persist_directory="./chroma_db" # This creates a folder to store the data!
)

print("Success! Your documents are now embedded and saved.")