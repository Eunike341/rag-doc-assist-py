import os
import warnings
from dotenv import load_dotenv

# 1. Load your API key from the .env file silently
load_dotenv()

warnings.filterwarnings("ignore", category=DeprecationWarning) 

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain,
)
from langchain_classic.chains import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate


# --- Step 2: Load the Document ---
print("Loading document...")
loader = PyPDFLoader("Special mathematic rules.pdf")
raw_documents = loader.load()
print(f"Successfully loaded {len(raw_documents)} raw page(s).")


# --- Step 3: Chunk the Text ---
print("\nChunking text...")

# 1. Initialize the splitter with your parameters
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,      # The maximum number of characters per chunk
    chunk_overlap=20,    # The number of characters to repeat from the previous chunk
    length_function=len,  # Use standard Python string length calculation
)

# 2. Pass your loaded raw documents into the splitter
# This handles extracting the 'page_content' from every single page automatically
chunked_documents = text_splitter.split_documents(raw_documents)

# 3. Print out the results to inspect your chunks
print(f"Created {len(chunked_documents)} smaller text chunks.")

# Let's inspect the first couple of chunks to see how they look
for i, chunk in enumerate(chunked_documents[:2]):
    print(f"\n--- CHUNK {i+1} ---")
    print(f"Character Count: {len(chunk.page_content)}")
    print(f"Metadata: {chunk.metadata}")
    print("Content Preview:")
    print(chunk.page_content[:100]) # Show just the first 100 characters
    print("----------------")


# --- Step 4: Initialize the Gemini Embedding Model ---
print("\nInitializing Gemini Embedding Model...")
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")

# --- Step 5: Populate the Vector Database ---
print("Creating Chroma vector database and embedding chunks (this might take a moment)...")

# This automatically embeds your text and saves it locally
vector_store = Chroma.from_documents(
    documents=chunked_documents,
    embedding=embeddings,
    persist_directory="./chroma_db" # This creates a folder to store the data!
)

print("Success! Your documents are now embedded and saved.")

# --- Phase 3 & 4: Retrieval, Generation, and Citations ---
print("\nSetting up the Retriever and LLM...")

# Step 6: Set Up the Retriever
# Tell the database to fetch the top 3 most relevant chunks based on the math
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

# Step 7: Engineer the RAG Prompt
# This strict prompt forces the AI to only use your document
system_prompt = (
    "You are a helpful assistant. Use the following pieces of retrieved context to answer the question. "
    "If you don't know the answer, just say that you don't know. Do not make up information."
    "\n\n"
    "Context: {context}"
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

# Initialize the main Gemini Chat model (the "brain")
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# Step 8: Connect the Chain
# This chains the LLM, the Prompt, and the Retrieved Context all together
question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)


# --- Execution ---
print("\n================ SYSTEM READY ================")

# Ask a question that is actually answered inside your PDF!
user_question = "4+2=?" 

print(f"\nUser Question: {user_question}")
print("Thinking...\n")

# Invoke the chain to get the answer
response = rag_chain.invoke({"input": user_question})

print("--- AI Answer ---")
print(response["answer"])

# Phase 4: Cite the Sources
# The chain automatically returns the chunks it used under the "context" key
print("\n--- Sources Used ---")
for i, doc in enumerate(response["context"]):
    # Add 1 to the page number because LangChain starts counting at 0
    page_num = doc.metadata.get('page', 'Unknown') + 1 
    source_file = doc.metadata.get('source', 'Unknown')
    
    print(f"Citation {i+1}: {source_file} (Page {page_num})")

print("\n==============================================")