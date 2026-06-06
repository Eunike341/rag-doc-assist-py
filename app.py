from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain,
)
from langchain_classic.chains import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate

# Load your API key from the .env file
load_dotenv()

print("Loading Database and AI Models...")
# Instantly load the existing database
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")
vector_store = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

# --- Retrieval, Generation, and Citations ---
print("\nSetting up the Retriever and LLM...")

# Set Up the Retriever
# Tell the database to fetch the top 3 most relevant chunks based on the math
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

# Initialize the main Gemini Chat model (the "brain")
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# Engineer the RAG Prompt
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



# Connect the Chain
# This chains the LLM, the Prompt, and the Retrieved Context all together
question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)


# --- INTERACTIVE CHAT LOOP ---
print("\n================ SYSTEM READY ================")
print("Type 'quit' or 'exit' to stop the chat.\n")

while True:
    user_question = input("You: ")
    
    if user_question.lower() in ['quit', 'exit']:
        print("Goodbye!")
        break
        
    print("\nAI is thinking...")
    
    # Generate the response
    response = rag_chain.invoke({"input": user_question})
    
    # Print the Answer
    print("\n--- AI Answer ---")
    print(response["answer"])
    
    # Print the Citations
    print("\n--- Sources Used ---")
    for i, doc in enumerate(response["context"]):
        page_num = doc.metadata.get('page', 'Unknown') + 1 
        source_file = doc.metadata.get('source', 'Unknown')
        print(f"[{i+1}] {source_file} (Page {page_num})")
        
    print("\n" + "-"*50 + "\n")