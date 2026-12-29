from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

PDF_PATH = "data/TechCorp_Official_Employee_Handbook.pdf"
PERSIST_DIR = "./chroma_db"
EMBEDDING_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash-lite"

PROMPT_TEMPLATE = """Answer the question based on the following context:

Context: {context}

Question: {question}
"""


def format_docs(docs):
    """Format retrieved LangChain Document objects into a single context string."""
    return "\n\n".join(doc.page_content for doc in docs)


def get_vector_store(pdf_path=PDF_PATH, persist_dir=PERSIST_DIR):
    """Load the persisted Chroma vector store, indexing the PDF if empty."""
    embeddings_model = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    vector_store = Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings_model,
    )

    if vector_store._collection.count() == 0:
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
        chunks = text_splitter.split_documents(documents)
        vector_store.add_documents(chunks)

    return vector_store


def build_answer_chain():
    """Build the prompt -> LLM -> string parser chain."""
    llm = ChatGoogleGenerativeAI(
        model=CHAT_MODEL,
        max_output_tokens=1024,
    )
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=PROMPT_TEMPLATE,
    )
    return prompt | llm | StrOutputParser()


def build_rag_chain(vector_store=None):
    """Build an end-to-end LCEL RAG chain for CLI or programmatic use."""
    store = vector_store or get_vector_store()
    return (
        {"context": store.as_retriever() | format_docs, "question": RunnablePassthrough()}
        | build_answer_chain()
    )


def query_rag(question, vector_store=None, answer_chain=None):
    """Retrieve matching chunks once, generate an answer, and return both."""
    store = vector_store or get_vector_store()
    chain = answer_chain or build_answer_chain()
    docs = store.as_retriever().invoke(question)
    answer = chain.invoke({"context": format_docs(docs), "question": question})
    sources = [
        {
            "page": (doc.metadata.get("page", 0) + 1) if isinstance(doc.metadata.get("page"), int) else None,
            "snippet": doc.page_content.strip(),
        }
        for doc in docs
    ]
    return {"answer": answer, "sources": sources}
