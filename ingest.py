from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_voyageai import VoyageAIEmbeddings
from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain_chroma import Chroma
from dotenv import load_dotenv
import os

load_dotenv()


def load_resume():
    loader = PyPDFLoader("docs/resume.pdf")
    return loader.load()


def load_linkedin():
    files = [
        "docs/linkedin/Profile.csv",
        "docs/linkedin/Positions.csv",
        "docs/linkedin/Education.csv",
        "docs/linkedin/Skills.csv",
        "docs/linkedin/Certifications.csv",
    ]
    docs = []
    for path in files:
        if os.path.exists(path):  # skip if file is empty or missing
            loader = CSVLoader(file_path=path, metadata_columns=[], source_column=None)
            docs.extend(loader.load())
    return docs


def ingest():
    print("Loading resume...")
    resume_docs = load_resume()

    print("Loading LinkedIn via Apify...")
    linkedin_docs = load_linkedin()

    all_docs = resume_docs + linkedin_docs
    print(f"Loaded {len(all_docs)} documents total")

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(all_docs)
    print(f"Split into {len(chunks)} chunks")

    Chroma.from_documents(
        documents=chunks,
        embedding=VoyageAIEmbeddings(
            model="voyage-3",
            voyage_api_key=os.environ["VOYAGE_API_KEY"],
        ),
        persist_directory="./chroma_db",
    )
    print("Vector store ready!")


if __name__ == "__main__":
    ingest()
