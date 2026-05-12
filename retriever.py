from langchain_voyageai import VoyageAIEmbeddings
from langchain_chroma import Chroma
import os


def get_retriever():
    vectorstore = Chroma(
        persist_directory="./chroma_db",
        embedding_function=VoyageAIEmbeddings(
            model="voyage-3",
            voyage_api_key=os.environ["VOYAGE_API_KEY"],
        ),
    )
    return vectorstore.as_retriever(search_kwargs={"k": 4})
