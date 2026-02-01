import streamlit as st
import os
from langchain_groq import ChatGroq
from langchain_community.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFDirectoryLoader

from dotenv import load_dotenv
load_dotenv()


## Load Groq API
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
groq_api_key = os.getenv("GROK_API_KEY")

llm = ChatGroq(groq_api_key=groq_api_key,model_name="llama-3.1-8b-instant")

## Prompt
prompt = ChatPromptTemplate.from_template(
   """
   Answer the question based on the context provided only.
   Provide the most accurate responce at the best of your ability based on the question.
   <context>
   {context}
   <context>
   Question:{input}
   
   """
)

def create_vector_embeddings():
    if "vectors" not in st.session_state:
        st.session_state.loader = PyPDFDirectoryLoader("Research_papers")
        st.session_state.embeddings = OllamaEmbeddings()
        st.session_state.docs = st.session_state.loader.load()
        st.session_state.text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
        st.session_state.final_documents = st.session_state.text_splitter.split_documents(st.session_state.docs[:50])
        st.session_state.vectors = FAISS.from_documents(st.session_state.final_documents,st.session_state.embeddings)

st.title("RAG Document Q&A with Groq and Llama3")
user_prompt = st.text_input("Enter your query from the Research_paper")

if st.button("Document Embedding"):
    create_vector_embeddings()
    st.write("Your Vector Database is Ready")

import time

if user_prompt:
    document_chain=create_stuff_documents_chain(llm,prompt)
    retriever=st.session_state.vectors.as_retriever()
    retrieval_chain=create_retrieval_chain(retriever,document_chain)

    start=time.process_time()
    response = retrieval_chain.invoke({"input":user_prompt})
    print(f"Response Time:{time.process_time()-start}")
    st.write(response['answer'])

## With streamlit Expander
    with st.expander("Document Similarity Search"):
        for i,doc in enumerate(response['context']):
            st.write(doc.page_content)
            st.write("-------------------------")