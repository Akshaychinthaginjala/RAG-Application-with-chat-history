## RAG Document Q&A with chat history
import streamlit as st
import os
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain,create_history_aware_retriever
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.runnables.history import RunnableWithMessageHistory

import os
from dotenv import load_dotenv
load_dotenv()

os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

## Setup Streamlit
st.title("Conversational RAG with PDF uploads and Chat History")
st.write("Upload PDFs and Chat with the content")

## Input the Groq API Key
api_key = st.text_input("Drop your Groq API Key",type="password")

## Check if groq API key is provided
if api_key:
    llm = ChatGroq(model_name= "llama-3.1-8b-instant")

    ## Chat interface

    session_id = st.text_input("Session_ID", value="Default_session")
    ## statefully manage history

    if 'store' not in st.session_state:
        st.session_state.store={}
    uploaded_files = st.file_uploader("Choose a PDF File", type="PDF", accept_multiple_files=True) 

    ## Process Uploaded PDFs
    if uploaded_files:
        documents=[]
        for uploaded_file in uploaded_files:
            temppdf=f"./temp.pdf"
            with open(temppdf,"wb") as file:
                file.write(uploaded_file.getvalue())
                file_name=uploaded_file.name
            loader = PyPDFLoader(temppdf)
            docs = loader.load()
            documents.extend(docs)

        ## Split and create embeddings for the documents
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=5000,chunk_overlap=200)
        splits = text_splitter.split_documents(documents)
        vectorstore = Chroma.from_documents(splits,embeddings)
        retriever = vectorstore.as_retriever()


        contextualize_q_system_prompt=(
            "Given a chat history and a latest user question"
            "which might reference context in the chat history"
            "formulate a standalone question which can be understood wthout the chat history"
            "Do not answer the question"
            "just reformulate it if needed otherwise return it as it is"
            
        )   
        contextualize_q_prompt = ChatPromptTemplate.from_messages(
            [
                ("system",contextualize_q_system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human","{input}"),
            ]
        ) 

        history_aware_retriever = create_history_aware_retriever(llm,retriever,contextualize_q_prompt)

        ## Answer Question
        system_prompt=('''
            you are an assisstant for question-answering tasks
            use the following pieces of retrieved context to answer
            the question. if you donot know the answer say that you donot know
            use three to four sentences maximum and keep the answer concise
            \n\n
            {context}''')
            
        
        prompt_qa = ChatPromptTemplate.from_messages([
            
                ("system",system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human","{input}"),
            ])
        
        question_answer_chain = create_stuff_documents_chain(llm,prompt_qa)
        rag_chain = create_retrieval_chain(history_aware_retriever,question_answer_chain)

        def get_session_history(session:str)->BaseChatMessageHistory:
            if session_id not in st.session_state.store:
                st.session_state.store[session_id]=ChatMessageHistory()
            return st.session_state.store[session_id]    
        
        conversational_rag_chain = RunnableWithMessageHistory(
            rag_chain,
            get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer",
        )

        user_input = st.text_input("Your question:")
        if user_input:
            session_history = get_session_history(session_id)
            response = conversational_rag_chain.invoke(
                {"input":user_input},
                config={"configurable":{"session_id":session_id}},
            )

            st.write(st.session_state.store)
            st.write("Assistant: ", response['answer'])
            st.write("chat_history: ",session_history.messages)

else:
    st.warning("Please enter your Groq API key")
