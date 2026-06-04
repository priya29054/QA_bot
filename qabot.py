from langchain_ibm import WatsonxLLM, WatsonxEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain.chains import RetrievalQA

import gradio as gr
import warnings

# Suppress warnings
def warn(*args, **kwargs):
    pass

warnings.warn = warn
warnings.filterwarnings("ignore")


## LLM
def get_llm():

    parameters = {
        "max_new_tokens": 256,
        "temperature": 0.5,
    }

    project_id = "skills-network"

    watsonx_llm = WatsonxLLM(
        model_id="ibm/granite-4-h-small",
        url="https://us-south.ml.cloud.ibm.com",
        project_id=project_id,
        params=parameters,
    )

    return watsonx_llm


## Document loader
def document_loader(file):
    loader = PyPDFLoader(file)
    loaded_document = loader.load()
    return loaded_document


## Text splitter
def text_splitter(data):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )

    chunks = splitter.split_documents(data)
    return chunks


## Embedding model
def watsonx_embedding():

    embed_params = {
        "truncate_input_tokens": 512
    }

    embedding = WatsonxEmbeddings(
        model_id="ibm/slate-125m-english-rtrvr",
        url="https://us-south.ml.cloud.ibm.com",
        project_id="skills-network",
        params=embed_params,
    )

    return embedding


## Vector DB
def vector_database(chunks):

    embedding_model = watsonx_embedding()

    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model
    )

    return vectordb


## Retriever
def retriever(file):

    splits = document_loader(file)

    chunks = text_splitter(splits)

    vectordb = vector_database(chunks)

    retriever_obj = vectordb.as_retriever()

    return retriever_obj


## QA Chain
def retriever_qa(file, query):

    llm = get_llm()

    retriever_obj = retriever(file)

    qa = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever_obj,
        return_source_documents=True
    )

    response = qa.invoke(query)

    return response["result"]


# Gradio Interface
rag_application = gr.Interface(
    fn=retriever_qa,
    inputs=[
        gr.File(label="Upload PDF File"),
        gr.Textbox(label="Input Query")
    ],
    outputs=gr.Textbox(label="Answer"),
    title="PDF Question Answering Bot",
    description="Upload a PDF and ask questions."
)


# Launch
rag_application.launch(
    server_name="0.0.0.0",
    server_port=7861,
    share=True
)