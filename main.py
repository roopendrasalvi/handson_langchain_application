import os
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_pinecone import PineconeVectorStore
from langchain.chains import RetrievalQA
from langchain_classic.schema import SystemMessage, HumanMessage
from huggingface_hub import InferenceClient
from pypdf import PdfReader
from pinecone import Pinecone,ServerlessSpec
import streamlit as st

load_dotenv()

model = st.selectbox("Select LLM Model", ["-", "OpenAi", "Hugging Face"])
custom_prompt = st.sidebar.text_input("Enter your prompt here")
if custom_prompt:   
    prompt = custom_prompt
else:
    prompt = "You are a helpful AI assistant. Who is an expert in Python programming."

upload_pdf= st.sidebar.file_uploader("Upload PDF",type=["pdf"])


def get_client():
    client=AzureChatOpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_version="2024-05-01-preview",
        deployment_name=os.getenv("DEPLOYMENT_NAME"),
        openai_api_type="azure"
    )
    return client

def using_openai(prompt=prompt):
    client = get_client()

    if "messages" not in st.session_state:
        st.write("Initializing chat session...", st.session_state)
        st.session_state.messages = []
    elif len(st.session_state.messages) > 0:
        prompt = st.session_state.messages[0]['content']
    # else:
    #     st.write("Initializing chat session...", st.session_state)
        

    # messages = [{"role": "system", "content": "You are a helpful AI assistant. Who answers in Hindi language rather than English"}]
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if query := st.chat_input("OpenAI Prompt:"):
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            # messages=PromptTemplate(template = "You are a helpful AI assistant.") 
            messages = [
                SystemMessage(content= prompt),
                HumanMessage(content=query)
            ]
        #     chain = LLMChain(
        #     llm=client,             
        #     prompt=messages,       
        #     verbose=True        
        # )
        response = client.invoke(messages)
            # response = client.ChatCompletion.create(
            #     engine=os.getenv("DEPLOYMENT_NAME"),
            #     messages=[{"role": role, "content": content} for role, content in messages]
            #     )
            # response = client.chat.completions.create(
            #     model=os.getenv("DEPLOYMENT_NAME"),
            #     messages=[{"role": m["role"], "content": m["content"]} for m in st.session_state.messages],
            #     )
        st.write(response.content)
        # result = st.write(response.choices[0].message.content)
        st.session_state.messages.append({"role": "assistant", "content": response.content})
        # st.write('Result: ',st.session_state.messages)
        # reply = response.choices[0].message.content
        # st.markdown(reply)
        # st.session_state.messages.append({"role": "assistant", "content": reply})

def using_hugging_face(prompt=prompt):
    HUGGINGFACEHUB_API_TOKEN = os.getenv("HUGGING_FACE_API")
    repo_id = "mistralai/Mistral-7B-Instruct-v0.2"
    client = InferenceClient(model= repo_id , token= HUGGINGFACEHUB_API_TOKEN)
    prompt = "You are a helpful AI assistant. Who is an expert in Python programming."

    if "messages" not in st.session_state:
        st.session_state.messages = []
    elif len(st.session_state.messages) > 0:
        prompt = st.session_state.messages[0]['content']

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if query := st.chat_input("HF Prompt:"):
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            response = client.chat_completion(
            messages = [
                {"role" : "system" , "content" : prompt},
                {"role" : "user" , "content" : query}
                ]

            )
            result = st.write(response.choices[0].message.content)
        st.session_state.messages.append({"role": "assistant", "content": response.choices[0].message.content})

def fixed_size_chunker(text, chunk_size=100, overlap=20):
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap  # move start back by overlap
        if start < 0:
            start = 0

    return chunks

def setup_pinecone(pdf_text):
    pc=Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index_name="pdf-index"
    client = get_client()

    if index_name not in[i['name']for i in pc.list_indexes()]:
        pc.create_index(
            name=index_name,
            dimension=1536,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws",region="us-east-1")
        )
    index=pc.Index(index_name)
    # st.success("created Pinecone index")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=20)
    
    embeddings=AzureOpenAIEmbeddings(
    deployment="text-embedding-3-small",
    model="text-embedding-3-small",
    openai_api_type="azure",
    openai_api_key=os.getenv("OPENAI_API_KEY"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    openai_api_version="2023-05-15",
    chunk_size=2048
    )


    vectors=[]
    # for i,doc in enumerate(pdf_text):
    chunks = fixed_size_chunker(pdf_text)
    for i in range(len(chunks)):
        vector=embeddings.embed_query(chunks[i])
        vectors.append({
            "id":str(i),
            "values":vector,
            "metadata":{"text":chunks[i]}
        })
    index.upsert(vectors=vectors)

    chunks = text_splitter.create_documents([pdf_text])
    
    vectorstore = PineconeVectorStore.from_documents(chunks, index_name=index_name, embedding=embeddings)

    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 5})

    qa_chain=RetrievalQA.from_chain_type(
    llm=client,
    retriever=retriever,
    # chain_type_kwargs={"prompt": "You are a helpful AI assistant. Answer the question based on the context provided."}
    )
    
    # vectors=[]
    # chain = PebbloRetrievalQA.from_chain_type(llm=client, chain_type="stuff", retriever=retriever, verbose=True)
    if "messages" not in st.session_state:
        st.session_state.messages = []


    # messages = [{"role": "system", "content": "You are a helpful AI assistant. Who answers in Hindi language rather than English"}]

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("LangChain Prompt:"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
            answer = qa_chain.run(prompt)
        with st.chat_message("assistant"):
            # st.write("Answer: ", answer)
            st.write(answer)
    # chunks = fixed_size_chunker(pdf_text)
    # for i in range(len(chunks)):
    #     vector=embeddings.embed_query(chunks[i])
    #     vectors.append({
    #         "id":str(i),
    #         "values":vector,
    #         "metadata":{"role":doc["role"],"text":doc["text"]}
    #     })
    # index.upsert(vectors=vectors)
    # st.success("Data uploaded to pinecone")


    
    # if "messages" not in st.session_state:
    #     st.session_state.messages = []

    # # messages = [{"role": "system", "content": "You are a helpful AI assistant. Who answers in Hindi language rather than English"}]

    # for message in st.session_state.messages:
    #     with st.chat_message(message["role"]):
    #         st.markdown(message["content"])

    # if prompt := st.chat_input("Prompt:"):
    #     st.session_state.messages.append({"role": "user", "content": prompt})
    #     with st.chat_message("user"):
    #         st.markdown(prompt)

        # with st.chat_message("assistant"):  
        #     response = client.chat.completions.create(
        #         model=os.getenv("DEPLOYMENT_NAME"),
        #         messages=[{"role": m["role"], "content": m["content"]} for m in st.session_state.messages],
        #         )
        #     result = st.write(response.choices[0].message.content)
        # st.session_state.messages.append({"role": "assistant", "content": response.choices[0].message.content})
if upload_pdf:
    pdf_text = ""
    reader= PdfReader(upload_pdf)
    for page in reader.pages:
        pdf_text+=page.extract_text()
    setup_pinecone(pdf_text)

if model == "OpenAi":
    using_openai(prompt=prompt)
elif model == "Hugging Face":
    using_hugging_face(prompt=prompt)
# @app.route("/chat", methods=["POST"])
# def chat_completion_without_rag(prompt, user_message):

    # with st.chat_message("user"):
    #     st.markdown(f"{user_message}")
    # # try:
        # submit_button = st.button("Submit")
        # if submit_button:
        # if not user_message:
        #     st.write("Error: Empty message")

        # chat_history = request.json.get("history", [])
        # st.write('Prompt', prompt)
        # st.write('User Message', user_message)
        # messages = [{"role": "system", "content": prompt}]
        # for msg in chat_history:
        #     messages.append(msg)
    #     st.session_state.messages.append({"role": "user", "content": user_message})

    #     response = client.chat.completions.create(
    #                 model=os.getenv("DEPLOYMENT_NAME"),
    #                 messages=messages,
    #                 max_tokens=300
    #             )

    #     reply = response.choices[0].message.content

    #     st.write(reply)
    
    # except Exception as e:
    #     return f"Error: {str(e)}", 500
    

# st.title("LLM")

# status = st.radio("Select Prompt Type", ["","Default Prompt", "Custom Prompt"])

# if st.button("Default Prompt"):
#     user_message = st.text_input("User Message: ")
#     submit = st.button("Submit")
    
#     if submit:
#         chat_completion_without_rag(prompt="You are a helpful AI assistant.", user_message = user_message)
# elif st.button("Custom Prompt"):
#     prompt = st.text_input("Prompt: ")
#     user_message = st.text_input("User Message: ")
#     submit = st.button("Submit")
#     if submit:
#         chat_completion_without_rag(prompt=prompt, user_message = user_message)
# if __name__ == "__main__":
#     # app.run(debug=True)
#     chat_completion_without_rag(prompt)


