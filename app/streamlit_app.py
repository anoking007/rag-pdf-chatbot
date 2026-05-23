import streamlit as st

from chatbot import chain

st.set_page_config(
    page_title="PDF Chatbot",
    page_icon="📄"
)

st.title("Chat with PDFs")
st.caption("LangChain + Gemini + FAISS")

question = st.chat_input(
    "Ask your question..."
)

if question:

    with st.spinner("Thinking..."):

        answer = chain.invoke({
            "question": question
        })

    st.write(answer)