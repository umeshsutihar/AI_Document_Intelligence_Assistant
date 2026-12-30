
import streamlit as st
import pymupdf
import numpy as np
import faiss

from sentence_transformers import SentenceTransformer
from transformers import pipeline

st.set_page_config(
    page_title="AI Document Assistant",
    page_icon="📄"
)

st.title("📄 AI Document Intelligence Assistant")
st.write("Upload a PDF and ask questions about its content.")

@st.cache_resource
def load_models():
    embedding_model = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    language_model = pipeline(
        "text2text-generation",
        model="google/flan-t5-small"
    )

    return embedding_model, language_model


model, llm = load_models()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "current_file" not in st.session_state:
    st.session_state.current_file = None


uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)

if uploaded_file:

    if st.session_state.current_file != uploaded_file.name:
        st.session_state.chat_history = []
        st.session_state.current_file = uploaded_file.name

    doc = pymupdf.open(
        stream=uploaded_file.getvalue(),
        filetype="pdf"
    )

    page_chunks = []

    for page_number, page in enumerate(doc, start=1):
        text = page.get_text()

        start = 0

        while start < len(text):
            end = start + 300

            page_chunks.append({
                "text": text[start:end],
                "page": page_number
            })

            start += 250

    if not page_chunks:
        st.error("No readable text found in this PDF.")

    else:

        texts = [
            chunk["text"] for chunk in page_chunks
        ]

        embeddings = model.encode(texts)

        embeddings = np.array(
            embeddings
        ).astype("float32")

        faiss.normalize_L2(embeddings)

        index = faiss.IndexFlatIP(
            embeddings.shape[1]
        )

        index.add(embeddings)

        st.success(
            f"PDF processed! Total chunks: {index.ntotal}"
        )

        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.write(message["content"])

        question = st.chat_input(
            "Ask a question about your PDF..."
        )

        if question:

            st.session_state.chat_history.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.write(question)

            question_embedding = model.encode([question])

            question_embedding = np.array(
                question_embedding
            ).astype("float32")

            faiss.normalize_L2(question_embedding)

            k = min(3, index.ntotal)

            scores, indices = index.search(
                question_embedding, k
            )

            similarity = float(scores[0][0])

            if similarity < 0.35:

                answer = (
                    "The document does not contain "
                    "enough relevant information."
                )

                pages = []

            else:

                context = ""
                pages = set()

                for i in indices[0]:

                    chunk = page_chunks[i]

                    context += chunk["text"] + "\n"

                    pages.add(chunk["page"])

                history_text = ""

                for message in st.session_state.chat_history[-5:-1]:
                    history_text += (
                        message["role"] + ": "
                        + message["content"] + "\n"
                    )

                prompt = f"""
                Answer the question using only the document context.

                If the answer is not present, say:
                The document does not contain enough information.

                Previous conversation:
                {history_text}

                Document context:
                {context}

                Question:
                {question}

                Answer:
                """

                result = llm(
                    prompt,
                    max_new_tokens=150,
                    do_sample=False
                )

                answer = result[0]["generated_text"]

            st.session_state.chat_history.append({
                "role": "assistant",
                "content": answer
            })

            with st.chat_message("assistant"):
                st.write(answer)

                if pages:
                    st.caption(
                        "Source pages: " + str(sorted(pages))
                    )

                    with st.expander("View retrieved evidence"):
                        for i in indices[0]:
                            chunk = page_chunks[i]
                            st.write(
                                f"Page {chunk['page']}: {chunk['text']}"
                            )

        if st.button("Clear conversation"):
            st.session_state.chat_history = []
            st.rerun()

    doc.close()
