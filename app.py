import os
import json
from pathlib import Path

import streamlit as st
import chromadb

from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from groq import Groq
RAG_DISTANCE_THRESHOLD = 1.3
CLASSIFICATION_THRESHOLD = 0.75


# =========================================================
# 1. Load environment variables
# =========================================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY was not found in the .env file.")
    st.stop()


# =========================================================
# 2. Create Groq client
# =========================================================

groq_client = Groq(
    api_key=GROQ_API_KEY
)


# =========================================================
# 3. Streamlit configuration
# =========================================================

st.set_page_config(
    page_title="CloudFlow AI Support",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 CloudFlow AI Support")
st.caption(
    "AI-powered Tier-1 support • Billing • Technical • Account Access"
)

st.caption(
    "Tier-1 customer support assistant"
)


# =========================================================
# 4. Load embedding model
# =========================================================

@st.cache_resource
def load_embedding_model():

    return SentenceTransformer(
        "all-MiniLM-L6-v2"
    )


embedding_model = load_embedding_model()


# =========================================================
# 5. Create document chunks
# =========================================================

def create_chunks(text, source):

    paragraphs = [
        paragraph.strip()
        for paragraph in text.split("\n\n")
        if paragraph.strip()
    ]

    chunks = []

    for index, paragraph in enumerate(paragraphs):

        chunks.append(
            {
                "id": f"{source}_{index}",
                "text": paragraph,
                "source": source
            }
        )

    return chunks


# =========================================================
# 6. Load knowledge base into ChromaDB
# =========================================================

@st.cache_resource
def load_knowledge_base():

    client = chromadb.PersistentClient(
        path="./chroma_db"
    )

    # Remove old collection so the database
    # always reflects the current knowledge base.
    try:

        client.delete_collection(
            name="cloudflow_support"
        )

    except Exception:

        pass

    collection = client.create_collection(
        name="cloudflow_support"
    )

    knowledge_base_path = Path(
        "knowledge_base"
    )

    all_chunks = []

    for file_path in knowledge_base_path.glob(
        "*.txt"
    ):

        text = file_path.read_text(
            encoding="utf-8"
        )

        chunks = create_chunks(
            text,
            file_path.name
        )

        all_chunks.extend(chunks)

    documents = [
        chunk["text"]
        for chunk in all_chunks
    ]

    ids = [
        chunk["id"]
        for chunk in all_chunks
    ]

    metadatas = [
        {
            "source": chunk["source"]
        }
        for chunk in all_chunks
    ]

    embeddings = embedding_model.encode(
        documents
    ).tolist()

    collection.add(
        documents=documents,
        embeddings=embeddings,
        ids=ids,
        metadatas=metadatas
    )

    return collection


collection = load_knowledge_base()


# =========================================================
# 7. Retrieve relevant information
# =========================================================

def retrieve_documents(
    question,
    number_of_results=3
):

    question_embedding = embedding_model.encode(
        [question]
    ).tolist()

    results = collection.query(
        query_embeddings=question_embedding,
        n_results=number_of_results,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    return results
# =========================================================
# 8. Classify customer ticket
# =========================================================

def classify_ticket(question):

    system_prompt = """
You are a customer support ticket classifier for CloudFlow.

Classify the customer's message into exactly ONE of these categories:

billing
technical
account_access
out_of_scope

Category definitions:

billing:
Questions about payments, charges, invoices, refunds,
subscriptions, upgrades, or downgrades.

technical:
Questions about errors, bugs, dashboard problems,
browser problems, loading problems, or product functionality.

account_access:
Questions about login, password reset, locked accounts,
or accessing a CloudFlow account.

out_of_scope:
Questions unrelated to CloudFlow customer support.

Return ONLY valid JSON in this format:

{
    "category": "billing",
    "confidence": 0.95,
    "reason": "Short explanation"
}

Confidence must be a number between 0 and 1.
"""

    response = groq_client.chat.completions.create(
        model="openai/gpt-oss-20b",

        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": question
            }
        ],

        temperature=0
    )

    result = response.choices[0].message.content

    try:

        classification = json.loads(result)

    except json.JSONDecodeError:

        classification = {
            "category": "out_of_scope",
            "confidence": 0.0,
            "reason": "The classifier returned an invalid response."
        }

    return classification


# =========================================================
# 8. Generate grounded answer using Groq
# =========================================================

def generate_answer(
    question,
    documents,
    metadatas
):

    context_parts = []

    for document, metadata in zip(
        documents,
        metadatas
    ):

        context_parts.append(
            f"Source: {metadata['source']}\n"
            f"Information:\n{document}"
        )

    context = "\n\n---\n\n".join(
        context_parts
    )

    system_prompt = """
You are CloudFlow's Tier-1 customer support assistant.

Your job is to answer customer questions using ONLY
the information provided in the CloudFlow knowledge base.

IMPORTANT RULES:

1. Do not invent information.
2. Do not use outside knowledge.
3. Do not make assumptions.
4. If the provided information is insufficient,
   clearly say that you cannot answer reliably
   and that human support is required.
5. Give concise and helpful answers.
6. Do not mention that you are using embeddings,
   vector databases, or internal technical systems.
"""

    user_prompt = f"""
Knowledge base information:

{context}

Customer question:

{question}

Answer the customer's question using only the
knowledge base information above.
"""

    response = groq_client.chat.completions.create(
        model="openai/gpt-oss-20b",

        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],

        temperature=0
    )

    return response.choices[0].message.content


# =========================================================
# 10. Chat interface
# =========================================================

user_question = st.chat_input(
    "Describe your problem..."
)


if user_question:

    # -----------------------------
    # Display user message
    # -----------------------------

    with st.chat_message("user"):

        st.write(user_question)


    # -----------------------------
    # Classify ticket
    # -----------------------------

    with st.spinner(
        "Classifying your request..."
    ):

        classification = classify_ticket(
            user_question
        )


    category = classification.get(
        "category",
        "out_of_scope"
    )

    confidence = classification.get(
        "confidence",
        0.0
    )

    reason = classification.get(
        "reason",
        "No reason provided."
    )


    # -----------------------------
    # Display classification
    # -----------------------------

    st.info(
        f"**Category:** "
        f"{category.replace('_', ' ').title()}  \n"
        f"**Confidence:** "
        f"{confidence:.0%}  \n"
        f"**Reason:** {reason}"
    )


    # -----------------------------
    # Out-of-scope check
    # -----------------------------

    if category == "out_of_scope":

        st.warning(
            "⚠️ Human Support Required"
        )

        st.write(
            "This request is outside the scope "
            "of CloudFlow customer support."
        )

        st.write(
            f"**Escalation reason:** {reason}"
        )

        st.info(
            "Your request should be reviewed by "
            "a human support agent."
        )

        st.stop()


    # -----------------------------
    # Low classification confidence
    # -----------------------------

    if confidence < CLASSIFICATION_THRESHOLD:

        st.warning(
            "⚠️ Human Support Required"
        )

        st.write(
            "The system is not confident enough "
            "about the ticket category."
        )

        st.write(
            f"**Escalation reason:** {reason}"
        )

        st.write(
            f"Classification confidence: "
            f"{confidence:.0%}"
        )

        st.info(
            "Your request should be reviewed by "
            "a human support agent."
        )

        st.stop()


    # -----------------------------
    # Retrieve knowledge
    # -----------------------------

    with st.spinner(
        "Searching CloudFlow knowledge base..."
    ):

        results = retrieve_documents(
            user_question
        )


    documents = results["documents"][0]

    metadatas = results["metadatas"][0]

    distances = results["distances"][0]

    best_distance = distances[0]


    # -----------------------------
    # RAG relevance check
    # -----------------------------

    if best_distance > RAG_DISTANCE_THRESHOLD:

        st.warning(
            "⚠️ Human Support Required"
        )

        st.write(
            "I couldn't find enough relevant information "
            "in the CloudFlow knowledge base to answer "
            "this question reliably."
        )

        st.write(
            "**Escalation reason:** "
            "Knowledge-base relevance is too low."
        )

        st.info(
            "Your request should be reviewed by "
            "a human support agent."
        )

        st.stop()


    # -----------------------------
    # Generate grounded answer
    # -----------------------------

    with st.chat_message("assistant"):

        with st.spinner(
            "Generating answer..."
        ):

            answer = generate_answer(
                user_question,
                documents,
                metadatas
            )


        # -------------------------
        # Check for unsupported answer
        # -------------------------

        refusal_phrases = [
            "I don't have enough information",
            "I do not have enough information",
            "I cannot answer reliably",
            "I can't answer reliably",
            "contact our support team",
            "human support"
        ]


        answer_lower = answer.lower()


        should_escalate = any(
            phrase.lower() in answer_lower
            for phrase in refusal_phrases
        )


        # -------------------------
        # Escalation
        # -------------------------

        if should_escalate:

            st.warning(
                "⚠️ Human Support Required"
            )

            st.write(
                "I couldn't find enough relevant information "
                "in the CloudFlow knowledge base to answer "
                "this question reliably."
            )

            st.write(
                "**Escalation reason:** "
                "The retrieved knowledge-base information "
                "does not contain a reliable answer to "
                "this question."
            )

            st.info(
                "Your request should be reviewed by "
                "a human support agent."
            )


        # -------------------------
        # Normal answer
        # -------------------------

        else:

            st.write(answer)


            # ---------------------
            # Show sources
            # ---------------------

            st.divider()

            st.subheader("📚 Sources")


            unique_sources = []


            for metadata in metadatas:

                source = metadata["source"]


                if source not in unique_sources:

                    unique_sources.append(source)


            for source in unique_sources:

                st.write(
                    f"• {source}"
                )