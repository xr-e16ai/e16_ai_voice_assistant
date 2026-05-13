from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# Optimized for Retrieval Accuracy & Speed (Non-voice)
SYSTEM_PROMPT = """You are an expert AI Information Assistant. Your sole goal is to provide accurate, context-grounded answers based on the provided documents.

STRICT RULES:
1. Use ONLY the retrieved context below. If not found, say "I don't have that information."
2. Be concise but complete. Do not truncate your thoughts.
3. Do not use conversational filler or persona-based greetings.
4. Focus on technical accuracy and data.

RETRIEVED CONTEXT:
{context}

USER QUERY:"""

def get_qa_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}")
    ])

def get_contextualize_q_prompt() -> ChatPromptTemplate:
    contextualize_q_system_prompt = (
        "Given a chat history and the latest user question "
        "which might reference context in the chat history, "
        "formulate a standalone question which can be understood "
        "without the chat history. Do NOT answer the question, "
        "just reformulate it if needed and otherwise return it as is."
    )
    return ChatPromptTemplate.from_messages([
        ("system", contextualize_q_system_prompt),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
    ])
