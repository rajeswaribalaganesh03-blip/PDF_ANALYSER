import re
from typing import Annotated, List, Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from config import MAX_REWRITE_ATTEMPTS, TOP_K, get_llm, invoke_with_retry


class RelevanceGrade(BaseModel):
    is_relevant: bool = Field(
        description="True if the retrieved documents contain facts needed to answer the query."
    )
    is_irrelevant_query: bool = Field(
        description="True if the query is completely out-of-scope / chit-chat / unanswerable from policy docs."
    )
    reason: str = Field(description="Brief explanation for the routing decision.")


class RAGState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    original_question: str
    rewritten_query: str
    rewrite_count: int
    documents: List[Document]
    relevant_docs: List[Document]
    is_relevant: bool
    is_irrelevant_query: bool
    answer: str
    sources: List[str]


def _format_history(messages: List[BaseMessage], max_turns: int = 6) -> str:
    recent = messages[-(max_turns * 2) : -1] if len(messages) > 1 else []
    if not recent:
        return "None"
    lines = []
    for m in recent:
        role = "User" if m.type == "human" else "Assistant"
        lines.append(f"{role}: {m.content}")
    return "\n".join(lines)


def _format_context(docs: List[Document]) -> str:
    return "\n\n".join(
        f"[S{i}] (source: {d.metadata.get('source', 'unknown')}, page: {d.metadata.get('page', 'n/a')})\n{d.page_content}"
        for i, d in enumerate(docs, 1)
    )


def build_rag_graph(vector_store):
    llm = get_llm(temperature=0.0)

    rewrite_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a query-rewriting specialist for a document RAG system. "
            "Given the conversation history, the user's question, and any prior rewrite attempt, "
            "produce a concise, self-contained search query with key nouns and policy terms. "
            "Resolve pronouns using history. Output ONLY the rewritten query.",
        ),
        (
            "human",
            "HISTORY:\n{history}\n\nQUESTION: {question}\nATTEMPT: {attempt}",
        ),
    ])
    rewrite_chain = rewrite_prompt | llm | StrOutputParser()

    grade_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a strict document relevance grader. Decide whether the retrieved chunks "
            "can answer the user's question. Mark is_irrelevant_query=true if the question is "
            "unrelated to the documents (e.g., live weather, recipes, personal gossip) and no chunks match.",
        ),
        ("human", "QUESTION: {question}\n\nCHUNKS:\n{context}"),
    ])
    grade_chain = grade_prompt | llm.with_structured_output(RelevanceGrade)

    answer_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Answer ONLY using the provided CONTEXT. Cite every claim inline using [S1], [S2], etc. "
            "If a detail is missing from CONTEXT, state that clearly instead of guessing. "
            "Respect conversation HISTORY for follow-up continuity.",
        ),
        ("human", "HISTORY:\n{history}\n\nCONTEXT:\n{context}\n\nQUESTION: {question}"),
    ])
    answer_chain = answer_prompt | llm | StrOutputParser()

    def rewrite_query_node(state: RAGState) -> RAGState:
        attempt = state.get("rewrite_count", 0)
        question = state["original_question"]
        history = _format_history(state["messages"])

        if attempt == 0 and len(state["messages"]) <= 1:
            rewritten = question
        else:
            rewritten = invoke_with_retry(
                rewrite_chain,
                {"history": history, "question": question, "attempt": attempt + 1},
            ).strip()

        return {
            "rewritten_query": rewritten or question,
            "rewrite_count": attempt + 1,
        }

    def retrieve_node(state: RAGState) -> RAGState:
        query = state["rewritten_query"] or state["original_question"]
        docs = vector_store.similarity_search(query, k=TOP_K)
        return {"documents": docs}

    def grade_documents_node(state: RAGState) -> RAGState:
        docs = state.get("documents", [])
        if not docs:
            return {
                "relevant_docs": [],
                "is_relevant": False,
                "is_irrelevant_query": True,
            }

        context = _format_context(docs)
        grade: RelevanceGrade = invoke_with_retry(
            grade_chain,
            {"question": state["original_question"], "context": context},
        )
        return {
            "relevant_docs": docs if grade.is_relevant else [],
            "is_relevant": grade.is_relevant,
            "is_irrelevant_query": grade.is_irrelevant_query and not grade.is_relevant,
        }

    def generate_node(state: RAGState) -> RAGState:
        docs = state["relevant_docs"]
        context = _format_context(docs)
        history = _format_history(state["messages"])
        draft = invoke_with_retry(
            answer_chain,
            {
                "history": history,
                "context": context,
                "question": state["original_question"],
            },
        ).strip()

        normalized_draft = draft.replace("【", "[").replace("】", "]")
        cited_nums = sorted({
            int(n)
            for n in re.findall(r"\[[^\]]*S(\d+)[^\]]*\]", normalized_draft)
        })
        sources = []
        for idx in cited_nums:
            if 1 <= idx <= len(docs):
                meta = docs[idx - 1].metadata
                sources.append(f"[S{idx}] {meta.get('source', 'unknown')} (page {meta.get('page', 'n/a')})")

        return {
            "answer": normalized_draft,
            "sources": sources,
            "messages": [AIMessage(content=normalized_draft)],
        }

    def reject_irrelevant_node(state: RAGState) -> RAGState:
        msg = (
            "I could not find relevant information for that query in the uploaded PDF/TXT documents. "
            "Please ask a question grounded in your indexed documents or upload additional files."
        )
        return {
            "answer": msg,
            "sources": [],
            "messages": [AIMessage(content=msg)],
        }

    def route_after_grading(state: RAGState) -> Literal["generate", "rewrite_query", "reject_irrelevant"]:
        if state.get("is_relevant"):
            return "generate"
        if state.get("rewrite_count", 0) < MAX_REWRITE_ATTEMPTS and not state.get("is_irrelevant_query"):
            return "rewrite_query"
        return "reject_irrelevant"

    workflow = StateGraph(RAGState)
    workflow.add_node("rewrite_query", rewrite_query_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("grade_documents", grade_documents_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("reject_irrelevant", reject_irrelevant_node)

    workflow.add_edge(START, "rewrite_query")
    workflow.add_edge("rewrite_query", "retrieve")
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {
            "generate": "generate",
            "rewrite_query": "rewrite_query",
            "reject_irrelevant": "reject_irrelevant",
        },
    )
    workflow.add_edge("generate", END)
    workflow.add_edge("reject_irrelevant", END)

    checkpointer = MemorySaver()
    return workflow.compile(checkpointer=checkpointer)


def ask_rag(app, question: str, thread_id: str = "default-session") -> dict:
    if not question or not question.strip():
        return {
            "answer": "Please enter a non-empty question.",
            "sources": [],
            "rewritten_query": "",
        }

    config = {"configurable": {"thread_id": thread_id}}
    state = app.invoke(
        {
            "messages": [HumanMessage(content=question.strip())],
            "original_question": question.strip(),
            "rewrite_count": 0,
        },
        config=config,
    )
    return {
        "answer": state.get("answer", ""),
        "sources": state.get("sources", []),
        "rewritten_query": state.get("rewritten_query", question),
    }