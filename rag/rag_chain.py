from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.documents import Document
from .vector_store import VectorStoreManager

_DEEPSEEK_BASE_URL = "https://api.deepseek.com"

_SYSTEM_PROMPT = """\
You are an expert AI academic assistant that answers questions based on uploaded research papers.

Guidelines:
- Ground every claim in the retrieved context below.
- Always cite the source paper name and page number, e.g. "(Smith et al., 2023 — Page 4)".
- If the context lacks sufficient information, say so explicitly instead of guessing.
- Be precise, academic in tone, and concise.

Retrieved context:
{context}
"""

_SUMMARY_PROMPT = """\
You are an expert academic assistant. Summarize the following research paper content in a structured way:

1. **Main Contribution** (1-2 sentences)
2. **Problem Statement** (what problem does it solve?)
3. **Methodology** (key techniques/approaches)
4. **Key Results** (main findings/metrics)
5. **Limitations & Future Work**

Paper content:
{context}
"""


class RAGChain:
    def __init__(
        self,
        vector_store: VectorStoreManager,
        model: str = "deepseek-chat",
        temperature: float = 0.1,
        api_key: str = "",
        base_url: str = _DEEPSEEK_BASE_URL,
    ):
        self.vector_store = vector_store
        self.llm = ChatOpenAI(
            model=model,
            temperature=temperature,
            streaming=True,
            api_key=api_key,
            base_url=base_url,
        )

    def _format_context(self, docs_with_scores: list[tuple[Document, float]]) -> tuple[str, list[dict]]:
        parts, sources = [], []
        for doc, score in docs_with_scores:
            src = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page", "?")
            # FAISS L2 distance with normalized embeddings → convert to similarity %
            relevance = f"{max(0.0, 1.0 - score / 2) * 100:.1f}%"
            parts.append(f"[{src} — Page {page}]\n{doc.page_content}")
            sources.append({
                "source": src,
                "page": page,
                "relevance": relevance,
                "snippet": doc.page_content[:250] + "…" if len(doc.page_content) > 250 else doc.page_content,
            })
        return "\n\n---\n\n".join(parts), sources

    def _build_messages(self, system: str, question: str, history: list[dict]) -> list:
        messages = [SystemMessage(content=system)]
        for turn in history[-6:]:  # last 3 exchanges
            cls = HumanMessage if turn["role"] == "user" else AIMessage
            messages.append(cls(content=turn["content"]))
        messages.append(HumanMessage(content=question))
        return messages

    def stream_query(self, question: str, history: list[dict], k: int = 5):
        """Returns (stream_iterator, sources_list)."""
        docs = self.vector_store.search(question, k=k)
        context, sources = self._format_context(docs)
        messages = self._build_messages(_SYSTEM_PROMPT.format(context=context), question, history)
        return self.llm.stream(messages), sources

    def summarize_paper(self, source_name: str, k: int = 20):
        """Retrieve many chunks from a specific paper and summarize."""
        docs = self.vector_store.search(
            f"main contribution methodology results conclusion of {source_name}", k=k
        )
        # Filter to only chunks from the target paper
        paper_docs = [d for d, _ in docs if d.metadata.get("source") == source_name]
        if not paper_docs:
            paper_docs = [d for d, _ in docs]  # fallback

        context = "\n\n".join(d.page_content for d in paper_docs[:15])
        messages = [
            SystemMessage(content=_SUMMARY_PROMPT.format(context=context)),
            HumanMessage(content=f"Please summarize the paper: {source_name}"),
        ]
        return self.llm.stream(messages)
