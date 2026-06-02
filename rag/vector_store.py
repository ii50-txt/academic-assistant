from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from config import EMBEDDING_MODEL


class VectorStoreManager:
    def __init__(self, embedding_model: str = EMBEDDING_MODEL):
        self._embedding_model_name = embedding_model
        self._embeddings: HuggingFaceEmbeddings | None = None  # lazy
        self._store: FAISS | None = None
        self.registry: dict[str, int] = {}

    @property
    def embeddings(self) -> HuggingFaceEmbeddings:
        if self._embeddings is None:
            self._embeddings = HuggingFaceEmbeddings(
                model_name=self._embedding_model_name,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
        return self._embeddings

    @property
    def is_ready(self) -> bool:
        return self._store is not None

    @property
    def total_chunks(self) -> int:
        return sum(self.registry.values())

    def add_documents(self, docs: list[Document], source_name: str) -> None:
        if self._store is None:
            self._store = FAISS.from_documents(docs, self.embeddings)
        else:
            self._store.add_documents(docs)
        self.registry[source_name] = len(docs)

    def search(self, query: str, k: int = 5) -> list[tuple[Document, float]]:
        if self._store is None:
            return []
        return self._store.similarity_search_with_score(query, k=k)

    def clear(self) -> None:
        self._store = None
        self.registry.clear()
