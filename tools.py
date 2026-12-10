import os
from pathlib import Path

import chromadb
from chromadb.api.types import QueryResult
from langchain_core.documents import Document
from langchain_core.tools import BaseTool, tool
from langchain_openai import OpenAIEmbeddings

from schemas import BudgetArgs, SearchArgs

DOCUMENTS: list[Document] = [
    Document(
        id="paris-transit",
        page_content="У Парижі густа мережа метро. Для короткої поїздки згрупуй зупинки за районами й порівняй вартість окремих поїздок із денним проїзним.",
        metadata={
            "city": "Париж",
            "topic": "Транспорт"
        }
    ),
    Document(
        id="paris-museums",
        page_content="До Лувру й музею Орсе варто забронювати квитки на визначений час. Виділи кілька годин на кожен музей і заздалегідь перевір дні роботи.",
        metadata={
            "city": "Париж",
            "topic": "Музеї"
        }
    ),
    Document(
        id="paris-walks",
        page_content="Прогулянка вздовж Сени поєднує пам’ятки центру Парижа. Острів Сіте й Латинський квартал можна включити в один піший маршрут.",
        metadata={
            "city": "Париж",
            "topic": "Піші маршрути"
        }
    ),
    Document(
        id="rome-history",
        page_content="Колізей і Римський форум можна відвідати за один день. Перед плануванням маршруту перевір, які зони охоплює квиток на визначений час.",
        metadata={
            "city": "Рим",
            "topic": "Історичні пам’ятки"
        }
    ),
    Document(
        id="rome-transit",
        page_content="Центром Рима часто найзручніше пересуватися пішки. Метро допоможе дістатися від історичного центру до житла в віддалених районах.",
        metadata={
            "city": "Рим",
            "topic": "Транспорт"
        }
    ),
    Document(
        id="barcelona-sights",
        page_content="Для відвідування Сагради Фамілії та парку Ґуель зазвичай обирають визначений час входу. Заплануй їх на різний час із запасом на дорогу.",
        metadata={
            "city": "Барселона",
            "topic": "Пам’ятки"
        }
    ),
    Document(
        id="barcelona-areas",
        page_content="Готичним кварталом із вузькими вулицями зручно гуляти пішки. Для відпочинку на пляжі рушай до Барселонети й залиш час на зворотну дорогу.",
        metadata={
            "city": "Барселона",
            "topic": "Піші маршрути"
        }
    ),
    Document(
        id="trip-budget",
        page_content="Складай бюджет окремо для проживання, щоденних і разових транспортних витрат. Помнож ціну за ніч на кількість ночей і зазнач, скільки днів добових витрат враховано.",
        metadata={
            "city": "Будь-яке місто",
            "topic": "Бюджет"
        }
    ),
]


def make_tools(chroma_path: Path) -> dict[str, BaseTool]:
    # Індекс відкривається лише тоді, коли модель обирає пошук.
    @tool(args_schema=SearchArgs)
    def search_knowledge(query: str) -> QueryResult:
        """
        Знайди три найрелевантніші довідки в локальній базі за українським запитом.
        """
        embeddings = OpenAIEmbeddings(
            model="google/gemini-embedding-2",
            base_url="https://openrouter.ai/api/v1",
            api_key=os.environ["OPENROUTER_API_KEY"],
            dimensions=768,
            check_embedding_ctx_length=False,
            request_timeout=60,
        )
        collection = chromadb.PersistentClient(path=str(chroma_path)).get_or_create_collection(
            "travel_uk_gemini_embedding_2",
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
        )
        document_ids = [document.id for document in DOCUMENTS if document.id is not None]
        stored_ids = set(collection.get(ids=document_ids, include=[])["ids"])
        missing = [document for document in DOCUMENTS if document.id not in stored_ids]
        if missing:
            texts = [document.page_content for document in missing]
            collection.upsert(
                ids=[document.id for document in missing],
                documents=texts,
                embeddings=embeddings.embed_documents(texts),
                metadatas=[document.metadata for document in missing],
            )
        return collection.query(
            query_embeddings=[embeddings.embed_query(query)],
            n_results=3,
            include=["documents", "metadatas"],
        )

    @tool(args_schema=BudgetArgs)
    def calculate_budget(nights: int, nightly_eur: float, daily_eur: float = 0, transport_eur: float = 0) -> float:
        """
        Підсумуй проживання, добові витрати та транспорт у євро. Помнож добові витрати на кількість ночей.
        """
        return round(nights * (nightly_eur + daily_eur) + transport_eur, 2)

    return {item.name: item for item in (search_knowledge, calculate_budget)}
