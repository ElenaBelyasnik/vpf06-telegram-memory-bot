#!/usr/bin/env python3
"""
Telegram-бот с комбинированной памятью (короткая + длинная) на aiogram 3.x,
OpenAI-совместимом API (ProxyAPI) и ChromaDB.

Короткая память: последние 10 сообщений диалога для каждого пользователя.
Длинная память: векторная база ChromaDB на основе загруженных документов (PDF, TXT, DOCX).

При ответе бот:
- Ищет релевантные фрагменты в векторной базе (долгая память)
- Добавляет историю диалога (короткая память)
- Формирует запрос к модели с контекстом документов и историей
- Если контекст не найден — отвечает на основе истории и общих знаний

Запуск: python bot_dual_memory.py
"""

import asyncio
import logging
import os
import tempfile
from collections import deque
from functools import wraps
from pathlib import Path
from typing import Dict, Deque, List

from aiogram import Bot, Dispatcher, types
from aiogram.exceptions import TelegramNetworkError
from aiogram.filters import Command
from aiogram.types import Message
from openai import OpenAI
from dotenv import load_dotenv
import chromadb
import aiohttp

# Опциональные импорты для работы с файлами
try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

try:
    from docx import Document
except ImportError:
    Document = None

# ---------------------------------------------------------------------------
# 0. Вспомогательные функции для работы с сетью
# ---------------------------------------------------------------------------
async def safe_send_message(message: Message, text: str) -> bool:
    """
    Безопасно отправляет сообщение с обработкой сетевых ошибок.
    
    Returns:
        True если сообщение отправлено успешно, False в случае ошибки
    """
    try:
        await message.answer(text)
        return True
    except TelegramNetworkError as e:
        logger.error(f"Ошибка отправки сообщения: {e}")
        try:
            await message.answer("⚠️ Произошла сетевая ошибка. Попробуйте позже.")
        except Exception:
            pass
        return False
    except Exception as e:
        logger.error(f"Неожиданная ошибка при отправке: {e}")
        return False


# ---------------------------------------------------------------------------
# 0.1. Декоратор для повторных попыток при сетевых ошибках
# ---------------------------------------------------------------------------
def retry_on_network_error(max_retries: int = 3, delay: float = 1.0):
    """
    Декоратор для повторных попыток при сетевых ошибках.
    
    Args:
        max_retries: максимальное количество попыток
        delay: задержка между попытками в секундах
    """
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            for attempt in range(max_retries):
                try:
                    return await func(*args, **kwargs)
                except (TelegramNetworkError, aiohttp.ClientError, OSError) as e:
                    if attempt < max_retries - 1:
                        logger.warning(f"Сетевая ошибка (попытка {attempt + 1}/{max_retries}): {e}. Повтор через {delay} сек...")
                        await asyncio.sleep(delay)
                    else:
                        logger.error(f"Не удалось выполнить {func.__name__} после {max_retries} попыток: {e}")
                        raise
        return wrapper
    return decorator

# ---------------------------------------------------------------------------
# 1. Загрузка переменных окружения из .env
# ---------------------------------------------------------------------------
load_dotenv()

# ---------------------------------------------------------------------------
# 2. Настройка логирования
# ---------------------------------------------------------------------------
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
logging.basicConfig(
    level=logging.getLevelName(LOG_LEVEL),
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 3. Константы и настройки
# ---------------------------------------------------------------------------
BOT_TOKEN = os.getenv("BOT_TOKEN")
if not BOT_TOKEN:
    raise RuntimeError("BOT_TOKEN не найден в .env файле.")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY не найден в .env файле.")

OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.7"))

# Короткая память: максимальное количество сообщений
MAX_MEMORY = 10

# Длинная память: настройки ChromaDB
MEMORY_DIR = Path("./memory")
MEMORY_DIR.mkdir(exist_ok=True)

# Настройки чанкинга
CHUNK_SIZE = 500        # размер чанка в символах
CHUNK_OVERLAP = 50      # перекрытие между чанками

# Количество релевантных документов для поиска
TOP_K = 5

# Embedding модель
EMBEDDING_MODEL = "text-embedding-3-small"

# Системный промпт — комбинированный
SYSTEM_PROMPT = (
    "Ты — дружелюбный и полезный Telegram-бот с комбинированной памятью.\n\n"
    "У тебя есть два типа памяти:\n"
    "1. **Короткая память** — последние 10 сообщений диалога (для контекста разговора)\n"
    "2. **Длинная память** — загруженные пользователем документы (PDF, TXT, DOCX)\n\n"
    "Если в сообщении есть контекст из загруженных документов, "
    "используй его для ответа. Если документов нет или информация не найдена — "
    "отвечай на основе истории диалога и общих знаний. "
    "Отвечай кратко, по делу и на языке пользователя."
)

# ---------------------------------------------------------------------------
# 4. Инициализация клиентов OpenAI и ChromaDB
# ---------------------------------------------------------------------------
# Общий клиент OpenAI (используется и для чата, и для эмбеддингов)
if OPENAI_BASE_URL:
    client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
else:
    client = OpenAI(api_key=OPENAI_API_KEY)

# ChromaDB PersistentClient — сохраняет данные в ./memory
chroma_client = chromadb.PersistentClient(path=str(MEMORY_DIR))

logger.info(f"OpenAI client инициализирован: model={OPENAI_MODEL}, temperature={TEMPERATURE}")
logger.info(f"Embedding model: {EMBEDDING_MODEL}")
logger.info(f"ChromaDB путь: {MEMORY_DIR}")

# ---------------------------------------------------------------------------
# 5. Короткая память (словарь: user_id -> очередь сообщений)
# ---------------------------------------------------------------------------
memory: Dict[int, Deque[dict]] = {}


def get_user_memory(user_id: int) -> Deque[dict]:
    """
    Возвращает очередь сообщений для указанного пользователя.
    Если пользователь новый — создаёт новую очередь с системным промптом.
    """
    if user_id not in memory:
        memory[user_id] = deque(maxlen=MAX_MEMORY)
        memory[user_id].append({"role": "system", "content": SYSTEM_PROMPT})
        logger.info(f"Создана новая короткая память для пользователя {user_id}")
    return memory[user_id]


# ---------------------------------------------------------------------------
# 6. Длинная память (ChromaDB)
# ---------------------------------------------------------------------------
def get_user_collection(user_id: int) -> chromadb.Collection:
    """Возвращает коллекцию ChromaDB для пользователя, создаёт если нет."""
    collection_name = f"user_{user_id}"
    try:
        return chroma_client.get_collection(name=collection_name)
    except chromadb.errors.NotFoundError:
        logger.info(f"Создана новая коллекция ChromaDB для пользователя {user_id}")
        return chroma_client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Разбивает текст на чанки с перекрытием."""
    if not text or not text.strip():
        return []

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = start + chunk_size
        chunk = text[start:end]

        if end < text_len:
            last_period = chunk.rfind(".")
            last_newline = chunk.rfind("\n")
            split_point = max(last_period, last_newline)

            if split_point > chunk_size * 0.5:
                chunk = chunk[:split_point + 1]
                start = start + split_point + 1 - overlap
            else:
                start = end - overlap
        else:
            start = end

        if chunk.strip():
            chunks.append(chunk.strip())

    logger.info(f"Текст разбит на {len(chunks)} чанков")
    return chunks


def extract_text_from_pdf(file_path: Path) -> str:
    """Извлекает текст из PDF-файла."""
    if PdfReader is None:
        logger.error("Модуль pypdf не установлен. pip install pypdf")
        raise RuntimeError("Для работы с PDF необходим модуль pypdf")
    try:
        reader = PdfReader(str(file_path))
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        return text
    except Exception as e:
        logger.error(f"Ошибка парсинга PDF: {e}")
        raise RuntimeError(f"Не удалось извлечь текст из PDF: {e}")


def extract_text_from_docx(file_path: Path) -> str:
    """Извлекает текст из DOCX-файла."""
    if Document is None:
        logger.error("Модуль python-docx не установлен. pip install python-docx")
        raise RuntimeError("Для работы с DOCX необходим модуль python-docx")
    try:
        doc = Document(str(file_path))
        text = "\n".join([para.text for para in doc.paragraphs])
        return text
    except Exception as e:
        logger.error(f"Ошибка парсинга DOCX: {e}")
        raise RuntimeError(f"Не удалось извлечь текст из DOCX: {e}")


def extract_text_from_txt(file_path: Path) -> str:
    """Извлекает текст из TXT-файла."""
    try:
        text = file_path.read_text(encoding="utf-8")
        return text
    except UnicodeDecodeError:
        try:
            text = file_path.read_text(encoding="cp1251")
            return text
        except Exception as e:
            logger.error(f"Ошибка чтения TXT: {e}")
            raise RuntimeError(f"Не удалось прочитать TXT-файл: {e}")


def extract_text_from_file(file_path: Path) -> str:
    """Извлекает текст из файла в зависимости от формата."""
    ext = file_path.suffix.lower()

    if ext == ".pdf":
        return extract_text_from_pdf(file_path)
    elif ext == ".docx":
        return extract_text_from_docx(file_path)
    elif ext in (".txt", ".text", ".log"):
        return extract_text_from_txt(file_path)
    else:
        supported = ", ".join([".pdf", ".txt", ".docx"])
        raise ValueError(f"Формат '{ext}' не поддерживается. Поддерживаемые форматы: {supported}")


async def download_file(bot: Bot, file_id: str) -> Path:
    """Скачивает файл из Telegram по file_id."""
    file = await bot.get_file(file_id)
    ext = Path(file.file_path).suffix if file.file_path else ".bin"

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False, dir=str(MEMORY_DIR)) as f:
        temp_path = Path(f.name)

    if not file.file_path:
        raise RuntimeError("Не удалось определить путь файла в Telegram")

    await bot.download_file(file.file_path, str(temp_path))
    logger.info(f"Файл скачан: {temp_path}")
    return temp_path


def create_embeddings(texts: List[str]) -> List[List[float]]:
    """Создаёт эмбеддинги для списка текстов через OpenAI API."""
    if not texts:
        return []

    try:
        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=texts,
        )
        embeddings = [item.embedding for item in response.data]
        logger.info(f"Создано {len(embeddings)} эмбеддингов")
        return embeddings
    except Exception as e:
        logger.error(f"Ошибка создания эмбеддингов: {e}")
        raise RuntimeError(f"Не удалось создать эмбеддинги: {e}")


# ---------------------------------------------------------------------------
# 7. Загрузка файла в базу знаний (длинная память)
# ---------------------------------------------------------------------------
def load_file_to_db(file_path: Path, user_id: int) -> str:
    """
    Загружает текст из файла в векторную базу ChromaDB.
    
    1. Извлекает текст из файла
    2. Разбивает на чанки
    3. Создаёт эмбеддинги
    4. Сохраняет в ChromaDB
    """
    collection = get_user_collection(user_id)

    # Шаг 1: Извлечение текста
    logger.info(f"Извлечение текста из файла: {file_path}")
    text = extract_text_from_file(file_path)

    if not text.strip():
        return "⚠️ Файл пустой или не удалось извлечь текст."

    logger.info(f"Извлечено {len(text)} символов")

    # Шаг 2: Чанкирование
    chunks = chunk_text(text)

    if not chunks:
        return "⚠️ Не удалось разбить текст на чанки."

    # Шаг 3: Создание эмбеддингов
    logger.info("Создание эмбеддингов...")
    embeddings = create_embeddings(chunks)

    # Шаг 4: Сохранение в ChromaDB
    ids = [f"chunk_{i}" for i in range(len(chunks))]
    collection.upsert(ids=ids, embeddings=embeddings, documents=chunks)

    total = collection.count()
    logger.info(f"Сохранено {len(chunks)} чанков. Всего в базе: {total}")

    return (
        f"✅ Файл успешно загружен!\n\n"
        f"📄 Извлечено символов: {len(text)}\n"
        f"📊 Создано чанков: {len(chunks)}\n"
        f"💾 Всего документов в базе: {total}\n\n"
        "Теперь задайте вопрос по содержимому файла."
    )


# ---------------------------------------------------------------------------
# 8. Поиск контекста в длинной памяти
# ---------------------------------------------------------------------------
def search_context(user_id: int, query: str) -> tuple[bool, str]:
    """
    Ищет релевантные фрагменты в векторной базе ChromaDB.
    
    Returns:
        (found, context_text) — найден ли контекст и сам контекст
    """
    collection = get_user_collection(user_id)
    total = collection.count()

    if total == 0:
        return False, ""

    # Эмбеддинг запроса
    try:
        embed_response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=query,
        )
        query_embedding = embed_response.data[0].embedding
    except Exception as e:
        logger.error(f"Ошибка эмбеддинга запроса: {e}")
        return False, ""

    # Поиск
    try:
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=TOP_K,
            include=["documents", "distances"],
        )
    except Exception as e:
        logger.error(f"Ошибка поиска в ChromaDB: {e}")
        return False, ""

    documents = results.get("documents", [[]])[0]

    if not documents:
        return False, ""

    # Формируем контекст
    context_parts = []
    for i, doc in enumerate(documents):
        context_parts.append(f"[Документ {i + 1}]:\n{doc}")

    context = "\n---\n".join(context_parts)
    logger.info(f"Найдено {len(documents)} релевантных фрагментов")

    return True, context


# ---------------------------------------------------------------------------
# 9. Формирование запроса к модели с комбинированной памятью
# ---------------------------------------------------------------------------
def build_request(
    user_id: int,
    user_message: str,
    doc_context: str,
    has_context: bool,
) -> tuple[list[dict], str]:
    """
    Формирует список сообщений для запроса к модели.
    
    Returns:
        Кортеж из двух элементов:
        - messages: список сообщений в формате OpenAI API
        - user_content: текст сообщения пользователя с контекстом или без
    
    Структура запроса:
    - system: системный промпт
    - history: история диалога (короткая память)
    - user: текущее сообщение + контекст документов (если найден)
    """
    messages = []

    # Системный промпт
    messages.append({"role": "system", "content": SYSTEM_PROMPT})

    # Короткая память: история диалога
    user_mem = get_user_memory(user_id)
    for msg in user_mem:
        messages.append(msg)

    # Длинная память: контекст документов
    if has_context and doc_context:
        user_content = (
            f"Вот контекст из загруженных документов:\n\n"
            f"{doc_context}\n\n"
            f"Вопрос: {user_message}\n\n"
            f"Используй информацию из документов для ответа."
        )
    else:
        user_content = user_message

    return messages, user_content


# ---------------------------------------------------------------------------
# 10. Запрос к модели
# ---------------------------------------------------------------------------
def ask_llm(messages: list[dict], user_content: str) -> str:
    """Отправляет запрос к модели и возвращает ответ."""
    # Обновляем последнее сообщение пользователя с контекстом
    messages[-1]["content"] = user_content

    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=messages,  # type: ignore[arg-type]
        temperature=TEMPERATURE,
    )
    content = response.choices[0].message.content if response.choices else ""
    return content or ""


# ---------------------------------------------------------------------------
# 11. Создание и настройка бота и диспетчера
# ---------------------------------------------------------------------------
bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()


# ---------------------------------------------------------------------------
# 12. Обработчики команд
# ---------------------------------------------------------------------------
@dp.message(Command("start"))
async def cmd_start(message: Message) -> None:
    """Обработка команды /start — приветствие, сброс короткой памяти."""
    user_id = message.from_user.id if message.from_user else 0

    # Сброс короткой памяти
    memory[user_id] = deque(maxlen=MAX_MEMORY)
    memory[user_id].append({"role": "system", "content": SYSTEM_PROMPT})

    await safe_send_message(
        message,
        "🤖 *Бот с комбинированной памятью*\n\n"
        f"Я помню последние {MAX_MEMORY} сообщений нашего диалога (короткая память)\n"
        f"и могу отвечать на вопросы по загруженным документам (долгая память).\n\n"
        f"Модель: {OPENAI_MODEL}\n\n"
        "Как пользоваться:\n"
        "1. Загрузите файл (PDF, TXT, DOCX) — я сохраню его в базе знаний\n"
        "2. Задайте вопрос — я отвечу на основе документов и истории диалога\n\n"
        "Доступные команды:\n"
        "/start — начать диалог и сбросить короткую память\n"
        "/clear — очистить короткую память\n"
        "/help — показать описание функционала"
    )


@dp.message(Command("clear"))
async def cmd_clear(message: Message) -> None:
    """Обработка команды /clear — очистка короткой памяти (истории диалога)."""
    user_id = message.from_user.id if message.from_user else 0
    memory[user_id] = deque(maxlen=MAX_MEMORY)
    memory[user_id].append({"role": "system", "content": SYSTEM_PROMPT})
    await safe_send_message(message, "✅ Короткая память очищена. История диалога сброшена.")


@dp.message(Command("help"))
async def cmd_help(message: Message) -> None:
    """Обработка команды /help — описание функционала бота."""
    await safe_send_message(
        message,
        "🤖 *Бот с комбинированной памятью*\n\n"
        f"Я работаю с {TOP_K} векторной базой ChromaDB и LLM ({OPENAI_MODEL}).\n\n"
        "У меня два типа памяти:\n\n"
        "📌 **Короткая память**\n"
        f"Помню последние {MAX_MEMORY} сообщений диалога для контекста.\n\n"
        "📚 **Длинная память**\n"
        "Загруженные документы (PDF, TXT, DOCX) сохраняются в векторную базу.\n"
        "При вопросе я ищу релевантные фрагменты и отвечаю на основе документов.\n\n"
        "Как пользоваться:\n"
        "1. Загрузите файл (PDF, TXT, DOCX)\n"
        "2. Задайте вопрос — я отвечу на основе документов и истории диалога\n"
        "3. Если документов нет — отвечу на основе общих знаний\n\n"
        "Доступные команды:\n"
        "/start — начать диалог и сбросить короткую память\n"
        "/clear — очистить историю диалога\n"
        "/help — показать это сообщение"
    )


# ---------------------------------------------------------------------------
# 13. Обработка загруженных файлов (длинная память)
# ---------------------------------------------------------------------------
@dp.message(lambda msg: msg.document and msg.document.mime_type)
async def handle_file(message: Message) -> None:
    """Обработка загруженных файлов — индексация в ChromaDB."""
    user_id = message.from_user.id if message.from_user else 0
    doc = message.document
    if not doc:
        await safe_send_message(message, "❌ Не удалось получить информацию о файле.")
        return

    mime_type = doc.mime_type
    file_name = doc.file_name or "unknown"

    logger.info(f"Пользователь {user_id} загрузил файл: {file_name} ({mime_type})")

    supported_mimes = {
        "application/pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "text/plain",
    }

    if mime_type not in supported_mimes:
        await safe_send_message(
            message,
            "❌ Формат файла не поддерживается.\n\n"
            "Пожалуйста, загрузите файл в одном из форматов:\n"
            "- PDF (.pdf)\n"
            "- DOCX (.docx)\n"
            "- TXT (.txt)"
        )
        return

    # Скачиваем файл
    try:
        temp_path = await download_file(bot, doc.file_id)
    except Exception as e:
        logger.error(f"Ошибка скачивания файла: {e}")
        await safe_send_message(message, "❌ Не удалось скачать файл. Попробуйте позже.")
        return

    # Загружаем в базу знаний
    try:
        result = load_file_to_db(temp_path, user_id)
        await safe_send_message(message, result)
    except ValueError as e:
        await safe_send_message(message, f"❌ {e}")
    except RuntimeError as e:
        await safe_send_message(message, f"❌ {e}")
    except Exception as e:
        logger.error(f"Ошибка загрузки файла: {e}")
        await safe_send_message(message, "❌ Произошла ошибка при обработке файла.")
    finally:
        try:
            temp_path.unlink(missing_ok=True)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 14. Основной обработчик сообщений (комбинированная память)
# ---------------------------------------------------------------------------
@dp.message(lambda msg: msg.text and not msg.text.startswith("/"))
async def handle_message(message: Message) -> None:
    """
    Основной обработчик текстовых сообщений.
    
    Логика работы:
    1. Сохраняем сообщение пользователя в короткую память.
    2. Ищем релевантные фрагменты в ChromaDB (долгая память).
    3. Формируем запрос: системный промпт + история + контекст документов + сообщение.
    4. Отправляем ответ модели и сохраняем в историю.
    """
    user_id = message.from_user.id if message.from_user else 0
    user_text = message.text
    if not user_text:
        await safe_send_message(message, "⚠️ Сообщение пустое.")
        return

    # 1. Короткая память: сохраняем сообщение
    user_mem = get_user_memory(user_id)
    user_mem.append({"role": "user", "content": user_text})
    logger.info(f"Пользователь {user_id}: {user_text}")

    # 2. Долгая память: ищем контекст в ChromaDB
    try:
        has_context, doc_context = search_context(user_id, user_text)
    except Exception as e:
        logger.error(f"Ошибка поиска контекста: {e}")
        has_context, doc_context = False, ""

    # 3. Формируем запрос к модели
    messages, user_content = build_request(user_id, user_text, doc_context, has_context)

    # 4. Отправляем индикатор набора
    try:
        await message.answer_chat_action(action="typing")  # type: ignore[attr-defined]
    except Exception:
        pass

    # 5. Запрашиваем ответ
    try:
        answer = ask_llm(messages, user_content)
    except Exception as e:
        logger.error(f"Ошибка запроса к модели: {e}")
        answer = "⚠️ Произошла ошибка при обработке запроса. Попробуйте позже."
    
    logger.info(f"Бот (user {user_id}): {answer[:100]}...")

    # 6. Сохраняем ответ в короткую память
    user_mem.append({"role": "assistant", "content": answer})

    # 7. Отправляем ответ пользователю
    try:
        await message.answer(answer)
    except TelegramNetworkError as e:
        logger.error(f"Ошибка отправки ответа: {e}")
        await safe_send_message(message, "⚠️ Произошла ошибка при отправке ответа. Попробуйте позже.")


# ---------------------------------------------------------------------------
# 15. Запуск бота
# ---------------------------------------------------------------------------
async def main() -> None:
    """Точка входа: запускает polling бота."""
    logger.info("🚀 Запуск Telegram-бота с комбинированной памятью...")
    logger.info(f"Короткая память: {MAX_MEMORY} сообщений")
    logger.info(f"Длинная память: ChromaDB ({MEMORY_DIR})")
    logger.info(f"Модель: {OPENAI_MODEL}, Embedding: {EMBEDDING_MODEL}")
    await dp.start_polling(bot)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Бот остановлен.")
