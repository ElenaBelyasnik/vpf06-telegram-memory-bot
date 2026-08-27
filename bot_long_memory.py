#!/usr/bin/env python3
"""
Telegram-бот с длинной памятью на aiogram 3.x, OpenAI-совместимом API (ProxyAPI) и ChromaDB.

Бот позволяет загружать файлы (PDF, TXT, DOCX), извлекает текст, разбивает на чанки,
создаёт эмбеддинги и сохраняет в векторную базу ChromaDB. При вопросе бот ищет
релевантные фрагменты в базе и отвечает на основе загруженных документов.

Запуск: python bot_long_memory.py
"""

import asyncio
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Dict, List

import aiohttp
from aiogram import Bot, Dispatcher, types
from aiogram.filters import Command
from aiogram.types import Message, BufferedInputFile
from openai import OpenAI
from dotenv import load_dotenv
import chromadb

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

# Настройки ChromaDB
MEMORY_DIR = Path("./memory")
MEMORY_DIR.mkdir(exist_ok=True)

# Настройки чанкинга
CHUNK_SIZE = 500        # размер чанка в символах
CHUNK_OVERLAP = 50      # перекрытие между чанками

# Количество релевантных документов для поиска
TOP_K = 5

# Системный промпт — бот отвечает строго на основе документов
SYSTEM_PROMPT = (
    "Ты — помощник, который отвечает на вопросы строго на основе предоставленных "
    "документов. Если ответ содержится в документах — дай развёрнутый ответ. "
    "Если ответ не найден в документах — честно скажи, что информации недостаточно, "
    "и не выдумывай ответ. Отвечай на языке пользователя."
)

# ---------------------------------------------------------------------------
# 4. Инициализация клиентов OpenAI и ChromaDB
# ---------------------------------------------------------------------------
# Клиент для чат-комплитионс
if OPENAI_BASE_URL:
    chat_client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
else:
    chat_client = OpenAI(api_key=OPENAI_API_KEY)

# Клиент для эмбеддингов (используем тот же base_url)
if OPENAI_BASE_URL:
    embed_client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
else:
    embed_client = OpenAI(api_key=OPENAI_API_KEY)

# Embedding модель
EMBEDDING_MODEL = "text-embedding-3-small"

logger.info(f"Chat client инициализирован: model={OPENAI_MODEL}")
logger.info(f"Embedding client инициализирован: model={EMBEDDING_MODEL}")

# ChromaDB PersistentClient — сохраняет данные в ./memory
chroma_client = chromadb.PersistentClient(path=str(MEMORY_DIR))

logger.info(f"ChromaDB PersistentClient инициализирован: path={MEMORY_DIR}")

# ---------------------------------------------------------------------------
# 5. Вспомогательные функции
# ---------------------------------------------------------------------------
def get_user_collection(user_id: int) -> chromadb.Collection:
    """
    Возвращает коллекцию ChromaDB для указанного пользователя.
    Если коллекция не существует — создаёт новую.
    """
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
    """
    Разбивает текст на чанки заданного размера с перекрытием.
    
    Args:
        text: исходный текст
        chunk_size: размер чанка (по умолчанию 500)
        overlap: перекрытие между чанками (по умолчанию 50)
    
    Returns:
        Список строк-чанков
    """
    if not text or not text.strip():
        return []
    
    chunks = []
    start = 0
    text_len = len(text)
    
    while start < text_len:
        end = start + chunk_size
        chunk = text[start:end]
        
        # Если это не последний чанк, пытаемся разбить по предложению
        if end < text_len:
            # Ищем конец предложения внутри чанка
            last_period = chunk.rfind(".")
            last_newline = chunk.rfind("\n")
            split_point = max(last_period, last_newline)
            
            if split_point > chunk_size * 0.5:  # не режем слишком рано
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
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(file_path))
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        return text
    except ImportError:
        logger.error("Модуль pypdf не установлен. pip install pypdf")
        raise RuntimeError("Для работы с PDF необходим модуль pypdf")
    except Exception as e:
        logger.error(f"Ошибка парсинга PDF: {e}")
        raise RuntimeError(f"Не удалось извлечь текст из PDF: {e}")


def extract_text_from_docx(file_path: Path) -> str:
    """Извлекает текст из DOCX-файла."""
    try:
        from docx import Document
        doc = Document(str(file_path))
        text = "\n".join([para.text for para in doc.paragraphs])
        return text
    except ImportError:
        logger.error("Модуль python-docx не установлен. pip install python-docx")
        raise RuntimeError("Для работы с DOCX необходим модуль python-docx")
    except Exception as e:
        logger.error(f"Ошибка парсинга DOCX: {e}")
        raise RuntimeError(f"Не удалось извлечь текст из DOCX: {e}")


def extract_text_from_txt(file_path: Path) -> str:
    """Извлекает текст из TXT-файла."""
    try:
        text = file_path.read_text(encoding="utf-8")
        return text
    except UnicodeDecodeError:
        # Пробуем другую кодировку
        try:
            text = file_path.read_text(encoding="cp1251")
            return text
        except Exception as e:
            logger.error(f"Ошибка чтения TXT: {e}")
            raise RuntimeError(f"Не удалось прочитать TXT-файл: {e}")


def extract_text_from_file(file_path: Path) -> str:
    """
    Извлекает текст из файла в зависимости от формата.
    
    Поддерживаемые форматы: .pdf, .txt, .docx
    """
    ext = file_path.suffix.lower()
    
    if ext == ".pdf":
        return extract_text_from_pdf(file_path)
    elif ext == ".docx":
        return extract_text_from_docx(file_path)
    elif ext in (".txt", ".text", ".log"):
        return extract_text_from_txt(file_path)
    else:
        supported = ", ".join([".pdf", ".txt", ".docx"])
        raise ValueError(
            f"Формат '{ext}' не поддерживается. "
            f"Поддерживаемые форматы: {supported}"
        )


async def download_file(bot: Bot, file_id: str) -> Path:
    """
    Скачивает файл из Telegram по file_id и возвращает путь к временному файлу.
    """
    file = await bot.get_file(file_id)
    ext = Path(file.file_path).suffix if file.file_path else ".bin"
    
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False, dir=str(MEMORY_DIR)) as f:
        temp_path = Path(f.name)
    
    await bot.download_file(file.file_path, str(temp_path))
    logger.info(f"Файл скачан: {temp_path}")
    return temp_path


def create_embeddings(texts: List[str]) -> List[List[float]]:
    """
    Создаёт эмбеддинги для списка текстов через OpenAI API.
    
    Args:
        texts: список текстовых строк
    
    Returns:
        Список векторов эмбеддингов
    """
    if not texts:
        return []
    
    try:
        response = embed_client.embeddings.create(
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
# 6. Загрузка файла в базу знаний
# ---------------------------------------------------------------------------
def load_file_to_db(file_path: Path, user_id: int) -> str:
    """
    Загружает текст из файла в векторную базу ChromaDB для пользователя.
    
    1. Извлекает текст из файла
    2. Разбивает на чанки
    3. Создаёт эмбеддинги
    4. Сохраняет в ChromaDB
    
    Args:
        file_path: путь к загруженному файлу
        user_id: идентификатор пользователя
    
    Returns:
        Сообщение о результате загрузки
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
# 7. Поиск и ответ на вопрос
# ---------------------------------------------------------------------------
def ask_with_context(user_id: int, question: str) -> str:
    """
    Ищет релевантные фрагменты в базе и формирует ответ модели.
    
    1. Создаёт эмбеддинг вопроса
    2. Ищет похожие фрагменты в ChromaDB
    3. Формирует контекст из найденных фрагментов
    4. Отправляет запрос к модели с контекстом
    
    Args:
        user_id: идентификатор пользователя
        question: вопрос пользователя
    
    Returns:
        Ответ модели
    """
    collection = get_user_collection(user_id)
    total = collection.count()
    
    # Если база пуста — сообщаем об этом
    if total == 0:
        return (
            "⚠️ База знаний пуста.\n\n"
            "Загрузите файл (PDF, TXT или DOCX), и я смогу отвечать "
            "на вопросы по его содержимому."
        )
    
    # Шаг 1: Создаём эмбеддинг вопроса
    try:
        embed_response = embed_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=question,
        )
        question_embedding = embed_response.data[0].embedding
    except Exception as e:
        logger.error(f"Ошибка эмбеддинга вопроса: {e}")
        return "⚠️ Ошибка при обработке вопроса. Попробуйте позже."
    
    # Шаг 2: Поиск релевантных фрагментов
    try:
        results = collection.query(
            query_embeddings=[question_embedding],
            n_results=TOP_K,
            include=["documents", "distances"],
        )
    except Exception as e:
        logger.error(f"Ошибка поиска в ChromaDB: {e}")
        return "⚠️ Ошибка при поиске в базе знаний."
    
    # Извлекаем найденные документы
    documents = results.get("documents", [[]])[0]
    distances = results.get("distances", [[]])[0]
    
    if not documents:
        return (
            "⚠️ Релевантная информация не найдена.\n\n"
            "Попробуйте переформулировать вопрос или загрузите новый документ."
        )
    
    # Формируем контекст из найденных фрагментов
    context_parts = []
    for i, doc in enumerate(documents):
        # Показываем релевантность (чем меньше distance — тем лучше)
        context_parts.append(f"[Документ {i + 1}]:\n{doc}")
    
    context = "\n---\n".join(context_parts)
    logger.info(f"Найдено {len(documents)} релевантных фрагментов")
    
    # Шаг 3: Формируем запрос к модели
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Вот контекст из загруженных документов:\n\n"
                f"{context}\n\n"
                f"Вопрос: {question}\n\n"
                f"Ответьте на вопрос строго на основе предоставленных документов."
            ),
        },
    ]
    
    # Шаг 4: Отправляем запрос к модели
    try:
        response = chat_client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=messages,
            temperature=TEMPERATURE,
        )
        answer = response.choices[0].message.content if response.choices else ""
        return answer or "⚠️ Модель не вернула ответ."
    except Exception as e:
        logger.error(f"Ошибка запроса к модели: {e}")
        return "⚠️ Ошибка при генерации ответа. Попробуйте позже."


# ---------------------------------------------------------------------------
# 8. Создание и настройка бота и диспетчера
# ---------------------------------------------------------------------------
bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()

# ---------------------------------------------------------------------------
# 9. Обработчики команд
# ---------------------------------------------------------------------------
@dp.message(Command("start"))
async def cmd_start(message: Message) -> None:
    """Обработка команды /start — приветствие и сброс базы знаний."""
    user_id = message.from_user.id
    # Очищаем коллекцию ChromaDB
    try:
        collection_name = f"user_{user_id}"
        chroma_client.delete_collection(name=collection_name)
        logger.info(f"Коллекция {collection_name} удалена")
    except Exception:
        pass  # Коллекция могла ещё не существовать
    
    await message.answer(
        "🤖 *Бот с длинной памятью*\n\n"
        f"Я работаю с {TOP_K} векторной базой ChromaDB и "
        f"LLM ({OPENAI_MODEL}).\n\n"
        "Можно загрузить файл (PDF, TXT, DOCX) и задавать вопросы по его содержимому.\n\n"
        "Доступные команды:\n"
        "/start — начать диалог и очистить базу знаний\n"
        "/clear — очистить базу знаний\n"
        "/help — показать описание функционала"
    )


@dp.message(Command("clear"))
async def cmd_clear(message: Message) -> None:
    """Обработка команды /clear — очистка базы знаний."""
    user_id = message.from_user.id
    try:
        collection_name = f"user_{user_id}"
        chroma_client.delete_collection(name=collection_name)
        logger.info(f"Коллекция {collection_name} очищена")
        await message.answer("✅ База знаний очищена.")
    except Exception:
        await message.answer("База знаний уже пуста.")


@dp.message(Command("help"))
async def cmd_help(message: Message) -> None:
    """Обработка команды /help — описание функционала бота."""
    await message.answer(
        "🤖 *Бот с длинной памятью*\n\n"
        "Я работаю с векторной базой ChromaDB и нейросетью. "
        f"Модель: {OPENAI_MODEL}.\n\n"
        "Как пользоваться:\n"
        "1. Загрузите файл (PDF, TXT, DOCX)\n"
        "2. Я извлеку текст и сохраню в базе знаний\n"
        "3. Задайте вопрос — я отвечу на основе документа\n\n"
        "Доступные команды:\n"
        "/start — начать диалог и очистить базу знаний\n"
        "/clear — очистить базу знаний\n"
        "/help — показать это сообщение"
    )


# ---------------------------------------------------------------------------
# 10. Обработка загруженных файлов
# ---------------------------------------------------------------------------
@dp.message(lambda msg: msg.document and msg.document.mime_type)
async def handle_file(message: Message) -> None:
    """
    Обработка загруженных файлов.
    
    Поддерживаемые форматы:
    - application/pdf — PDF-файлы
    - application/vnd.openxmlformats-officedocument.wordprocessingml.document — DOCX
    - text/plain — TXT-файлы
    """
    user_id = message.from_user.id
    doc = message.document
    
    # Определяем MIME-тип
    mime_type = doc.mime_type
    file_name = doc.file_name or "unknown"
    
    logger.info(f"Пользователь {user_id} загрузил файл: {file_name} ({mime_type})")
    
    # Проверяем поддерживаемый формат
    supported_mimes = {
        "application/pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "text/plain",
    }
    
    if mime_type not in supported_mimes:
        await message.answer(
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
        await message.answer("❌ Не удалось скачать файл. Попробуйте позже.")
        return
    
    # Загружаем в базу знаний
    try:
        result = load_file_to_db(temp_path, user_id)
        await message.answer(result)
    except ValueError as e:
        await message.answer(f"❌ {e}")
    except RuntimeError as e:
        await message.answer(f"❌ {e}")
    except Exception as e:
        logger.error(f"Ошибка загрузки файла: {e}")
        await message.answer("❌ Произошла ошибка при обработке файла.")
    finally:
        # Удаляем временный файл
        try:
            temp_path.unlink(missing_ok=True)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 11. Основной обработчик сообщений (вопросы)
# ---------------------------------------------------------------------------
@dp.message(lambda msg: msg.text and not msg.text.startswith("/"))
async def handle_question(message: Message) -> None:
    """
    Основной обработчик текстовых сообщений.
    
    Бот ищет релевантные фрагменты в базе знаний и отвечает на основе документов.
    """
    user_id = message.from_user.id
    question = message.text
    
    logger.info(f"Пользователь {user_id}: {question}")
    
    # Отправляем индикатор набора текста
    try:
        await message.answer_chat_action(action="typing")
    except Exception:
        pass
    
    # Запрашиваем ответ с контекстом
    answer = ask_with_context(user_id, question)
    logger.info(f"Бот (user {user_id}): {answer[:100]}...")
    
    await message.answer(answer)


# ---------------------------------------------------------------------------
# 12. Запуск бота
# ---------------------------------------------------------------------------
async def main() -> None:
    """Точка входа: запускает polling бота."""
    logger.info("🚀 Запуск Telegram-бота с длинной памятью...")
    logger.info(f"Модель: {OPENAI_MODEL}")
    logger.info(f"Embedding модель: {EMBEDDING_MODEL}")
    logger.info(f"ChromaDB путь: {MEMORY_DIR}")
    await dp.start_polling(bot)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Бот остановлен.")
