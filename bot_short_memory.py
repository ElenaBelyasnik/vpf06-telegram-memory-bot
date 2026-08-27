#!/usr/bin/env python3
"""
Telegram-бот с короткой памятью на aiogram 3.x и OpenAI-совместимым API (ProxyAPI).

Бот запоминает последние 10 сообщений (и пользователя, и бота) для каждого пользователя.
Память хранится в оперативной памяти (словарь user_id -> очередь сообщений).

Запуск: python bot_short_memory.py
"""

import asyncio
import logging
import os
from collections import deque
from typing import Dict, Deque

from aiogram import Bot, Dispatcher, types
from aiogram.filters import Command
from aiogram.types import Message
from openai import OpenAI
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# 1. Загрузка переменных окружения из .env
# ---------------------------------------------------------------------------
load_dotenv()

# ---------------------------------------------------------------------------
# 2. Настройка логирования
# ---------------------------------------------------------------------------
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
logging.basicConfig(level=logging.getLevelName(LOG_LEVEL))
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 3. Константы и настройки
# ---------------------------------------------------------------------------
BOT_TOKEN = os.getenv("BOT_TOKEN")
if not BOT_TOKEN:
    raise RuntimeError("BOT_TOKEN не найден в .env файле. Создайте .env и добавьте BOT_TOKEN.")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY не найден в .env файле. Создайте .env и добавьте OPENAI_API_KEY.")

OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.7"))

# Максимальное количество сообщений в памяти для каждого пользователя
MAX_MEMORY = 10

# Системный промпт — определяет поведение бота
SYSTEM_PROMPT = (
    "Ты — дружелюбный и полезный Telegram-бот. "
    "Отвечай кратко, по делу и на русском языке. "
    "Если пользователь задаёт вопрос на другую тему, отвечай вежливо и в рамках своих возможностей."
)

# ---------------------------------------------------------------------------
# 4. Инициализация клиента OpenAI
# ---------------------------------------------------------------------------
# Создаём клиент с параметрами из .env
if OPENAI_BASE_URL:
    client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
else:
    client = OpenAI(api_key=OPENAI_API_KEY)

logger.info(f"OpenAI client инициализирован: model={OPENAI_MODEL}, temperature={TEMPERATURE}")

# ---------------------------------------------------------------------------
# 5. Память бота (словарь: user_id -> очередь сообщений)
# ---------------------------------------------------------------------------
# Каждый пользователь хранит до MAX_MEMORY последних сообщений в формате OpenAI:
# [{"role": "user" | "assistant" | "system", "content": "..."}]
memory: Dict[int, Deque[dict]] = {}

# ---------------------------------------------------------------------------
# 6. Функция запроса к языковой модели
# ---------------------------------------------------------------------------
def ask_llm(messages: list[dict]) -> str:
    """
    Отправляет список сообщений в OpenAI-совместимую модель и возвращает ответ.

    Args:
        messages: список сообщений в формате OpenAI API
                  [{"role": "system"/"user"/"assistant", "content": "..."}]

    Returns:
        Строка с ответом модели
    """
    try:
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=messages,
            temperature=TEMPERATURE,
        )
        # Извлекаем текст ответа из первого выбора
        content = response.choices[0].message.content if response.choices else ""
        return content or ""
    except Exception as e:
        logger.error(f"Ошибка запроса к модели: {e}")
        return "Извините, произошла ошибка при обработке вашего запроса."


# ---------------------------------------------------------------------------
# 7. Управление памятью пользователя
# ---------------------------------------------------------------------------
def get_user_memory(user_id: int) -> Deque[dict]:
    """
    Возвращает очередь сообщений для указанного пользователя.
    Если пользователь новый — создаёт новую очередь с системным промптом.
    """
    if user_id not in memory:
        memory[user_id] = deque(maxlen=MAX_MEMORY)
        # Добавляем системный промпт в начало истории
        memory[user_id].append({"role": "system", "content": SYSTEM_PROMPT})
        logger.info(f"Создана новая память для пользователя {user_id}")
    return memory[user_id]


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
    """Обработка команды /start — приветствие и очистка памяти."""
    await message.answer(
        "Привет! Я бот с короткой памятью. "
        f"Я помню последние {MAX_MEMORY} сообщений нашего диалога.\n\n"
        "Просто напишите мне сообщение, и я отвечу!"
    )
    # Сбрасываем память при команде /start
    memory[message.from_user.id] = deque(maxlen=MAX_MEMORY)
    memory[message.from_user.id].append({"role": "system", "content": SYSTEM_PROMPT})


@dp.message(Command("help"))
async def cmd_help(message: Message) -> None:
    """Обработка команды /help — описание функционала бота."""
    await message.answer(
        "🤖 *Бот с короткой памятью*\n\n"
        "Я общаюсь с вами, используя нейросеть, и помню последние "
        f"{MAX_MEMORY} сообщений нашего диалога.\n\n"
        "Доступные команды:\n"
        "/start — начать диалог и сбросить память\n"
        "/clear — очистить историю диалога\n"
        "/help — показать это сообщение\n\n"
        "Просто напишите сообщение, и я отвечу!"
    )


@dp.message(Command("clear"))
async def cmd_clear(message: Message) -> None:
    """Обработка команды /clear — очистка памяти пользователя."""
    user_id = message.from_user.id
    if user_id in memory:
        memory[user_id] = deque(maxlen=MAX_MEMORY)
        memory[user_id].append({"role": "system", "content": SYSTEM_PROMPT})
        await message.answer("Память очищена. Наш диалог начинается заново.")
    else:
        await message.answer("Память уже пуста.")


# ---------------------------------------------------------------------------
# 10. Основной обработчик сообщений
# ---------------------------------------------------------------------------
@dp.message()
async def handle_message(message: Message) -> None:
    """
    Основной обработчик текстовых сообщений.

    Логика работы:
    1. Сохраняем сообщение пользователя в историю.
    2. Формируем запрос к модели: системный промпт + история + текущее сообщение.
    3. Отправляем ответ модели пользователю.
    4. Сохраняем ответ модели в историю.
    """
    user_id = message.from_user.id
    user_text = message.text

    # 1. Получаем (или создаём) память пользователя
    user_mem = get_user_memory(user_id)

    # 2. Сохраняем сообщение пользователя в историю
    user_mem.append({"role": "user", "content": user_text})
    logger.info(f"Пользователь {user_id}: {user_text}")

    # 3. Формируем список сообщений для запроса к модели
    #    Берём ВСЮ историю (до maxlen) + текущее сообщение уже добавлено
    messages = list(user_mem)

    # 4. Отправляем запрос к модели
    answer = ask_llm(messages)

    # 5. Сохраняем ответ модели в историю
    user_mem.append({"role": "assistant", "content": answer})
    logger.info(f"Бот (user {user_id}): {answer[:100]}...")

    # 6. Отправляем ответ пользователю
    await message.answer(answer)


# ---------------------------------------------------------------------------
# 11. Запуск бота
# ---------------------------------------------------------------------------
async def main() -> None:
    """Точка входа: запускает polling бота."""
    logger.info("🚀 Запуск Telegram-бота с короткой памятью...")
    await dp.start_polling(bot)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Бот остановлен.")
