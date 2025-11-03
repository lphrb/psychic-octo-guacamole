from aiocache import Cache

cache = Cache(Cache.MEMORY)
DEFAULT_USER = "test_user"

async def fetch_history(user_id: str) -> list[dict[str, str]]:
    """Get conversation history for a user"""
    history = await cache.get(user_id)
    return history if history is not None else []

async def save_message(user_id: str, role: str, content: str):
    """Save new message to conversation history"""
    history = await fetch_history(user_id)
    history.append({"role": role, "content": content})
    await cache.set(user_id, history)
