import asyncio
import logging
from google import genai
from pydantic import SecretStr

logger = logging.getLogger(__name__)

class LLMService:
    def __init__(self, api_key: str = None, gemini_client=None):
        # If gemini_client is provided, use it. 
        # Otherwise, create a new one using the api_key.
        if gemini_client:
            self.gemini_client = gemini_client
        else:
            # Handle SecretStr if you used it in Settings, otherwise treat as raw str
            key = api_key.get_secret_value() if isinstance(api_key, SecretStr) else api_key
            self.gemini_client = genai.Client(api_key=key)

    async def generate(self, prompt: str, model="gemini-2.5-flash", max_retries=3):
        for i in range(max_retries):
            try:
                # Sử dụng asyncio.to_thread để gọi API không bị treo server
                response = await asyncio.to_thread(
                    self.gemini_client.models.generate_content,
                    model=model,
                    contents=prompt
                )
                return response.text
            except Exception as e:
                if "503" in str(e) or "UNAVAILABLE" in str(e):
                    wait_time = (i + 1) * 5
                    logger.warning(f"Gemini quá tải (503), thử lại lần {i+1} sau {wait_time}s...")
                    await asyncio.sleep(wait_time)
                else:
                    logger.error(f"Lỗi Gemini: {str(e)}")
                    raise e
        raise Exception("Gemini thất bại sau nhiều lần thử.")
    def is_ready(self) -> bool:
        """Health check — returns True if the Gemini client is initialised."""        
        return self.gemini_client is not None

