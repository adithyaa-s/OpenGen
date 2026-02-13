"""
Base agent class with common functionality.

Uses google-genai (new SDK) instead of the deprecated google-generativeai.
Uses ollama Python SDK with streaming for local models — no HTTP timeout issues.
"""

from abc import ABC, abstractmethod
from typing import Optional
from google import genai
from google.genai import types
import ollama as ollama_sdk

from config import settings
from utils import logger


class BaseAgent(ABC):
    """Base class for all agents."""

    def __init__(self, model_name: str, provider: str = "gemini"):
        self.model_name = model_name
        self.provider = provider

        if provider == "gemini":
            self.client = genai.Client(api_key=settings.google_api_key)

        logger.info(f"Initialized {self.__class__.__name__} with {provider}:{model_name}")

    @abstractmethod
    def get_system_prompt(self) -> str:
        pass

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Generate a response from the LLM."""
        sys_prompt = system_prompt or self.get_system_prompt()
        logger.info(f"{self.__class__.__name__} generating response...")

        if self.provider == "gemini":
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=sys_prompt,
                )
            )
            return response.text

        elif self.provider == "ollama":
            return self._generate_ollama(sys_prompt, prompt)

    def _generate_ollama(self, system_prompt: str, prompt: str) -> str:
        """
        Call local Ollama using the ollama SDK with streaming.

        Streaming means tokens are consumed as they arrive — no read timeout
        no matter how long generation takes on slow hardware.
        """
        logger.info(f"Streaming from Ollama ({self.model_name})...")

        full_response = ""
        stream = ollama_sdk.chat(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": prompt},
            ],
            stream=True,
        )
        for chunk in stream:
            token = chunk["message"]["content"]
            full_response += token
            print(token, end="", flush=True)  # live output so user sees progress

        print()  # newline after streaming ends
        return full_response