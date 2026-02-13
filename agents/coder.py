"""
Coder agent - generates code using Qwen 2.5 Coder via Ollama.

Key design decisions for a 3B local model:
  - Context is trimmed to ~2000 chars so the prompt stays manageable
  - Prompt is tight and directive — no fluff
  - Streaming is used (handled in BaseAgent) so there's no timeout
"""

import re
from .base_agent import BaseAgent
from config import CODER_PROMPT, settings
from utils import logger

# Max characters of RAG context to send to the small local model.
# Full context can be 10k+ chars which overwhelms a 3B model.
_MAX_CONTEXT_CHARS = 2000


class CoderAgent(BaseAgent):
    """Coder agent for generating code."""

    def __init__(self):
        super().__init__(model_name=settings.coder_model, provider="ollama")

    def get_system_prompt(self) -> str:
        return CODER_PROMPT

    def _trim_context(self, context: str) -> str:
        """Keep only the most relevant part of the retrieved context."""
        if len(context) <= _MAX_CONTEXT_CHARS:
            return context
        trimmed = context[:_MAX_CONTEXT_CHARS]
        # Don't cut mid-sentence
        last_newline = trimmed.rfind("\n")
        if last_newline > _MAX_CONTEXT_CHARS // 2:
            trimmed = trimmed[:last_newline]
        return trimmed + "\n[...context trimmed for model size...]"

    def generate_code(self, user_request: str, plan: str, context: str) -> str:
        """Generate code based on plan and retrieved documentation."""
        trimmed_context = self._trim_context(context)

        prompt = f"""Task: {user_request}

Plan:
{plan}

Relevant docs:
{trimmed_context}

Write the complete, runnable code. Output code only."""

        logger.info(f"Sending ~{len(prompt)} char prompt to coder...")
        code = self.generate(prompt)
        logger.info("Code generation complete")
        return self._clean(code)

    def fix_code(self, code: str, error: str, context: str) -> str:
        """Fix broken code given an error message."""
        prompt = f"""Fix this code.

Error: {error}

Code:
{code}

Docs:
{self._trim_context(context)}

Output the fixed code only."""
        return self._clean(self.generate(prompt))

    def add_feature(self, existing_code: str, feature_request: str, context: str) -> str:
        """Extend existing code with a new feature."""
        prompt = f"""Add this feature: {feature_request}

Existing code:
{existing_code}

Docs:
{self._trim_context(context)}

Output the complete updated code only."""
        return self._clean(self.generate(prompt))

    def _clean(self, code: str) -> str:
        """Strip markdown fences if the model wrapped the output."""
        code = re.sub(r"^```[\w]*\n", "", code)
        code = re.sub(r"\n```$", "", code)
        return code.strip()