"""
Response generator: the "G" in RAG.

Wraps LLM backends with a consistent interface.
Supported backends:
  - OpenAI (GPT-4o, GPT-4-turbo, GPT-3.5)
  - Anthropic Claude (claude-3-5-sonnet, claude-3-haiku)
  - MockGenerator (for testing without API keys)

The prompt template is the most important thing to get right in RAG.
A well-crafted template tells the model to:
  1. Answer ONLY from provided context
  2. Cite sources explicitly
  3. Say "I don't know" if the context is insufficient
This prevents hallucination — the model making up facts not in the retrieved docs.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
# Response dataclass                                                   #
# ------------------------------------------------------------------ #


@dataclass
class GeneratorResponse:
    """Structured output from the generator."""

    answer: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def __str__(self) -> str:
        return self.answer


# ------------------------------------------------------------------ #
# Prompt template                                                      #
# ------------------------------------------------------------------ #

SYSTEM_PROMPT = """You are a precise question-answering assistant.
Answer the user's question using ONLY the provided context.
If the context doesn't contain enough information to answer, say:
"I don't have enough information in the provided documents to answer that."

Rules:
- Be concise and direct.
- Reference specific sources when you cite facts (e.g., "According to [1]...").
- Do not invent facts or draw on outside knowledge.
- If the question is ambiguous, answer the most likely interpretation."""

USER_PROMPT_TEMPLATE = """Context:
{context}

Question: {question}

Answer:"""


# ------------------------------------------------------------------ #
# Backend implementations                                              #
# ------------------------------------------------------------------ #


class OpenAIGenerator:
    """Uses OpenAI Chat Completions API."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        temperature: float = 0.1,
        max_tokens: int = 1024,
        api_key: str | None = None,
    ):
        import openai

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = openai.OpenAI(api_key=api_key or os.environ["OPENAI_API_KEY"])

    def generate(self, question: str, context: str) -> GeneratorResponse:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": USER_PROMPT_TEMPLATE.format(context=context, question=question),
                },
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        usage = response.usage
        return GeneratorResponse(
            answer=response.choices[0].message.content.strip(),
            model=self.model,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
        )


class AnthropicGenerator:
    """Uses Anthropic Claude API."""

    def __init__(
        self,
        model: str = "claude-3-haiku-20240307",
        temperature: float = 0.1,
        max_tokens: int = 1024,
        api_key: str | None = None,
    ):
        import anthropic

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = anthropic.Anthropic(api_key=api_key or os.environ["ANTHROPIC_API_KEY"])

    def generate(self, question: str, context: str) -> GeneratorResponse:
        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": USER_PROMPT_TEMPLATE.format(context=context, question=question),
                }
            ],
            temperature=self.temperature,
        )
        usage = response.usage
        return GeneratorResponse(
            answer=response.content[0].text.strip(),
            model=self.model,
            prompt_tokens=usage.input_tokens if usage else 0,
            completion_tokens=usage.output_tokens if usage else 0,
        )


class MockGenerator:
    """
    Returns a canned response for testing.
    Shows how the context would be used without an API call.
    """

    MODEL_NAME = "mock-generator-v1"

    def generate(self, question: str, context: str) -> GeneratorResponse:
        answer = (
            f"[MOCK RESPONSE — no LLM API key configured]\n\n"
            f"Question: {question}\n\n"
            f"Retrieved context ({len(context)} chars):\n"
            f"{context[:500]}{'...' if len(context) > 500 else ''}\n\n"
            f"To get a real answer, set OPENAI_API_KEY or ANTHROPIC_API_KEY."
        )
        return GeneratorResponse(answer=answer, model=self.MODEL_NAME)


# ------------------------------------------------------------------ #
# Factory                                                              #
# ------------------------------------------------------------------ #


class Generator:
    """
    Auto-selects the best available LLM backend.

    Priority: OpenAI > Anthropic > Mock
    Override with backend='openai' | 'anthropic' | 'mock'.
    """

    @staticmethod
    def create(
        backend: str = "auto",
        model: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        openai_api_key: str | None = None,
        anthropic_api_key: str | None = None,
    ):
        if backend == "openai":
            return OpenAIGenerator(
                model=model or "gpt-4o-mini",
                temperature=temperature,
                max_tokens=max_tokens,
                api_key=openai_api_key,
            )

        if backend == "anthropic":
            return AnthropicGenerator(
                model=model or "claude-3-haiku-20240307",
                temperature=temperature,
                max_tokens=max_tokens,
                api_key=anthropic_api_key,
            )

        if backend == "mock":
            return MockGenerator()

        # Auto-detect from environment
        if os.environ.get("OPENAI_API_KEY") or openai_api_key:
            try:
                gen = OpenAIGenerator(model=model or "gpt-4o-mini", api_key=openai_api_key)
                logger.info("Using OpenAI generator (%s)", gen.model)
                return gen
            except ImportError:
                pass

        if os.environ.get("ANTHROPIC_API_KEY") or anthropic_api_key:
            try:
                gen = AnthropicGenerator(model=model or "claude-3-haiku-20240307", api_key=anthropic_api_key)
                logger.info("Using Anthropic generator (%s)", gen.model)
                return gen
            except ImportError:
                pass

        logger.warning("No LLM API key found; using MockGenerator.")
        return MockGenerator()
