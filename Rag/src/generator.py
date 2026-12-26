"""Step 6 - Generate: build a prompt from the retrieved chunks and let the LLM answer."""
from typing import Any, Dict, List

from langchain.chat_models import init_chat_model

from . import config

NO_ANSWER = "I don't know based on the documents."

PROMPT_TEMPLATE = """You are a helpful assistant. Answer the question using ONLY the numbered context below.
- After each fact, cite the context number it came from, like [1] or [2].
- If the context does not contain the answer, say "{no_answer}"
- Be concise.

Context:
{context}

Question: {question}

Answer:"""


def create_llm(model: str = config.LLM_MODEL, provider: str = config.LLM_PROVIDER,
               temperature: float = config.LLM_TEMPERATURE):
    """Create the chat model. Switch provider/model in config.py."""
    return init_chat_model(model, model_provider=provider, temperature=temperature)


def build_context(chunks: List[Dict[str, Any]]) -> str:
    """Join chunks into one numbered block so the LLM can cite them as [1], [2], ..."""
    return "\n\n".join(
        f"[{i}] (Source: {c['metadata']['source_file']}, page {c['metadata'].get('page', 0) + 1})\n"
        f"{c['content']}"
        for i, c in enumerate(chunks, start=1)
    )


def generate_answer(llm, question: str, context: str) -> str:
    """Fill the prompt template and return the LLM's answer text."""
    prompt = PROMPT_TEMPLATE.format(no_answer=NO_ANSWER, context=context, question=question)
    return llm.invoke(prompt).content
