
"""Three-layer conversation memory for Swiggy Care Copilot."""

from functools import lru_cache
import re

from sentence_transformers import SentenceTransformer
import numpy as np


EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_CONTEXT_TOKENS = 150


@lru_cache(maxsize=1)
def load_embedding_model():
    """Load MiniLM once and reuse it across conversations."""
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


class ConversationMemory:
    """Buffer, key-fact and semantic memory for one conversation."""

    def __init__(self, max_context_tokens=MAX_CONTEXT_TOKENS):
        self.buffer = []
        self.key_facts = {}
        self.vector_memory = []
        self.max_context_tokens = max_context_tokens
        self.model = load_embedding_model()

    def _extract_key_facts(self, text):
        """Extract simple, explicit facts from a user message."""
        patterns = {
            "name": r"\b(?:my name is|i am|i'm|this is)\s+([A-Z][a-z]+)\b",
            "city": r"\b(?:from|live in|living in)\s+([A-Z][a-z]+)\b",
            "order_id": r"\b(ORD\d{6})\b"
        }

        for key, pattern in patterns.items():
            matches = re.findall(pattern, text, flags=re.IGNORECASE)
            if matches:
                value = matches[-1]
                self.key_facts[key] = (
                    value.upper() if key == "order_id" else value.title()
                )

    def add_turn(self, role, text):
        """Store a user or assistant turn in buffer and semantic memory."""
        if role not in {"user", "assistant"}:
            raise ValueError("role must be 'user' or 'assistant'")

        if not isinstance(text, str) or not text.strip():
            return

        text = text.strip()
        turn_number = len(self.buffer) + 1

        self.buffer.append({
            "turn": turn_number,
            "role": role,
            "text": text
        })

        if role == "user":
            self._extract_key_facts(text)

        embedding = self.model.encode(
            [text],
            normalize_embeddings=True
        )[0]

        self.vector_memory.append({
            "turn": turn_number,
            "role": role,
            "text": text,
            "embedding": embedding
        })

    def recall(self, query, k=2):
        """Return the most semantically relevant earlier turns."""
        if not isinstance(query, str) or not query.strip():
            return []

        if not self.vector_memory:
            return []

        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=True
        )[0]

        scores = []
        for item in self.vector_memory:
            score = float(np.dot(query_embedding, item["embedding"]))
            scores.append((score, item))

        scores.sort(key=lambda pair: pair[0], reverse=True)

        return [
            {
                "turn": item["turn"],
                "role": item["role"],
                "text": item["text"],
                "similarity": round(score, 4)
            }
            for score, item in scores[:k]
        ]

    def history_for_prompt(self):
        """Return the newest buffer turns that fit the token budget."""
        selected = []
        token_count = 0

        for item in reversed(self.buffer):
            line = f"{item['role']}: {item['text']}"
            line_tokens = len(line.split())

            if token_count + line_tokens > self.max_context_tokens:
                break

            selected.append(line)
            token_count += line_tokens

        selected.reverse()

        return {
            "history": "\n".join(selected),
            "token_count": token_count,
            "dropped_turns": len(self.buffer) - len(selected)
        }

    def build_context(self, query):
        """Combine key facts, recent history and semantic recall."""
        history = self.history_for_prompt()
        recalled = self.recall(query, k=2)

        facts_text = (
            ", ".join(
                f"{key}={value}"
                for key, value in self.key_facts.items()
            )
            if self.key_facts
            else "No key facts stored."
        )

        recalled_text = (
            "\n".join(
                f"Turn {item['turn']} ({item['role']}): {item['text']}"
                for item in recalled
            )
            if recalled
            else "No relevant earlier turns found."
        )

        prompt_context = (
            f"Key facts: {facts_text}\n\n"
            f"Recent conversation:\n{history['history']}\n\n"
            f"Relevant earlier turns:\n{recalled_text}"
        )

        return {
            "context": prompt_context,
            "key_facts": self.key_facts.copy(),
            "history_token_count": history["token_count"],
            "dropped_turns": history["dropped_turns"],
            "recalled_turns": recalled
        }
