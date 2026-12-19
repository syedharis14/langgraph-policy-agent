import hashlib

import numpy as np
import pytest
from langchain_core.runnables import RunnableLambda

from policy_agent.corpus import load_corpus
from policy_agent.retrieval import Retriever, tokenize


def hash_embed(texts, is_query):
    """Offline stand-in for an embedding model: hashed bag of words."""
    out = np.zeros((len(texts), 512))
    for row, text in enumerate(texts):
        for token in tokenize(text):
            out[row, int(hashlib.md5(token.encode()).hexdigest(), 16) % 512] += 1
    return out


class ScriptedModel:
    """Returns prepared structured outputs in order and records each prompt."""

    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.prompts = []

    def with_structured_output(self, schema):
        def respond(prompt):
            self.prompts.append(prompt)
            output = self.outputs.pop(0)
            assert isinstance(output, schema), f"expected {schema.__name__}, got {output!r}"
            return output

        return RunnableLambda(respond)


@pytest.fixture(scope="session")
def chunks():
    return load_corpus()


@pytest.fixture(scope="session")
def retriever(chunks):
    return Retriever(chunks, hash_embed)
