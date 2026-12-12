"""Import stubs so server.py can load without the vector-store stack.

The command-execution path under test does not use the FAISS index.
OpenAI embeddings and LangChain are replaced before server.py is imported
so startup does not call out to a model API. The MCP tools themselves stay
the real functions registered on the real FastMCP instance.
"""

import os
import sys
import types
from unittest.mock import MagicMock

# Not a credential. Stops server.py from calling load_dotenv during import.
os.environ.setdefault("OPENAI_API_KEY", "placeholder")


def _module(name: str) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__path__ = []  # type: ignore[attr-defined]
    module.__package__ = name
    sys.modules[name] = module
    return module


if "langchain" not in sys.modules:
    langchain = _module("langchain")
    schema = _module("langchain.schema")
    schema.Document = MagicMock
    langchain.schema = schema

    langchain_openai = _module("langchain_openai")
    langchain_openai.OpenAIEmbeddings = MagicMock

    langchain_community = _module("langchain_community")
    vectorstores = _module("langchain_community.vectorstores")
    store = MagicMock()
    store.similarity_search.return_value = []
    faiss_cls = MagicMock()
    faiss_cls.load_local.return_value = store
    vectorstores.FAISS = faiss_cls
    langchain_community.vectorstores = vectorstores
