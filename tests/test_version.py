"""__version__ deve refletir o metadata do pacote (fonte única = pyproject)."""
from __future__ import annotations

import importlib.metadata as md

import jangada_ai


def test_version_bate_com_metadata():
    # guarda contra regressão (ex.: literal hardcoded que dessincroniza do pyproject).
    assert jangada_ai.__version__ == md.version("jangada-ai")
