"""Chunking de texto: divide em pedaços com sobreposição, sem cortar palavras."""
from __future__ import annotations


def chunk_text(text: str, size: int = 1000, overlap: int = 200) -> list[str]:
    """Divide `text` em chunks de ~`size` caracteres com `overlap` de sobreposição.

    Tenta quebrar em espaço para não cortar palavras no meio.
    """
    if size <= 0:
        raise ValueError("size deve ser > 0")
    if overlap < 0 or overlap >= size:
        import warnings

        warnings.warn(
            f"chunk_text: overlap={overlap} inválido para size={size}; usando {size // 5}",
            stacklevel=2,
        )
        overlap = size // 5
    text = text.strip()
    if not text:
        return []

    chunks: list[str] = []
    n = len(text)
    start = 0
    while start < n:
        end = min(start + size, n)
        if end < n:  # tenta recuar até um espaço, sem cortar palavra
            sp = text.rfind(" ", start + size // 2, end)
            if sp > start:
                end = sp
        pedaco = text[start:end].strip()
        if pedaco:
            chunks.append(pedaco)
        if end >= n:
            break
        prox = end - overlap
        if prox > start:
            # alinha o início do overlap a um limite de palavra (não começa no meio)
            sp = text.find(" ", prox, end)
            if prox > 0 and not text[prox - 1].isspace() and sp != -1:
                prox = sp + 1
        start = prox if prox > start else end  # garante progresso
    return chunks
