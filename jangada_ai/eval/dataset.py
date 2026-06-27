"""Dataset/Example: os casos sobre os quais a qualidade é medida.

Um `Example` tem `inputs` (o que vai para o `target`), `reference` (gabarito
opcional) e `metadata`. Um `Dataset` é uma coleção iterável de exemplos.

Fontes nesta fase: memória (`from_records`) e arquivo (`from_jsonl`). Sincronizar
com o backend (`pull`/`push`) entra na Fase 2/3.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator


@dataclass
class Example:
    """Um caso de teste: entradas + gabarito opcional."""

    inputs: dict[str, Any]
    reference: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _to_example(item: Any) -> Example:
    """Converte um dict (`{inputs, reference, metadata}`) ou `Example` em `Example`."""
    if isinstance(item, Example):
        return item
    if isinstance(item, dict):
        return Example(
            inputs=item.get("inputs", {}),
            reference=item.get("reference"),
            metadata=item.get("metadata", {}) or {},
        )
    raise TypeError(f"exemplo deve ser Example ou dict, veio {type(item).__name__}")


class Dataset:
    """Coleção de `Example` (iterável). Use os construtores `from_*`."""

    def __init__(self, examples: Iterable[Any], *, name: str | None = None) -> None:
        self.name = name
        self.examples: list[Example] = [_to_example(e) for e in examples]

    def __iter__(self) -> Iterator[Example]:
        return iter(self.examples)

    def __len__(self) -> int:
        return len(self.examples)

    @classmethod
    def from_records(
        cls, records: Iterable[dict[str, Any]], *, name: str | None = None
    ) -> "Dataset":
        """Cria a partir de uma lista de dicts `{inputs, reference, metadata}`."""
        return cls(records, name=name)

    @classmethod
    def from_jsonl(cls, path: str, *, name: str | None = None) -> "Dataset":
        """Cria a partir de um arquivo JSONL (uma linha por exemplo)."""
        examples: list[Example] = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    examples.append(_to_example(json.loads(line)))
        return cls(examples, name=name or path)
