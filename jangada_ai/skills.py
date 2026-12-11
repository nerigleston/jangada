"""Agent Skills: pastas com `SKILL.md` carregadas sob demanda pelo agente.

Segue a especificação aberta do formato (https://agentskills.io/specification):
cada skill é uma pasta com um `SKILL.md` (frontmatter YAML com `name` e
`description`, seguido das instruções em Markdown) e arquivos opcionais
(`references/`, `scripts/`, `assets/`...).

O carregamento é progressivo, como pede a spec:

1. o modelo vê só **nome e descrição** de cada skill (no system prompt);
2. quando decide usar uma, chama a tool `load_skill(name)` e recebe as
   instruções do `SKILL.md` e a lista de arquivos da pasta;
3. se precisar de um arquivo, chama `load_skill(name, file="references/x.md")`.

A lib só **lê** arquivos (texto) de dentro da pasta da skill; nunca executa os
scripts. Python puro, sem dependência: o frontmatter é lido por um parser
mínimo de YAML que cobre o que a spec usa (escalares, aspas, blocos `|`/`>` e o
mapa `metadata`).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

__all__ = ["Skill", "load_skills", "skills_prompt", "skill_tool"]

_NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_MAX_FILE_CHARS = 100_000
_MAX_LISTED_FILES = 200


def _unquote(v: str) -> str:
    v = v.strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
        inner = v[1:-1]
        if v[0] == "'":
            return inner.replace("''", "'")
        return (inner.replace('\\"', '"').replace("\\n", "\n")
                .replace("\\t", "\t").replace("\\\\", "\\"))
    # comentário no fim da linha (`valor  # nota`)
    return re.sub(r"\s+#.*$", "", v)


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Separa o frontmatter YAML (`---` ... `---`) do corpo Markdown.

    Parser mínimo: chaves de topo `chave: valor`, valores entre aspas, blocos
    `|`/`>` e um nível de mapa aninhado (ex.: `metadata`). Sem frontmatter,
    devolve `({}, texto)`.
    """
    texto = text.lstrip("﻿")
    linhas = texto.splitlines()
    if not linhas or linhas[0].strip() != "---":
        return {}, texto
    fim = next((i for i in range(1, len(linhas)) if linhas[i].strip() in ("---", "...")), None)
    if fim is None:
        raise ValueError("SKILL.md com frontmatter sem o `---` de fechamento.")
    meta: dict[str, Any] = {}
    bloco = linhas[1:fim]
    i = 0
    while i < len(bloco):
        linha = bloco[i]
        if not linha.strip() or linha.lstrip().startswith("#") or linha[0] in " \t":
            i += 1
            continue
        if ":" not in linha:
            raise ValueError(f"linha inválida no frontmatter do SKILL.md: {linha!r}")
        chave, _, valor = linha.partition(":")
        chave, valor = chave.strip(), valor.strip()
        i += 1
        filhos: list[str] = []
        while i < len(bloco) and (not bloco[i].strip() or bloco[i][0] in " \t"):
            filhos.append(bloco[i])
            i += 1
        while filhos and not filhos[-1].strip():
            filhos.pop()
        if valor[:1] in ("|", ">"):
            corpo = [f.strip() for f in filhos]
            if valor[0] == "|":
                meta[chave] = "\n".join(corpo)
            else:
                paragrafos, atual = [], []
                for c in corpo:
                    if c:
                        atual.append(c)
                    else:
                        paragrafos.append(" ".join(atual))
                        atual = []
                paragrafos.append(" ".join(atual))
                meta[chave] = "\n".join(paragrafos)
        elif valor == "" and filhos:
            sub: dict[str, str] = {}
            for f in filhos:
                if not f.strip() or f.strip().startswith("#"):
                    continue
                k, sep, v = f.strip().partition(":")
                if not sep:
                    raise ValueError(f"linha inválida em `{chave}` no SKILL.md: {f!r}")
                sub[k.strip()] = _unquote(v)
            meta[chave] = sub
        else:
            partes = [valor] + [f.strip() for f in filhos if f.strip()]
            meta[chave] = _unquote(" ".join(partes))
    corpo = "\n".join(linhas[fim + 1:]).strip("\n")
    return meta, corpo


@dataclass
class Skill:
    """Uma skill no formato `SKILL.md`.

    Crie com `Skill.from_dir(pasta)`, `Skill.from_markdown(texto)` ou direto
    (`Skill(name=..., description=..., instructions=...)`). `files` permite
    anexar arquivos em memória (caminho relativo -> conteúdo) a uma skill sem
    pasta; numa skill de disco os arquivos são lidos da pasta sob demanda.
    """

    name: str
    description: str
    instructions: str = ""
    path: Path | None = None
    license: str | None = None
    compatibility: str | None = None
    allowed_tools: str | None = None
    metadata: dict[str, str] = field(default_factory=dict)
    files: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not 1 <= len(self.name) <= 64 \
                or not _NAME_RE.match(self.name):
            raise ValueError(
                f"nome de skill inválido: {self.name!r}. Use 1 a 64 caracteres: letras "
                "minúsculas, números e hífens (sem hífen no início, no fim ou repetido)."
            )
        desc = (self.description or "").strip()
        if not 1 <= len(desc) <= 1024:
            raise ValueError(
                f"skill {self.name!r}: `description` é obrigatória e tem até 1024 caracteres."
            )
        self.description = desc

    @classmethod
    def from_markdown(cls, text: str, *, path: str | Path | None = None,
                      files: dict[str, str] | None = None) -> "Skill":
        """Monta a skill a partir do conteúdo de um `SKILL.md`."""
        meta, corpo = parse_frontmatter(text)
        if "name" not in meta or "description" not in meta:
            raise ValueError("SKILL.md precisa de `name` e `description` no frontmatter.")
        metadata = meta.get("metadata") or {}
        if not isinstance(metadata, dict):
            raise ValueError("`metadata` do SKILL.md precisa ser um mapa chave: valor.")
        return cls(
            name=str(meta["name"]),
            description=str(meta["description"]),
            instructions=corpo,
            path=Path(path) if path is not None else None,
            license=meta.get("license") or None,
            compatibility=meta.get("compatibility") or None,
            allowed_tools=meta.get("allowed-tools") or None,
            metadata={str(k): str(v) for k, v in metadata.items()},
            files=dict(files or {}),
        )

    @classmethod
    def from_dir(cls, path: str | Path) -> "Skill":
        """Lê `<pasta>/SKILL.md`. O `name` precisa ser igual ao nome da pasta."""
        pasta = Path(path).expanduser().resolve()
        arquivo = pasta / "SKILL.md"
        if not arquivo.is_file():
            raise FileNotFoundError(f"não há SKILL.md em {pasta}")
        skill = cls.from_markdown(arquivo.read_text(encoding="utf-8"), path=pasta)
        if skill.name != pasta.name:
            raise ValueError(
                f"skill {skill.name!r}: o `name` do SKILL.md precisa ser igual ao nome "
                f"da pasta ({pasta.name!r})."
            )
        return skill

    def list_files(self) -> list[str]:
        """Caminhos relativos dos arquivos da skill (sem o `SKILL.md`)."""
        nomes = set(self.files)
        if self.path is not None and self.path.is_dir():
            for p in sorted(self.path.rglob("*")):
                rel = p.relative_to(self.path)
                if p.is_file() and rel.as_posix() != "SKILL.md" \
                        and not any(parte.startswith(".") for parte in rel.parts):
                    nomes.add(rel.as_posix())
                    if len(nomes) >= _MAX_LISTED_FILES:
                        break
        return sorted(nomes)

    def read_file(self, relpath: str) -> str:
        """Lê um arquivo de texto da skill. Só aceita caminhos dentro da pasta dela."""
        rel = (relpath or "").strip()
        while rel.startswith("./"):
            rel = rel[2:]
        if rel in self.files:
            return self.files[rel]
        if self.path is None:
            raise FileNotFoundError(f"skill {self.name!r} não tem o arquivo {relpath!r}")
        base = self.path.resolve()
        alvo = (base / rel).resolve()
        if alvo == base or not alvo.is_relative_to(base):
            raise PermissionError(f"caminho fora da pasta da skill {self.name!r}: {relpath!r}")
        if not alvo.is_file():
            raise FileNotFoundError(f"skill {self.name!r} não tem o arquivo {relpath!r}")
        try:
            conteudo = alvo.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            raise ValueError(f"{relpath!r} não é um arquivo de texto (UTF-8).") from None
        if len(conteudo) > _MAX_FILE_CHARS:
            conteudo = conteudo[:_MAX_FILE_CHARS] + "\n\n[arquivo truncado]"
        return conteudo


def load_skills(*paths: str | Path | Skill | Iterable[Any]) -> list[Skill]:
    """Carrega skills de pastas.

    Cada caminho pode ser a pasta de uma skill (tem `SKILL.md`) ou uma pasta que
    contém várias skills (cada subpasta com `SKILL.md`). Objetos `Skill` passam
    direto. Nomes repetidos levantam `ValueError`.
    """
    achadas: list[Skill] = []
    for item in paths:
        if isinstance(item, Skill):
            achadas.append(item)
            continue
        if not isinstance(item, (str, Path)):
            achadas.extend(load_skills(*item))
            continue
        pasta = Path(item).expanduser()
        if (pasta / "SKILL.md").is_file():
            achadas.append(Skill.from_dir(pasta))
        elif pasta.is_dir():
            for sub in sorted(p for p in pasta.iterdir() if (p / "SKILL.md").is_file()):
                achadas.append(Skill.from_dir(sub))
        else:
            raise FileNotFoundError(f"pasta de skills não encontrada: {pasta}")
    vistos: set[str] = set()
    for s in achadas:
        if s.name in vistos:
            raise ValueError(f"skill repetida: {s.name!r}")
        vistos.add(s.name)
    return achadas


def skills_prompt(skills: list[Skill]) -> str:
    """Trecho de system prompt com o catálogo (nome e descrição) das skills."""
    if not skills:
        return ""
    linhas = [
        "Você tem skills (instruções especializadas) disponíveis. Quando a tarefa "
        "combinar com a descrição de uma delas, chame a tool `load_skill` com o nome "
        "da skill antes de responder e siga as instruções que ela devolver. Para ler "
        "um arquivo citado nas instruções, chame `load_skill` de novo com `file`.",
        "Skills disponíveis:",
    ]
    linhas += [f"- {s.name}: {s.description}" for s in skills]
    return "\n".join(linhas)


def skill_tool(skills: list[Skill]) -> Callable[..., str]:
    """Tool `load_skill(name, file="")` que entrega instruções e arquivos das skills.

    Use num loop próprio com `LLM.complete(tools=[...])` quando não usar o
    `Agent(skills=...)`, junto com `skills_prompt()` no system prompt.
    """
    por_nome = {s.name: s for s in skills}

    def load_skill(name: str, file: str = "") -> str:
        """Carrega uma skill pelo nome: devolve as instruções e a lista de arquivos. Com `file`, devolve o conteúdo desse arquivo da skill."""
        skill = por_nome.get(name)
        if skill is None:
            raise ValueError(
                f"skill desconhecida: {name!r}. Disponíveis: {', '.join(sorted(por_nome))}"
            )
        if file:
            return skill.read_file(file)
        partes = [f"# Skill: {skill.name}", skill.instructions or "(sem instruções)"]
        arquivos = skill.list_files()
        if arquivos:
            partes.append(
                "Arquivos da skill (leia com load_skill(name, file=...)):\n"
                + "\n".join(f"- {a}" for a in arquivos)
            )
        return "\n\n".join(partes)

    return load_skill
