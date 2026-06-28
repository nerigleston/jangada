#!/usr/bin/env python3
"""Gera um relatório do que precisa ser revisado nas docs de manutenção.

Lê os `maintenance/*.md` (guias internos de "o que pesquisar nas docs oficiais"
para manter modelos/preços/endpoints/headers em dia) e produz um resumo em
Markdown: idade desde a última verificação e quantos itens de checklist (`- [ ]`)
estão em aberto por arquivo. Sem rede, sem segredos, só heurística sobre os .md.

Uso:
    python scripts/check-maintenance.py            # imprime no stdout
    python scripts/check-maintenance.py --stale-days 120

Pensado para rodar no GitHub Action `maintenance-check.yml`, que abre/atualiza
uma issue com a saída. Não decide nada sozinho — só sinaliza o que olhar.
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAINT = ROOT / "maintenance"

# "_Última verificação: jun/2026 ..._" ou datas tipo 2026-06.
_MESES = {
    "jan": 1, "fev": 2, "mar": 3, "abr": 4, "mai": 5, "jun": 6,
    "jul": 7, "ago": 8, "set": 9, "out": 10, "nov": 11, "dez": 12,
}
_RE_VERIF = re.compile(r"[Úu]ltima verifica[çc][ãa]o[:\s]+([^\n.]+)", re.IGNORECASE)
_RE_MES_ANO = re.compile(r"([a-z]{3})[a-z]*/(\d{4})", re.IGNORECASE)
_RE_ISO = re.compile(r"(\d{4})-(\d{2})(?:-(\d{2}))?")
_RE_ANO = re.compile(r"\b(20\d{2})\b")
_RE_OPEN = re.compile(r"^\s*-\s*\[\s*\]", re.MULTILINE)


def _parse_date(texto: str) -> dt.date | None:
    m = _RE_MES_ANO.search(texto)
    if m and m.group(1).lower() in _MESES:
        return dt.date(int(m.group(2)), _MESES[m.group(1).lower()], 1)
    m = _RE_ISO.search(texto)
    if m:
        y, mo, d = m.group(1), m.group(2), m.group(3)
        return dt.date(int(y), int(mo), int(d or 1))
    m = _RE_ANO.search(texto)
    if m:
        return dt.date(int(m.group(1)), 1, 1)
    return None


def _title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return fallback


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stale-days", type=int, default=90,
                    help="idade (dias) a partir da qual marca como 'revisar' (default 90)")
    args = ap.parse_args(argv)

    if not MAINT.is_dir():
        print(f"Diretório não encontrado: {MAINT}", file=sys.stderr)
        return 2

    hoje = dt.date.today()
    arquivos = sorted(p for p in MAINT.glob("*.md") if p.name != "CLAUDE.md")

    linhas: list[str] = []
    stale: list[str] = []
    total_abertos = 0

    for path in arquivos:
        text = path.read_text(encoding="utf-8")
        titulo = _title(text, path.stem)
        abertos = len(_RE_OPEN.findall(text))
        total_abertos += abertos

        verif = _RE_VERIF.search(text)
        data = _parse_date(verif.group(1)) if verif else None
        if data:
            idade = (hoje - data).days
            quando = f"{data.isoformat()} ({idade} dias atrás)"
            velho = idade >= args.stale_days
        else:
            quando = "sem data de verificação"
            velho = True

        # Os itens de checklist são recorrentes (research permanente), não TODOs —
        # por isso o flag olha só a idade desde a última verificação.
        flag = "⚠️ revisar" if velho else "ok"
        if velho:
            stale.append(path.name)
        linhas.append(f"| `{path.name}` | {titulo} | {quando} | {abertos} | {flag} |")

    out: list[str] = []
    out.append("# Relatório de manutenção — jangada")
    out.append("")
    out.append(f"Gerado em **{hoje.isoformat()}** · limiar de obsolescência: "
               f"**{args.stale_days} dias**.")
    out.append("")
    out.append("Este relatório é heurístico (não acessa rede): mostra a idade desde "
               "a *última verificação* registrada em cada guia e quantos itens de "
               "checklist seguem em aberto. Para revisar de fato, abra o `.md` e siga "
               "os links das docs oficiais (modelos, preços, endpoints, headers beta).")
    out.append("")
    out.append("| Arquivo | Tema | Última verificação | Itens abertos | Status |")
    out.append("|---|---|---|---|---|")
    out.extend(linhas)
    out.append("")
    out.append(f"**Resumo:** {len(arquivos)} guias · {len(stale)} para revisar · "
               f"{total_abertos} itens de checklist em aberto.")
    if stale:
        out.append("")
        out.append("**Priorize** (sem data ou acima do limiar): "
                   + ", ".join(f"`{n}`" for n in stale) + ".")
    out.append("")
    out.append("> Lembrete: `maintenance/pricing.md` é o mais volátil (preços mudam "
               "sempre). Confirme antes de mexer em `pricing.py`.")

    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
