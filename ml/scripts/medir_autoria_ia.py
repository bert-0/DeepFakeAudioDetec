"""Quanto do código do repositório o assistente (Claude Code) escreveu.

Compara o código de um commit com os registros das sessões do Claude Code que
estão neste computador (`~/.claude/projects`). Os registros só são lidos: nada
deles é copiado, e a saída tem só contagens.

Método (RESUMO_TCC §10.2.58):
1. Para cada arquivo, junta o texto novo de cada chamada de Write (o conteúdo),
   Edit e MultiEdit (o `new_string`), em todas as sessões. Chamada que falhou ou
   ficou sem resultado não conta, porque não mudou o arquivo.
2. Percorre o código do commit em `ml/src`, `ml/scripts`, `ml/web` e `ml/tests`
   (.py, .html, .css, .js e .yaml), sem as linhas em branco e sem as que têm
   menos de 8 caracteres fora os espaços.
3. Uma linha é do assistente se aparece, igual depois de tirar os espaços das
   pontas, no texto que ele escreveu para aquele arquivo.

A coluna "só novas" é uma conferência mais rigorosa. O `new_string` de um Edit
repete linhas vizinhas que já estavam no arquivo, e um Write regrava o arquivo
inteiro; ali só contam as linhas que não existiam antes da chamada. O "antes" é o
arquivo guardado no registro ou, sem ele, o `old_string`.

Não entra: o que foi escrito por comando do terminal, por sessões na web ou no
claude.ai, por sessões já apagadas, e a troca de um trecho no meio de uma linha.
O `--conferir-git` mostra o tamanho disso, sem mudar o método: cruza cada linha
com o último commit que mexeu nela (`git blame`) e com os comandos de terminal.

Uso (de dentro de ml/):
    python scripts/medir_autoria_ia.py --commit 4e11936 --conferir-git --saida outputs/autoria_ia.json
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
PASTAS = ("src", "scripts", "web", "tests")
EXTENSOES = {".py", ".html", ".css", ".js", ".yaml"}
MINIMO_CARACTERES = 8
FERRAMENTAS = ("Write", "Edit", "MultiEdit")
TERMINAL = ("Bash", "PowerShell")
SEM_TESTES, COM_TESTES = "total sem os testes", "total com os testes"
#: Quem assina o último commit que mexeu na linha. As sessões na web fazem o commit
#: como "Claude"; as locais, com a conta do grupo e o crédito no Co-Authored-By.
WEB = 'autor "Claude" (sessões na web)'
CREDITO = "conta do grupo, com crédito ao Claude"
SEM_MENCAO = "sem menção ao Claude"


@dataclass
class Coleta:
    """O que os registros dizem: por arquivo, as linhas escritas pelo assistente."""

    escritas: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    novas: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    #: linhas dos comandos de terminal que deram certo, sem saber de qual arquivo são.
    terminal: set[str] = field(default_factory=set)
    chamadas: Counter = field(default_factory=Counter)
    falhas: int = 0
    sem_resultado: int = 0
    #: sessão -> (primeiro, último) horário, em UTC, como está no registro.
    sessoes: dict[str, tuple[str, str]] = field(default_factory=dict)


def linhas(texto: str) -> list[str]:
    """As linhas que contam, sem os espaços das pontas."""
    limpas = (linha.strip() for linha in texto.splitlines())
    return [x for x in limpas if len("".join(x.split())) >= MINIMO_CARACTERES]


def pastas_dos_registros(raiz: Path, base: Path) -> list[Path]:
    """As pastas deste projeto: o Claude Code troca por "-" o que não é letra nem
    número no caminho. Uma sessão aberta numa subpasta ganha um sufixo."""
    nome = re.sub(r"[^A-Za-z0-9]", "-", str(raiz)).lower()
    if not base.is_dir():
        return []
    return sorted(p for p in base.iterdir()
                  if p.is_dir() and (p.name.lower() == nome or p.name.lower().startswith(nome + "-")))


def no_repositorio(caminho: str, raiz: Path | str) -> str | None:
    """O caminho dentro do repositório, com "/" e em minúsculas (o Windows não as
    diferencia), ou None se o arquivo é de fora."""
    alvo = caminho.replace("\\", "/").lower()
    prefixo = str(raiz).replace("\\", "/").rstrip("/").lower() + "/"
    return alvo[len(prefixo):] if alvo.startswith(prefixo) else None


def _trocas(ferramenta: str, entrada: dict, original: str | None) -> list[tuple[str, str]]:
    """(texto novo, texto que já existia) de cada troca da chamada."""
    if ferramenta == "Write":
        return [(entrada.get("content") or "", original or "")]
    edicoes = entrada.get("edits") or [] if ferramenta == "MultiEdit" else [entrada]
    return [(e.get("new_string") or "", (e.get("old_string") or "") if original is None else original)
            for e in edicoes]


def ler_registros(registros: list[Path], raiz: Path | str) -> Coleta:
    """Lê os .jsonl e junta o que cada chamada que deu certo escreveu."""
    coleta = Coleta()
    pedidos: dict[str, tuple[str, str, dict]] = {}
    comandos: dict[str, str] = {}
    respondidos: set[str] = set()
    for registro in registros:
        with open(registro, encoding="utf-8", errors="replace") as f:
            for bruta in f:
                try:
                    d = json.loads(bruta)
                except json.JSONDecodeError:
                    continue  # numa sessão aberta, a última linha pode estar pela metade
                if not isinstance(d, dict):
                    continue
                if d.get("timestamp"):
                    sessao, hora = d.get("sessionId") or registro.stem, d["timestamp"]
                    inicio, fim = coleta.sessoes.get(sessao, (hora, hora))
                    coleta.sessoes[sessao] = (min(inicio, hora), max(fim, hora))
                mensagem = d.get("message")
                conteudo = mensagem.get("content") if isinstance(mensagem, dict) else None
                blocos = [b for b in conteudo if isinstance(b, dict)] if isinstance(conteudo, list) else []
                resultados = [b for b in blocos if b.get("type") == "tool_result"]
                for b in blocos:
                    if b.get("type") != "tool_use":
                        continue
                    if b.get("name") in FERRAMENTAS:
                        arquivo = no_repositorio(str(b["input"].get("file_path", "")), raiz)
                        if arquivo:
                            pedidos.setdefault(b["id"], (b["name"], arquivo, b["input"]))
                    elif b.get("name") in TERMINAL:
                        comandos[b["id"]] = b["input"].get("command") or ""
                for b in resultados:
                    chave = b.get("tool_use_id")
                    if chave in comandos and not b.get("is_error"):
                        coleta.terminal.update(linhas(comandos[chave]))
                    # A mesma chamada se repete quando a sessão é retomada ou copiada.
                    if chave not in pedidos or chave in respondidos:
                        continue
                    respondidos.add(chave)
                    if b.get("is_error"):
                        coleta.falhas += 1
                        continue
                    # O `toolUseResult` é do registro todo: com vários resultados, não
                    # dá para saber de qual chamada ele é.
                    extra = d.get("toolUseResult") if len(resultados) == 1 else None
                    original = extra.get("originalFile") if isinstance(extra, dict) else None
                    ferramenta, arquivo, entrada = pedidos[chave]
                    coleta.chamadas[ferramenta] += 1
                    for novo, antes in _trocas(ferramenta, entrada, original):
                        texto = set(linhas(novo))
                        coleta.escritas[arquivo] |= texto
                        coleta.novas[arquivo] |= texto - set(linhas(antes))
    coleta.sem_resultado = len(pedidos) - len(respondidos)
    return coleta


def _git(raiz: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(raiz), *args], check=True,
                          capture_output=True).stdout.decode("utf-8", errors="replace")


def codigo_do_commit(raiz: Path, commit: str) -> dict[str, str]:
    """{caminho: texto} dos arquivos de código do commit, e não da pasta de trabalho."""
    alvos = [f"ml/{p}" for p in PASTAS]
    nomes = _git(raiz, "ls-tree", "-r", "-z", "--name-only", commit, "--", *alvos).split("\0")
    return {n: _git(raiz, "show", f"{commit}:{n}") for n in nomes if Path(n).suffix.lower() in EXTENSOES}


def medir(codigo: dict[str, str], coleta: Coleta) -> dict[str, dict[str, int]]:
    """Por arquivo: linhas consideradas, do assistente e só as novas."""
    saida = {}
    for nome, texto in codigo.items():
        consideradas, chave = linhas(texto), nome.lower()
        escritas, novas = coleta.escritas.get(chave, set()), coleta.novas.get(chave, set())
        saida[nome] = {"linhas": len(consideradas),
                       "assistente": sum(x in escritas for x in consideradas),
                       "so_novas": sum(x in novas for x in consideradas)}
    return saida


def agrupar(por_arquivo: dict[str, dict[str, int]]) -> dict[str, dict[str, int]]:
    """Soma por pasta e nos totais com e sem os testes."""
    def somar(nomes):
        escolhidos = [por_arquivo[n] for n in nomes]
        return {"arquivos": len(escolhidos),
                **{c: sum(x[c] for x in escolhidos) for c in ("linhas", "assistente", "so_novas")}}

    de = {p: [n for n in por_arquivo if n.startswith(f"ml/{p}/")] for p in PASTAS}
    grupos = {f"ml/{p}": somar(nomes) for p, nomes in de.items()}
    grupos[SEM_TESTES] = somar([n for p, nomes in de.items() if p != "tests" for n in nomes])
    grupos[COM_TESTES] = somar([n for nomes in de.values() for n in nomes])
    return grupos


def origem_dos_commits(raiz: Path, commit: str) -> dict[str, str]:
    """{hash: quem assina}, para todos os commits até o medido."""
    formato = "%H%x1f%an%x1f%(trailers:key=Co-Authored-By,valueonly,separator=%x2C)"
    origens = {}
    for registro in _git(raiz, "log", f"--format={formato}", commit).split("\n"):
        if registro:
            chave, autor, credito = registro.split("\x1f")
            origens[chave] = WEB if autor == "Claude" else CREDITO if "claude" in credito.lower() else SEM_MENCAO
    return origens


def conferir_git(raiz: Path, commit: str, codigo: dict[str, str],
                 coleta: Coleta) -> dict[str, dict[str, Counter]]:
    """Por total e por quem assina o último commit da linha: quantas o método atribui,
    quantas só aparecem em comandos de terminal e quantas não têm registro aqui."""
    origens = origem_dos_commits(raiz, commit)
    contas = {g: {o: Counter() for o in (WEB, CREDITO, SEM_MENCAO)} for g in (SEM_TESTES, COM_TESTES)}
    for nome in codigo:
        escritas, atual = coleta.escritas.get(nome.lower(), set()), ""
        for bruta in _git(raiz, "blame", "--line-porcelain", commit, "--", nome).split("\n"):
            if not bruta.startswith("\t"):
                chave = bruta.split(" ", 1)[0]
                atual = chave if chave in origens else atual
                continue
            for x in linhas(bruta[1:]):
                classe = ("assistente" if x in escritas else
                          "terminal" if x in coleta.terminal else "sem_registro")
                contas[COM_TESTES][origens[atual]][classe] += 1
                if not nome.startswith("ml/tests/"):
                    contas[SEM_TESTES][origens[atual]][classe] += 1
    return contas


def porcento(parte: int, todo: int) -> str:
    return f"{100 * parte / todo:.1f}%".replace(".", ",") if todo else "—"


def _milhar(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def tabela(grupos: dict[str, dict[str, int]]) -> str:
    saida = ["| pasta | arquivos | linhas consideradas | do assistente | % | só novas | % |",
             "|---|---|---|---|---|---|---|"]
    for nome, g in grupos.items():
        saida.append(f"| {nome} | {g['arquivos']} | {_milhar(g['linhas'])} | {_milhar(g['assistente'])} | "
                     f"{porcento(g['assistente'], g['linhas'])} | {_milhar(g['so_novas'])} | "
                     f"{porcento(g['so_novas'], g['linhas'])} |")
    return "\n".join(saida)


def tabela_git(contas: dict[str, dict[str, Counter]]) -> str:
    saida = ["| último commit da linha | linhas | % | pelo método | só no terminal | sem registro aqui |",
             "|---|---|---|---|---|---|"]
    for grupo, por_origem in contas.items():
        todas = sum(sum(c.values()) for c in por_origem.values())
        saida.append(f"| **{grupo}** | {_milhar(todas)} | | | | |")
        for origem, c in por_origem.items():
            n = sum(c.values())
            saida.append(f"| {origem} | {_milhar(n)} | {porcento(n, todas)} | {_milhar(c['assistente'])} | "
                         f"{_milhar(c['terminal'])} | {_milhar(c['sem_registro'])} |")
    return "\n".join(saida)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Linhas de código escritas pelo assistente, pelos registros")
    p.add_argument("--registros", nargs="+", type=Path,
                   help="pastas com os .jsonl (padrão: as deste projeto em ~/.claude/projects)")
    p.add_argument("--raiz", type=Path, default=RAIZ, help="raiz do repositório")
    p.add_argument("--commit", default="HEAD", help="commit medido")
    p.add_argument("--conferir-git", action="store_true",
                   help="cruza as linhas com o git blame e com os comandos de terminal")
    p.add_argument("--saida", type=Path, help="JSON com as contagens (sem nenhum texto)")
    args = p.parse_args(argv)

    pastas = args.registros or pastas_dos_registros(args.raiz, Path.home() / ".claude" / "projects")
    registros = sorted(r for pasta in pastas for r in pasta.rglob("*.jsonl"))
    if not registros:
        print("[ERRO] nenhum registro de sessão encontrado")
        return 1
    commit = _git(args.raiz, "rev-parse", "--short", args.commit).strip()
    coleta = ler_registros(registros, args.raiz)
    codigo = codigo_do_commit(args.raiz, commit)
    por_arquivo = medir(codigo, coleta)
    grupos = agrupar(por_arquivo)

    inicio = min((i for i, _ in coleta.sessoes.values()), default="")
    fim = max((f for _, f in coleta.sessoes.values()), default="")
    print(f"Commit medido: {commit}")
    print(f"Sessões: {len(coleta.sessoes)} (de {inicio} a {fim}, em UTC)")
    print("Chamadas que escreveram no repositório: "
          + ", ".join(f"{f} {coleta.chamadas[f]}" for f in FERRAMENTAS)
          + f"; fora da conta: {coleta.falhas} com erro e {coleta.sem_resultado} sem resultado\n")
    print(tabela(grupos))
    contas = conferir_git(args.raiz, commit, codigo, coleta) if args.conferir_git else {}
    if contas:
        print("\nConferência pelo Git (não muda o resultado acima):\n\n" + tabela_git(contas))
    if args.saida:
        args.saida.parent.mkdir(parents=True, exist_ok=True)
        args.saida.write_text(json.dumps(
            {"commit": commit, "sessoes": len(coleta.sessoes), "inicio_utc": inicio, "fim_utc": fim,
             "chamadas": dict(coleta.chamadas), "falhas": coleta.falhas,
             "sem_resultado": coleta.sem_resultado, "grupos": grupos, "git": contas,
             "arquivos": por_arquivo}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
