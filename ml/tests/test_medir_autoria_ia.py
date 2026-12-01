"""Medida da autoria do código (scripts/medir_autoria_ia.py).

Registros e repositório sintéticos: nenhuma sessão real é lida.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts.medir_autoria_ia import (
    COM_TESTES,
    CREDITO,
    SEM_MENCAO,
    SEM_TESTES,
    WEB,
    agrupar,
    codigo_do_commit,
    conferir_git,
    ler_registros,
    linhas,
    main,
    medir,
    no_repositorio,
    pastas_dos_registros,
    tabela,
    tabela_git,
)

RAIZ = "E:\\projeto\\Repo"


def _pedido(chave, ferramenta, arquivo, **entrada):
    return {"type": "assistant", "sessionId": "s1", "timestamp": "2026-10-03T01:00:00.000Z",
            "message": {"content": [{"type": "text", "text": "vou editar"},
                                    {"type": "tool_use", "id": chave, "name": ferramenta,
                                     "input": {"file_path": arquivo, **entrada}}]}}


def _resultado(*chaves, erro=False, original=None):
    d = {"type": "user", "sessionId": "s1", "timestamp": "2026-10-04T01:00:00.000Z",
         "message": {"content": [{"type": "tool_result", "tool_use_id": c, "is_error": erro} for c in chaves]}}
    return d if original is None else {**d, "toolUseResult": {"originalFile": original}}


def _registro(pasta, *itens, nome="sessao.jsonl"):
    pasta.mkdir(parents=True, exist_ok=True)
    caminho = pasta / nome
    caminho.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in itens), encoding="utf-8")
    return caminho


def test_linhas_curtas_e_em_branco_nao_contam():
    texto = "\n   \nx = 1\n    return valor\n}  )  ]\n  a b c d e f g\n  a b c d e f g h\n"
    assert linhas(texto) == ["return valor", "a b c d e f g h"], "8 caracteres, sem contar os espaços"


def test_caminho_dentro_do_repositorio():
    assert no_repositorio("e:\\Projeto\\repo\\ml\\src\\A.py", RAIZ) == "ml/src/a.py"
    assert no_repositorio("E:/projeto/Repo/ml/web/app.py", RAIZ) == "ml/web/app.py"
    assert no_repositorio("E:\\projeto\\Repo2\\ml\\src\\a.py", RAIZ) is None
    assert no_repositorio("C:\\Temp\\a.py", RAIZ) is None


def test_junta_write_edit_e_multiedit_do_mesmo_arquivo(tmp_path):
    a = RAIZ + "\\ml\\src\\a.py"
    registro = _registro(
        tmp_path,
        _pedido("1", "Write", a, content="linha do write\n"), _resultado("1"),
        _pedido("2", "Edit", a, old_string="x", new_string="    linha do edit  \n"), _resultado("2"),
        _pedido("3", "MultiEdit", a, edits=[{"old_string": "x", "new_string": "linha um do multi"},
                                            {"old_string": "y", "new_string": "linha dois do multi"}]),
        _resultado("3"),
        _pedido("4", "Write", "C:\\Temp\\rascunho.py", content="linha de fora do repositório"), _resultado("4"))
    c = ler_registros([registro], RAIZ)
    assert dict(c.escritas) == {"ml/src/a.py": {"linha do write", "linha do edit", "linha um do multi",
                                                "linha dois do multi"}}
    assert dict(c.chamadas) == {"Write": 1, "Edit": 1, "MultiEdit": 1}
    assert c.sessoes == {"s1": ("2026-10-03T01:00:00.000Z", "2026-10-04T01:00:00.000Z")}


def test_chamada_com_erro_ou_sem_resultado_nao_conta(tmp_path):
    a = RAIZ + "/ml/src/a.py"
    registro = _registro(tmp_path,
                         _pedido("1", "Write", a, content="linha recusada"), _resultado("1", erro=True),
                         _pedido("2", "Write", a, content="linha interrompida"))
    with open(registro, "a", encoding="utf-8") as f:
        f.write('{"type": "assistant", "mess')  # a sessão aberta deixa a última linha pela metade
    c = ler_registros([registro], RAIZ)
    assert not c.escritas and not c.chamadas
    assert (c.falhas, c.sem_resultado) == (1, 1)


def test_chamada_repetida_em_outro_registro_conta_uma_vez(tmp_path):
    itens = [_pedido("1", "Write", RAIZ + "/ml/src/a.py", content="linha escrita"), _resultado("1")]
    registros = [_registro(tmp_path, *itens, nome=n) for n in ("a.jsonl", "b.jsonl")]
    assert dict(ler_registros(registros, RAIZ).chamadas) == {"Write": 1}


def test_so_novas_tira_o_que_ja_estava_no_arquivo(tmp_path):
    a = RAIZ + "/ml/src/a.py"
    registro = _registro(
        tmp_path,
        # Sem o arquivo anterior, o "antes" é o old_string.
        _pedido("1", "Edit", a, old_string="linha do grupo", new_string="linha do grupo\nlinha nova um"),
        _resultado("1"),
        # Com ele, vale o arquivo inteiro: a linha estava lá, fora do old_string.
        _pedido("2", "Edit", a, old_string="x", new_string="outra do grupo\nlinha nova dois"),
        _resultado("2", original="outra do grupo\nx\n"),
        _pedido("3", "Write", a, content="mais uma do grupo\nlinha nova três"),
        _resultado("3", original="mais uma do grupo\n"))
    c = ler_registros([registro], RAIZ)
    assert c.escritas["ml/src/a.py"] >= {"linha do grupo", "outra do grupo", "mais uma do grupo"}
    assert c.novas["ml/src/a.py"] == {"linha nova um", "linha nova dois", "linha nova três"}


def test_arquivo_anterior_so_vale_com_um_resultado_no_registro(tmp_path):
    a, b = RAIZ + "/ml/src/a.py", RAIZ + "/ml/src/b.py"
    registro = _registro(tmp_path,
                         _pedido("1", "Edit", a, old_string="x", new_string="linha de a.py"),
                         _pedido("2", "Edit", b, old_string="x", new_string="linha de b.py"),
                         _resultado("1", "2", original="linha de a.py\nlinha de b.py"))
    c = ler_registros([registro], RAIZ)
    assert c.novas["ml/src/a.py"] == {"linha de a.py"} and c.novas["ml/src/b.py"] == {"linha de b.py"}


def test_mede_por_arquivo_e_soma_com_e_sem_os_testes(tmp_path):
    registro = _registro(tmp_path,
                         _pedido("1", "Write", RAIZ + "/ml/src/A.py", content="linha escrita\nlinha repetida"),
                         _resultado("1"),
                         _pedido("2", "Write", RAIZ + "/ml/tests/test_a.py", content="linha do teste"),
                         _resultado("2"))
    codigo = {"ml/src/A.py": "linha escrita\n  linha escrita\nlinha do grupo\n\nx = 1\n",
              "ml/web/app.py": "linha escrita\n",  # igual, mas escrita para outro arquivo
              "ml/tests/test_a.py": "linha do teste\n"}
    por_arquivo = medir(codigo, ler_registros([registro], RAIZ))
    assert por_arquivo["ml/src/A.py"] == {"linhas": 3, "assistente": 2, "so_novas": 2}
    assert por_arquivo["ml/web/app.py"]["assistente"] == 0
    grupos = agrupar(por_arquivo)
    assert grupos["ml/scripts"] == {"arquivos": 0, "linhas": 0, "assistente": 0, "so_novas": 0}
    assert grupos["total sem os testes"] == {"arquivos": 2, "linhas": 4, "assistente": 2, "so_novas": 2}
    assert grupos["total com os testes"] == {"arquivos": 3, "linhas": 5, "assistente": 3, "so_novas": 3}
    texto = tabela(grupos)
    assert "| total sem os testes | 2 | 4 | 2 | 50,0% | 2 | 50,0% |" in texto
    assert "| ml/scripts | 0 | 0 | 0 | — | 0 | — |" in texto, "pasta vazia não divide por zero"


def test_acha_a_pasta_do_projeto_pelo_caminho(tmp_path):
    for nome in ("E--projeto-Repo", "e--projeto-repo-ml", "E--projeto-Repo2", "E--outro"):
        (tmp_path / nome).mkdir()
    achadas = [p.name for p in pastas_dos_registros(Path("E:\\projeto\\Repo"), tmp_path)]
    assert sorted(achadas, key=str.lower) == ["E--projeto-Repo", "e--projeto-repo-ml"]
    assert pastas_dos_registros(Path("E:\\projeto\\Repo"), tmp_path / "nao_existe") == []


def _git(raiz, *args, autor="t"):
    subprocess.run(["git", "-C", str(raiz), "-c", f"user.name={autor}", "-c", "user.email=t@t",
                    "-c", "commit.gpgsign=false", *args], check=True, capture_output=True)


@pytest.fixture()
def repositorio(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("sem git")
    raiz = tmp_path / "repo"
    for nome, texto in {"ml/src/a.py": "linha do assistente\nlinha do grupo é esta\n",
                        "ml/web/templates/p.html": "<p>pagina inicial</p>\n",
                        "ml/web/requirements.txt": "fastapi==1.0.0\n",
                        "ml/train.py": "fora das quatro pastas\n"}.items():
        (raiz / nome).parent.mkdir(parents=True, exist_ok=True)
        (raiz / nome).write_text(texto, encoding="utf-8")

    _git(raiz, "init", "-q")
    _git(raiz, "add", ".")
    _git(raiz, "commit", "-q", "-m", "teste")
    return raiz


def test_conferencia_pelo_git_separa_quem_assina_o_commit(repositorio, tmp_path):
    a, t = repositorio / "ml/src/a.py", repositorio / "ml/tests/test_a.py"
    with open(a, "a", encoding="utf-8") as f:
        f.write("linha da sessão na web\n")
    _git(repositorio, "commit", "-q", "-a", "-m", "na web", autor="Claude")
    with open(a, "a", encoding="utf-8") as f:
        f.write("linha escrita no terminal\nlinha sem registro\n")
    t.parent.mkdir()
    t.write_text("linha do assistente no teste\n", encoding="utf-8")
    _git(repositorio, "add", ".")
    _git(repositorio, "commit", "-q", "-m", "local\n\nCo-Authored-By: Claude Opus <noreply@anthropic.com>")
    comandos = {"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": "c", "name": "Bash",
         "input": {"command": "cat >> a.py <<FIM\nlinha escrita no terminal\nFIM"}},
        {"type": "tool_use", "id": "e", "name": "Bash", "input": {"command": "linha sem registro"}}]}}
    registro = _registro(tmp_path / "registros", comandos, _resultado("c"), _resultado("e", erro=True),
                         _pedido("1", "Write", str(a), content="linha do assistente"), _resultado("1"),
                         _pedido("2", "Write", str(t), content="linha do assistente no teste"), _resultado("2"))
    coleta = ler_registros([registro], repositorio)
    assert sum(coleta.chamadas.values()) == 2, "comando de terminal não é chamada de escrita"
    assert coleta.sem_resultado == 0
    contas = conferir_git(repositorio, "HEAD", codigo_do_commit(repositorio, "HEAD"), coleta)
    sem, com = contas[SEM_TESTES], contas[COM_TESTES]
    assert dict(sem[SEM_MENCAO]) == {"assistente": 1, "sem_registro": 2}, "o a.py e o p.html do 1º commit"
    assert dict(sem[WEB]) == {"sem_registro": 1}
    assert dict(sem[CREDITO]) == {"terminal": 1, "sem_registro": 1}, "comando com erro não conta"
    assert dict(com[CREDITO]) == {"assistente": 1, "terminal": 1, "sem_registro": 1}
    assert f"| {CREDITO} | 3 | 42,9% | 1 | 1 | 1 |" in tabela_git(contas)


def test_le_o_commit_e_nao_a_pasta_de_trabalho(repositorio):
    (repositorio / "ml/src/a.py").write_text("mudança sem commit\n", encoding="utf-8")
    (repositorio / "ml/src/novo.py").write_text("arquivo sem commit\n", encoding="utf-8")
    codigo = codigo_do_commit(repositorio, "HEAD")
    assert sorted(codigo) == ["ml/src/a.py", "ml/web/templates/p.html"]
    assert "linha do grupo é esta" in codigo["ml/src/a.py"]


def test_saida_tem_so_contagens(repositorio, tmp_path, capsys):
    pasta = tmp_path / "registros"
    segredo = "linha do assistente"
    _registro(pasta, _pedido("1", "Write", str(repositorio / "ml/src/a.py"), content=segredo), _resultado("1"))
    saida = tmp_path / "saida" / "autoria.json"
    assert main(["--raiz", str(repositorio), "--registros", str(pasta), "--saida", str(saida)]) == 0
    impresso = capsys.readouterr().out
    assert "| ml/src | 1 | 2 | 1 | 50,0% | 1 | 50,0% |" in impresso and "Sessões: 1" in impresso
    gravado = saida.read_text(encoding="utf-8")
    assert json.loads(gravado)["grupos"]["total com os testes"]["linhas"] == 3
    assert segredo not in impresso + gravado, "o texto das sessões nunca sai do registro"
    assert main(["--raiz", str(repositorio), "--registros", str(tmp_path / "vazia")]) == 1
