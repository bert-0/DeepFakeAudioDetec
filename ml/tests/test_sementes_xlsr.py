"""Cabeça do modelo final com outras sementes (scripts/sementes_xlsr.py), com camadas sintéticas."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scripts import sementes_xlsr as S  # noqa: E402


def _npz(pasta, nome, n=80, seed=0):
    """A diferença entre as classes mora na camada 3."""
    rng = np.random.default_rng(seed)
    y = (np.arange(n) % 2).astype(np.int8)
    camadas = rng.standard_normal((n, 25, 8)).astype(np.float16)
    camadas[:, 3, :] += (y[:, None] * 1.5).astype(np.float16)
    np.savez(pasta / f"{nome}.npz", arquivo=np.array([f"a{i}.wav" for i in range(n)]),
             classe=np.where(y == 1, "A01", "bonafide"), rotulo=y, cnn=np.zeros((n, 8), np.float16),
             camadas=camadas, lfcc=np.zeros((n, 120), np.float32), medidas=np.zeros((n, 2), np.float32),
             nomes_medidas=np.array(["a", "b"]))


def test_resumo_usa_o_desvio_amostral():
    r = S.resumir([0.96, 0.97, 0.98])
    assert r["media"] == pytest.approx(0.97) and r["desvio"] == pytest.approx(0.01)
    assert (r["minimo"], r["maximo"]) == (0.96, 0.98)


def test_criterio_pede_media_e_desvio():
    assert S.passa({"media": 0.92, "desvio": 0.0099}, 0.92), "média igual ao mínimo passa"
    assert not S.passa({"media": 0.9199, "desvio": 0.001}, 0.92)
    assert not S.passa({"media": 0.99, "desvio": 0.01}, 0.92), "desvio de 0,01 não é menor que 0,01"


def test_minimos_sao_os_mais_exigentes_dos_criterios_registrados():
    """§10.2.43, §10.2.48 e §10.2.49, para ninguém afrouxar depois do resultado."""
    registrados = {"eval da ASVspoof 5": (0.95, 0.955), "2019 LA": (0.95, 0.954),
                   "BRSpeech-DF, teste": (0.90, 0.901), "ReplayDF, 44 montagens": (0.85, 0.948),
                   "In-the-Wild, 16 pessoas": (0.85, 0.92)}
    assert {nome: minimo for nome, (_, minimo) in S.REGUAS.items()} == {n: max(v) for n, v in registrados.items()}
    assert S.SEMENTES == (42, 43, 44, 45, 46) and S.DESVIO_MAXIMO == 0.01


def test_a_semente_original_e_o_padrao_do_treino():
    import inspect

    from scripts.xlsr_congelado import treinar

    assert inspect.signature(treinar).parameters["semente"].default == S.SEMENTES[0]


def test_tabela_mostra_o_criterio_so_na_auc():
    atual = {"reguas": {"r": {"auc": 0.95, "eer": 0.10}}}
    sementes = {1: {"reguas": {"r": {"auc": 0.94, "eer": 0.11}}}, 2: {"reguas": {"r": {"auc": 0.96, "eer": 0.09}}}}
    resumo = S.juntar(atual, sementes, {"r": 0.92})
    assert not resumo["r"]["passou"], "desvio de 0,0141"
    texto = S.tabelas(atual, sementes, resumo)
    assert "| r | 0,9500 | 0,9400 | 0,9600 |" in texto
    assert "| r | 0,9500 | 0,9500 | 0,0141 | 0,9400 | 0,9600 | ≥ 0,920 | não |" in texto
    assert "| r | 10,00 | 10,00 | 1,41 | 9,00 | 11,00 |" in texto


def test_treina_avalia_e_nao_mexe_no_checkpoint_em_uso(tmp_path, monkeypatch, capsys):
    from scripts.xlsr_congelado import ler, treinar

    monkeypatch.setattr("scripts.xlsr_congelado.LOTE", 16)
    monkeypatch.setattr(S, "TREINO", {"a": "treino_a", "b": "treino_b"})
    monkeypatch.setattr(S, "DEVS", {"dev": "dev"})
    monkeypatch.setattr(S, "REGUAS", {"régua": ("regua", 0.5)})
    for i, nome in enumerate(("treino_a", "treino_b", "dev", "regua")):
        _npz(tmp_path, nome, seed=i)
    atual = tmp_path / "cabeca.pt"
    treinar({n: ler(tmp_path / f"{a}.npz") for n, a in S.TREINO.items()}, {"dev": ler(tmp_path / "dev.npz")},
            atual, dispositivo="cpu", epocas=3)
    bytes_antes = atual.read_bytes()
    saida = tmp_path / "r.json"
    comuns = ["--sementes", "42", "43", "44", "--atual", str(atual), "--ssl", str(tmp_path),
              "--dispositivo", "cpu", "--epocas", "3", "--json", str(saida)]

    assert S.main(comuns) == 0
    r = json.loads(saida.read_text(encoding="utf-8"))
    assert atual.read_bytes() == bytes_antes
    assert all((tmp_path / f"cabeca_s{s}.pt").is_file() for s in (42, 43, 44))
    assert list(r["sementes"]) == ["42", "43", "44"]
    assert r["diferenca_da_semente_original"]["régua"] == 0, "a mesma semente repete o treino"
    assert r["sementes"]["42"]["reguas"] == r["atual"]["reguas"]
    assert r["sementes"]["43"]["perda_dev"] != r["sementes"]["42"]["perda_dev"], "outra semente, outro treino"
    aucs = [x["reguas"]["régua"]["auc"] for x in r["sementes"].values()]
    assert r["resumo"]["régua"]["auc"]["media"] == pytest.approx(np.mean(aucs))

    antes = {s: (tmp_path / f"cabeca_s{s}.pt").read_bytes() for s in (42, 43, 44)}
    assert S.main(comuns) == 1, "com um arquivo de semente já salvo, não treina por cima"
    assert "já existe" in capsys.readouterr().out
    assert S.main([*comuns, "--so-avaliar"]) == 0
    assert antes == {s: (tmp_path / f"cabeca_s{s}.pt").read_bytes() for s in (42, 43, 44)}
    assert json.loads(saida.read_text(encoding="utf-8"))["resumo"] == r["resumo"]
