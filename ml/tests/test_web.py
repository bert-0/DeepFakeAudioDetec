"""Interface web (web/app.py): envio, resultado, histórico e API."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

pytest.importorskip("fastapi")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient

from src.config import load_config
from src.limiares import centrado
from src.models import build_model


@pytest.fixture()
def cliente(tmp_path, monkeypatch):
    config = load_config("configs/baseline.yaml")
    torch.manual_seed(0)
    ckpt = tmp_path / "m.pt"
    torch.save({"model_state": build_model(config["model"]).state_dict(),
                "config": config, "threshold": 0.5}, ckpt)
    monkeypatch.setenv("DETECTOR_CONFIG", "configs/baseline.yaml")
    monkeypatch.setenv("DETECTOR_CHECKPOINT", str(ckpt))
    monkeypatch.setenv("DETECTOR_BANCO", str(tmp_path / "h.db"))
    import web.app as modulo

    importlib.reload(modulo)
    return TestClient(modulo.app)


def _wav(tmp_path, taxa=16000, segundos=5.0):
    rng = np.random.default_rng(0)
    arq = tmp_path / "voz.wav"
    sf.write(arq, (rng.standard_normal(int(taxa * segundos)) * 0.1).astype(np.float32), taxa)
    return arq


def test_paginas_abrem(cliente):
    for rota in ("/", "/historico", "/sobre", "/ao-vivo", "/resultado"):
        assert cliente.get(rota).status_code == 200


def test_envio_gera_resultado_e_entra_no_historico(cliente, tmp_path):
    with open(_wav(tmp_path), "rb") as fh:
        r = cliente.post("/analisar", files={"arquivo": ("voz.wav", fh, "audio/wav")},
                         follow_redirects=False)
    assert r.status_code == 303
    pagina = cliente.get(r.headers["location"])
    assert pagina.status_code == 200
    assert "voz.wav" in pagina.text and 'class="barra' in pagina.text
    assert "arquivo nativo de 16 kHz" in pagina.text
    assert "protótipo" not in pagina.text and "confiança" not in pagina.text
    assert "voz.wav" in cliente.get("/historico").text

    rel = cliente.get(r.headers["location"] + "/relatorio.json")
    assert rel.status_code == 200 and "attachment" in rel.headers["content-disposition"]
    assert rel.json()["arquivo"] == "voz.wav" and rel.json()["janelas"]


def test_api_devolve_json_e_escolhe_limiar_pela_taxa(cliente, tmp_path):
    with open(_wav(tmp_path, taxa=48000), "rb") as fh:
        r = cliente.post("/api/analisar", files={"arquivo": ("voz.wav", fh, "audio/wav")})
    dados = r.json()
    assert r.status_code == 200
    assert dados["janelas"] and 0 <= dados["score_medio"] <= 1
    assert "48 kHz" in dados["origem_limiar"]


def test_formato_recusado(cliente):
    r = cliente.post("/analisar", files={"arquivo": ("x.txt", b"ola", "text/plain")})
    assert r.status_code == 400


def test_analise_inexistente(cliente):
    assert cliente.get("/analises/999").status_code == 404


def test_arquivo_curto_nao_e_inconclusivo(cliente, tmp_path):
    """Os áudios do ASVspoof (2-3 s) cabem numa janela só — a unidade em que o
    modelo foi medido. Inconclusivo é só quando não há fala nenhuma."""
    with open(_wav(tmp_path, segundos=2.5), "rb") as fh:
        r = cliente.post("/analisar", files={"arquivo": ("curto.wav", fh, "audio/wav")})
    assert r.status_code == 200
    assert "Inconclusivo" not in r.text
    import re

    assert re.search(r"[01] de 1 janela acima do limiar", r.text)


def test_ao_vivo_sem_sessao(cliente):
    assert cliente.get("/api/ao-vivo").json() == {"existe": False, "rodando": False}


class _ProcFalso:
    """Faz o papel do monitor.py: roda até o arquivo de parada aparecer."""

    def __init__(self, parar: Path):
        self.parar = parar
        self.returncode = None

    def poll(self):
        if self.parar.exists():
            self.returncode = 0
        return self.returncode

    def wait(self, timeout=None):
        return self.poll()

    def terminate(self):
        self.returncode = -1


def test_sessao_ao_vivo_inicia_mostra_so_a_atual_e_vai_para_resultados(cliente, tmp_path,
                                                                     monkeypatch):
    import web.app as modulo
    from monitor import gravar_json
    from src.capture.analyzer import Agregador, Leitura

    monkeypatch.setenv("DETECTOR_PASTA_AO_VIVO", str(tmp_path / "ao_vivo"))
    monkeypatch.setattr(modulo, "_iniciar_monitor",
                        lambda j, w, parar, log, **kw: _ProcFalso(parar))

    assert cliente.post("/api/ao-vivo/iniciar").json() == {"ok": True}
    assert cliente.post("/api/ao-vivo/iniciar").status_code == 409, "uma sessão por vez"
    d = cliente.get("/api/ao-vivo").json()
    assert d["rodando"] and not d["existe"], "ainda sem janela: nada de sessão antiga"

    ag = Agregador(janela_s=4.0, passo_s=2.0)
    for i in range(50):
        ag.adicionar(Leitura(indice=i, instante=2.0 * i, score=0.1 + 0.01 * i, rms=0.1))
    gravar_json(ag, modulo._estado["sessao"]["json"], limiar=0.98,
                origem_limiar="recalibrado", ativo=True)
    d = cliente.get("/api/ao-vivo").json()
    assert d["existe"] and d["rodando"] and len(d["leituras"]) == 40
    assert "peso" in d["leituras"][0]

    parou = cliente.post("/api/ao-vivo/parar").json()
    assert parou["ok"] and parou["analise_id"]
    d = cliente.get("/api/ao-vivo").json()
    assert not d["rodando"]
    import time

    agora = time.time() + 100
    monkeypatch.setattr(modulo, "time", SimpleNamespace(time=lambda: agora, strftime=time.strftime,
                                                        localtime=time.localtime))
    assert cliente.get("/api/ao-vivo").json()["decorrido_s"] == d["decorrido_s"], \
        "o relógio para quando a sessão encerra"
    assert "Sessão ao vivo" in cliente.get("/historico").text
    assert cliente.get(f"/analises/{parou['analise_id']}").status_code == 200


def test_monitor_para_quando_o_arquivo_de_parada_aparece(tmp_path):
    """O caminho real que a interface usa: o monitor vê o arquivo e encerra como
    num Ctrl+C, gravando o JSON final com ativo=false."""
    import json
    import subprocess
    import sys

    config = load_config("configs/baseline.yaml")
    ckpt = tmp_path / "m.pt"
    torch.save({"model_state": build_model(config["model"]).state_dict(),
                "config": config}, ckpt)
    parar = tmp_path / "parar"
    parar.touch()
    saida = tmp_path / "s.json"
    r = subprocess.run([sys.executable, "monitor.py", "--config", "configs/baseline.yaml",
                        "--checkpoint", str(ckpt), "--arquivo", str(_wav(tmp_path, segundos=30)),
                        "--json", str(saida), "--parar-com", str(parar), "--device", "cpu"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert json.loads(saida.read_text(encoding="utf-8"))["ativo"] is False


def _enviar(cliente, tmp_path, nome):
    with open(_wav(tmp_path), "rb") as fh:
        r = cliente.post("/analisar", files={"arquivo": (nome, fh, "audio/wav")},
                         follow_redirects=False)
    return int(r.headers["location"].rsplit("/", 1)[1])


def test_aba_resultado_leva_a_analise_mais_recente(cliente, tmp_path):
    assert "Nenhuma análise ainda" in cliente.get("/resultado").text
    _enviar(cliente, tmp_path, "a.wav")
    ultima = _enviar(cliente, tmp_path, "b.wav")
    r = cliente.get("/resultado", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == f"/analises/{ultima}"


def test_excluir_alguns_e_limpar_tudo(cliente, tmp_path):
    ids = [_enviar(cliente, tmp_path, f"f{i}.wav") for i in range(3)]
    r = cliente.post("/historico/excluir", data={"ids": [ids[0], ids[2]]})
    assert r.status_code == 200
    assert "f1.wav" in r.text and "f0.wav" not in r.text and "f2.wav" not in r.text
    assert cliente.get(f"/analises/{ids[0]}").status_code == 404

    r = cliente.post("/historico/limpar")
    assert "O histórico está vazio" in r.text
    assert "Nenhuma análise ainda" in cliente.get("/resultado").text


def test_limpar_nos_testes_nao_apaga_as_gravacoes_reais(cliente):
    """O conftest põe as pastas da interface no tmp: a limpeza não chega a outputs/."""
    import web.app as modulo

    real = (Path(__file__).resolve().parent.parent / "outputs").resolve()
    for pasta in (modulo.pasta_ao_vivo(), modulo.pasta_clones()):
        assert real not in pasta.resolve().parents and pasta.resolve() != real


def test_excluir_sem_selecao_nao_quebra(cliente):
    assert cliente.post("/historico/excluir", data={}).status_code == 200


def test_trocar_arquivo_e_botao_e_o_campo_fica_fora_da_area_escondida(cliente):
    """O navegador não abre o seletor de um campo dentro de um elemento escondido."""
    html = cliente.get("/").text
    zona = html[html.index('id="zona"'):html.index("</label>", html.index('id="zona"'))]
    assert 'type="file"' not in zona
    assert '<button type="button" id="trocar"' in html


def _sessao_encerrada(cliente, modulo):
    from monitor import gravar_json
    from src.capture.analyzer import Agregador, Leitura

    cliente.post("/api/ao-vivo/iniciar")
    sessao = modulo._estado["sessao"]
    Path(sessao["wav"]).write_bytes(b"RIFF")
    Path(sessao["log"]).write_text("ok", encoding="utf-8")
    ag = Agregador(janela_s=4.0, passo_s=2.0)
    for i in range(5):
        ag.adicionar(Leitura(indice=i, instante=2.0 * i, score=0.3, rms=0.1))
    gravar_json(ag, sessao["json"], limiar=0.7, origem_limiar="recalibrado", ativo=False)
    return cliente.post("/api/ao-vivo/parar").json()["analise_id"]


def test_excluir_registro_apaga_a_gravacao_ao_vivo(cliente, tmp_path, monkeypatch):
    import web.app as modulo

    pasta = tmp_path / "ao_vivo"
    monkeypatch.setenv("DETECTOR_PASTA_AO_VIVO", str(pasta))
    monkeypatch.setattr(modulo, "_iniciar_monitor", lambda j, w, parar, log, **kw: _ProcFalso(parar))

    analise_id = _sessao_encerrada(cliente, modulo)
    outro = _enviar(cliente, tmp_path, "fica.wav")
    assert list(pasta.glob("sessao_*.wav"))

    cliente.post("/historico/excluir", data={"ids": [analise_id]})
    assert not list(pasta.iterdir()), "gravação, JSON, log e marca de parada apagados"
    assert cliente.get(f"/analises/{outro}").status_code == 200
    assert cliente.get("/api/ao-vivo").json() == {"existe": False, "rodando": False}


def test_limpar_apaga_todas_as_gravacoes_e_nada_fora_da_pasta(cliente, tmp_path, monkeypatch):
    import web.app as modulo

    pasta = tmp_path / "ao_vivo"
    monkeypatch.setenv("DETECTOR_PASTA_AO_VIVO", str(pasta))
    monkeypatch.setattr(modulo, "_iniciar_monitor", lambda j, w, parar, log, **kw: _ProcFalso(parar))

    _sessao_encerrada(cliente, modulo)
    antiga = pasta / "sessao_20260101_000000.wav"   # salva antes do caminho ir ao banco
    antiga.write_bytes(b"RIFF")
    fora = tmp_path / "fora.wav"
    fora.write_bytes(b"RIFF")
    r = SimpleNamespace(arquivo="x", duracao_s=1.0, taxa_nativa=None, score_medio=0.1,
                        score_maximo=0.1, limiar=0.5, origem_limiar="", aviso_limiar=None,
                        janelas_uteis=1, janelas_independentes=1.0, janelas=[])
    modulo.banco().salvar(r, "m", gravacao=str(fora))

    cliente.post("/historico/limpar")
    assert not list(pasta.iterdir())
    assert fora.exists(), "caminho fora da pasta ao vivo nunca é apagado"


def test_ao_vivo_pelo_microfone_passa_a_fonte_ao_monitor(cliente, tmp_path, monkeypatch):
    import web.app as modulo

    pedidos = []

    def falso(j, w, parar, log, **kw):
        pedidos.append(kw)
        return _ProcFalso(parar)

    monkeypatch.setenv("DETECTOR_PASTA_AO_VIVO", str(tmp_path / "ao_vivo"))
    monkeypatch.setattr(modulo, "_iniciar_monitor", falso)

    r = cliente.post("/api/ao-vivo/iniciar", json={"fonte": "microfone", "dispositivo": "Headset"})
    assert r.json() == {"ok": True}
    assert pedidos[-1] == {"fonte": "microfone", "dispositivo": "Headset"}
    assert cliente.get("/api/ao-vivo").json()["fonte"] == "microfone"
    cliente.post("/api/ao-vivo/parar")

    cliente.post("/api/ao-vivo/iniciar")
    assert pedidos[-1] == {"fonte": "sistema", "dispositivo": None}, "sem corpo: som do computador"
    cliente.post("/api/ao-vivo/parar")

    assert cliente.post("/api/ao-vivo/iniciar", json={"fonte": "webcam"}).status_code == 422


def test_comando_do_monitor_leva_fonte_e_dispositivo(cliente, tmp_path, monkeypatch):
    import subprocess

    import web.app as modulo

    capturado = {}
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: capturado.setdefault("cmd", cmd))
    modulo._iniciar_monitor(tmp_path / "s.json", tmp_path / "s.wav", tmp_path / "s.parar",
                            tmp_path / "s.log", fonte="microfone", dispositivo="Headset")
    cmd = capturado["cmd"]
    assert cmd[cmd.index("--fonte") + 1] == "microfone"
    assert cmd[cmd.index("--dispositivo-audio") + 1] == "Headset"


def test_lista_de_dispositivos_nao_quebra_sem_placa_de_som(cliente):
    d = cliente.get("/api/ao-vivo/dispositivos").json()
    assert set(d) >= {"sistema", "microfone", "padrao"}
    assert "Microfone" in cliente.get("/ao-vivo").text


def test_arquivo_ilegivel_volta_para_o_envio_com_frase_legivel(cliente):
    r = cliente.post("/analisar", files={"arquivo": ("gravacao.mp3", b"isto nao e audio", "audio/mpeg")})
    assert r.status_code == 422 and "text/html" in r.headers["content-type"]
    assert "Não foi possível ler o áudio" in r.text and "FFmpeg" not in r.text
    assert "Temp" not in r.text and "envio.mp3" not in r.text and '{"detail"' not in r.text
    assert 'action="/analisar"' in r.text, "a página de envio volta, pronta para outra tentativa"

    r = cliente.post("/analisar", files={"arquivo": ("voz.txt", b"x", "text/plain")})
    assert r.status_code == 400 and "Formato não aceito" in r.text


def test_envio_aceita_so_os_formatos_testados(cliente):
    """Só WAV, FLAC e MP3 foram testados (decisão do grupo depois da banca)."""
    for ext in (".m4a", ".ogg", ".opus", ".aac"):
        r = cliente.post("/analisar", files={"arquivo": (f"voz{ext}", b"qualquer coisa", "audio/mpeg")})
        assert r.status_code == 400, ext
        assert f"Formato não aceito ({ext}). Use WAV, FLAC ou MP3." in r.text
    pagina = cliente.get("/").text
    assert 'accept=".flac,.mp3,.wav"' in pagina and "WAV · FLAC · MP3" in pagina


def test_relatorio_baixa_com_qualquer_nome(cliente, tmp_path):
    from urllib.parse import unquote

    for nome in ("fala – teste 🎤.wav", "ação.wav"):
        analise_id = _enviar(cliente, tmp_path, nome)
        r = cliente.get(f"/analises/{analise_id}/relatorio.json")
        assert r.status_code == 200
        cab = r.headers["content-disposition"]
        assert unquote(cab.split("filename*=UTF-8''")[1]) == nome.rsplit(".", 1)[0] + "_relatorio.json"
        cab.encode("latin-1")   # cabeçalho HTTP válido


def test_relatorio_de_sessao_ao_vivo_nao_vira_pasta(cliente, tmp_path, monkeypatch):
    import web.app as modulo

    monkeypatch.setenv("DETECTOR_PASTA_AO_VIVO", str(tmp_path / "ao_vivo"))
    monkeypatch.setattr(modulo, "_iniciar_monitor", lambda j, w, parar, log, **kw: _ProcFalso(parar))
    analise_id = _sessao_encerrada(cliente, modulo)
    cab = cliente.get(f"/analises/{analise_id}/relatorio.json").headers["content-disposition"]
    assert 'filename="Sessao ao vivo (som do computador) ' in cab and "/" not in cab.split(";")[1]


def test_audio_longo_marca_barras_densas(cliente):
    import web.app as modulo

    r = SimpleNamespace(arquivo="longo.wav", duracao_s=540.0, taxa_nativa=16000, score_medio=0.2,
                        score_maximo=0.5, limiar=0.65, origem_limiar="original",
                        aviso_limiar=None, janelas_uteis=269, janelas_independentes=135.0,
                        janelas=[{"t": 2.0 * i, "score": 0.2, "util": True, "peso": 1.0}
                                 for i in range(269)])
    analise_id = modulo.banco().salvar(r, "m")
    pagina = cliente.get(f"/analises/{analise_id}").text
    assert 'class="barras densas"' in pagina and pagina.count('class="barra abaixo') == 269


def test_post_de_outro_site_e_recusado(cliente):
    outro = {"origin": "https://site-qualquer.example"}
    assert cliente.post("/historico/limpar", headers=outro).status_code == 403
    assert cliente.post("/api/ao-vivo/iniciar", headers=outro).status_code == 403
    mesma = {"origin": "http://testserver"}
    assert cliente.post("/historico/excluir", data={}, headers=mesma).status_code == 200


# --------------------------------------------------------------------------- #
# Escala centrada no limiar (src/limiares.py): a tela muda, a decisão não
# --------------------------------------------------------------------------- #
def _sessao(cliente, tmp_path, monkeypatch, limiar, scores):
    import web.app as modulo
    from monitor import gravar_json
    from src.capture.analyzer import Agregador, Leitura

    monkeypatch.setenv("DETECTOR_PASTA_AO_VIVO", str(tmp_path / "ao_vivo"))
    monkeypatch.setattr(modulo, "_iniciar_monitor", lambda j, w, parar, log, **kw: _ProcFalso(parar))
    assert cliente.post("/api/ao-vivo/iniciar").json() == {"ok": True}
    ag = Agregador(janela_s=4.0, passo_s=2.0)
    for i, s in enumerate(scores):
        ag.adicionar(Leitura(indice=i, instante=2.0 * i, score=s, rms=0.1))
    gravar_json(ag, modulo._estado["sessao"]["json"], limiar=limiar, origem_limiar="fusão",
                ativo=True)
    return modulo


def test_api_ao_vivo_manda_o_score_centrado(cliente, tmp_path, monkeypatch):
    _sessao(cliente, tmp_path, monkeypatch, 0.0117, [0.0003, 0.0117, 0.05])
    d = cliente.get("/api/ao-vivo").json()
    assert [round(x["centrado"], 2) for x in d["leituras"]] == [0.02, 0.5, 0.82]
    assert d["centrado_medio"] == pytest.approx(centrado(d["resumo"]["score_medio"], 0.0117))
    assert "0,50 = limiar" in cliente.get("/ao-vivo").text


def test_resultado_da_sessao_desenha_o_limiar_no_meio(cliente, tmp_path, monkeypatch):
    _sessao(cliente, tmp_path, monkeypatch, 0.0117, [0.0003, 0.05, 0.05])
    analise = cliente.post("/api/ao-vivo/parar").json()["analise_id"]
    pagina = cliente.get(f"/analises/{analise}").text
    assert 'class="linha-limiar" style="bottom: 50%"' in pagina
    assert "0 = voz humana · 0,50 = limiar · 1 = voz sintética" in pagina
    altura = round(centrado(0.05, 0.0117) * 100, 1)
    assert altura > 80 and f"height: {altura}%" in pagina, \
        "0,05 com limiar 0,0117 fica bem acima do meio"


def test_ao_vivo_roda_a_fusao_quando_configurada(cliente, tmp_path, monkeypatch):
    import subprocess

    import web.app as modulo

    caminho = tmp_path / "limiar.json"
    caminho.write_text(json.dumps({"modelos": [{"checkpoint": "checkpoints/a.pt"},
                                               {"checkpoint": "checkpoints/b.pt"}]}),
                       encoding="utf-8")
    monkeypatch.setenv("DETECTOR_LIMIAR_FUSAO", str(caminho))
    capturado = {}
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: capturado.setdefault("cmd", cmd))
    modulo._iniciar_monitor(tmp_path / "s.json", tmp_path / "s.wav", tmp_path / "s.parar",
                            tmp_path / "s.log", fonte="microfone")
    cmd = capturado["cmd"]
    assert cmd[cmd.index("--limiar-fusao") + 1] == str(caminho)
    assert "--checkpoint" not in cmd and "--config" not in cmd
    assert modulo._modelo_ao_vivo() == "fusão: a + b"


def test_paginas_nao_dependem_de_dialogos_do_navegador(cliente, tmp_path):
    """O navegador embutido do app responde "cancelar" a confirm() sem mostrar nada:
    excluir e limpar o histórico não faziam nada (24/10/2026)."""
    with open(_wav(tmp_path), "rb") as fh:
        cliente.post("/analisar", files={"arquivo": ("voz.wav", fh, "audio/wav")})
    for rota in ("/historico", "/ao-vivo", "/", "/resultado"):
        texto = cliente.get(rota).text
        assert "confirm(" not in texto and "alert(" not in texto, rota
    historico = cliente.get("/historico").text
    assert 'id="confirmacao"' in historico and ".submit()" in historico


# --------------------------------------------------------------------------- #
# Enviar arquivo com o modelo, a regra e o limiar do ensaio 2 (DETECTOR_LIMIAR_FUSAO)
# --------------------------------------------------------------------------- #
@pytest.fixture()
def cliente_ensaio(tmp_path, monkeypatch):
    from src.scores import checkpoint_fingerprint

    config = load_config("configs/baseline.yaml")
    torch.manual_seed(0)
    estado = build_model(config["model"]).state_dict()
    ckpt = tmp_path / "modelo_teste.pt"
    torch.save({"model_state": estado, "config": config, "threshold": 0.5}, ckpt)
    limiar = tmp_path / "limiar.json"
    limiar.write_text(json.dumps({
        "regra": "logodds", "limiar": -8.0, "origem": "limiar do treino de modelo_teste",
        "modelos": [{"config": "configs/baseline.yaml", "checkpoint": str(ckpt),
                     "impressao": checkpoint_fingerprint(estado)}]}), encoding="utf-8")
    monkeypatch.setenv("DETECTOR_LIMIAR_FUSAO", str(limiar))
    monkeypatch.setenv("DETECTOR_BANCO", str(tmp_path / "h.db"))
    import web.app as modulo

    importlib.reload(modulo)
    return TestClient(modulo.app)


def test_enviar_arquivo_usa_o_limiar_do_ensaio(cliente_ensaio, tmp_path):
    from src.capture.analyzer import sigmoide

    with open(_wav(tmp_path, taxa=24000), "rb") as fh:
        dados = cliente_ensaio.post("/api/analisar",
                                    files={"arquivo": ("clone.wav", fh, "audio/wav")}).json()
    assert dados["limiar"] == pytest.approx(sigmoide(-8.0))
    assert dados["origem_limiar"] == "limiar do treino de modelo_teste"
    pagina = cliente_ensaio.get(f"/analises/{dados['id']}").text
    assert "modelo_teste" in pagina and "0,50 = limiar" in pagina
    sobre = cliente_ensaio.get("/sobre").text
    assert "Modelos em uso" in sobre and "relatório do TCC" in sobre
    assert "18,99%" not in sobre, "os números do baseline_v2 não valem para outro modelo"


def test_ensaio_usa_a_taxa_comum_e_a_media_nos_logodds(tmp_path, monkeypatch):
    import web.analise as analise

    vistos = {}
    original = analise.FileSource

    class _Fonte(original):
        def __init__(self, caminho, sample_rate, bloco=1600, taxa_comum=None):
            vistos["taxa_comum"] = taxa_comum
            super().__init__(caminho, sample_rate, bloco, taxa_comum)

    monkeypatch.setattr(analise, "FileSource", _Fonte)
    from src.scores import checkpoint_fingerprint

    config = load_config("configs/baseline.yaml")
    estado = build_model(config["model"]).state_dict()
    ckpt = tmp_path / "m.pt"
    torch.save({"model_state": estado, "config": config, "threshold": 0.5}, ckpt)
    limiar = tmp_path / "l.json"
    limiar.write_text(json.dumps({"regra": "logodds", "limiar": 0.0, "modelos": [
        {"config": "configs/baseline.yaml", "checkpoint": str(ckpt),
         "impressao": checkpoint_fingerprint(estado)}]}), encoding="utf-8")
    d = analise.Detector(limiar_fusao=str(limiar))
    assert d.regra == "logodds" and d.modelo == "m"
    d.analisar(_wav(tmp_path, taxa=24000))
    assert vistos["taxa_comum"] == analise.TAXA_COMUM_FUSAO == 48000


def test_scores_pequenos_mantem_o_lado_do_limiar():
    """Com limiar de 0,00017, 4 casas decimais trocariam o lado de uma janela."""
    from web.analise import significativos

    assert significativos(0.000164321) == 0.000164321 and round(0.000164321, 4) == 0.0002
    assert significativos(0.123456789) == 0.123457
