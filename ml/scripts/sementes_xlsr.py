"""A cabeça do modelo final treinada com outras sementes (RESUMO_TCC §10.2.59).

O professor recomendou repetir experimentos com sementes diferentes, e o grupo
decidiu fazer isso só com a cabeça do modelo final (§10.2.49). Aqui roda o mesmo
`treinar` do `xlsr_congelado.py`, com os mesmos domínios na mesma ordem (ela muda o
sorteio dos lotes), e só a semente muda. Ela sorteia os pesos iniciais, o dropout e
a ordem dos lotes. As amostras, as divisões e as representações do XLS-R são sempre
as mesmas, então a variação delas não entra na conta.

O checkpoint em uso só é lido: cada semente vai para um arquivo novo, e o script
para antes de treinar se algum deles já existir.

Uso (de dentro de ml/):
    python scripts/sementes_xlsr.py                # treina as cinco e avalia
    python scripts/sementes_xlsr.py --so-avaliar   # refaz as tabelas sem treinar
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

#: A semente do §10.2.49 e as quatro seguintes, escolhidas antes de rodar.
SEMENTES = (42, 43, 44, 45, 46)
ATUAL = "checkpoints/xlsr_congelado_itw.pt"
#: Os do treino do §10.2.49, na mesma ordem.
TREINO = {"asv5": "asv5_train", "brspeech": "brspeech_treino", "salas": "sala_treino", "cv": "cv_treino",
          "replaydf": "replaydf_treino", "inthewild": "inthewild_treino"}
DEVS = {"asv5": "asv5_dev", "brspeech": "brspeech_val", "salas": "sala_dev", "cv": "cv_dev",
        "replaydf": "replaydf_dev", "inthewild": "inthewild_dev"}
#: Régua: (representações, AUC mínima). O mínimo é o mais exigente entre o §10.2.43,
#: o §10.2.48 e o §10.2.49. As réguas dos ensaios saíram com os clones (§10.2.57).
REGUAS = {"eval da ASVspoof 5": ("asv5_eval", 0.955), "2019 LA": ("asv19_train", 0.954),
          "BRSpeech-DF, teste": ("brspeech_test", 0.901), "ReplayDF, 44 montagens": ("replaydf_regua", 0.948),
          "In-the-Wild, 16 pessoas": ("inthewild_regua", 0.92)}
DESVIO_MAXIMO = 0.01


def caminho_da_semente(atual: Path, semente: int) -> Path:
    return atual.with_name(f"{atual.stem}_s{semente}{atual.suffix}")


def resumir(valores) -> dict[str, float]:
    """O desvio é o amostral (n − 1): as sementes são uma amostra das possíveis."""
    v = np.asarray(valores, dtype=np.float64)
    return {"media": float(v.mean()), "desvio": float(v.std(ddof=1)), "minimo": float(v.min()),
            "maximo": float(v.max())}


def passa(resumo_auc: dict[str, float], minimo: float) -> bool:
    """O critério da régua: a média no mínimo ou acima dele, e o desvio abaixo de 0,01."""
    return resumo_auc["media"] >= minimo and resumo_auc["desvio"] < DESVIO_MAXIMO


def _hash(caminho: Path) -> str:
    return hashlib.sha256(caminho.read_bytes()).hexdigest()


def avaliar(modelo: Path, reguas: dict[str, dict], dispositivo: str) -> tuple[dict, dict[str, np.ndarray]]:
    """(época, camadas mais pesadas, AUC e EER de cada régua) e os scores."""
    import torch

    from scripts.estudo_pente import auc
    from scripts.estudo_ssl import eer
    from scripts.xlsr_congelado import carregar, pontuar

    cabeca, ck, dev = carregar(modelo, dispositivo)
    pesos = torch.softmax(cabeca.pesos.detach(), 0).cpu().numpy()
    r = {"arquivo": modelo.name, "epoca": int(ck["epoca"]), "perda_dev": float(ck["perda_dev"]),
         "camadas_mais_pesadas": [int(i) for i in np.argsort(pesos)[::-1][:5]], "reguas": {}}
    scores = {}
    for nome, d in reguas.items():
        s = scores[nome] = pontuar(cabeca, d, dev)
        reais, falsos = s[d["rotulo"] == 0], s[d["rotulo"] == 1]
        r["reguas"][nome] = {"auc": float(auc(falsos, reais)), "eer": float(eer(reais, falsos)[0])}
    return r, scores


def juntar(atual: dict, por_semente: dict[int, dict], minimos: dict[str, float]) -> dict[str, dict]:
    """Por régua: o resumo das sementes, o valor do checkpoint atual e o critério."""
    saida = {}
    for nome, minimo in minimos.items():
        medidas = {m: resumir([r["reguas"][nome][m] for r in por_semente.values()]) for m in ("auc", "eer")}
        saida[nome] = {"minimo": minimo, "atual": atual["reguas"][nome], **medidas,
                       "passou": passa(medidas["auc"], minimo)}
    return saida


def _n(x: float, casas: int = 4) -> str:
    return f"{x:.{casas}f}".replace(".", ",")


def tabelas(atual: dict, por_semente: dict[int, dict], resumo: dict[str, dict]) -> str:
    nomes = " | ".join(str(s) for s in por_semente)
    linhas = []
    for medida, titulo, f in (("auc", "AUC", _n), ("eer", "EER (%)", lambda x: _n(100 * x, 2))):
        linhas += [f"{titulo} por semente", "", f"| régua | atual | {nomes} |", "|---|---" + "|---" * len(por_semente) + "|"]
        for nome in resumo:
            valores = " | ".join(f(r["reguas"][nome][medida]) for r in por_semente.values())
            linhas.append(f"| {nome} | {f(atual['reguas'][nome][medida])} | {valores} |")
        linhas += ["", f"{titulo}: resumo das sementes", ""]
        criterio = medida == "auc"
        linhas += ["| régua | atual | média | desvio-padrão | mínimo | máximo |" + (" critério | passou |" if criterio else ""),
                   "|---|---|---|---|---|---|" + ("---|---|" if criterio else "")]
        for nome, r in resumo.items():
            m = r[medida]
            linha = (f"| {nome} | {f(r['atual'][medida])} | {f(m['media'])} | {f(m['desvio'])} | "
                     f"{f(m['minimo'])} | {f(m['maximo'])} |")
            if criterio:
                linha += f" ≥ {_n(r['minimo'], 3)} | {'sim' if r['passou'] else 'não'} |"
            linhas.append(linha)
        linhas.append("")
    return "\n".join(linhas)


def main(argv=None) -> int:
    from scripts.xlsr_congelado import EPOCAS, ler, treinar

    p = argparse.ArgumentParser(description="Cabeça do modelo final com sementes diferentes")
    p.add_argument("--sementes", type=int, nargs="+", default=list(SEMENTES))
    p.add_argument("--atual", type=Path, default=Path(ATUAL), help="checkpoint em uso, só para comparar")
    p.add_argument("--ssl", type=Path, default=Path("outputs/ssl"), help="pasta das representações")
    p.add_argument("--so-avaliar", action="store_true", help="usa os checkpoints das sementes já treinados")
    p.add_argument("--dispositivo", default="cuda")
    p.add_argument("--epocas", type=int, default=EPOCAS)
    p.add_argument("--json", type=Path, default=Path("outputs/xlsr_sementes.json"))
    args = p.parse_args(argv)

    destinos = {s: caminho_da_semente(args.atual, s) for s in args.sementes}
    existentes = [d.name for d in destinos.values() if d.exists()]
    if existentes and not args.so_avaliar:
        print(f"[ERRO] já existe: {', '.join(existentes)}. Nada foi treinado (--so-avaliar usa os que existem).")
        return 1
    hash_antes = _hash(args.atual)

    def abrir(itens):
        return {nome: ler(args.ssl / f"{arquivo}.npz") for nome, arquivo in itens.items()}

    if not args.so_avaliar:
        treino, devs = abrir(TREINO), abrir(DEVS)
        for semente, destino in destinos.items():
            print(f"\n== semente {semente}", flush=True)
            r = treinar(treino, devs, destino, semente=semente, dispositivo=args.dispositivo, epocas=args.epocas)
            destino.with_suffix(".json").write_text(json.dumps(r, indent=1), encoding="utf-8")
        del treino, devs

    reguas = abrir({nome: arquivo for nome, (arquivo, _) in REGUAS.items()})
    atual, scores_atual = avaliar(args.atual, reguas, args.dispositivo)
    por_semente, repeticao = {}, None
    for semente, destino in destinos.items():
        por_semente[semente], scores = avaliar(destino, reguas, args.dispositivo)
        if semente == SEMENTES[0]:
            repeticao = {n: float(np.abs(scores[n] - scores_atual[n]).max()) for n in reguas}
    resumo = juntar(atual, por_semente, {nome: minimo for nome, (_, minimo) in REGUAS.items()})

    print()
    for nome, r in [("atual", atual), *por_semente.items()]:
        print(f"{nome}: época {r['epoca']}, perda média nos devs {_n(r['perda_dev'])}, "
              f"camadas mais pesadas {r['camadas_mais_pesadas']}")
    if repeticao:
        print(f"Semente {SEMENTES[0]} contra o checkpoint atual, maior diferença de score: "
              f"{max(repeticao.values()):.2e}")
    print("\n" + tabelas(atual, por_semente, resumo))
    mantem = all(r["passou"] for r in resumo.values())
    print(f"Critério (todas as réguas): {'o resultado se mantém' if mantem else 'o resultado NÃO se mantém'}")

    inalterado = _hash(args.atual) == hash_antes
    print(f"Checkpoint em uso inalterado: {'sim' if inalterado else 'NÃO'} (sha256 {hash_antes[:16]})")
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(
        {"atual": atual, "sementes": por_semente, "diferenca_da_semente_original": repeticao, "resumo": resumo,
         "desvio_maximo": DESVIO_MAXIMO, "mantem": mantem, "sha256_atual": hash_antes}, ensure_ascii=False,
        indent=1) + "\n", encoding="utf-8")
    print(f"Resultado: {args.json}")
    return 0 if inalterado else 1


if __name__ == "__main__":
    raise SystemExit(main())
