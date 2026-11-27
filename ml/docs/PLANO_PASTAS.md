# Plano: uma pasta por pessoa em `data/vozes`

Decisão (27/11/2026): o plano agora; mover os arquivos **só depois da entrega
final do TCC**, para os caminhos citados no RESUMO e no texto não mudarem antes
dela. Entra junto com a mudança dos scripts já combinada (`MAPA_DO_CODIGO.md`,
"Depois da banca: as pastas"), começando pelas vozes, que são menos arquivos.

## Por quê

- As pastas misturam os códigos de antes e de depois de 06/11/2026. Usam os de
  outubro (L01 = L05, L02 = L06): `teste_proprio/`, `ensaio2/`, `ensaio5/`,
  `outro_mic/`, `reparadas/` e `L02/`. Usam os atuais: `calibracao/`,
  `referencias/`, `teste/`, `fala_livre/`, `descartadas/` e `L06/`.
- **A pasta `data/vozes/L02/` é do L06** (o L02 de outubro). A aba Clonar grava a
  referência em `data/vozes/<código>/referencia/`, então uma gravação do L02 de
  hoje cairia na pasta do L06. Nada seria sobrescrito, porque os nomes são
  diferentes, mas as vozes de duas pessoas ficariam juntas. **Até a mudança, não
  gravar a referência do L02 pela aba.**
- Com uma pasta por pessoa, cumprir o prazo do termo para as vozes reais vira
  apagar uma pasta.

## Estrutura nova

```
data/vozes/
  vozes_autorizadas.json
  L01/  teste/  fala_livre/  referencia/
  L02/  calibracao/  referencia/
  L03/  calibracao/  fala_livre/  referencia/
  L04/  calibracao/  descartadas/  referencia/
  L05/  ensaio1/{real,referencia}  ensaio2/real  ensaio5/{real,referencia}
        celular/  headset/  reparadas/{embutido,headset,referencia}  copia_sintese/
  L06/  ensaio3/{real,referencia}  reparadas/embutido  frases/  referencia/
```

A referência preparada que a aba Clonar usa fica dentro da pasta da pessoa
(`L01/referencia/L01.wav`), e a pasta `referencias/` deixa de existir.

## De → para (caminhos em `data/vozes/`, contagem de 27/11/2026)

| hoje | depois | arquivos | de quem |
|---|---|---|---|
| `teste/L01` | `L01/teste` | 10 | L01 |
| `fala_livre/L01` | `L01/fala_livre` | 3 | L01 |
| `referencias/L01.wav` | `L01/referencia/L01.wav` | 1 | L01 |
| `calibracao/L02` | `L02/calibracao` | 10 | L02 |
| `referencias/L02.wav` | `L02/referencia/L02.wav` | 1 | L02 |
| `calibracao/L03` | `L03/calibracao` | 10 | L03 |
| `fala_livre/L03` | `L03/fala_livre` | 3 | L03 |
| `referencias/L03.wav` | `L03/referencia/L03.wav` | 1 | L03 |
| `calibracao/L04` | `L04/calibracao` | 9 | L04 |
| `descartadas/` | `L04/descartadas` | 1 | L04 |
| `referencias/L04.wav` | `L04/referencia/L04.wav` | 1 | L04 |
| `teste_proprio/real` | `L05/ensaio1/real` | 10 | L05 |
| `teste_proprio/referencia` | `L05/ensaio1/referencia` | 2 | L05 |
| `ensaio2/real` | `L05/ensaio2/real` | 10 | L05 |
| `ensaio5/real` | `L05/ensaio5/real` | 10 | L05 |
| `ensaio5/referencia` | `L05/ensaio5/referencia` | 2 | L05 |
| `outro_mic/celular` | `L05/celular` | 10 | L05 |
| `outro_mic/headset` | `L05/headset` | 5 | L05 |
| `reparadas/L01_embutido` | `L05/reparadas/embutido` | 10 | L05 |
| `reparadas/L01_headset` | `L05/reparadas/headset` | 5 | L05 |
| `reparadas/L01_referencia` | `L05/reparadas/referencia` | 2 | L05 |
| `L02/real` | `L06/ensaio3/real` | 10 | L06 (ensaios 3 e 4) |
| `L02/referencia` | `L06/ensaio3/referencia` | 2 | L06 |
| `reparadas/L02_embutido` | `L06/reparadas/embutido` | 10 | L06 |
| `L06/frases` | `L06/frases` (fica) | 10 | L06 |
| `L06/referencia` | `L06/referencia` (fica) | 1 | L06 |
| `referencias/L06.wav` | `L06/referencia/L06.wav` | 1 | L06 |
| **total** | | **150** | mais o `vozes_autorizadas.json` |

Fora de `data/vozes`: as 10 gravações originais de `outputs/demo_propria/` são
voz real de uma pessoa guardada em `outputs/`. Confirmar de quem são (a voz
própria de setembro, provavelmente o L05) e levar para `L05/copia_sintese/`.

## O que muda junto

- `vozes_autorizadas.json`: o caminho da referência de cada voz (o script de
  mudança faz isso).
- `web/referencia.py`: a referência preparada vai para
  `data/vozes/<código>/referencia/`, e não mais para `referencias/`; o teste em
  `tests/test_referencia.py` acompanha.
- `scripts/teste_voz_propria.py`: o `PASTA_PADRAO` (`teste_proprio`). Os
  exemplos de uso de outros 14 scripts citam caminhos antigos, quase todos de
  clones apagados (§10.2.57); atualizar os que ainda existem.
- Documentos: `CLAUDE.md` (2 menções), `README.md`, `MAPA_DO_CODIGO.md`,
  `PLANO_INCREMENTO_4.md` e `etica/PROTOCOLO_GRAVACAO.md` (1 cada).
- **Ficam como estão:** o RESUMO_TCC, com os caminhos da época e uma seção nova
  com esta tabela, e os resultados em `outputs/` que citam caminhos antigos,
  que são registro histórico.

## Como fazer

1. Um script com a tabela acima como dados, que só mostra o que faria, até
   receber `--aplicar`. Ele recusa se algum destino já existir ou se faltar
   alguma origem.
2. Ao aplicar: move (no mesmo disco, sem copiar), confere a contagem e o hash de
   cada arquivo antes e depois, atualiza a lista de vozes, apaga as pastas que
   ficaram vazias e guarda a tabela inversa para desfazer (`--desfazer`).
3. Teste do script em `tests/`, com pastas falsas em `tmp_path`.
4. Depois: `pytest`, `ruff`, `scripts/conferir.py`, e a aba Clonar listando as 6
   vozes com a referência certa.
5. Commit com a tabela no RESUMO.

**Pronto quando:** 150 arquivos nas pastas novas, hashes iguais, nenhuma pasta
antiga sobrando, testes passando e a aba Clonar igual a antes.
