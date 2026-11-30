"""Diagnóstico: por que imagens diferentes dão o mesmo resultado?

Uso (na pasta folhas, com o venv ativo), passando 2 ou mais imagens salvas no computador:
  python diagnostico.py "C:\\caminho\\img1.png" "C:\\caminho\\img2.png" "C:\\caminho\\img3.png"

Ele roda o MESMO caminho do site (extrator + modelo), sem navegador, e mostra em cada etapa
se as imagens realmente produzem resultados diferentes.
"""
import hashlib
import sys
from pathlib import Path

import joblib
import numpy as np

from extrator_personalizado import extrair, ler_imagem

BASE = Path(__file__).parent
CANDIDATOS = [BASE / "saida_treinamento" / "modelo_folhas.joblib", BASE / "modelo_folhas.joblib"]


def nome(classe):
    return str(classe).replace("___", " — ").replace("_", " ")


def top3(proba, classes):
    ordem = np.argsort(proba)[::-1][:3]
    return [(nome(classes[i]), round(float(proba[i]) * 100, 1)) for i in ordem]


def main():
    caminhos = sys.argv[1:]
    if len(caminhos) < 2:
        sys.exit('Passe pelo menos 2 imagens: python diagnostico.py "img1.png" "img2.png" "img3.png"')
    arq = next((c for c in CANDIDATOS if c.exists()), None)
    if arq is None:
        sys.exit("modelo_folhas.joblib não encontrado.")
    modelo = joblib.load(arq)

    # Modelo base, antes da calibração (se houver calibração)
    base = modelo
    cals = getattr(modelo, "calibrated_classifiers_", None)
    if cals:
        base = getattr(cals[0], "estimator", None) or getattr(cals[0], "base_estimator", modelo)

    impressoes_vetor, saidas_cal, saidas_cru = [], [], []
    for c in caminhos:
        dados = Path(c).read_bytes()
        x = extrair(ler_imagem(dados)).reshape(1, -1)
        id_arquivo = hashlib.md5(dados).hexdigest()[:8]
        id_vetor = hashlib.md5(x.astype(np.float32).tobytes()).hexdigest()[:8]
        cru = base.predict_proba(x)[0]
        lp = base.predict_log_proba(x)[0]
        ordem = np.argsort(lp)[::-1]
        margem = float(lp[ordem[0]] - lp[ordem[1]])
        cal = modelo.predict_proba(x)[0]
        classes = modelo.classes_

        print(f"\n=== {Path(c).name}")
        print(f"  arquivo (id)            : {id_arquivo}")
        print(f"  vetor de características: id {id_vetor} | soma {x.sum():.4f} | primeiros {np.round(x[0, :3], 4)}")
        print(f"  modelo ANTES da calibração: {top3(cru, base.classes_)} | folga entre 1º e 2º (log): {margem:.1f}")
        print(f"  modelo FINAL (o do site)  : {top3(cal, classes)}")
        impressoes_vetor.append(id_vetor)
        saidas_cal.append(tuple(round(float(p), 3) for p in np.sort(cal)[::-1][:3]))
        saidas_cru.append(tuple(round(float(p), 3) for p in np.sort(cru)[::-1][:3]))

    print("\n================ CONCLUSÃO ================")
    arquivos_distintos = len({hashlib.md5(Path(c).read_bytes()).hexdigest() for c in caminhos}) > 1
    if not arquivos_distintos:
        print("Os arquivos que você passou são idênticos. Passe imagens diferentes.")
    elif len(set(impressoes_vetor)) == 1:
        print("As imagens diferentes geraram o MESMO vetor de características.")
        print("-> O problema está na entrada/extrator (a imagem não está influenciando o vetor).")
    elif len(set(saidas_cal)) == 1:
        print("Os vetores são DIFERENTES, mas o modelo final devolveu probabilidades idênticas.")
        if len(set(saidas_cru)) > 1:
            print("-> A calibração está achatando as probabilidades (o modelo antes dela diferencia).")
        else:
            print("-> O Naive Bayes está saturado (probabilidades extremas): a confiança não depende da imagem.")
    else:
        print("Vetores e probabilidades DIFERENTES para cada imagem.")
        print("-> O modelo e o extrator reagem à imagem. Se o site mostra o mesmo resultado,")
        print("   o problema está na página/navegador (a imagem nova não chega ao servidor).")


if __name__ == "__main__":
    main()
