"""Treinamento Naive Bayes, retomável, para classificação de doenças foliares.

Estrutura esperada do dataset:
  color/
    Apple___Apple_scab/imagem1.jpg
    Tomato___healthy/imagem2.jpg

Uso no Colab ou terminal:
  python -u treinar_personalizado.py /caminho/color /content/saida --backup /content/drive/MyDrive/cache_folhas

O que o script faz:
- extrai as características de cada imagem uma única vez, em lotes, com leitura de imagens
  em paralelo (threads) enquanto a GPU trabalha;
- grava o cache em .npy + checkpoint JSON e retoma de onde parou;
- (opcional) copia o cache para uma pasta de backup (ex.: Google Drive) e o restaura
  sozinho se o Colab reiniciar e apagar o /content;
- classificador: PowerTransformer -> PCA(whiten) -> GaussianNB (Naive Bayes), com busca de
  parâmetros por validação cruzada e calibração das probabilidades;
- avalia em um teste independente e salva o modelo final em joblib.

O arquivo extrator_personalizado.py deve estar na mesma pasta deste script.
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import skew
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    log_loss,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer

from calibracao import temperar_modelo
from extrator_personalizado import (
    TOTAL_FEATURES,
    VERSAO_EXTRATOR,
    dispositivo,
    extrair_lote,
    ler_imagem,
)

try:
    import psutil
except ImportError:  # só para o log; não é obrigatório
    psutil = None

SEMENTE = 42
TEST_SIZE = 0.20
N_SPLITS_MAX = 3
LIMIAR_SUGERIDO = 0.70
PRINT_A_CADA_LOTES = 20
CHECKPOINT_A_CADA_LOTES = 5
BACKUP_A_CADA_IMAGENS = 5000
THREADS_LEITURA = min(4, os.cpu_count() or 1)
EXTENSOES_IMAGEM = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
ARQUIVOS_CACHE = ["caracteristicas.npy", "validos.npy", "imagens_com_erro.txt", "progresso.json"]
T0 = time.time()


def argumentos():
    p = argparse.ArgumentParser(description="Treina um classificador Naive Bayes de doenças foliares.")
    p.add_argument("dataset", nargs="?", default="color", help="Pasta com subpastas por classe.")
    p.add_argument("saida", nargs="?", default="saida_treinamento", help="Pasta para modelo e cache.")
    p.add_argument("--batch-size", type=int, default=32 if dispositivo() == "cuda" else 12)
    p.add_argument("--max-por-classe", type=int, default=800,
                   help="Máximo de imagens por classe (padrão 800; use 0 para usar todas).")
    p.add_argument("--backup", default=None,
                   help="Pasta (ex.: no Google Drive) onde o cache é copiado e restaurado.")
    p.add_argument("--sem-busca", action="store_true",
                   help="Pula a busca de parâmetros (PCA=128, var_smoothing=1e-9).")
    p.add_argument("--sem-calibracao", action="store_true",
                   help="Não aplica a calibração por temperatura (as probabilidades ficam saturadas).")
    p.add_argument("--percentil-novidade", type=float, default=1.0,
                   help="Percentual de fotos de validação rejeitadas como 'fora do padrão' "
                        "(padrão 1.0; menor = site mais permissivo).")
    return p.parse_args()


def recursos():
    ram = f"RAM {psutil.virtual_memory().percent:.0f}%" if psutil else "RAM n/d"
    return f"{ram} | {time.time() - T0:.0f}s"


def listar_imagens(pasta_dataset, max_por_classe=None):
    pasta_dataset = Path(pasta_dataset)
    if not pasta_dataset.is_dir():
        raise FileNotFoundError(f"Pasta do dataset não encontrada: {pasta_dataset.resolve()}")
    caminhos, rotulos = [], []
    rng = np.random.default_rng(SEMENTE)
    for pasta_classe in sorted(p for p in pasta_dataset.iterdir() if p.is_dir()):
        arquivos = sorted(p for p in pasta_classe.iterdir()
                          if p.is_file() and p.suffix.lower() in EXTENSOES_IMAGEM)
        if max_por_classe and len(arquivos) > max_por_classe:
            ids = np.sort(rng.choice(len(arquivos), max_por_classe, replace=False))
            arquivos = [arquivos[int(i)] for i in ids]
        caminhos.extend(str(p.resolve()) for p in arquivos)
        rotulos.extend([pasta_classe.name] * len(arquivos))
    if not caminhos:
        raise ValueError(f"Nenhuma imagem encontrada em subpastas de {pasta_dataset.resolve()}.")
    return caminhos, np.asarray(rotulos, dtype=str)


def assinatura_dataset(caminhos, rotulos):
    """Assinatura que NÃO depende do caminho absoluto nem da data dos arquivos.
    Assim o cache continua válido quando o Colab reinicia e baixa o dataset de novo."""
    sha = hashlib.sha256()
    sha.update(VERSAO_EXTRATOR.encode("utf-8"))
    for caminho, rotulo in zip(caminhos, rotulos):
        p = Path(caminho)
        sha.update(f"{p.parent.name}/{p.name}|{rotulo}|{p.stat().st_size}\n".encode("utf-8", errors="replace"))
    return sha.hexdigest()


def salvar_json_atomico(caminho, dados):
    caminho = Path(caminho)
    tmp = caminho.with_suffix(caminho.suffix + ".tmp")
    tmp.write_text(json.dumps(dados, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, caminho)


def copiar_backup(pasta_cache, backup):
    """Copia o cache para o backup. O JSON de progresso vai por último, então ele nunca
    promete mais do que os dados já copiados."""
    destino = Path(backup) / "cache_extracao"
    destino.mkdir(parents=True, exist_ok=True)
    for nome in ARQUIVOS_CACHE:
        origem = Path(pasta_cache) / nome
        if origem.exists():
            tmp = destino / (nome + ".tmp")
            shutil.copy2(origem, tmp)
            os.replace(tmp, destino / nome)
    print(f"  backup do cache salvo em {destino}")


def restaurar_backup(pasta_cache, backup):
    origem = Path(backup) / "cache_extracao"
    if (Path(pasta_cache) / "progresso.json").exists() or not (origem / "progresso.json").exists():
        return
    print(f"Restaurando cache do backup: {origem}")
    for nome in ARQUIVOS_CACHE:
        if (origem / nome).exists():
            shutil.copy2(origem / nome, Path(pasta_cache) / nome)


def _ler_um(caminho):
    try:
        return ler_imagem(caminho), None
    except Exception as erro:
        return None, erro


def carregar_ou_extrair(caminhos, rotulos, pasta_saida, batch_size, backup=None):
    pasta_cache = Path(pasta_saida) / "cache_extracao"
    pasta_cache.mkdir(parents=True, exist_ok=True)
    if backup:
        restaurar_backup(pasta_cache, backup)
    arquivo_X = pasta_cache / "caracteristicas.npy"
    arquivo_validos = pasta_cache / "validos.npy"
    arquivo_meta = pasta_cache / "progresso.json"
    arquivo_erros = pasta_cache / "imagens_com_erro.txt"

    print("Calculando assinatura do dataset...")
    fingerprint = assinatura_dataset(caminhos, rotulos)
    n = len(caminhos)

    retomar, metadados = False, None
    if arquivo_meta.exists() and arquivo_X.exists() and arquivo_validos.exists():
        try:
            metadados = json.loads(arquivo_meta.read_text(encoding="utf-8"))
            retomar = (
                metadados.get("fingerprint") == fingerprint
                and metadados.get("versao_extrator") == VERSAO_EXTRATOR
                and int(metadados.get("total_imagens", -1)) == n
                and int(metadados.get("total_features", -1)) == TOTAL_FEATURES
            )
            if retomar:
                X = np.load(arquivo_X, mmap_mode="r+")
                validos = np.load(arquivo_validos, mmap_mode="r+")
                retomar = X.shape == (n, TOTAL_FEATURES) and validos.shape == (n,)
        except Exception as erro:
            print(f"Cache anterior não pôde ser retomado ({erro}). Será recriado.")
            retomar = False

    if retomar:
        inicio = max(0, min(int(metadados.get("concluidas", 0)), n))
        if metadados.get("concluido") and inicio == n:
            print(f"Cache completo encontrado: {arquivo_X}")
            return X, validos
        print(f"Retomando extração do ponto {inicio:,}/{n:,}.")
        modo_erros = "a"
    else:
        print("Criando novo cache de características...")
        X = np.lib.format.open_memmap(arquivo_X, mode="w+", dtype=np.float32, shape=(n, TOTAL_FEATURES))
        validos = np.lib.format.open_memmap(arquivo_validos, mode="w+", dtype=np.bool_, shape=(n,))
        validos[:] = False
        X[:] = 0.0
        X.flush()
        validos.flush()
        inicio, modo_erros = 0, "w"
        metadados = {"fingerprint": fingerprint, "versao_extrator": VERSAO_EXTRATOR,
                     "total_imagens": n, "total_features": TOTAL_FEATURES,
                     "concluidas": 0, "concluido": False}
        salvar_json_atomico(arquivo_meta, metadados)

    info = dispositivo()
    print(f"Dispositivo da extração: {info} | lote: {batch_size} | threads de leitura: {THREADS_LEITURA}")
    if info == "cpu":
        print("Aviso: GPU não detectada. A extração será bem mais lenta.")

    pool = ThreadPoolExecutor(max_workers=THREADS_LEITURA)

    def submeter(ini):
        fim = min(ini + batch_size, n)
        return [(i, pool.submit(_ler_um, caminhos[i])) for i in range(ini, fim)]

    lotes_ck, lotes_total, ultimo_backup = 0, 0, inicio
    proximo = submeter(inicio) if inicio < n else []
    with open(arquivo_erros, modo_erros, encoding="utf-8") as log_erros:
        for inicio_lote in range(inicio, n, batch_size):
            fim_lote = min(inicio_lote + batch_size, n)
            atual = proximo
            proximo = submeter(fim_lote) if fim_lote < n else []   # lê o próximo lote enquanto este é processado

            imagens, idx_ok = [], []
            for i, fut in atual:
                img, erro = fut.result()
                if erro is not None:
                    validos[i] = False
                    log_erros.write(f"{caminhos[i]}\t{type(erro).__name__}: {erro}\n")
                else:
                    imagens.append(img)
                    idx_ok.append(i)

            if imagens:
                try:
                    carac = extrair_lote(imagens, espelhar=False, batch_size=batch_size)
                except Exception:
                    # Algo no lote falhou: isola a imagem problemática em vez de derrubar tudo.
                    linhas, idx_ok2 = [], []
                    for i, img in zip(idx_ok, imagens):
                        try:
                            linhas.append(extrair_lote([img], espelhar=False, batch_size=1)[0])
                            idx_ok2.append(i)
                        except Exception as erro:
                            validos[i] = False
                            log_erros.write(f"{caminhos[i]}\t{type(erro).__name__}: {erro}\n")
                    idx_ok = idx_ok2
                    carac = np.asarray(linhas, dtype=np.float32) if linhas else None
                if carac is not None and len(idx_ok):
                    if carac.shape != (len(idx_ok), TOTAL_FEATURES):
                        raise RuntimeError(f"Formato inesperado do extrator: {carac.shape}")
                    ids = np.asarray(idx_ok, dtype=np.int64)
                    X[ids] = carac
                    validos[ids] = True

            lotes_ck += 1
            lotes_total += 1
            if lotes_ck >= CHECKPOINT_A_CADA_LOTES or fim_lote == n:
                X.flush()
                validos.flush()
                log_erros.flush()
                metadados.update({"concluidas": fim_lote, "concluido": fim_lote == n})
                salvar_json_atomico(arquivo_meta, metadados)
                lotes_ck = 0
                if backup and (fim_lote - ultimo_backup >= BACKUP_A_CADA_IMAGENS or fim_lote == n):
                    copiar_backup(pasta_cache, backup)
                    ultimo_backup = fim_lote

            if lotes_total % PRINT_A_CADA_LOTES == 0 or fim_lote == n:
                print(f"Extração: {fim_lote:,}/{n:,} ({100.0 * fim_lote / n:.1f}%) | {recursos()}", flush=True)

    pool.shutdown()
    X.flush()
    validos.flush()
    metadados.update({"concluidas": n, "concluido": True})
    salvar_json_atomico(arquivo_meta, metadados)
    print(f"Cache concluído e salvo em: {pasta_cache}")
    return X, validos


def criar_pipeline(n_componentes=128, suavizacao=1e-9, memoria=None):
    """Naive Bayes Gaussiano sobre características transformadas.
    - PowerTransformer: aproxima cada característica de uma normal (o GaussianNB assume isso);
    - PCA com whitening: decorrela as características (ataca a suposição de independência)."""
    return Pipeline(
        steps=[
            ("transformacao", PowerTransformer(method="yeo-johnson")),
            ("pca", PCA(n_components=n_componentes, whiten=True, random_state=SEMENTE)),
            ("nb", GaussianNB(var_smoothing=suavizacao)),
        ],
        memory=memoria,
    )


def selecionar_modelo(X_treino, y_treino, pasta_saida, sem_busca=False):
    menor_classe = int(np.unique(y_treino, return_counts=True)[1].min())
    n_splits = min(N_SPLITS_MAX, menor_classe)

    if sem_busca or n_splits < 2:
        print("Busca desativada/indisponível; usando PCA=128 e var_smoothing=1e-9.")
        k = min(128, X_treino.shape[1])
        modelo = criar_pipeline(k, 1e-9)
        modelo.fit(X_treino, y_treino)
        return modelo, {"metodo": "configuracao_padrao", "n_componentes": k, "var_smoothing": 1e-9}

    menor_fold = len(X_treino) * (n_splits - 1) // n_splits
    comps = [c for c in (64, 128, 256, 512) if c < menor_fold and c <= X_treino.shape[1]]
    grade = {"pca__n_components": comps, "nb__var_smoothing": [1e-12, 1e-9, 1e-6, 1e-3]}
    print(f"Busca: {len(comps) * 4} combinações x {n_splits} dobras (validação cruzada, F1 macro).")

    cache_pipe = Path(pasta_saida) / ".cache_pipeline"       # evita refazer o PowerTransformer/PCA
    busca = GridSearchCV(
        estimator=criar_pipeline(memoria=str(cache_pipe)),
        param_grid=grade,
        scoring="f1_macro",
        cv=StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEMENTE),
        n_jobs=1,
        verbose=1,
        refit=True,
        error_score="raise",
    )
    busca.fit(X_treino, y_treino)
    melhor = busca.best_estimator_.set_params(memory=None)
    shutil.rmtree(cache_pipe, ignore_errors=True)

    info = {
        "metodo": "GridSearchCV + StratifiedKFold",
        "melhor_f1_macro_cv": float(busca.best_score_),
        "n_componentes": int(busca.best_params_["pca__n_components"]),
        "var_smoothing": float(busca.best_params_["nb__var_smoothing"]),
        "folds_cv": int(n_splits),
    }
    print(f"Melhor F1 macro na validação cruzada: {busca.best_score_:.4f}")
    print(f"Melhores parâmetros: {busca.best_params_}")
    return melhor, info


def grupo_caracteristica(i):
    return "ConvNeXt" if i < 768 else ("HSV" if i < 800 else "LBP")


def salvar_analise_exploratoria(X, y, classes, contagens, pasta_saida):
    """Arquivos para a parte de análise exploratória do trabalho."""
    pasta_saida = Path(pasta_saida)
    with open(pasta_saida / "distribuicao_classes.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["classe", "imagens"])
        w.writerows(zip(classes, map(int, contagens)))
    fig, ax = plt.subplots(figsize=(9, 0.28 * len(classes) + 2))
    ax.barh([str(c) for c in classes], contagens, color="#3f6b3a")
    ax.set_xlabel("Imagens usadas")
    ax.set_title("Distribuição das classes")
    plt.tight_layout()
    fig.savefig(pasta_saida / "distribuicao_classes.png", dpi=150)
    plt.close(fig)

    media, desvio = X.mean(axis=0), X.std(axis=0)
    minimo, maximo, assim = X.min(axis=0), X.max(axis=0), skew(X, axis=0)
    with open(pasta_saida / "estatisticas_caracteristicas.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["indice", "grupo", "media", "desvio", "minimo", "maximo", "assimetria"])
        for i in range(X.shape[1]):
            w.writerow([i, grupo_caracteristica(i), f"{media[i]:.6g}", f"{desvio[i]:.6g}",
                        f"{minimo[i]:.6g}", f"{maximo[i]:.6g}", f"{np.nan_to_num(assim[i]):.4g}"])


def salvar_matriz(y_real, y_pred, classes, destino):
    tamanho = max(10, min(24, 0.42 * len(classes) + 8))
    fig, ax = plt.subplots(figsize=(tamanho, tamanho * 0.85))
    ConfusionMatrixDisplay.from_predictions(
        y_real, y_pred, labels=classes, display_labels=classes,
        xticks_rotation=90, ax=ax, colorbar=False, cmap="Blues",
    )
    ax.set_title("Matriz de confusão — teste independente")
    plt.tight_layout()
    fig.savefig(destino, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    args = argumentos()
    pasta_dataset = Path(args.dataset).resolve()
    pasta_saida = Path(args.saida).resolve()
    pasta_saida.mkdir(parents=True, exist_ok=True)
    max_por_classe = args.max_por_classe or None

    caminhos, y_original = listar_imagens(pasta_dataset, max_por_classe)
    classes_orig, cont_orig = np.unique(y_original, return_counts=True)
    print("\n========== DATASET ==========")
    print(f"Pasta: {pasta_dataset}")
    print(f"Imagens: {len(caminhos):,} | Classes: {len(classes_orig)} | "
          f"Máx. por classe: {max_por_classe or 'todas'} | Dispositivo: {dispositivo()}")

    X_cache, validos_cache = carregar_ou_extrair(
        caminhos, y_original, pasta_saida, max(1, args.batch_size), args.backup
    )
    indices_validos = np.flatnonzero(np.asarray(validos_cache, dtype=bool))
    if len(indices_validos) == 0:
        raise RuntimeError("Nenhuma imagem pôde ser processada pelo extrator.")

    X = np.asarray(X_cache[indices_validos], dtype=np.float32)
    y = y_original[indices_validos]
    classes, contagens = np.unique(y, return_counts=True)
    print("\n========== CARACTERÍSTICAS ==========")
    print(f"Imagens válidas: {len(y):,}/{len(y_original):,} | Matriz X: {X.shape} | Classes: {len(classes)}")
    raras = [str(c) for c, n in zip(classes, contagens) if n < 2]
    if raras:
        raise ValueError("Classes com menos de 2 imagens válidas: " + ", ".join(raras))
    salvar_analise_exploratoria(X, y, classes, contagens, pasta_saida)

    idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=TEST_SIZE, stratify=y, random_state=SEMENTE)
    X_tr, X_te, y_tr, y_te = X[idx_tr], X[idx_te], y[idx_tr], y[idx_te]

    print("\n========== TREINAMENTO (Naive Bayes) ==========")
    print(f"Treino: {len(idx_tr):,} | teste independente: {len(idx_te):,}")
    base, info_busca = selecionar_modelo(X_tr, y_tr, pasta_saida, sem_busca=args.sem_busca)
    acc_base = float(accuracy_score(y_te, base.predict(X_te)))

    modelo_avaliacao = base
    if not args.sem_calibracao:
        print("Calibrando probabilidades (temperatura)...")
        modelo_avaliacao = temperar_modelo(base, X_tr, y_tr, percentil_novidade=args.percentil_novidade)
        print(f"Temperatura ajustada: {modelo_avaliacao.temperatura:.1f}")
        print(f"Limiar de novidade (percentil {args.percentil_novidade:g} da validação): "
              f"{modelo_avaliacao.limiar_novidade:.1f}")

    proba = modelo_avaliacao.predict_proba(X_te)
    previsoes = modelo_avaliacao.classes_[proba.argmax(axis=1)]
    conf = proba.max(axis=1)
    acuracia = float(accuracy_score(y_te, previsoes))
    f1_macro = float(f1_score(y_te, previsoes, average="macro", zero_division=0))
    acc_bal = float(balanced_accuracy_score(y_te, previsoes))
    relatorio = classification_report(y_te, previsoes, labels=classes, target_names=classes,
                                      digits=4, zero_division=0)

    print("\n========== RESULTADO NO TESTE ==========")
    print(f"Acurácia:            {acuracia:.4f}" +
          ("" if args.sem_calibracao else f" (sem calibração: {acc_base:.4f})"))
    print(f"F1 macro:            {f1_macro:.4f}")
    perda_final = log_loss(y_te, proba, labels=list(modelo_avaliacao.classes_))
    perda_crua = log_loss(y_te, base.predict_proba(X_te), labels=list(base.classes_))
    print(f"Log-loss no teste:   {perda_final:.4f} (Naive Bayes cru, sem calibração: {perda_crua:.4f})")
    print(f"Acurácia balanceada: {acc_bal:.4f}")
    print(relatorio)

    acertou = previsoes == y_te
    print(f"Confiança média: {conf[acertou].mean():.2f} nos acertos | "
          f"{conf[~acertou].mean() if (~acertou).any() else float('nan'):.2f} nos erros")
    print("Limiar de confiança -> fotos respondidas / acurácia nelas:")
    tabela_limiar = []
    for lim in (0.5, 0.6, 0.7, 0.8, 0.9):
        m = conf >= lim
        if m.any():
            a = float(accuracy_score(y_te[m], previsoes[m]))
            tabela_limiar.append({"limiar": lim, "respondidas": float(m.mean()), "acuracia": a})
            print(f"  {lim:.1f}: {m.mean():.0%} respondidas, acurácia {a:.4f}")

    novidade = None
    if getattr(modelo_avaliacao, "limiar_novidade", None) is not None:
        pont_te = modelo_avaliacao.pontuacao(X_te)
        rejeitadas = pont_te < modelo_avaliacao.limiar_novidade
        novidade = {"limiar": float(modelo_avaliacao.limiar_novidade),
                    "percentil": float(args.percentil_novidade),
                    "fracao_teste_rejeitada": float(rejeitadas.mean()),
                    "acuracia_nas_aceitas": float(accuracy_score(y_te[~rejeitadas], previsoes[~rejeitadas]))
                    if (~rejeitadas).any() else None,
                    "pontuacao_teste_percentis": {str(q): float(np.percentile(pont_te, q))
                                                  for q in (0.1, 1, 5, 50)}}
        print(f"Fotos fora do padrão no teste: {rejeitadas.mean():.1%} "
              f"(esperado ~{args.percentil_novidade:g}%) | acurácia nas aceitas: "
              f"{novidade['acuracia_nas_aceitas']:.4f}")

    arquivo_relatorio = pasta_saida / "relatorio_teste.txt"
    arquivo_relatorio.write_text(
        f"AVALIAÇÃO EM TESTE INDEPENDENTE ({TEST_SIZE:.0%})\nAcurácia: {acuracia:.6f}\n"
        f"F1 macro: {f1_macro:.6f}\nAcurácia balanceada: {acc_bal:.6f}\n\n{relatorio}",
        encoding="utf-8")
    salvar_matriz(y_te, previsoes, classes, pasta_saida / "matriz_confusao_teste.png")

    print("\nAjustando o modelo final com todas as imagens válidas...")
    if args.sem_calibracao:
        modelo_final = clone(base).fit(X, y)
    else:
        modelo_final = temperar_modelo(base, X, y, percentil_novidade=args.percentil_novidade)
    arquivo_modelo = pasta_saida / "modelo_folhas.joblib"
    joblib.dump(modelo_final, arquivo_modelo, compress=3)

    salvar_json_atomico(pasta_saida / "resumo_treinamento.json", {
        "dataset": str(pasta_dataset),
        "total_imagens_encontradas": int(len(y_original)),
        "imagens_validas": int(len(y)),
        "imagens_com_erro": int(len(y_original) - len(y)),
        "total_classes": int(len(classes)),
        "classes": classes.tolist(),
        "dimensao_caracteristicas": int(TOTAL_FEATURES),
        "versao_extrator": VERSAO_EXTRATOR,
        "algoritmo": "PowerTransformer + PCA(whiten) + GaussianNB",
        "calibrado": not args.sem_calibracao,
        "calibracao": None if args.sem_calibracao else "temperatura sobre log-probabilidades do Naive Bayes",
        "temperatura": getattr(modelo_final, "temperatura", None),
        "limiar_sugerido": LIMIAR_SUGERIDO,
        "limiar_novidade": getattr(modelo_final, "limiar_novidade", None),
        "novidade_no_teste": novidade,
        "avaliacao": {"proporcao_teste": TEST_SIZE, "acuracia": acuracia, "f1_macro": f1_macro,
                      "acuracia_balanceada": acc_bal, "busca": info_busca,
                      "tabela_limiar": tabela_limiar},
        "modelo": str(arquivo_modelo),
    })

    print("\n========== CONCLUÍDO ==========")
    print(f"Modelo salvo: {arquivo_modelo}")
    print(f"Demais arquivos (relatório, matriz, distribuição, estatísticas) em: {pasta_saida}")


if __name__ == "__main__":
    main()
