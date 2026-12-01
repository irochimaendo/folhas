"""Site: envia a foto, o Flask extrai as características e o Naive Bayes classifica.
Usa o extrator_personalizado.py, o calibracao.py e o modelo_folhas.joblib gerado por
treinar_personalizado.py."""
import base64
import hashlib
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request

import calibracao  # noqa: F401  (o joblib precisa deste módulo para carregar o modelo)
from extrator_personalizado import extrair, ler_imagem

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024

BASE = Path(__file__).parent
CAMINHOS_MODELO = [BASE / "saida_treinamento" / "modelo_folhas.joblib", BASE / "modelo_folhas.joblib"]
arquivo_modelo = next((c for c in CAMINHOS_MODELO if c.exists()), None)
if arquivo_modelo is None:
    raise FileNotFoundError("modelo_folhas.joblib não encontrado. Coloque-o em: "
                            + " ou ".join(str(c) for c in CAMINHOS_MODELO))
modelo = joblib.load(arquivo_modelo)
LIMIAR = 0.70   # ajuste usando a tabela de limiares que o treino imprime

# Foto fora do padrão ("não reconheci"): o limiar vem salvo dentro do modelo (treino novo).
# Para ajustar à mão, coloque um número aqui (veja a linha "[novidade]" no terminal):
# mais NEGATIVO = mais permissivo; mais perto de zero = rejeita mais fotos.
LIMIAR_NOVIDADE = None


def nome_legivel(classe):
    return classe.replace("___", " — ").replace("_", " ")


def avaliar_novidade(X):
    """Devolve (pontuação média, limiar usado, fora_do_padrao). Sem suporte no modelo -> (None, None, False)."""
    if not hasattr(modelo, "pontuacao"):
        return None, None, False
    pont = float(modelo.pontuacao(X).mean())
    limiar = LIMIAR_NOVIDADE if LIMIAR_NOVIDADE is not None else getattr(modelo, "limiar_novidade", None)
    fora = limiar is not None and pont < limiar
    print(f"[novidade] pontuacao={pont:.1f} limiar={limiar} fora_do_padrao={fora}", flush=True)
    return pont, limiar, bool(fora)


def prever(dados):
    img = ler_imagem(dados)
    X = np.stack([extrair(img), extrair(img, espelhar=True)])   # foto + versão espelhada
    proba = modelo.predict_proba(X).mean(axis=0)
    ordem = np.argsort(proba)[::-1][:3]
    top = [(nome_legivel(modelo.classes_[i]), round(float(proba[i]) * 100, 1)) for i in ordem]
    _, _, fora = avaliar_novidade(X)
    # Foto fora do padrão nunca é marcada como confiável, mesmo com probabilidade alta.
    confiavel = float(proba[ordem[0]]) >= LIMIAR and not fora
    return top, confiavel, fora


def processar(arq):
    """Lê o arquivo enviado e devolve (resultado, bytes). Cada chamada usa SÓ a imagem recebida."""
    dados = arq.read()
    id_img = hashlib.md5(dados).hexdigest()[:8]
    print(f"[previsão] arquivo={arq.filename!r} bytes={len(dados)} md5={id_img}", flush=True)
    top, confiavel, fora = prever(dados)
    return {"top": top, "confiavel": confiavel, "fora_do_padrao": fora,
            "arquivo": arq.filename, "md5": id_img}, dados


@app.after_request
def sem_cache(resp):
    resp.headers["Cache-Control"] = "no-store"     # nunca reaproveitar uma resposta antiga
    return resp


@app.route("/prever", methods=["POST"])
def api_prever():
    """Usada pela página (sem recarregar): devolve JSON com o resultado desta imagem."""
    arq = request.files.get("foto")
    if not arq or arq.filename == "":
        return jsonify(ok=False, erro="Nenhuma imagem recebida."), 400
    try:
        resultado, _ = processar(arq)
        return jsonify(ok=True, **resultado)
    except ValueError as e:
        return jsonify(ok=False, erro=str(e)), 400
    except Exception:
        app.logger.exception("Erro ao analisar a imagem")
        return jsonify(ok=False, erro="Erro ao analisar a imagem. Veja o terminal."), 500


@app.route("/", methods=["GET", "POST"])
def index():
    """GET mostra a página. O POST aqui é só um plano B para navegador sem JavaScript."""
    ctx = {}
    if request.method == "POST":
        arq = request.files.get("foto")
        if not arq or arq.filename == "":
            ctx["erro"] = "Escolha uma foto antes de prever."
        else:
            try:
                resultado, dados = processar(arq)
                ctx.update(top=resultado["top"], confiavel=resultado["confiavel"],
                           fora_do_padrao=resultado["fora_do_padrao"],
                           imagem=base64.b64encode(dados).decode(),
                           mime=arq.mimetype or "image/jpeg")
            except ValueError as e:
                ctx["erro"] = str(e)
    return render_template("index.html", **ctx)


if __name__ == "__main__":
    app.run(debug=False)
