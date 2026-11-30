"""Calibração por temperatura + detecção de fotos fora do padrão para o Naive Bayes.

1) Temperatura
   O GaussianNB costuma ser extremamente confiante: com muitas características, as
   probabilidades saem como 100% / 0%. Aqui a calibração usa as LOG-probabilidades (que não
   saturam) divididas por uma temperatura T, ajustada para minimizar o erro de
   log-verossimilhança em previsões fora da amostra. A classe prevista não muda; só a
   confiança deixa de ser exagerada.

2) Foto fora do padrão ("não reconheci")
   A temperatura NÃO resolve o caso de uma foto muito diferente das do treino (fundo
   bagunçado, várias folhas, não é folha...): o Naive Bayes sempre escolhe alguma classe, e
   costuma escolher as mesmas. Para detectar isso usamos a pontuação
   max_classe log p(x, classe) no espaço onde o GaussianNB opera: quanto menor, mais a foto
   foge do que o modelo viu. O limiar é um percentil das pontuações de imagens de
   validação (previsões fora da amostra), então só rejeita de propósito ~1% das fotos do
   próprio dataset.

Este módulo precisa estar na mesma pasta do treinar_personalizado.py e do app.py
(o modelo salvo em joblib faz referência a ele).
"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold


def pontuacao_verossimilhanca(pipeline, X):
    """Maior log p(x, classe) segundo o GaussianNB do pipeline (um valor por linha de X).

    As etapas anteriores ao GaussianNB (PowerTransformer + PCA) são aplicadas antes.
    Os valores são todos negativos; quanto MAIS NEGATIVO, mais estranha é a foto.
    """
    nb = pipeline[-1]
    Z = np.asarray(pipeline[:-1].transform(X), dtype=np.float64)
    var = getattr(nb, "var_", None)
    if var is None:                       # scikit-learn antigo
        var = nb.sigma_
    melhor = np.full(len(Z), -np.inf)
    for k in range(len(nb.classes_)):
        ll = (-0.5 * np.sum(np.log(2.0 * np.pi * var[k]))
              - 0.5 * np.sum((Z - nb.theta_[k]) ** 2 / var[k], axis=1))
        melhor = np.maximum(melhor, np.log(nb.class_prior_[k]) + ll)
    return melhor


class ModeloTemperado:
    """Pipeline com GaussianNB + temperatura + limiar de novidade.

    Expõe predict, predict_proba, classes_, pontuacao e fora_do_padrao.
    """

    def __init__(self, pipeline, temperatura, limiar_novidade=None, percentil_novidade=None):
        self.pipeline = pipeline
        self.temperatura = float(temperatura)
        self.limiar_novidade = None if limiar_novidade is None else float(limiar_novidade)
        self.percentil_novidade = percentil_novidade

    @property
    def classes_(self):
        return self.pipeline.classes_

    def predict_proba(self, X):
        lp = np.asarray(self.pipeline.predict_log_proba(X), dtype=np.float64) / self.temperatura
        return np.exp(lp - logsumexp(lp, axis=1, keepdims=True))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def pontuacao(self, X):
        """Quanto menor (mais negativa), mais a foto foge do padrão do treino."""
        return pontuacao_verossimilhanca(self.pipeline, X)

    def fora_do_padrao(self, X, limiar=None):
        """True para as linhas de X que ficam abaixo do limiar de novidade."""
        if limiar is None:
            limiar = getattr(self, "limiar_novidade", None)   # modelos antigos não têm o atributo
        if limiar is None:
            raise ValueError("Este modelo foi treinado sem limiar de novidade; treine novamente.")
        return self.pontuacao(X) < limiar


def _nll(temperatura, log_proba, idx_verdadeiro):
    z = log_proba / temperatura
    z = z - logsumexp(z, axis=1, keepdims=True)
    return -float(np.mean(z[np.arange(len(idx_verdadeiro)), idx_verdadeiro]))


def ajustar_temperatura(log_proba, idx_verdadeiro):
    """Busca o T que minimiza a log-verossimilhança negativa (grade grossa + refinamento)."""
    lp = np.asarray(log_proba, dtype=np.float64)
    grade = np.logspace(-1, 6, 141)
    erros = [_nll(t, lp, idx_verdadeiro) for t in grade]
    i = int(np.argmin(erros))
    lo, hi = np.log10(grade[max(i - 1, 0)]), np.log10(grade[min(i + 1, len(grade) - 1)])
    res = minimize_scalar(lambda u: _nll(10 ** u, lp, idx_verdadeiro),
                          bounds=(lo, hi), method="bounded")
    return float(10 ** res.x)


def temperar_modelo(pipeline, X, y, n_splits=3, semente=42, percentil_novidade=1.0):
    """Ajusta T e o limiar de novidade com previsões fora da amostra (validação cruzada) e
    devolve o modelo final treinado em todos os dados recebidos.

    percentil_novidade: percentual das imagens de validação que ficam abaixo do limiar
    (1.0 = rejeita ~1% das fotos parecidas com as do treino). Menor = mais permissivo.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    classes, contagens = np.unique(y, return_counts=True)
    n_splits = max(2, min(n_splits, int(contagens.min())))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=semente)

    lp = np.zeros((len(y), len(classes)))
    pontuacoes = np.zeros(len(y))
    for ids_tr, ids_va in cv.split(X, y):
        m = clone(pipeline).fit(X[ids_tr], y[ids_tr])
        lp[ids_va] = m.predict_log_proba(X[ids_va])
        pontuacoes[ids_va] = pontuacao_verossimilhanca(m, X[ids_va])

    idx = np.searchsorted(classes, y)
    temperatura = ajustar_temperatura(lp, idx)
    limiar = float(np.percentile(pontuacoes, percentil_novidade))
    return ModeloTemperado(clone(pipeline).fit(X, y), temperatura, limiar, percentil_novidade)
