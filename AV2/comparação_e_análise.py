import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression, Ridge, Lasso

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

#DATASETs

#days
#df = pd.read_csv('/content/drive/MyDrive/2026.2/ia/AV 2/dataset/day.csv')

#hour
df = pd.read_csv('/content/drive/MyDrive/2026.2/ia/AV 2/dataset/hour.csv')

# Configurações dos gráficos
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 5)
plt.rcParams["font.size"] = 11

# Organizar os dados cronologicamente
df = df.copy()

df["dteday"] = pd.to_datetime(df["dteday"])

df = df.sort_values("dteday").reset_index(drop=True)

# Separar variáveis numéricas e categóricas
num_cols = [
    "temp", "atemp", "hum", "windspeed"
]

cat_cols = [
    "season", "yr", "mnth", "holiday",
    "weekday", "workingday", "weathersit"
]

# Features e variável-alvo
X = df[num_cols + cat_cols].copy()
y = df["cnt"].copy()

"""ANALISE EXPLORATORIA"""

# 2.1 Distribuição da variável-alvo

plt.figure(figsize=(10, 5))

sns.histplot(
    data=df,
    x="cnt",
    bins=30,
    kde=True
)

plt.title("Distribuição da demanda de bicicletas")
plt.xlabel("Quantidade de bicicletas alugadas")
plt.ylabel("Frequência")

plt.tight_layout()
plt.show()


# 2.2 Relação entre temperatura e demanda

plt.figure(figsize=(10, 5))

sns.scatterplot(
    data=df,
    x="temp",
    y="cnt",
    alpha=0.5
)

plt.title("Temperatura versus demanda de bicicletas")
plt.xlabel("Temperatura normalizada")
plt.ylabel("Quantidade de bicicletas alugadas")

plt.tight_layout()
plt.show()


# 2.3 Matriz de correlação

colunas_corr = num_cols + ["cnt"]

correlacao = df[colunas_corr].corr()

plt.figure(figsize=(9, 7))

sns.heatmap(
    correlacao,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    vmin=-1,
    vmax=1
)

plt.title("Matriz de correlação das variáveis")

plt.tight_layout()
plt.show()

"""DIVISÃO CRONOLÓGICA DOS DADOS"""

# Divisão: 80% treinamento / 20% teste

corte = int(len(X) * 0.80)

X_train = X.iloc[:corte]
X_test = X.iloc[corte:]

y_train = y.iloc[:corte]
y_test = y.iloc[corte:]

# Datas correspondentes ao conjunto de teste
datas_teste = df["dteday"].iloc[corte:]

"""PRÉ-PROCESSAMENTO"""

preprocess = ColumnTransformer([

    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), num_cols),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]), cat_cols)

])

"""TREINAMENTO DOS MODELOS"""

# MODELO 1: REGRESSÃO LINEAR

pipe_linear = Pipeline([
    ("prep", preprocess),
    ("model", LinearRegression())
])

pipe_linear.fit(X_train, y_train)

pred_linear = pipe_linear.predict(X_test)


# MODELO 2: RIDGE

pipe_ridge = Pipeline([
    ("prep", preprocess),
    ("model", Ridge())
])

grid_ridge = GridSearchCV(
    pipe_ridge,
    {"model__alpha": [0.01, 0.1, 1, 10, 100]},
    cv=TimeSeriesSplit(n_splits=5),
    scoring="neg_mean_absolute_error"
)

grid_ridge.fit(X_train, y_train)

pred_ridge = grid_ridge.predict(X_test)


# MODELO 3: LASSO

pipe_lasso = Pipeline([
    ("prep", preprocess),
    ("model", Lasso(max_iter=20000))
])

grid_lasso = GridSearchCV(
    pipe_lasso,
    {"model__alpha": [0.001, 0.01, 0.1, 1, 10]},
    cv=TimeSeriesSplit(n_splits=5),
    scoring="neg_mean_absolute_error"
)

grid_lasso.fit(X_train, y_train)

pred_lasso = grid_lasso.predict(X_test)

"""AVALIAÇÃO E TABELA DE MÉTRICAS"""

# Função para calcular as métricas

def avaliar(y_real, y_previsto):

    mse = mean_squared_error(y_real, y_previsto)

    return {
        "MAE": mean_absolute_error(y_real, y_previsto),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": r2_score(y_real, y_previsto)
    }


# Comparação dos três modelos

resultados = pd.DataFrame({

    "Linear": avaliar(y_test, pred_linear),

    "Ridge": avaliar(y_test, pred_ridge),

    "Lasso": avaliar(y_test, pred_lasso)

}).T


print("RESULTADOS DOS MODELOS")
display(resultados.round(3))


# Melhores hiperparâmetros

print("Melhor alpha Ridge:", grid_ridge.best_params_)
print("Melhor alpha Lasso:", grid_lasso.best_params_)

"""GRAFICO DE VALORES REAIS X PREVISTOS"""

modelos = {
    "Linear": pred_linear,
    "Ridge": pred_ridge,
    "Lasso": pred_lasso
}

plt.figure(figsize=(15, 6))

plt.plot(
    datas_teste,
    y_test,
    label="Valores reais",
    color="black",
    linewidth=2
)

for nome, previsoes in modelos.items():

    plt.plot(
        datas_teste,
        previsoes,
        label=nome,
        alpha=0.8
    )

plt.title("Comparação entre valores reais e previstos")
plt.xlabel("Data")
plt.ylabel("Quantidade de bicicletas")

plt.legend()
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

"""GRAFICO DE DISPERSÃO DE VALORES REAIS X PREVISTOS"""

fig, axes = plt.subplots(1, 3, figsize=(17, 5))

for ax, (nome, previsoes) in zip(axes, modelos.items()):

    ax.scatter(
        y_test,
        previsoes,
        alpha=0.6
    )

    minimo = min(y_test.min(), previsoes.min())
    maximo = max(y_test.max(), previsoes.max())

    ax.plot(
        [minimo, maximo],
        [minimo, maximo],
        color="red",
        linestyle="--"
    )

    ax.set_title(nome)
    ax.set_xlabel("Valores reais")
    ax.set_ylabel("Valores previstos")

fig.suptitle("Valores reais versus valores previstos")

plt.tight_layout()
plt.show()

"""GRAFICO DE ANÁLISE DE RESÍDUOS"""

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for ax, (nome, previsoes) in zip(axes, modelos.items()):

    residuos = y_test.to_numpy() - previsoes

    sns.histplot(
        residuos,
        bins=25,
        kde=True,
        ax=ax
    )

    ax.axvline(
        0,
        color="red",
        linestyle="--"
    )

    ax.set_title(nome)
    ax.set_xlabel("Resíduos")
    ax.set_ylabel("Frequência")

fig.suptitle("Distribuição dos resíduos dos modelos")

plt.tight_layout()
plt.show()

"""VERIFICAR DE ERROS APRESENTAÇÃO PADRAO RELACIONADO AOS VAL.PREVISTOS"""

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for ax, (nome, previsoes) in zip(axes, modelos.items()):

    residuos = y_test.to_numpy() - previsoes

    ax.scatter(
        previsoes,
        residuos,
        alpha=0.5
    )

    ax.axhline(
        0,
        color="red",
        linestyle="--"
    )

    ax.set_title(nome)
    ax.set_xlabel("Valores previstos")
    ax.set_ylabel("Resíduos")

fig.suptitle("Resíduos versus valores previstos")

plt.tight_layout()
plt.show()

"""GRAFICO DE COMPARAÇÃO DAS MÉTRICAS"""

metricas = ["MAE", "MSE", "RMSE", "R2"]

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

axes = axes.flatten()

for ax, metrica in zip(axes, metricas):

    sns.barplot(
        x=resultados.index,
        y=resultados[metrica],
        ax=ax
    )

    ax.set_title(metrica)
    ax.set_xlabel("Modelo")
    ax.set_ylabel("Valor")

fig.suptitle("Comparação das métricas de regressão")

plt.tight_layout()
plt.show()

"""IDENTIFICAR MELHOR MODELO"""

melhor_modelo = resultados["MAE"].idxmin()

print("Melhor modelo:", melhor_modelo)

print("\nMétricas do melhor modelo:")
display(resultados.loc[[melhor_modelo]].round(3))