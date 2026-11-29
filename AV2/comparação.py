

from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error, r2_score

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os

# ==========================================
# 10. VISUALIZACAO DOS RESULTADOS
# ==========================================
# Criar pasta para armazenar os resultados
os.makedirs("resultados", exist_ok=True)

print("\n==========================================")
print("SECAO 10 - VISUALIZACAO DOS RESULTADOS")
print("==========================================")

# Criar tabela completa de metricas

metricas = []

modelos = {
    "Regressao Linear": previsoes_linear,
    "Ridge": previsoes_ridge,
    "Lasso": previsoes_lasso
}

for nome, previsoes in modelos.items():

    mae = mean_absolute_error(y_test, previsoes)

    mse = mean_squared_error(y_test, previsoes)

    rmse = np.sqrt(mse)

    r2 = r2_score(y_test, previsoes)

    metricas.append({
        "Modelo": nome,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    })

tabela_metricas = pd.DataFrame(metricas)

print("\nTabela de metricas:")
print(tabela_metricas.round(3).to_string(index=False))


# Gerar imagem da tabela

fig, ax = plt.subplots(figsize=(11, 3))

ax.axis("off")

tabela = ax.table(
    cellText=tabela_metricas.round(3).values,
    colLabels=tabela_metricas.columns,
    cellLoc="center",
    loc="center"
)

tabela.auto_set_font_size(False)
tabela.set_fontsize(11)
tabela.scale(1.2, 2)

plt.title("Metricas de avaliacao dos modelos", pad=20)

plt.tight_layout()

plt.savefig(
    "resultados/tabela_metricas.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

# ==========================================
# TABELA COMPARATIVA DOS MODELOS
# ==========================================

tabela_comparativa = tabela_metricas.sort_values(
    by="RMSE",
    ascending=True
).reset_index(drop=True)

tabela_comparativa.insert(
    0,
    "Posicao",
    range(1, len(tabela_comparativa) + 1)
)

print("\nTabela comparativa:")
print(tabela_comparativa.round(3).to_string(index=False))


# Gerar imagem

fig, ax = plt.subplots(figsize=(11, 3))

ax.axis("off")

tabela = ax.table(
    cellText=tabela_comparativa.round(3).values,
    colLabels=tabela_comparativa.columns,
    cellLoc="center",
    loc="center"
)

tabela.auto_set_font_size(False)
tabela.set_fontsize(11)
tabela.scale(1.2, 2)

plt.title(
    "Comparacao de desempenho dos modelos",
    pad=20
)

plt.tight_layout()

plt.savefig(
    "resultados/tabela_comparativa.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

# ==========================================
# GRAFICOS: VALORES REAIS X PREVISTOS
# ==========================================

for nome, previsoes in modelos.items():

    plt.figure(figsize=(8, 6))

    sns.scatterplot(
        x=y_test,
        y=previsoes,
        alpha=0.4
    )

    # Linha de previsao perfeita

    minimo = min(y_test.min(), previsoes.min())
    maximo = max(y_test.max(), previsoes.max())

    plt.plot(
        [minimo, maximo],
        [minimo, maximo],
        linestyle="--",
        label="Previsao perfeita"
    )

    plt.title(f"Valores reais x previstos - {nome}")

    plt.xlabel("Valores reais")
    plt.ylabel("Valores previstos")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    nome_arquivo = nome.lower().replace(" ", "_")

    plt.savefig(
        f"resultados/real_previsto_{nome_arquivo}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

# ==========================================
# ANALISE DA DISTRIBUICAO DOS RESIDUOS
# ==========================================

for nome, previsoes in modelos.items():

    residuos = y_test - previsoes

    nome_arquivo = nome.lower().replace(" ", "_")

    # --------------------------------------
    # GRAFICO 1 - HISTOGRAMA DOS RESIDUOS
    # --------------------------------------

    plt.figure(figsize=(8, 5))

    sns.histplot(
        residuos,
        kde=True,
        bins=30
    )

    plt.axvline(
        0,
        linestyle="--",
        label="Residuo zero"
    )

    plt.title(f"Distribuicao dos residuos - {nome}")

    plt.xlabel("Residuos")
    plt.ylabel("Frequencia")

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        f"resultados/residuos_histograma_{nome_arquivo}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()


    # --------------------------------------
    # GRAFICO 2 - RESIDUOS X PREVISTOS
    # --------------------------------------

    plt.figure(figsize=(8, 5))

    sns.scatterplot(
        x=previsoes,
        y=residuos,
        alpha=0.4
    )

    plt.axhline(
        0,
        linestyle="--",
        label="Residuo zero"
    )

    plt.title(f"Residuos x valores previstos - {nome}")

    plt.xlabel("Valores previstos")
    plt.ylabel("Residuos")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        f"resultados/residuos_previstos_{nome_arquivo}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

# ==========================================
# RESUMO ESTATISTICO DOS RESIDUOS
# ==========================================

resumo_residuos = []

for nome, previsoes in modelos.items():

    residuos = y_test - previsoes

    resumo_residuos.append({

        "Modelo": nome,

        "Media": residuos.mean(),

        "Desvio padrao": residuos.std(),

        "Minimo": residuos.min(),

        "Maximo": residuos.max(),

        "Mediana": residuos.median()

    })

tabela_residuos = pd.DataFrame(resumo_residuos)

print("\nResumo estatistico dos residuos:")

print(
    tabela_residuos.round(3).to_string(index=False)
)


# Salvar imagem da tabela

fig, ax = plt.subplots(figsize=(12, 3))

ax.axis("off")

tabela = ax.table(
    cellText=tabela_residuos.round(3).values,
    colLabels=tabela_residuos.columns,
    cellLoc="center",
    loc="center"
)

tabela.auto_set_font_size(False)
tabela.set_fontsize(10)
tabela.scale(1.2, 2)

plt.title("Resumo estatistico dos residuos", pad=20)

plt.tight_layout()

plt.savefig(
    "resultados/tabela_resumo_residuos.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

# ==========================================
# 11. COMPARACAO FINAL DOS MODELOS
# ==========================================

print("\n==========================================")
print("COMPARACAO FINAL DOS MODELOS")
print("==========================================")

# Organizar os resultados pelo menor RMSE

comparacao_final = tabela_metricas.sort_values(
    by="RMSE",
    ascending=True
).reset_index(drop=True)

print("\nDesempenho dos modelos no conjunto de teste:")
print(comparacao_final.round(3).to_string(index=False))


# Identificar o melhor modelo pelo RMSE

melhor_modelo = comparacao_final.iloc[0]

print("\n==========================================")
print("MELHOR MODELO IDENTIFICADO")
print("==========================================")

print("\nModelo:", melhor_modelo["Modelo"])

print("MAE:", round(melhor_modelo["MAE"], 3))

print("MSE:", round(melhor_modelo["MSE"], 3))

print("RMSE:", round(melhor_modelo["RMSE"], 3))

print("R2:", round(melhor_modelo["R2"], 3))


# Comparar os modelos graficamente

fig, ax = plt.subplots(figsize=(9, 5))

sns.barplot(
    data=comparacao_final,
    x="Modelo",
    y="RMSE"
)

plt.title("Comparacao do RMSE dos modelos no conjunto de teste")

plt.xlabel("Modelos")
plt.ylabel("RMSE")

plt.tight_layout()

plt.savefig(
    "resultados/comparacao_final_rmse.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()


# Gerar conclusao automatica

print("\n==========================================")
print("CONCLUSAO DA COMPARACAO")
print("==========================================")

print(
    f"O modelo {melhor_modelo['Modelo']} apresentou "
    f"o menor RMSE ({melhor_modelo['RMSE']:.3f}) "
    "no conjunto de teste."
)

print(
    f"Seu MAE foi de {melhor_modelo['MAE']:.3f}, "
    f"seu MSE foi de {melhor_modelo['MSE']:.3f} "
    f"e seu R2 foi de {melhor_modelo['R2']:.3f}."
)

print(
    "\nConsiderando o RMSE como criterio principal, "
    "este modelo apresentou o melhor desempenho "
    "entre os modelos avaliados."
)

print("\nComparacao final concluida!")

