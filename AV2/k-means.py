import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score



# CARREGAR OS DADOS


dados = pd.read_csv("dataset/dados_padronizados.csv")

print("Dados carregados:")
print(dados.head())

print("\nQuantidade de amostras:", dados.shape[0])



# A) TESTAR DIFERENTES VALORES DE K


# Verificar quantidade de amostras distintas
amostras_distintas = len(dados.drop_duplicates())

# Testar K de 2 ate 10, respeitando as amostras distintas
maior_k = min(10, amostras_distintas - 1, len(dados) - 1)

if maior_k < 2:
    raise ValueError("Nao existem amostras distintas suficientes.")

resultados = []

print("\nTestando diferentes valores de K:")

for k in range(2, maior_k + 1):

    modelo = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    grupos = modelo.fit_predict(dados)

    # Calcular Silhouette Score
    silhouette = silhouette_score(dados, grupos)

    # Guardar os resultados
    resultados.append({
        "K": k,
        "Inercia": modelo.inertia_,
        "Silhouette": silhouette
    })

    print("K:", k,
          "| Inercia:", round(modelo.inertia_, 2),
          "| Silhouette:", round(silhouette, 4))



# B) APRESENTAR A INERCIA E O SILHOUETTE


tabela = pd.DataFrame(resultados)

print("\nResultados dos testes:")
print(tabela.round(4))



# C) GRAFICO DO METODO DO COTOVELO


plt.figure(figsize=(8, 5))

plt.plot(
    tabela["K"],
    tabela["Inercia"],
    marker="o"
)

plt.title("Metodo do Cotovelo")
plt.xlabel("Quantidade de grupos (K)")
plt.ylabel("Inercia")

plt.xticks(tabela["K"])

plt.savefig("dataset/metodo_cotovelo.png")
plt.show()
plt.close()



# D) GRAFICO DO SILHOUETTE SCORE


plt.figure(figsize=(8, 5))

plt.plot(
    tabela["K"],
    tabela["Silhouette"],
    marker="o"
)

plt.title("Silhouette Score")
plt.xlabel("Quantidade de grupos (K)")
plt.ylabel("Silhouette Score")

plt.xticks(tabela["K"])

plt.savefig("dataset/silhouette.png")
plt.show()
plt.close()



# E) ESCOLHER A QUANTIDADE DE GRUPOS


# Selecionar o K com maior Silhouette Score
melhor_resultado = tabela["Silhouette"].idxmax()

melhor_k = int(tabela.loc[melhor_resultado, "K"])

print("\nMelhor quantidade de grupos:", melhor_k)

print(
    "Silhouette Score:",
    round(tabela.loc[melhor_resultado, "Silhouette"], 4)
)



# F) EXECUTAR O AGRUPAMENTO FINAL


kmeans_final = KMeans(
    n_clusters=melhor_k,
    random_state=42,
    n_init=10
)

grupos_finais = kmeans_final.fit_predict(dados)

# Carregar os dados antes da padronizacao
dados_originais = pd.read_csv(
    "dataset/dados_antes_escala.csv"
)

# Adicionar os grupos aos dados originais
resultado = dados_originais.copy()

resultado["cluster"] = grupos_finais

print("\nResultado do agrupamento:")
print(resultado.head())



# G) QUANTIDADE E PERCENTUAL POR GRUPO


print("\nQuantidade e percentual por grupo:")

quantidade = resultado["cluster"].value_counts().sort_index()

percentual = (
    resultado["cluster"].value_counts(normalize=True).sort_index() * 100
)

resumo = pd.DataFrame({
    "Quantidade": quantidade,
    "Percentual (%)": percentual.round(2)
})

print(resumo)


# Salvar resultados
tabela.to_csv("dataset/resultados_kmeans.csv", index=False)

resultado.to_csv(
    "dataset/agrupamentos_kmeans.csv",
    index=False
)

resumo.to_csv(
    "dataset/resumo_clusters.csv"
)

