import pandas as pd
import matplotlib.pyplot as plt

# Carregar os dados agrupados
df = pd.read_csv("dataset/agrupamentos_kmeans.csv")

# Características que serão analisadas
caracteristicas = [
    "temp",
    "hum",
    "windspeed",
    "casual",
    "registered"
]

# Calcular as médias de cada grupo
medias = df.groupby("cluster")[caracteristicas].mean()

# Calcular as medianas de cada grupo
medianas = df.groupby("cluster")[caracteristicas].median()

print("Médias de cada cluster:")
print(medias.round(2))

print("\nMedianas de cada cluster:")
print(medianas.round(2))

# Criar tabela comparativa
comparacao = pd.concat(
    [medias, medianas],
    axis=1,
    keys=["Médias", "Medianas"]
)

print("\nTabela comparativa:")
print(comparacao.round(2))

# Salvar os resultados
comparacao.to_csv("dataset/comparacao_clusters.csv")

print("\nAnálise concluída!")


# Calcular as médias para os gráficos
medias = df.groupby("cluster")[caracteristicas].mean()

# Gráfico 1: características climáticas
medias[["temp", "hum", "windspeed"]].plot(
    kind="bar",
    figsize=(8, 5)
)

plt.title("Características climáticas por cluster")
plt.xlabel("Cluster")
plt.ylabel("Média")
plt.xticks(rotation=0)
plt.legend(title="Características")
plt.tight_layout()
plt.savefig("dataset/grafico_clima_clusters.png")
plt.close()

# Gráfico 2: quantidade de usuários
medias[["casual", "registered"]].plot(
    kind="bar",
    figsize=(8, 5)
)

plt.title("Quantidade média de usuários por cluster")
plt.xlabel("Cluster")
plt.ylabel("Quantidade média de usuários")
plt.xticks(rotation=0)
plt.legend(title="Tipo de usuário")
plt.tight_layout()
plt.savefig("dataset/grafico_usuarios_clusters.png")
plt.close()

print("Gráficos criados com sucesso!")