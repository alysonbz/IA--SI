import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Carregar o dataset
df = pd.read_csv("dataset/day.csv")

# Número de amostras e características
print("Amostras:", df.shape[0])
print("Características:", df.shape[1])

# Tipos de dados
print("\nTipos de dados:")
print(df.dtypes)

# Informações gerais
print("\nInformações do dataset:")
df.info()


# Verificar valores ausentes
print("\nValores ausentes:")
print(df.isnull().sum())

# Verificar registros duplicados
print("\nRegistros duplicados:")
print(df.duplicated().sum())

# Verificar inconsistências na quantidade de bicicletas
print("\nRegistros com contagem incorreta:")
print((df["cnt"] != df["casual"] + df["registered"]).sum())


print("\nEstatísticas descritivas:")
print(df.describe().round(2))


# Histogramas
df[["temp", "hum", "windspeed", "cnt"]].hist(
    figsize=(10, 8),
    bins=20
)

plt.tight_layout()
plt.savefig("dataset/histogramas.png")
plt.show()

# Boxplots
plt.figure(figsize=(10, 5))
sns.boxplot(data=df[["temp", "hum", "windspeed", "cnt"]])

plt.title("Distribuição e valores discrepantes")
plt.savefig("dataset/boxplots.png")
plt.show()

# Distribuição do total de bicicletas alugadas
plt.figure(figsize=(8, 5))
sns.histplot(df["cnt"], bins=20, kde=True)

plt.title("Distribuição de bicicletas alugadas")
plt.xlabel("Quantidade de bicicletas")
plt.ylabel("Frequência")
plt.savefig("dataset/distribuicao.png")
plt.show()



# Gráfico de dispersão: temperatura e aluguel
plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="temp",
    y="cnt"
)

plt.title("Temperatura x Bicicletas alugadas")
plt.xlabel("Temperatura")
plt.ylabel("Quantidade de bicicletas")
plt.show()

# Matriz de correlação
plt.figure(figsize=(12, 8))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Matriz de correlação")
plt.show()


# Identificação de outliers
colunas = ["temp", "hum", "windspeed", "casual", "registered", "cnt"]

for coluna in colunas:
    Q1 = df[coluna].quantile(0.25)
    Q3 = df[coluna].quantile(0.75)

    IQR = Q3 - Q1

    limite_inferior = Q1 - 1.5 * IQR
    limite_superior = Q3 + 1.5 * IQR

    outliers = df[
        (df[coluna] < limite_inferior) |
        (df[coluna] > limite_superior)
    ]

    print(f"\n{coluna}: {len(outliers)} valores discrepantes")
