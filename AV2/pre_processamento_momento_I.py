import pandas as pd
from sklearn.preprocessing import StandardScaler

# Carregar o dataset
df = pd.read_csv("dataset/day.csv")


# A) Selecionar as caracteristicas
caracteristicas = [
    "temp",
    "hum",
    "windspeed",
    "casual",
    "registered"
]

dados = df[caracteristicas].copy()

print("Caracteristicas selecionadas:")
print(dados.head())


# B) Verificar e tratar os dados

print("\nValores ausentes:")
print(dados.isnull().sum())

print("\nRegistros duplicados:")
print(df.duplicated().sum())

print("\nRegistros inconsistentes:")
print((df["cnt"] != df["casual"] + df["registered"]).sum())

# Remover registros duplicados
df = df.drop_duplicates()

# Remover valores ausentes
df = df.dropna(subset=caracteristicas + ["cnt"])

# Remover registros inconsistentes
df = df[
    df["cnt"] == df["casual"] + df["registered"]
]

# Selecionar novamente as caracteristicas
dados = df[caracteristicas].copy()


# C) Verificar variaveis categoricas

print("\nTransformacao de variaveis categoricas:")
print("Nao foi necessaria, pois todas as caracteristicas selecionadas sao numericas.")


# Preservar os dados antes da padronizacao
dados.to_csv("dataset/dados_antes_escala.csv", index=False)


# D) Padronizar os dados

scaler = StandardScaler()

dados_padronizados = scaler.fit_transform(dados)

dados_padronizados = pd.DataFrame(
    dados_padronizados,
    columns=caracteristicas
)

print("\nDados padronizados:")
print(dados_padronizados.head())


# Salvar os dados padronizados
dados_padronizados.to_csv(
    "dataset/dados_padronizados.csv",
    index=False
)


# Resultado final
print("\nPre-processamento concluido")
print("Amostras:", dados_padronizados.shape[0])
print("Caracteristicas:", dados_padronizados.shape[1])