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