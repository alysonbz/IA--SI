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