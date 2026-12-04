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