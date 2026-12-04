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
