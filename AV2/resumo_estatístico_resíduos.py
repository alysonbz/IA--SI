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