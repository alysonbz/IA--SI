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