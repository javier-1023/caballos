# PERCEPTRÓN - Clasificador de caballos aptos para competencia
# Entradas: peso (kg) y altura (cm) del caballo
# Salida: 1 = apto para competencia, 0 = no apto

import numpy as np

# ── Datos de entrenamiento ──────────────────────────────────────────────────
# Cada fila es un caballo: [peso_normalizado, altura_normalizada]
# Normalizamos dividiendo entre el máximo para que los valores queden entre 0 y 1
X = np.array([
    [0.45, 0.60],   # caballo pequeño y bajo  → no apto
    [0.50, 0.65],   # caballo mediano          → no apto
    [0.80, 0.85],   # caballo grande y alto    → apto
    [0.90, 0.95],   # caballo muy grande       → apto
])

y = np.array([0, 0, 1, 1])  # etiquetas correctas

# ── Configuración del perceptrón ────────────────────────────────────────────
np.random.seed(42)
pesos = np.random.rand(2)   # pesos iniciales aleatorios
bias  = 0.0
tasa  = 0.1                 # tasa de aprendizaje (qué tan grande es cada ajuste)

def activacion_escalon(x):
    """Devuelve 1 si x >= 0.5, si no devuelve 0."""
    return 1 if x >= 0.5 else 0

# ── Entrenamiento ───────────────────────────────────────────────────────────
print("=== ENTRENANDO PERCEPTRÓN ===\n")

for epoca in range(20):  # 20 pasadas por todos los datos
    errores = 0
    for i in range(len(X)):
        suma    = np.dot(pesos, X[i]) + bias   # suma ponderada
        pred    = activacion_escalon(suma)      # aplicar función de activación
        error   = y[i] - pred                  # diferencia entre real y predicho

        # Ajustar pesos solo si hubo error
        pesos += tasa * error * X[i]
        bias  += tasa * error
        errores += abs(error)

    if errores == 0:
        print(f"Convergió en época {epoca + 1} — el perceptrón ya aprendió.\n")
        break

# ── Prueba final ────────────────────────────────────────────────────────────
print("=== RESULTADOS FINALES ===\n")
for i in range(len(X)):
    suma  = np.dot(pesos, X[i]) + bias
    pred  = activacion_escalon(suma)
    estado = "APTO" if pred == 1 else "NO APTO"
    print(f"Caballo {i+1}: predicción = {estado}  |  real = {'APTO' if y[i]==1 else 'NO APTO'}")

print(f"\nPesos finales aprendidos: {pesos.round(4)}")
print(f"Bias final: {round(bias, 4)}")
