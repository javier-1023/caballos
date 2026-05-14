# BACKPROPAGATION - Red neuronal para detectar si un caballo necesita atención veterinaria
# Entradas: peso, altura y edad del caballo (normalizados)
# Salida: 1 = necesita atención urgente, 0 = está bien

import numpy as np

# ── Datos de entrenamiento ──────────────────────────────────────────────────
# [peso_norm, altura_norm, edad_norm]
X = np.array([
    [0.3, 0.4, 0.2],   # caballo joven, liviano, bajo   → sano
    [0.5, 0.6, 0.5],   # caballo adulto, mediano         → sano
    [0.9, 0.5, 0.9],   # caballo muy pesado y viejo      → necesita atención
    [0.8, 0.4, 0.8],   # caballo pesado y viejo          → necesita atención
    [0.2, 0.3, 0.1],   # caballo muy joven y pequeño     → sano
    [0.7, 0.5, 0.85],  # caballo pesado, edad avanzada   → necesita atención
])

y = np.array([[0], [0], [1], [1], [0], [1]])  # etiquetas

# ── Funciones de activación ─────────────────────────────────────────────────
def sigmoide(x):
    return 1 / (1 + np.exp(-x))

def sigmoide_derivada(x):
    """Derivada de la sigmoide — necesaria para calcular gradientes."""
    return x * (1 - x)

# ── Inicializar pesos aleatoriamente ────────────────────────────────────────
np.random.seed(42)
# Capa oculta: 3 entradas → 4 neuronas
pesos_oculta  = np.random.rand(3, 4) - 0.5
bias_oculta   = np.zeros((1, 4))
# Capa de salida: 4 neuronas → 1 salida
pesos_salida  = np.random.rand(4, 1) - 0.5
bias_salida   = np.zeros((1, 1))

tasa = 0.5  # tasa de aprendizaje

# ── Entrenamiento ───────────────────────────────────────────────────────────
print("=== ENTRENANDO RED NEURONAL (BACKPROPAGATION) ===\n")

for epoca in range(5000):

    # FORWARD PASS — calcular predicción capa por capa
    z_oculta  = np.dot(X, pesos_oculta) + bias_oculta
    a_oculta  = sigmoide(z_oculta)       # activación de la capa oculta

    z_salida  = np.dot(a_oculta, pesos_salida) + bias_salida
    prediccion = sigmoide(z_salida)      # predicción final

    # CALCULAR ERROR
    error = y - prediccion               # diferencia entre real y predicho

    # BACKWARD PASS — propagar el error hacia atrás
    d_salida  = error * sigmoide_derivada(prediccion)
    d_oculta  = np.dot(d_salida, pesos_salida.T) * sigmoide_derivada(a_oculta)

    # ACTUALIZAR PESOS
    pesos_salida += np.dot(a_oculta.T, d_salida) * tasa
    bias_salida  += np.sum(d_salida, axis=0, keepdims=True) * tasa
    pesos_oculta += np.dot(X.T, d_oculta) * tasa
    bias_oculta  += np.sum(d_oculta, axis=0, keepdims=True) * tasa

    # Mostrar pérdida cada 1000 épocas
    if (epoca + 1) % 1000 == 0:
        perdida = np.mean(error ** 2)
        print(f"Época {epoca+1:5d} — Pérdida (MSE): {perdida:.6f}")

# ── Resultados finales ──────────────────────────────────────────────────────
print("\n=== RESULTADOS FINALES ===\n")
for i in range(len(X)):
    prob   = prediccion[i][0]
    pred   = 1 if prob >= 0.5 else 0
    estado = "ATENCIÓN URGENTE" if pred == 1 else "SANO"
    real   = "ATENCIÓN URGENTE" if y[i][0] == 1 else "SANO"
    print(f"Caballo {i+1}: predicción = {estado:<18} | real = {real}")
