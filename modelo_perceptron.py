import numpy as np

class PerceptronSimple:
    def __init__(self, n_inputs, tasa_aprendizaje=0.1, max_iter=1000, error_max=0.01, pesos_iniciales=None, umbral=None):
        """
        Clase que implementa un Perceptrón Simple con la Regla Delta.

        Parámetros:
        - n_inputs: número de entradas (features)
        - tasa_aprendizaje (η): valor entre 0 y 1
        - max_iter: número máximo de iteraciones (épocas)
        - error_max (ϵ): error máximo permitido (promedio por patrón)
        - pesos_iniciales: vector de pesos (si no se da, se generan aleatorios)
        - umbral (θ): valor inicial del umbral (si no se da, se genera aleatorio)
        """
        self.n_inputs = n_inputs
        self.tasa_aprendizaje = tasa_aprendizaje
        self.max_iter = max_iter
        self.error_max = error_max
        
        # Inicializar pesos
        if pesos_iniciales is None or len(pesos_iniciales) == 0:
            self.pesos = np.random.uniform(-1, 1, size=n_inputs)
        else:
            self.pesos = np.array(pesos_iniciales)
        
        # Inicializar umbral
        if umbral is None:
            self.umbral = np.random.uniform(-1, 1)
        else:
            self.umbral = umbral

        self.errors = []     # historial de errores por época
        self.history = []    # historial de (pesos, umbral) por época

    def funcion_activacion(self, x):
        """Función de activación escalón."""
        return 1 if x >= 0 else 0

    def predict(self, X):
        """
        Realiza predicciones para un conjunto de entradas.

        Parámetros:
        - X: matriz de entradas (n_patrones x n_inputs)

        Retorna:
        - Vector con predicciones (0 o 1)
        """
        salida = []
        for x in X:
            net = np.dot(x, self.pesos) - self.umbral
            salida.append(self.funcion_activacion(net))
        return np.array(salida)

    def entrenar(self, X, y):
        """
        Entrenamiento con la regla Delta (corrección de error).

        Parámetros:
        - X: matriz de entradas (n_patrones x n_inputs)
        - y: vector de salidas esperadas

        Condiciones de parada:
        1. Se alcanza el número máximo de iteraciones.
        2. El error promedio por patrón <= error_max.
        """
        n_patrones = len(y)

        for epoch in range(self.max_iter):
            total_error = 0

            for xi, yi in zip(X, y):
                # Calcular salida neta
                net = np.dot(xi, self.pesos) - self.umbral
                y_pred = self.funcion_activacion(net)

                # Calcular error
                error = yi - y_pred

                # Regla Delta: ajuste de pesos y umbral
                self.pesos += self.tasa_aprendizaje * error * xi
                self.umbral -= self.tasa_aprendizaje * error  

                total_error += abs(error)

            # Error promedio de la época
            error_promedio = total_error / n_patrones
            self.errors.append(error_promedio)

            # Guardar estado de pesos y umbral en cada época 📌
            self.history.append((self.pesos.copy(), self.umbral))

            # Condición de parada
            if error_promedio <= self.error_max:
                print(f"✅ Convergencia alcanzada en época {epoch+1}")
                break
