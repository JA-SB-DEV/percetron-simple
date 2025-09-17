import pandas as pd

def detect_dimensions(df: pd.DataFrame):
    """
    Detecta automáticamente dimensiones del dataset.
    
    - Entradas: todas las columnas excepto la última
    - Salidas: última columna
    - Patrones: filas
    """
    entradas = df.shape[1] - 1
    salidas = 1
    patrones = df.shape[0]
    
    return {
        "entradas": entradas,
        "salidas": salidas,
        "patrones": patrones
    }
