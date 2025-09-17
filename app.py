# app.py
import io
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from utils import detect_dimensions
from modelo_perceptron import PerceptronSimple

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# 🎨 Configuración inicial
st.set_page_config(page_title="Perceptrón Simple", page_icon="🧠", layout="wide")

st.markdown(
    """
    <h1 style='text-align: center; color: #2E7D32;'>🧠 Aplicativo Perceptrón Simple</h1>
    <p style='text-align: center; color: gray;'>Entrena, visualiza y prueba un perceptrón de forma interactiva</p>
    """,
    unsafe_allow_html=True
)

# ---- Menú lateral ----
menu = st.sidebar.radio(
    "📌 Navegación",
    ["📂 Cargar dataset", "⚙️ Configurar parámetros", "🚀 Entrenamiento", "📉 Visualización del error", "🧪 Probar patrones", "📊 Validación"]
)

# ---- Inicializar session_state ----
if "df" not in st.session_state:
    st.session_state.df = None
if "info" not in st.session_state:
    st.session_state.info = None
if "perceptron" not in st.session_state:
    st.session_state.perceptron = None
if "resultados" not in st.session_state:
    st.session_state.resultados = None
if "params" not in st.session_state:
    st.session_state.params = None
if "validation" not in st.session_state:
    st.session_state.validation = None  # guardará métricas y dataframes de validación

# ---------- Helpers ----------
def make_results_df(X, y, y_pred):
    """Crea DataFrame con columnas x1..xn, Esperado, Predicho"""
    n_features = X.shape[1]
    cols = [f"x{i+1}" for i in range(n_features)]
    df_res = pd.DataFrame(X, columns=cols)
    df_res["Esperado"] = y
    df_res["Predicho"] = y_pred
    return df_res

def to_excel_bytes(sheets: dict):
    """
    sheets: dict where key = sheet_name, value = DataFrame
    returns: bytes (Excel file)
    """
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for name, df in sheets.items():
            df.to_excel(writer, sheet_name=name, index=False)
        writer.save()
    processed_data = output.getvalue()
    return processed_data

# ---------- Sección: Cargar dataset ----------
if menu == "📂 Cargar dataset":
    st.header("📂 Cargar dataset")
    uploaded_file = st.file_uploader("📥 Sube un archivo (CSV, JSON o Excel)", type=["csv", "json", "xls", "xlsx"])

    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith(".csv"):
                st.session_state.df = pd.read_csv(uploaded_file)
            elif uploaded_file.name.endswith(".json"):
                st.session_state.df = pd.read_json(uploaded_file)
            else:
                st.session_state.df = pd.read_excel(uploaded_file)

            st.session_state.info = detect_dimensions(st.session_state.df)
            st.success("✅ Dataset cargado correctamente")

            with st.expander("👀 Vista previa del dataset"):
                st.dataframe(st.session_state.df.head())

            st.info(f"""
            **Dimensiones detectadas:**
            - 🔢 Entradas: {st.session_state.info['entradas']}
            - 🎯 Salidas: {st.session_state.info['salidas']}
            - 📊 Patrones: {st.session_state.info['patrones']}
            """)
        except Exception as e:
            st.error(f"Error al leer el archivo: {e}")

# ---------- Sección: Configurar parámetros ----------
elif menu == "⚙️ Configurar parámetros":
    st.header("⚙️ Configuración de parámetros")

    if st.session_state.info is None:
        st.warning("⚠️ Primero carga un dataset en '📂 Cargar dataset'")
    else:
        st.markdown("Configura los parámetros iniciales del perceptrón:")

        col1, col2 = st.columns(2)
        with col1:
            init_mode = st.radio("Pesos iniciales:", ["Aleatorios", "Manuales"])
            if init_mode == "Aleatorios":
                pesos_iniciales = np.random.uniform(-1, 1, size=st.session_state.info["entradas"])
            else:
                pesos_iniciales = []
                for i in range(st.session_state.info["entradas"]):
                    val = st.number_input(f"Peso w{i+1}", value=0.0, step=0.1, format="%.4f", key=f"peso_{i}")
                    pesos_iniciales.append(val)
                pesos_iniciales = np.array(pesos_iniciales)

        with col2:
            umbral_mode = st.radio("Umbral (θ):", ["Aleatorio", "Manual"])
            umbral = np.random.uniform(-1, 1) if umbral_mode == "Aleatorio" else st.number_input("Valor del umbral θ", value=0.0, step=0.1, format="%.4f")

        col1, col2, col3 = st.columns(3)
        with col1:
            tasa_aprendizaje = st.slider("Tasa de aprendizaje (η)", 0.01, 1.0, 0.1, step=0.01)
        with col2:
            max_iter = st.number_input("Iteraciones máximas", min_value=1, max_value=10000, value=1000)
        with col3:
            error_max = st.number_input("Error máximo permitido (ϵ)", min_value=0.0, max_value=1.0, value=0.01, step=0.01)

        st.session_state.params = {
            "pesos_iniciales": pesos_iniciales,
            "umbral": umbral,
            "tasa_aprendizaje": tasa_aprendizaje,
            "max_iter": int(max_iter),
            "error_max": float(error_max)
        }

        st.success("✅ Parámetros configurados correctamente")
        st.write("Parametros actuales:")
        st.write(st.session_state.params)

# ---------- Sección: Entrenamiento ----------
elif menu == "🚀 Entrenamiento":
    st.header("🚀 Entrenamiento del perceptrón")

    if st.session_state.df is None or st.session_state.params is None:
        st.warning("⚠️ Debes cargar un dataset y configurar parámetros antes de entrenar.")
    else:
        X = st.session_state.df.iloc[:, :-1].values
        y = st.session_state.df.iloc[:, -1].values

        # Crear y entrenar
        p = PerceptronSimple(
            n_inputs=st.session_state.info["entradas"],
            tasa_aprendizaje=st.session_state.params["tasa_aprendizaje"],
            max_iter=st.session_state.params["max_iter"],
            error_max=st.session_state.params["error_max"],
            pesos_iniciales=st.session_state.params["pesos_iniciales"],
            umbral=st.session_state.params["umbral"]
        )

        # Entrenamiento (si quieres ver "tiempo real" reemplaza por el bucle manual)
        p.entrenar(X, y)

        y_pred = p.predict(X)
        resultados = make_results_df(X, y, y_pred)

        st.session_state.perceptron = p
        st.session_state.resultados = resultados

        st.success("🎉 Entrenamiento completado")
        st.write("📊 **Resultados:**")
        st.write(f"- Pesos finales: `{p.pesos}`")
        st.write(f"- Umbral final: `{p.umbral}`")

        with st.expander("🔮 Predicciones del dataset"):
            st.dataframe(resultados)

# ---------- Sección: Visualización del error ----------
elif menu == "📉 Visualización del error":
    st.header("📉 Evolución del error")

    if st.session_state.perceptron is None:
        st.warning("⚠️ Primero entrena el modelo en '🚀 Entrenamiento'")
    else:
        fig, ax = plt.subplots()
        ax.plot(range(1, len(st.session_state.perceptron.errors) + 1), st.session_state.perceptron.errors, marker="o", color="blue")
        ax.set_xlabel("Época")
        ax.set_ylabel("Error promedio")
        ax.set_title("Curva de error")
        st.pyplot(fig)

# ---------- Sección: Probar patrones ----------
elif menu == "🧪 Probar patrones":
    st.header("🧪 Probar patrones")

    if st.session_state.perceptron is None:
        st.warning("⚠️ Primero entrena el modelo en '🚀 Entrenamiento'")
    else:
        st.markdown("### 📂 Probar con dataset")
        st.dataframe(st.session_state.resultados)

        st.markdown("### ✍️ Ingresar nuevo patrón")
        with st.form("new_pattern_form"):
            new_pattern = []
            for i in range(st.session_state.info["entradas"]):
                val = st.number_input(f"x{i+1}", value=0.0, step=1.0, format="%.4f", key=f"input_{i}")
                new_pattern.append(val)
            submitted = st.form_submit_button("Evaluar")
            if submitted:
                new_pattern = np.array(new_pattern)
                salida_pred = st.session_state.perceptron.predict([new_pattern])[0]
                st.info(f"👉 Entrada: {list(new_pattern)}")
                st.success(f"🔮 Salida calculada: **{salida_pred}**")

# ---------- Sección: Validación ----------
elif menu == "📊 Validación":
    st.header("📊 Validación del modelo")

    if st.session_state.df is None or st.session_state.params is None:
        st.warning("⚠️ Primero debes cargar un dataset y configurar parámetros")
    else:
        test_size = st.slider("Porcentaje para prueba (%)", 0.1, 0.9, 0.3, step=0.05)
        X = st.session_state.df.iloc[:, :-1].values
        y = st.session_state.df.iloc[:, -1].values

        # Split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

        # Entrenar en train (usamos los parámetros guardados)
        p_val = PerceptronSimple(
            n_inputs=st.session_state.info["entradas"],
            tasa_aprendizaje=st.session_state.params["tasa_aprendizaje"],
            max_iter=st.session_state.params["max_iter"],
            error_max=st.session_state.params["error_max"],
            pesos_iniciales=st.session_state.params["pesos_iniciales"],
            umbral=st.session_state.params["umbral"]
        )
        p_val.entrenar(X_train, y_train)

        # Predicciones
        y_train_pred = p_val.predict(X_train)
        y_test_pred = p_val.predict(X_test)

        # Métricas
        train_acc = accuracy_score(y_train, y_train_pred)
        train_prec = precision_score(y_train, y_train_pred, zero_division=0)
        train_rec = recall_score(y_train, y_train_pred, zero_division=0)
        train_f1 = f1_score(y_train, y_train_pred, zero_division=0)

        test_acc = accuracy_score(y_test, y_test_pred)
        test_prec = precision_score(y_test, y_test_pred, zero_division=0)
        test_rec = recall_score(y_test, y_test_pred, zero_division=0)
        test_f1 = f1_score(y_test, y_test_pred, zero_division=0)

        st.subheader("📈 Métricas (Entrenamiento)")
        st.write(f"- Accuracy: {train_acc:.4f}")
        st.write(f"- Precision: {train_prec:.4f}")
        st.write(f"- Recall: {train_rec:.4f}")
        st.write(f"- F1-score: {train_f1:.4f}")

        st.subheader("📈 Métricas (Prueba)")
        st.write(f"- Accuracy: {test_acc:.4f}")
        st.write(f"- Precision: {test_prec:.4f}")
        st.write(f"- Recall: {test_rec:.4f}")
        st.write(f"- F1-score: {test_f1:.4f}")

        # Matriz de confusión
        st.subheader("📉 Matriz de confusión (Prueba)")
        cm = confusion_matrix(y_test, y_test_pred)
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_xlabel("Predicho")
        ax.set_ylabel("Real")
        st.pyplot(fig)

        # Preparar data para descarga
        train_df = make_results_df(X_train, y_train, y_train_pred)
        test_df = make_results_df(X_test, y_test, y_test_pred)

        metrics_df = pd.DataFrame({
            "Conjunto": ["train", "test"],
            "accuracy": [train_acc, test_acc],
            "precision": [train_prec, test_prec],
            "recall": [train_rec, test_rec],
            "f1_score": [train_f1, test_f1]
        })

        cm_df = pd.DataFrame(cm, columns=[f"pred_{i}" for i in range(cm.shape[1])])
        cm_df.insert(0, "real", [f"real_{i}" for i in range(cm.shape[0])])

        # Guardar en session_state para uso posterior (si se desea)
        st.session_state.validation = {
            "perceptron": p_val,
            "train_df": train_df,
            "test_df": test_df,
            "metrics_df": metrics_df,
            "cm_df": cm_df
        }

        st.markdown("---")
        st.subheader("📥 Descargar resultados de validación")

        # Botón: descargar métricas CSV
        csv_metrics = metrics_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Descargar métricas (CSV)",
            data=csv_metrics,
            file_name="metrics_perceptron.csv",
            mime="text/csv"
        )

        # Botón: descargar matriz de confusión CSV
        csv_cm = cm_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Descargar matriz de confusión (CSV)",
            data=csv_cm,
            file_name="confusion_matrix.csv",
            mime="text/csv"
        )

        # Botón: descargar test results CSV
        csv_test = test_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Descargar resultados (test) - CSV",
            data=csv_test,
            file_name="test_results.csv",
            mime="text/csv"
        )

        # Botón: descargar todo como Excel (múltiples hojas)
        sheets = {
            "metrics": metrics_df,
            "train_results": train_df,
            "test_results": test_df,
            "confusion_matrix": cm_df
        }
        excel_bytes = to_excel_bytes(sheets)
        st.download_button(
            label="⬇️ Descargar TODO (Excel)",
            data=excel_bytes,
            file_name="validation_results.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
