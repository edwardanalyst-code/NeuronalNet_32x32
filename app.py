import streamlit as st
from PIL import Image
import tabs.ejecutar as ejecutar
import tabs.entrenar as entrenar
import tabs.generar as generar

st.set_page_config(page_title="DeepDigit 32x32", page_icon="🔢", layout="centered")

st.title("🔢 DeepDigit: Clasificador de Números")
st.markdown("Red Neuronal Convolucional para imágenes de 32x32 píxeles.")

# Diccionario de pestañas (Ejecutar primero para que sea la default)
tabs = {
    "🚀 Ejecutar": ejecutar.run,
    "🧠 Entrenar": entrenar.run,
    "📊 Generar Datos": generar.run
}

selection = st.sidebar.radio("Navegación", list(tabs.keys()))

st.divider()

# Ejecutar la lógica de la pestaña seleccionada
tabs[selection]()