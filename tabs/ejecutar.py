import streamlit as st
import numpy as np
import pandas as pd
import os
import time
from utils.canvas_component import draw_canvas

# --- Funciones Matemáticas de la Red ---
def sigmoid(x):
    """Función de activación para la predicción."""
    return 1 / (1 + np.exp(-x))

def predict(inputs_list, w_ih, w_ho):
    """Realiza el forward pass (paso hacia adelante) a pie."""
    inputs = np.array(inputs_list, ndmin=2).T
    
    # Capa oculta: Suma ponderada + activación
    hidden_inputs = np.dot(w_ih, inputs)
    hidden_outputs = sigmoid(hidden_inputs)
    
    # Capa de salida: Suma ponderada + activación
    final_inputs = np.dot(w_ho, hidden_outputs)
    final_outputs = sigmoid(final_inputs)
    
    return final_outputs

def save_feedback(image, digit):
    """Guarda la imagen para mejorar el dataset en el futuro."""
    base_dir = "dataset_creado"
    digit_dir = os.path.join(base_dir, str(digit))
    os.makedirs(digit_dir, exist_ok=True)
    
    timestamp = int(time.time() * 1000)
    file_path = os.path.join(digit_dir, f"feedback_{timestamp}.png")
    image.save(file_path)

# --- Pestaña Principal ---
def run():
    st.header("🚀 Ejecutar y Corregir")
    st.write("Dibuja un número y la red lo clasificará instantáneamente.")

    # 1. Validación de Pesos
    if not os.path.exists("pesos_red.npz"):
        st.error("⚠️ No se encontraron los pesos del modelo. Por favor, ve a la pestaña 'Entrenar' primero.")
        return

    # Cargar los pesos guardados (Aristas de la matriz)
    data = np.load("pesos_red.npz")
    w_ih = data['w_ih']
    w_ho = data['w_ho']

    # 2. Layout: Lienzo a la izquierda, Resultados a la derecha
    col_izq, col_der = st.columns([1.2, 1])

    with col_izq:
        img_gray, key_name = draw_canvas("ejecutar")

    with col_der:
        if img_gray:
            # Preprocesamiento y Predicción
            # Normalización compatible con NumPy 2.0 (float64)
            inputs = (np.asarray(img_gray, dtype=np.float64).flatten() / 255.0 * 0.99) + 0.01
            outputs = predict(inputs, w_ih, w_ho)
            probabilidades = outputs.flatten()
            prediccion_actual = np.argmax(probabilidades)
            confianza = probabilidades[prediccion_actual] * 100

            # Mostrar Métricas
            st.subheader("Predicción en tiempo real")
            st.metric("Número detectado", f"{prediccion_actual}", f"{confianza:.1f}% confianza")
            
            # Gráfico de probabilidades con etiquetas de 0-9
            chart_data = pd.DataFrame(
                probabilidades, 
                index=[str(i) for i in range(10)], 
                columns=["Confianza"]
            )
            st.bar_chart(chart_data, height=180)

            st.divider()
            st.write("**¿Es correcta la predicción?**")
            
            # Botones de Feedback
            c_si, c_no = st.columns(2)
            
            if c_si.button("✅ Sí", use_container_width=True):
                save_feedback(img_gray, prediccion_actual)
                st.toast(f"¡Confirmado como {prediccion_actual}!", icon="✅")
                time.sleep(1.2) # Pausa para ver el toast
                st.session_state[key_name] += 1
                st.rerun()

            if c_no.button("❌ No", use_container_width=True):
                st.session_state.esperando_correccion = True

            # Lógica de Corrección Manual
            if st.session_state.get("esperando_correccion", False):
                st.info("Ayúdanos a aprender:")
                real_digit = st.selectbox("¿Qué número es realmente?", list(range(10)))
                
                if st.button("Guardar Corrección", type="primary", use_container_width=True):
                    save_feedback(img_gray, real_digit)
                    st.session_state.esperando_correccion = False
                    st.toast(f"Corregido a {real_digit}. ¡Gracias!", icon="✍️")
                    time.sleep(1.2)
                    st.session_state[key_name] += 1
                    st.rerun()
        else:
            st.info("Esperando dibujo para predecir...")
            st.image("https://via.placeholder.com/320x150?text=Dibuja+a+la+izquierda", use_container_width=True)