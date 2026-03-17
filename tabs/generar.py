import streamlit as st
import os
import time
from utils.canvas_component import draw_canvas

def run():
    st.header("📊 Generador de Dataset")
    
    # 1. Selección del objetivo y dibujo
    target_digit = st.selectbox("Número a dibujar:", list(range(10)))
    img_gray, key_name = draw_canvas("generar")

    # 2. Lógica de guardado
    if st.button("💾 Guardar y Continuar", type="primary", use_container_width=True):
        if img_gray:
            base_dir = "dataset_creado"
            digit_dir = os.path.join(base_dir, str(target_digit))
            os.makedirs(digit_dir, exist_ok=True)

            # Guardar con timestamp para evitar colisiones de nombres
            timestamp = int(time.time() * 1000)
            img_gray.save(os.path.join(digit_dir, f"n{target_digit}_{timestamp}.png"))
            
            st.toast(f"Número {target_digit} guardado", icon="✅")
            
            # Limpiar lienzo y refrescar
            st.session_state[key_name] += 1
            st.rerun()
        else:
            st.warning("Dibuja algo antes de intentar guardar.")

    st.divider()

    # 3. Estado del Dataset (Contadores)
    st.subheader("Estado de tu Dataset")
    base_dir = "dataset_creado"
    
    # Creamos 5 columnas para que quepan los 10 números en 2 filas
    cols = st.columns(5)
    
    for i in range(10):
        folder = os.path.join(base_dir, str(i))
        # Contamos archivos si la carpeta existe, si no, es 0
        if os.path.exists(folder):
            count = len([f for f in os.listdir(folder) if f.endswith('.png')])
        else:
            count = 0
            
        # Usamos el operador módulo para distribuir en las 5 columnas
        cols[i % 5].metric(f"Dígito {i}", f"{count} imgs")

    st.info("💡 Consejo: Intenta tener una cantidad equilibrada de imágenes para cada número para que la red no tenga favoritos.")