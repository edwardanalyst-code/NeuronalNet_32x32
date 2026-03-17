import streamlit as st
from streamlit_drawable_canvas import st_canvas
from PIL import Image
import numpy as np

def draw_canvas(key_suffix):
    """Retorna la imagen procesada de 32x32 o None"""
    
    if f"canvas_key_{key_suffix}" not in st.session_state:
        st.session_state[f"canvas_key_{key_suffix}"] = 0

    col_tools, col_draw = st.columns([1, 3])

    with col_tools:
        stroke_width = st.slider("Grosor", 5, 30, 15, key=f"slider_{key_suffix}")
        tool = st.radio("Herramienta", ("Dibujar", "Borrar"), horizontal=True, key=f"tool_{key_suffix}")
        stroke_color = "#FFFFFF" if tool == "Dibujar" else "#000000"
        
        if st.button("🗑️ Limpiar", key=f"clear_{key_suffix}", use_container_width=True):
            st.session_state[f"canvas_key_{key_suffix}"] += 1
            st.rerun()

    with col_draw:
        canvas_result = st_canvas(
            stroke_width=stroke_width,
            stroke_color=stroke_color,
            background_color="#000000",
            height=280,
            width=280,
            drawing_mode="freedraw",
            key=f"canvas_{st.session_state[f'canvas_key_{key_suffix}']}",
        )

    if canvas_result.image_data is not None:
        # Procesar a 32x32 y escala de grises
        img = Image.fromarray(canvas_result.image_data.astype('uint8'), 'RGBA')
        img_gray = img.convert('L').resize((32, 32))
        return img_gray, f"canvas_key_{key_suffix}"
    
    return None, None