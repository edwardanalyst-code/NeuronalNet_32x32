# 🔢 Neural Network "A Pie"

Clasificador de dígitos (32x32) con red neuronal densa programada desde cero.

## 📂 Estructura del Proyecto

- `app.py`: Punto de entrada y gestión de navegación (Streamlit).
- `utils/`:
    - `canvas_component.py`: Componente de lienzo interactivo para dibujo y borrado.
- `tabs/`:
    - `generar.py`: Interfaz para recolección de datos y contadores.
    - `entrenar.py`: Lógica de la Red Neuronal (Sigmoide/Retropropagación) y entrenamiento.
    - `ejecutar.py`: Predicción en tiempo real y feedback del usuario.

## 📚 Bibliotecas Necesarias

Para ejecutar este proyecto, necesitas instalar:

```bash
pip install streamlit streamlit-drawable-canvas numpy pandas pillow