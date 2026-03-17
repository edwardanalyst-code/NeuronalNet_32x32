import streamlit as st
import numpy as np
import os
from PIL import Image

# --- CLASE DE LA RED NEURONAL "A PIE" ---
class NeuralNetwork:
    def __init__(self, input_nodes, hidden_nodes, output_nodes, learning_rate):
        self.in_nodes = input_nodes
        self.h_nodes = hidden_nodes
        self.out_nodes = output_nodes
        self.lr = learning_rate

        # Inicialización de pesos (Matriz de aristas)
        # Usamos una distribución normal para mejorar la convergencia
        self.w_ih = np.random.normal(0.0, pow(self.in_nodes, -0.5), (self.h_nodes, self.in_nodes))
        self.w_ho = np.random.normal(0.0, pow(self.h_nodes, -0.5), (self.out_nodes, self.h_nodes))

        # Función de activación Sigmoide
        self.activation_function = lambda x: 1 / (1 + np.exp(-x))

    def train(self, inputs_list, targets_list):
        # Convertir listas a matrices 2D
        inputs = np.array(inputs_list, ndmin=2).T
        targets = np.array(targets_list, ndmin=2).T

        # 1. FORWARD PASS (Propagación hacia adelante)
        hidden_inputs = np.dot(self.w_ih, inputs)
        hidden_outputs = self.activation_function(hidden_inputs)

        final_inputs = np.dot(self.w_ho, hidden_outputs)
        final_outputs = self.activation_function(final_inputs)

        # 2. BACKPROPAGATION (Retropropagación)
        # Error de salida (target - actual)
        output_errors = targets - final_outputs
        
        # Error de capa oculta (output_errors repartido por los pesos)
        hidden_errors = np.dot(self.w_ho.T, output_errors)

        # 3. GRADIENT DESCENT (Actualización de pesos)
        # Actualizar pesos entre oculta y salida
        self.w_ho += self.lr * np.dot((output_errors * final_outputs * (1.0 - final_outputs)), np.transpose(hidden_outputs))

        # Actualizar pesos entre entrada y oculta
        self.w_ih += self.lr * np.dot((hidden_errors * hidden_outputs * (1.0 - hidden_outputs)), np.transpose(inputs))

    def save_weights(self, filename="pesos_red.npz"):
        np.savez(filename, w_ih=self.w_ih, w_ho=self.w_ho)

    def load_weights(self, filename="pesos_red.npz"):
        if os.path.exists(filename):
            data = np.load(filename)
            self.w_ih = data['w_ih']
            self.w_ho = data['w_ho']
            return True
        return False

# --- LÓGICA DE STREAMLIT ---
def load_dataset(base_dir):
    inputs, targets = [], []
    for digit in range(10):
        path = os.path.join(base_dir, str(digit))
        if os.path.exists(path):
            for img_name in os.listdir(path):
                img = Image.open(os.path.join(path, img_name))
                # Normalizar: de 0-255 a 0.01-1.0 (evita ceros absolutos para la sigmoide)
                data = (np.asarray(img, dtype=np.float64).flatten() / 255.0 * 0.99) + 0.01
                inputs.append(data)
                
                # Crear vector de objetivo (One-hot encoding)
                target = np.zeros(10) + 0.01
                target[digit] = 0.99
                targets.append(target)
    return np.array(inputs), np.array(targets)

def run():
    st.header("🧠 Entrenamiento 'A Pie'")
    
    # Hiperparámetros
    col1, col2 = st.columns(2)
    with col1:
        lr = st.number_input("Tasa de aprendizaje (LR)", 0.001, 1.0, 0.1)
        epochs = st.slider("Iteraciones (Épocas)", 1, 100, 10)
    with col2:
        hidden = st.number_input("Neuronas Capa Oculta", 10, 500, 100)
        st.info("Entrada: 1024 neuronas | Salida: 10")

    nn = NeuralNetwork(input_nodes=1024, hidden_nodes=hidden, output_nodes=10, learning_rate=lr)
    
    # Intentar cargar pesos previos
    if nn.load_weights():
        st.warning("⚖️ Pesos previos cargados del archivo. El nuevo entrenamiento continuará desde ahí.")

    if st.button("🔥 Iniciar Entrenamiento"):
        dataset_path = "dataset_creado"
        if not os.path.exists(dataset_path):
            st.error("No hay datos. Ve a la pestaña 'Generar Datos' primero.")
            return

        inputs, targets = load_dataset(dataset_path)
        if len(inputs) == 0:
            st.error("Las carpetas están vacías.")
            return

        bar = st.progress(0)
        status = st.empty()
        
        for e in range(epochs):
            for i in range(len(inputs)):
                nn.train(inputs[i], targets[i])
            
            bar.progress((e + 1) / epochs)
            status.text(f"Época {e+1}/{epochs} completada.")

        nn.save_weights()
        st.success("✅ Entrenamiento finalizado y pesos guardados en `pesos_red.npz`")