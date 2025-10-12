# src/models.py
import tensorflow as tf
from tensorflow.keras import layers, models

# =====================================================
# 1. MLP - Modelo totalmente conectado (baseline)
# =====================================================
def mlp_model(input_shape=(28,28,1), num_classes=10):
    model = models.Sequential([
        layers.Flatten(input_shape=input_shape),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

# =====================================================
# 2. CNN pequena - kernel configurável (1x1 ou 3x3)
# =====================================================
def small_cnn(conv_kernel=3, input_shape=(28,28,1), num_classes=10):
    model = models.Sequential([
        layers.Conv2D(32, (conv_kernel, conv_kernel), activation='relu', padding='same', input_shape=input_shape),
        layers.MaxPooling2D((2,2)),
        layers.Conv2D(64, (conv_kernel, conv_kernel), activation='relu', padding='same'),
        layers.MaxPooling2D((2,2)),
        layers.Conv2D(128, (conv_kernel, conv_kernel), activation='relu', padding='same'),
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

# =====================================================
# 3. Compilação padrão
# =====================================================
def compile_model(model, learning_rate=1e-3):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

# =====================================================
# 4. Contagem de parâmetros
# =====================================================
def count_params(model):
    """
    Retorna o número total de parâmetros do modelo.
    """
    return model.count_params()

# =====================================================
# 5. Função auxiliar para salvar histórico de treino
# =====================================================
import matplotlib.pyplot as plt

def plot_history(history, output_path="figures/history.png"):
    plt.figure(figsize=(8,4))
    plt.subplot(1,2,1)
    plt.plot(history.history["accuracy"], label="Treino")
    plt.plot(history.history["val_accuracy"], label="Val")
    plt.title("Acurácia")
    plt.legend()
    
    plt.subplot(1,2,2)
    plt.plot(history.history["loss"], label="Treino")
    plt.plot(history.history["val_loss"], label="Val")
    plt.title("Perda")
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
