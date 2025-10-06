# scripts/generate_figures.py
import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import tensorflow as tf

from src.data import load_quickdraw  # seu loader
from src.viz import make_gradcam_heatmap, overlay_heatmap, plot_confusion

os.makedirs('figures', exist_ok=True)

# 1) exemplos do dataset (grid)
def save_sample_grid(subset_classes=10, max_samples=10000, seed=42, img_size=(28,28)):
    (X_train, y_train), *_ , class_names = load_quickdraw(subset_classes=subset_classes, max_samples=max_samples, seed=seed, img_size=img_size)
    # pegar 1 amostra por classe
    samples = []
    labels = []
    for c in range(len(class_names)):
        idx = np.where(y_train == c)[0][0]
        samples.append(X_train[idx].squeeze())
        labels.append(class_names[c])
    # plot grid
    n = len(samples)
    cols = 5
    rows = (n + cols - 1)//cols
    fig, axs = plt.subplots(rows, cols, figsize=(cols*2, rows*2))
    for i in range(rows*cols):
        r = i // cols; c = i % cols
        ax = axs[r,c] if rows>1 else axs[c]
        ax.axis('off')
        if i < n:
            ax.imshow(samples[i], cmap='gray')
            ax.set_title(labels[i], fontsize=8)
    plt.tight_layout()
    fig.savefig('figures/samples.png', dpi=150)
    plt.close(fig)
    print("Saved figures/samples.png")

# 2) Grad-CAM para 3 exemplos (requer modelo)
def save_gradcam_examples(model_path='src/final_model.h5', subset_classes=10, max_samples=10000, seed=42):
    model = tf.keras.models.load_model(model_path)
    (X_train, y_train), (X_val, y_val), (X_test, y_test), class_names = load_quickdraw(subset_classes=subset_classes, max_samples=max_samples, seed=seed)
    # escolher 3 amostras: correto, confuso, erro (simples: pegar 3 do teste)
    examples_idx = [0, 1, 2]
    # encontrar nome da última conv
    last_conv = None
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv = layer.name
            break
    if last_conv is None:
        print("Modelo não tem Conv2D — pule Grad-CAM")
        return
    for i, idx in enumerate(examples_idx):
        img = X_test[idx]
        x = img.reshape((1,) + img.shape)
        heatmap = make_gradcam_heatmap(x, model, last_conv)
        overlay = overlay_heatmap((img*255).astype('uint8'), heatmap, alpha=0.4)
        im = Image.fromarray(overlay)
        fname = f'figures/gradcam_{i}.png'
        im.save(fname)
        print("Saved", fname)

if __name__ == '__main__':
    save_sample_grid()
    # só execute isso se já tiver o modelo salvo:
    try:
        save_gradcam_examples()
    except Exception as e:
        print("Grad-CAM falhou (modelo ausente?):", e)
