# src/viz.py
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import os

def plot_history(history, out_path=None):
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.plot(history.history['accuracy'], label='train_acc')
    plt.plot(history.history['val_accuracy'], label='val_acc')
    plt.title('Acurácia')
    plt.legend()
    plt.subplot(1,2,2)
    plt.plot(history.history['loss'], label='train_loss')
    plt.plot(history.history['val_loss'], label='val_loss')
    plt.title('Loss')
    plt.legend()
    plt.tight_layout()
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        plt.savefig(out_path)
    plt.show()

def plot_confusion(y_true, y_pred, class_names, out_path=None):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(8,8))
    disp.plot(ax=ax, cmap='Blues', values_format='d')
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        fig.savefig(out_path)
    plt.show()

def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    grad_model = tf.keras.models.Model(
      [model.inputs], [model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
      conv_outputs, predictions = grad_model(img_array)
      if pred_index is None:
        pred_index = tf.argmax(predictions[0])
      loss = predictions[:, pred_index]
      grads = tape.gradient(loss, conv_outputs)
      pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
      conv_outputs = conv_outputs[0]
      heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
      heatmap = tf.squeeze(heatmap)
      heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
      return heatmap.numpy()

def overlay_heatmap(img, heatmap, alpha=0.4):
    import cv2, numpy as np
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    if img.ndim == 2 or img.shape[2] == 1:
        img_rgb = np.stack([img.squeeze()]*3, axis=-1)
    else:
        img_rgb = img
    superimposed = heatmap * alpha + np.uint8(255 * img_rgb)
    return np.uint8(superimposed / np.max(superimposed) * 255)
