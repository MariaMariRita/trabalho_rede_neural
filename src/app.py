# src/app.py
import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
from io import BytesIO
from src.viz import make_gradcam_heatmap, overlay_heatmap
import os

st.set_page_config(layout='wide')
st.title('QuickDraw - Demo (10 classes)')

@st.cache_resource
def load_model(path='src/final_model.h5'):
    model = tf.keras.models.load_model(path)
    return model

model = None
model_path = 'src/final_model.h5'
if os.path.exists(model_path):
    model = load_model(model_path)
else:
    st.warning(f"Modelo não encontrado em {model_path}. Treine e salve o modelo como final_model.h5")
    st.stop()

uploaded = st.file_uploader('Envie um desenho (PNG/JPG) com fundo branco', type=['png','jpg','jpeg'])
if uploaded is not None:
    img = Image.open(BytesIO(uploaded.read())).convert('L').resize((28,28))
    arr = np.array(img).astype('float32')/255.0
    arr_in = arr.reshape((1,28,28,1))
    st.image(img.resize((200,200)), caption='Imagem enviada', width=200)
    preds = model.predict(arr_in)
    probs = preds[0]
    # classes: tente carregar class_names (se tiver arquivo)
    try:
        from src.data import load_quickdraw
        _,_,_, class_names = load_quickdraw(subset_classes=10, max_samples=1000, seed=42)
    except:
        class_names = [f'class_{i}' for i in range(len(probs))]
    st.subheader("Probabilidades")
    for i,p in enumerate(probs):
        st.write(f"{class_names[i]}: {p:.3f}")
    pred_idx = int(np.argmax(probs))
    st.success(f'Predição: {class_names[pred_idx]} ({probs[pred_idx]:.3f})')

    # Grad-CAM
    # achar última conv
    last_conv = None
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv = layer.name
            break
    if last_conv is not None:
        heatmap = make_gradcam_heatmap(arr_in, model, last_conv, pred_index=pred_idx)
        overlay = overlay_heatmap((arr*255).astype('uint8'), heatmap)
        st.image(overlay, caption='Grad-CAM', width=300)
    else:
        st.info("Modelo não tem camadas Conv2D para Grad-CAM.")
