# src/train.py
import os
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.metrics import f1_score
from src.data import load_quickdraw, make_tf_dataset, set_seed
from src.viz import plot_history, plot_confusion, make_gradcam_heatmap, overlay_heatmap
from src.models import mlp_model, small_cnn, count_params

ds_train, ds_test = load_quickdraw(max_samples=10000)

def evaluate_and_save(model, X_test, y_test, class_names, out_prefix='figures/result'):
    preds_proba = model.predict(X_test, batch_size=128)
    preds = np.argmax(preds_proba, axis=1)
    acc = np.mean(preds == y_test)
    f1 = f1_score(y_test, preds, average='macro')
    os.makedirs('figures', exist_ok=True)
    plot_confusion(y_test, preds, class_names, out_path=f'{out_prefix}_confmat.png')
    return dict(accuracy=float(acc), f1=float(f1))

def build_augment():
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.1),
    ])
    return data_augmentation

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=['mlp','cnn'], default='cnn')
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max_samples', type=int, default=10000)
    p.add_argument('--img_size', type=int, nargs=2, default=(28,28))
    return p.parse_args()

if __name__ == '__main__':
    args = parse_args()
    set_seed(args.seed)
    (X_train, y_train), (X_val, y_val), (X_test, y_test), class_names = load_quickdraw(
        subset_classes=10, max_samples=args.max_samples, seed=args.seed, img_size=tuple(args.img_size)
    )

    input_shape = X_train.shape[1:]
    num_classes = len(class_names)

    if args.model == 'mlp':
        model = mlp_model(input_shape, num_classes, dropout=0.5, l2=1e-4)
    else:
        model = small_cnn(input_shape, num_classes, dropout=0.4, l2=1e-4)

    params = count_params(model)
    print(f"Model params: {params}")
    assert params <= 1_000_000, "Número de parâmetros excede 1 milhão."

    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model.summary()

    callbacks = [
        EarlyStopping(patience=6, restore_best_weights=True),
        ReduceLROnPlateau(patience=3, factor=0.5, verbose=1),
        ModelCheckpoint('src/best_model.h5', save_best_only=True)
    ]

    augment = build_augment()
    train_ds = make_tf_dataset(X_train, y_train, batch_size=args.batch_size, shuffle=True, augment_fn=lambda x: augment(x))
    val_ds = make_tf_dataset(X_val, y_val, batch_size=args.batch_size, shuffle=False)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks
    )

    os.makedirs('figures', exist_ok=True)
    plot_history(history, out_path='figures/history.png')

    metrics = evaluate_and_save(model, X_test, y_test, class_names, out_prefix='figures/result')
    print("Test metrics:", metrics)

    model.save('src/final_model.h5')

    # salvar exemplos de Grad-CAM (pegar 3 amostras do testset)
    import numpy as np
    idxs = np.random.RandomState(args.seed).choice(len(X_test), size=min(3, len(X_test)), replace=False)
    last_conv = None
    # tentar achar última camada conv
    for layer in reversed(model.layers):
        if hasattr(layer, 'filters'):
            last_conv = layer.name
            break
    if last_conv:
        for i, idx in enumerate(idxs):
            img = X_test[idx:idx+1]
            heatmap = make_gradcam_heatmap(img, model, last_conv)
            overlay = overlay_heatmap((img[0]*255).astype('uint8'), heatmap)
            import imageio
            imageio.imwrite(f'figures/gradcam_{i}.png', overlay)
    else:
        print("Não encontrou camada conv para Grad-CAM")
