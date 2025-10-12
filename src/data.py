# src/data.py
import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
from sklearn.model_selection import train_test_split

AUTOTUNE = tf.data.AUTOTUNE

def set_seed(seed=42):
    import random, os
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

def load_quickdraw(subset_classes=10, max_samples=10000, seed=42, img_size=(28,28)):
    """
    Carrega 'quickdraw_bitmap' via tfds, pega as primeiras subset_classes classes,
    estratifica e retorna (X_train,y_train),(X_val,y_val),(X_test,y_test), class_names.
    max_samples é total máximo (ex.: 10000).
    """
    set_seed(seed)
    ds_full, info = tfds.load('quickdraw_bitmap', split='train', with_info=True, as_supervised=False)
    labels = info.features['label'].names
    chosen = labels[:subset_classes]
    per_class = max_samples // subset_classes

    arrays = []
    for i, cls in enumerate(chosen):
        ds_cls = ds_full.filter(lambda ex: ex['label'] == i).take(per_class)
        for ex in tfds.as_numpy(ds_cls):
            img = ex['image']  # bitmap 28x28 uint8
            arrays.append((img, i))

    imgs = np.array([a[0] for a in arrays])
    labels_idx = np.array([a[1] for a in arrays])

    imgs = imgs.astype('float32') / 255.0
    if imgs.ndim == 3:
        imgs = imgs[..., np.newaxis]

    if img_size != (28,28):
        imgs = tf.image.resize(imgs, img_size).numpy()

    X_train, X_temp, y_train, y_temp = train_test_split(
        imgs, labels_idx, test_size=0.3, stratify=labels_idx, random_state=seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=seed
    )

    print(f"✅ Dataset carregado com {len(X_train)+len(X_val)+len(X_test)} amostras totais ({max_samples} solicitadas).")
    class_names = chosen
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), class_names

def make_tf_dataset(x, y, batch_size=64, shuffle=True, augment_fn=None):
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(x))
    if augment_fn:
        ds = ds.map(lambda xi, yi: (augment_fn(xi), yi), num_parallel_calls=AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(AUTOTUNE)
    return ds
