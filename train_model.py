import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_recall_fscore_support,
    accuracy_score
)

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam

# ============================
# 1. DATASET & GENERATORS
# ============================

# Dataset path
dataset_path = r"C:\Users\VIVEK SESETTI\PycharmProjects\PLant-Disease-classifier\Dataset_1"

img_size = (224, 224)
batch_size = 32
val_split = 0.2

# Data generators with augmentation for training
train_gen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=25,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest',
    validation_split=val_split
)

train_data = train_gen.flow_from_directory(
    dataset_path,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='training'
)

val_data = train_gen.flow_from_directory(
    dataset_path,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation'
)

num_classes = train_data.num_classes

# ============================
# 2. MODEL: MobileNetV2
# ============================

base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(img_size[0], img_size[1], 3)
)

# Freeze base layers initially
for layer in base_model.layers:
    layer.trainable = False

model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dropout(0.4),
    Dense(256, activation='relu'),
    Dropout(0.3),
    Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ============================
# 3. TRAIN (FROZEN BASE)
# ============================

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10,
    verbose=1
)

# ============================
# 4. FINE-TUNE (UNFREEZE LAST LAYERS)
# ============================

for layer in base_model.layers[-30:]:
    layer.trainable = True

model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history_finetune = model.fit(
    train_data,
    validation_data=val_data,
    epochs=5,
    verbose=1
)

# ============================
# 5. SAVE MODEL
# ============================

os.makedirs("model", exist_ok=True)
model_path = "model/plant_disease_model.h5"
model.save(model_path)
print(f"✅ MobileNetV2 model trained and saved successfully at: {model_path}")

# Final evaluation on validation set
val_loss, val_acc = model.evaluate(val_data)
print(f"Validation Accuracy: {val_acc * 100:.2f}%")

# ============================
# 6. METRICS & PLOTS
# ============================

print("\n=== Generating metrics & plots ===")

# Folder for metric images
metrics_dir = "metrics"
os.makedirs(metrics_dir, exist_ok=True)

# 6.1 Recreate validation generator with shuffle=False
eval_gen = ImageDataGenerator(
    rescale=1./255,
    validation_split=val_split
)

val_eval = eval_gen.flow_from_directory(
    dataset_path,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation',
    shuffle=False  # IMPORTANT for correct y_true order
)

# True labels
y_true = val_eval.classes  # shape (N,)

# Class names
idx_to_class = {v: k for k, v in val_eval.class_indices.items()}
class_names = [idx_to_class[i] for i in range(len(idx_to_class))]
print("Classes:", class_names)

# 6.2 Predictions
y_proba = model.predict(val_eval)
y_pred = np.argmax(y_proba, axis=1)

# Extra accuracy check
acc = accuracy_score(y_true, y_pred)
print("Validation accuracy (from predictions):", acc)

# Classification report
print("\nClassification report:\n")
print(classification_report(y_true, y_pred, target_names=class_names))

# 6.3 Confusion matrix plot
cm = confusion_matrix(y_true, y_pred)

fig, ax = plt.subplots(figsize=(6, 6))
im = ax.imshow(cm, interpolation='nearest', cmap='Greens')
ax.figure.colorbar(im, ax=ax)

ax.set(
    xticks=np.arange(len(class_names)),
    yticks=np.arange(len(class_names)),
    xticklabels=class_names,
    yticklabels=class_names,
    ylabel='True label',
    xlabel='Predicted label',
    title='Confusion Matrix'
)

plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

thresh = cm.max() / 2.0
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(
            j, i, format(cm[i, j], 'd'),
            ha="center", va="center",
            color="white" if cm[i, j] > thresh else "black"
        )

fig.tight_layout()
cm_path = os.path.join(metrics_dir, "confusion_matrix.png")
plt.savefig(cm_path, dpi=150)
plt.close(fig)
print(f"✅ Saved {cm_path}")

# 6.4 Per-class precision / recall / F1 bar plot
precision, recall, f1, support = precision_recall_fscore_support(
    y_true, y_pred, labels=np.arange(len(class_names))
)

x = np.arange(len(class_names))
width = 0.25

fig, ax = plt.subplots(figsize=(max(8, len(class_names) * 0.6), 4))

ax.bar(x - width, precision, width, label='Precision')
ax.bar(x,         recall,   width, label='Recall')
ax.bar(x + width, f1,       width, label='F1')

ax.set_xticks(x)
ax.set_xticklabels(class_names, rotation=45, ha='right')
ax.set_ylabel('Score')
ax.set_ylim(0, 1.05)
ax.set_title('Per-class Metrics')
ax.legend()
ax.grid(axis='y', alpha=0.3)

fig.tight_layout()
pcm_path = os.path.join(metrics_dir, "per_class_metrics.png")
plt.savefig(pcm_path, dpi=150)
plt.close(fig)
print(f"✅ Saved {pcm_path}")

# 6.5 Training curves (combine both phases)

acc_train = history.history.get('accuracy', []) + history_finetune.history.get('accuracy', [])
acc_val   = history.history.get('val_accuracy', []) + history_finetune.history.get('val_accuracy', [])
loss_train = history.history.get('loss', []) + history_finetune.history.get('loss', [])
loss_val   = history.history.get('val_loss', []) + history_finetune.history.get('val_loss', [])

epochs = range(1, len(acc_train) + 1)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

# Accuracy plot
axes[0].plot(epochs, acc_train, label='Train')
axes[0].plot(epochs, acc_val,   label='Val')
axes[0].set_title('Accuracy')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(alpha=0.3)

# Loss plot
axes[1].plot(epochs, loss_train, label='Train')
axes[1].plot(epochs, loss_val,   label='Val')
axes[1].set_title('Loss')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()
axes[1].grid(alpha=0.3)

fig.tight_layout()
tc_path = os.path.join(metrics_dir, "training_curves7.png")
plt.savefig(tc_path, dpi=150)
plt.close(fig)
print(f"✅ Saved {tc_path}")

print("\n🎉 Done! All metric images are in the 'metrics' folder.")
