# evaluate_val.py
import argparse
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, classification_report

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', default='dataset_small', help='dataset folder root (used train with validation_split)')
parser.add_argument('--model_dir', default='outputs_quick')
parser.add_argument('--model_name', default='model_best.h5')
parser.add_argument('--img_size', type=int, default=128)
parser.add_argument('--batch_size', type=int, default=16)
args = parser.parse_args()

model = load_model(f"{args.model_dir}/{args.model_name}")
print("Loaded model:", f"{args.model_dir}/{args.model_name}")

datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

val_gen = datagen.flow_from_directory(
    f"{args.dataset}/train",
    target_size=(args.img_size, args.img_size),
    batch_size=args.batch_size,
    class_mode='binary',
    subset='validation',
    shuffle=False
)

# Predict whole validation set
steps = int(np.ceil(val_gen.samples / args.batch_size))
preds = model.predict(val_gen, steps=steps, verbose=1)
y_prob = preds.ravel()
y_pred = (y_prob >= 0.5).astype(int)
y_true = val_gen.classes  # true labels from generator

print("\nClassification report:\n")
print(classification_report(y_true, y_pred, target_names=list(val_gen.class_indices.keys())))
print("Confusion matrix:\n", confusion_matrix(y_true, y_pred))
