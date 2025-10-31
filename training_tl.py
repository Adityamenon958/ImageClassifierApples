# training_tl.py
import os
import argparse
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

def build_tl_model(input_shape=(128,128,3), lr=1e-4, dropout_rate=0.4):
    base = MobileNetV2(include_top=False, weights='imagenet', input_shape=input_shape)
    base.trainable = False  # freeze base for initial training
    x = GlobalAveragePooling2D()(base.output)
    x = Dropout(dropout_rate)(x)
    out = Dense(1, activation='sigmoid')(x)
    model = Model(inputs=base.input, outputs=out)
    model.compile(optimizer=Adam(learning_rate=lr), loss='binary_crossentropy', metrics=['accuracy'])
    return model

def main(args):
    train_dir = os.path.join(args.dataset, 'train')
    if not os.path.isdir(train_dir):
        raise SystemExit(f"Train directory not found: {train_dir}")

    img_size = (args.img_size, args.img_size)
    batch_size = args.batch_size

    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.12,
        height_shift_range=0.12,
        shear_range=0.1,
        zoom_range=0.12,
        horizontal_flip=True,
        validation_split=0.2
    )

    train_gen = train_datagen.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='binary',
        subset='training',
        shuffle=True
    )

    val_gen = train_datagen.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='binary',
        subset='validation',
        shuffle=False
    )

    model = build_tl_model(input_shape=(args.img_size, args.img_size, 3), lr=args.lr, dropout_rate=args.dropout)
    model.summary()

    os.makedirs(args.output_dir, exist_ok=True)
    checkpoint_path = os.path.join(args.output_dir, 'model_tl_best.h5')
    checkpoint = ModelCheckpoint(checkpoint_path, save_best_only=True, monitor='val_accuracy', mode='max')
    early = EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)

    steps_per_epoch = max(1, train_gen.samples // batch_size)
    val_steps = max(1, val_gen.samples // batch_size)

    model.fit(
        train_gen,
        epochs=args.epochs,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_gen,
        validation_steps=val_steps,
        callbacks=[checkpoint, early]
    )

    final_model_path = os.path.join(args.output_dir, 'model_tl_final.h5')
    model.save(final_model_path)
    print("Saved TL model to:", final_model_path)
    print("Best model (checkpoint) to:", checkpoint_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='dataset', help='dataset folder path')
    parser.add_argument('--output_dir', default='outputs_tl', help='where to save model and outputs')
    parser.add_argument('--img_size', type=int, default=128)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--dropout', type=float, default=0.4)
    args = parser.parse_args()
    main(args)
