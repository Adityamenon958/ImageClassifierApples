# finetune_tl.py
import os
import argparse
from tensorflow.keras.models import load_model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam

def set_trainable_layers(model, unfreeze_from=100):
    """
    Unfreeze layers of the base model from the index 'unfreeze_from' to end.
    The index counts from 0 across all layers in the model.
    """
    total = len(model.layers)
    # keep first layers frozen, unfreeze last (total - unfreeze_from) layers
    for i, layer in enumerate(model.layers):
        if i < unfreeze_from:
            layer.trainable = False
        else:
            layer.trainable = True
    print(f"Total layers: {total}. Layers trainable from index {unfreeze_from} to {total-1}.")

def main(args):
    model_path = os.path.join(args.model_dir, args.model_name)
    if not os.path.exists(model_path):
        raise SystemExit("Model not found: " + model_path)

    print("Loading model:", model_path)
    model = load_model(model_path)
    # choose an index to unfreeze from
    set_trainable_layers(model, unfreeze_from=args.unfreeze_from)

    # recompile with a very low learning rate
    opt = Adam(learning_rate=args.lr)
    model.compile(optimizer=opt, loss='binary_crossentropy', metrics=['accuracy'])

    train_dir = os.path.join(args.dataset, 'train')
    if not os.path.isdir(train_dir):
        raise SystemExit("Train directory not found: " + train_dir)

    img_size = (args.img_size, args.img_size)
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        width_shift_range=0.08,
        height_shift_range=0.08,
        zoom_range=0.08,
        horizontal_flip=True,
        validation_split=0.2
    )

    train_gen = train_datagen.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=args.batch_size,
        class_mode='binary',
        subset='training',
        shuffle=True
    )

    val_gen = train_datagen.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=args.batch_size,
        class_mode='binary',
        subset='validation',
        shuffle=False
    )

    os.makedirs(args.output_dir, exist_ok=True)
    checkpoint_path = os.path.join(args.output_dir, 'model_tl_finetuned_best.h5')
    checkpoint = ModelCheckpoint(checkpoint_path, save_best_only=True, monitor='val_accuracy', mode='max', verbose=1)
    early = EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True, verbose=1)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1, min_lr=1e-7)

    steps_per_epoch = max(1, train_gen.samples // args.batch_size)
    val_steps = max(1, val_gen.samples // args.batch_size)

    history = model.fit(
        train_gen,
        epochs=args.epochs,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_gen,
        validation_steps=val_steps,
        callbacks=[checkpoint, reduce_lr, early]
    )

    final_path = os.path.join(args.output_dir, 'model_tl_finetuned_final.h5')
    model.save(final_path)
    print("Saved finetuned final model to:", final_path)
    print("Best checkpoint to:", checkpoint_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='dataset', help='dataset folder path')
    parser.add_argument('--model_dir', default='outputs_tl', help='where model is saved')
    parser.add_argument('--model_name', default='model_tl_best.h5', help='model file to load')
    parser.add_argument('--output_dir', default='outputs_tl', help='where to save finetuned model')
    parser.add_argument('--img_size', type=int, default=128)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-5, help='small LR for fine-tuning')
    parser.add_argument('--unfreeze_from', type=int, default=100, help='layer index to start unfreezing from')
    args = parser.parse_args()
    main(args)
