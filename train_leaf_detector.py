import argparse
import os

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model


def build_binary_leaf_detector(input_shape=(224, 224, 3)):
    """
    Builds a MobileNetV2 model for binary classification: Leaf (1) vs Non-Leaf (0).
    """
    base_model = MobileNetV2(
        weights="imagenet", include_top=False, input_shape=input_shape
    )
    base_model.trainable = False  # Freeze base layers for transfer learning

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.5)(x)
    predictions = Dense(1, activation="sigmoid")(x)  # Sigmoid for binary probability

    model = Model(inputs=base_model.input, outputs=predictions)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Binary Leaf Detector (Stage 1)")
    parser.add_argument(
        "--dataset_dir", type=str, required=False, help="Path to leaf/non-leaf dataset"
    )
    args = parser.parse_args()

    print("🚀 Initializing Stage 1: Leaf Detection Binary Classifier Training...")
    model = build_binary_leaf_detector()
    model.summary()

    if args.dataset_dir:
        print(f"Loading dataset from {args.dataset_dir}...")
        # Add tf.keras.preprocessing.image_dataset_from_directory logic here
        pass
    else:
        print("⚠️ No dataset directory provided. Training skipped.")

    save_dir = "saved_model"
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "leaf_detector_mobilenetv2.h5")

    print(f"💾 Saving model skeleton to {save_path}")
    model.save(save_path)
    print(
        "✅ Model saved successfully. Run this script with a dataset to properly train weights."
    )
