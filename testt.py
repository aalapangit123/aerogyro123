import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model
import cv2
import numpy as np


img_size = 224
batch_size = 32

datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train_data = datagen.flow_from_directory(
    "dataset",
    target_size=(img_size, img_size),
    batch_size=batch_size,
    subset="training"
)

val_data = datagen.flow_from_directory(
    "dataset",
    target_size=(img_size, img_size),
    batch_size=batch_size,
    subset="validation"
)

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(train_data.num_classes, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)
model = tf.keras.models.load_model("plant_model.h5")


model.save("plant_model.h5")

IMAGE_PATH = "test_leaf.jpg"

img = cv2.imread(IMAGE_PATH)

if img is None:
    print("❌ ERROR: Image not found. Check image path or name.")
    exit()

img = cv2.imread("test_leaf.jpg")
img = cv2.resize(img, (224, 224))
img = img / 255.0
img = img.reshape(1, 224, 224, 3)

prediction = model.predict(img)
class_names = list(train_data.class_indices.keys())

print("Predicted class:", class_names[np.argmax(prediction)])
print("Confidence:", round(np.max(prediction) * 100, 2), "%")