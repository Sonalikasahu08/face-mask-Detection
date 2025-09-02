import numpy as np
import os
import argparse
from imutils import paths
from tensorflow.keras.preprocessing.image import load_img
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from sklearn.preprocessing import LabelBinarizer
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Input
from tensorflow.keras.layers import AveragePooling2D
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt

# Argument parser for command-line inputs
ap = argparse.ArgumentParser()
ap.add_argument("-d", "--dataset", type=str, default="dataset",
                help="path to input dataset")
ap.add_argument("-m", "--model", type=str,
                default="mask_detector.model",
                help="path to output face mask detector model")
args = vars(ap.parse_args())

INIT_LR = 1e-4
EPOCHS = 20
BS = 32

# Ensure the dataset path exists
dataset_path = "C:/Users/sonal/Desktop/Face-Mask-Detection-master 2/Face-Mask-Detection-master/dataset"
if not os.path.exists(dataset_path):
    print(f"Error: Dataset path '{dataset_path}' does not exist!")
    exit()

# Check the dataset directory structure
print("Checking dataset directory structure...")
for subdir, dirs, files in os.walk(dataset_path):
    print(f"Directory: {subdir}, Files: {len(files)}")

# Loading the images
print("Loading images...")
imagePaths = list(paths.list_images(dataset_path))
data = []
labels = []

# Iterate over each image
for imagePath in imagePaths:
    label = imagePath.split(os.path.sep)[-2]
    image = load_img(imagePath, target_size=(224, 224))
    image = img_to_array(image)
    image = preprocess_input(image)  # normalization
    
    data.append(image)
    labels.append(label)

# Check if any images were loaded
if len(data) == 0:
    print("Error: No images were loaded. Please check your dataset directory.")
    exit()

# Convert lists to numpy arrays
data = np.array(data, dtype="float32")
labels = np.array(labels)

# Label binarization (turning labels into one-hot encoded format)
lb = LabelBinarizer()
labels = lb.fit_transform(labels)  # [0], [1], [1], [0] ...
labels = to_categorical(labels)    # [1,0], [0,1], [0,1], [1,0] ...

# Train-test split
(train_x, test_x, train_y, test_y) = train_test_split(data, labels, test_size=0.25,
                                                       stratify=labels,
                                                       random_state=42)

# Data augmentation
aug = ImageDataGenerator(
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    horizontal_flip=True,
    fill_mode="nearest"
)

# Load MobileNetV2 model for feature extraction
baseModel = MobileNetV2(weights="imagenet", include_top=False,
                        input_tensor=Input(shape=(224, 224, 3)))

# Build the head model for classification
headModel = baseModel.output
headModel = AveragePooling2D(pool_size=(7, 7))(headModel)
headModel = Flatten(name="flatten")(headModel)
headModel = Dense(128, activation="relu")(headModel)
headModel = Dropout(0.5)(headModel)  # Prevent overfitting
headModel = Dense(2, activation="softmax")(headModel)

# Combine base model and head model
model = Model(inputs=baseModel.input, outputs=headModel)

# Freeze the layers in the base model (MobileNetV2) to prevent retraining them
for layer in baseModel.layers:
    layer.trainable = False

# Compile the model
print("Compiling model...")
opt = Adam(learning_rate=INIT_LR, decay=INIT_LR / EPOCHS)
model.compile(loss="binary_crossentropy", optimizer=opt,
              metrics=["accuracy"])

# Train the model
print("Training head...")
H = model.fit(
    aug.flow(train_x, train_y, batch_size=BS),
    steps_per_epoch=len(train_x) // BS,
    validation_data=(test_x, test_y),
    validation_steps=len(test_x) // BS,
    epochs=EPOCHS
)

# Evaluate the model on the test set
print("Evaluating network...")
predIdxs = model.predict(test_x, batch_size=BS)
predIdxs = np.argmax(predIdxs, axis=1)

# Print classification report
print(classification_report(test_y.argmax(axis=1), predIdxs,
                            target_names=lb.classes_))

# Save the trained model
print("Saving mask detector model...")
model.save("my_model.keras") 

# Plot the training loss and accuracy
N = EPOCHS
plt.style.use("ggplot")
plt.figure()
plt.plot(np.arange(0, N), H.history["loss"], label="train_loss")
plt.plot(np.arange(0, N), H.history["val_loss"], label="val_loss")
plt.plot(np.arange(0, N), H.history["accuracy"], label="train_acc")
plt.plot(np.arange(0, N), H.history["val_accuracy"], label="val_acc")
plt.title("Training Loss and Accuracy")
plt.xlabel("Epoch #")
plt.ylabel("Loss/Accuracy")
plt.legend(loc="lower left")
plt.show()
