# ==============================================
# Handwritten Digit Classification using CNN
# Dataset: MNIST
# ==============================================

import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
import numpy as np

# ==============================================
# Load Dataset
# ==============================================

(X_train, y_train), (X_test, y_test) = mnist.load_data()

print("Training Images :", X_train.shape)
print("Testing Images :", X_test.shape)

# ==============================================
# Normalize Data
# ==============================================

X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

# Reshape Images

X_train = X_train.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)

# One-Hot Encoding

y_train_cat = to_categorical(y_train, 10)
y_test_cat = to_categorical(y_test, 10)

# ==============================================
# Build CNN Model
# ==============================================

model = Sequential()

model.add(Conv2D(32, (3,3), activation='relu',
                 input_shape=(28,28,1)))
model.add(MaxPooling2D((2,2)))

model.add(Conv2D(64, (3,3), activation='relu'))
model.add(MaxPooling2D((2,2)))

model.add(Flatten())

model.add(Dense(128, activation='relu'))

model.add(Dropout(0.3))

model.add(Dense(10, activation='softmax'))

# ==============================================
# Compile Model
# ==============================================

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ==============================================
# Train Model
# ==============================================

history = model.fit(
    X_train,
    y_train_cat,
    epochs=10,
    batch_size=128,
    validation_split=0.2
)

# ==============================================
# Evaluate Model
# ==============================================

loss, accuracy = model.evaluate(
    X_test,
    y_test_cat
)

print("\nTest Accuracy :", accuracy)

# ==============================================
# Predictions
# ==============================================

predictions = model.predict(X_test)

predicted_labels = np.argmax(predictions, axis=1)

print(classification_report(y_test, predicted_labels))

# ==============================================
# Save Model
# ==============================================

model.save("digit_classifier.h5")

print("Model Saved Successfully!")

# ==============================================
# Accuracy Graph
# ==============================================

plt.figure(figsize=(8,5))

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Model Accuracy")
plt.legend()

plt.show()

# ==============================================
# Loss Graph
# ==============================================

plt.figure(figsize=(8,5))

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Model Loss")
plt.legend()

plt.show()

# ==============================================
# Display Predictions
# ==============================================

plt.figure(figsize=(12,8))

for i in range(12):

    plt.subplot(3,4,i+1)

    plt.imshow(X_test[i].reshape(28,28), cmap='gray')

    plt.title(f"Predicted: {predicted_labels[i]}")

    plt.axis('off')

plt.tight_layout()

plt.show()

# ==============================================
# Predict Single Image
# ==============================================

index = 25

image = X_test[index].reshape(1,28,28,1)

prediction = model.predict(image)

digit = np.argmax(prediction)

print("Actual Digit :", y_test[index])
print("Predicted Digit :", digit)
