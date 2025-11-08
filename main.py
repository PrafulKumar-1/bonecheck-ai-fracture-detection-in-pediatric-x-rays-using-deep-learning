import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import cv2

# Generate synthetic data (replace with actual X-ray image data loading)
def generate_synthetic_data(num_samples=100, image_size=64):
    images = []
    labels = []
    for i in range(num_samples):
        # Create a blank image
        image = np.zeros((image_size, image_size), dtype=np.uint8)

        # Simulate a fracture (random line)
        if np.random.rand() > 0.5:  # 50% chance of fracture
            x1 = np.random.randint(0, image_size)
            y1 = np.random.randint(0, image_size)
            x2 = np.random.randint(0, image_size)
            y2 = np.random.randint(0, image_size)
            cv2.line(image, (x1, y1), (x2, y2), 255, 1)  # White line
            label = 1  # Fracture present
        else:
            label = 0  # No fracture

        images.append(image)
        labels.append(label)

    images = np.array(images).reshape(-1, image_size, image_size, 1) / 255.0 # Normalize
    labels = np.array(labels)
    return images, labels

# Generate the synthetic data
images, labels = generate_synthetic_data()

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(images, labels, test_size=0.2, random_state=42)

# Define the CNN model
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 1)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(1, activation='sigmoid')  # Binary classification (fracture/no fracture)
])

# Compile the model
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

# Train the model
history = model.fit(X_train, y_train, epochs=10, validation_data=(X_test, y_test))

# Evaluate the model
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy:.4f}")

# Make predictions (example)
predictions = model.predict(X_test)
predicted_labels = [1 if p > 0.5 else 0 for p in predictions]

# Visualize some results (optional)
num_visualize = 5
plt.figure(figsize=(10, 5))
for i in range(num_visualize):
    plt.subplot(1, num_visualize, i+1)
    plt.imshow(X_test[i].reshape(64, 64), cmap='gray')
    plt.title(f"True: {y_test[i]}, Pred: {predicted_labels[i]}")
    plt.axis('off')
plt.show()