import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt

# Load dataset
(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

# Class names
class_names = [
    'Airplane','Automobile','Bird','Cat','Deer',
    'Dog','Frog','Horse','Ship','Truck'
]

# Display image
plt.imshow(x_train[0])
plt.show()

print("Actual:", class_names[y_train[0][0]])

# Normalize data
x_train = x_train / 255.0
x_test = x_test / 255.0

# Build CNN model
model = keras.Sequential([

    keras.layers.Conv2D(
        32,(3,3),
        activation='relu',
        input_shape=(32,32,3)
    ),

    keras.layers.MaxPooling2D((2,2)),

    keras.layers.Conv2D(
        64,(3,3),
        activation='relu'
    ),

    keras.layers.MaxPooling2D((2,2)),

    keras.layers.Flatten(),

    keras.layers.Dense(
        64,
        activation='relu'
    ),

    keras.layers.Dense(
        10,
        activation='softmax'
    )
])

# Compile model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train model
model.fit(
    x_train,
    y_train,
    epochs=10
)

# Test model
loss, accuracy = model.evaluate(
    x_test,
    y_test
)

print("Accuracy:", accuracy)

# Prediction
prediction = model.predict(x_test)

print(
    "Predicted:",
    class_names[prediction[0].argmax()]
)