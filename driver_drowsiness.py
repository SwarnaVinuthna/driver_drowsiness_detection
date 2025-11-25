from google.colab import drive
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, average_precision_score, confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight
import seaborn as sns

# Step 1: Mount Google Drive
drive.mount('/content/drive')
dataset_path = '/content/drive/MyDrive/archive (2)/dataset_new'
train_dir = f'{dataset_path}/train'
test_dir = f'{dataset_path}/test'

# Step 2: Define parameters and data generators
IMG_HEIGHT = 128  # Increased resolution for better feature extraction
IMG_WIDTH = 128
BATCH_SIZE = 32
NUM_CLASSES = 4

# Enhanced data augmentation for training
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    shear_range=0.2
)
test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True
)
test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)
class_names = list(train_generator.class_indices.keys())
print("Class indices:", train_generator.class_indices)

# Compute class weights to handle imbalance
y_train = train_generator.classes
class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weight_dict = dict(enumerate(class_weights))
print("Class weights:", class_weight_dict)

# Step 3: Build the CNN model using Transfer Learning (VGG16)
base_model = tf.keras.applications.VGG16(weights='imagenet', include_top=False, input_shape=(IMG_HEIGHT, IMG_WIDTH, 3))
base_model.trainable = False  # Freeze the base model

# Updated model with additional dense layer
model = models.Sequential([
    base_model,
    layers.Flatten(),
    layers.Dense(256, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.01)),
    layers.Dropout(0.5),
    layers.Dense(128, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.01)),  # New dense layer
    layers.Dropout(0.4),  # New dropout layer
    layers.Dense(NUM_CLASSES, activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),  # Lower learning rate
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()

# Step 4: Train the model with Early Stopping
EPOCHS = 50
early_stopping = EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)

history = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // BATCH_SIZE,
    epochs=EPOCHS,
    validation_data=test_generator,
    validation_steps=test_generator.samples // BATCH_SIZE,
    class_weight=class_weight_dict,
    callbacks=[early_stopping]
)

# Step 5: Evaluate on both Train and Test sets
# Evaluate on training set
train_generator.reset()
train_loss, train_accuracy = model.evaluate(train_generator)
print(f"Training Accuracy: {train_accuracy * 100:.2f}%")

# Evaluate on test set
test_generator.reset()
test_loss, test_accuracy = model.evaluate(test_generator)
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# Step 6: Visualize Accuracy and Loss
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Test Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Test Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.tight_layout()
plt.savefig('/content/drive/MyDrive/accuracy_loss_plot.png')  # Save plot instead of plt.show()

# Step 7: Compute and Plot Precision-Recall Curve
test_generator.reset()
y_true = []
y_score = []

for i in range(test_generator.samples // BATCH_SIZE + 1):
    X_batch, y_batch = next(test_generator)
    y_pred = model.predict(X_batch, verbose=0)
    y_true.extend(y_batch)
    y_score.extend(y_pred)

y_true = np.array(y_true)
y_score = np.array(y_score)

plt.figure(figsize=(10, 8))
for i in range(NUM_CLASSES):
    precision, recall, _ = precision_recall_curve(y_true[:, i], y_score[:, i])
    ap = average_precision_score(y_true[:, i], y_score[:, i])
    plt.plot(recall, precision, lw=2, label=f'{class_names[i]} (AP = {ap:.2f})')

plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve for Each Class')
plt.legend(loc='best')
plt.grid(True)
plt.savefig('/content/drive/MyDrive/precision_recall_curve.png')  # Save plot instead of plt.show()

# Step 8: Compute and Plot Confusion Matrix
y_true_labels = np.argmax(y_true, axis=1)
y_pred_labels = np.argmax(y_score, axis=1)

cm = confusion_matrix(y_true_labels, y_pred_labels)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.savefig('/content/drive/MyDrive/confusion_matrix.png')  # Save plot instead of plt.show()

# Step 9: Compute Precision, Recall, and F1-Score
print("Classification Report:")
print(classification_report(y_true_labels, y_pred_labels, target_names=class_names))

# Step 10: Save the model
model.save('/content/drive/MyDrive/drowsiness_detection_cnn_updated.h5')
print("Model saved to Google Drive as 'drowsiness_detection_cnn_updated.h5'")
