# 🌿 Plant Disease Detection

A Deep Learning-based plant disease classification project that identifies plant diseases from leaf images using **Transfer Learning and Fine-Tuning with MobileNetV2**.

The project uses TensorFlow and Keras to classify plant leaf images into 15 different health conditions across Tomato, Potato, and Pepper plants.

It also includes a Streamlit web application where users can upload leaf images and receive disease predictions with confidence scores.

---

## 📌 Project Overview

This project explores deep learning techniques for automated plant disease classification using the **MobileNetV2 architecture**.

A MobileNetV2 model pretrained on ImageNet is used as the backbone. Custom classification layers are added to identify 15 plant disease and healthy-leaf categories.

The model development process involves:

- Transfer Learning using pretrained ImageNet weights.
- Feature extraction with a frozen MobileNetV2 backbone.
- Fine-tuning selected layers of the pretrained model.
- Model evaluation using an independent test dataset.
- Individual image prediction and confidence analysis.

---

## 📂 Dataset

**Dataset:** PlantVillage Dataset

The dataset contains labeled images of healthy and diseased plant leaves.

| Dataset Information | Details |
|---|---:|
| Total Images | 20,638 |
| Number of Classes | 15 |
| Training Images | 14,446 |
| Validation Images | 3,096 |
| Testing Images | 3,096 |

The dataset was divided using a **70:15:15 train-validation-test split**.

Stratified splitting was used to maintain approximately the same class distribution across all three subsets.

---

## 🚀 Features

- Upload plant leaf images through a Streamlit web interface.
- Classify 15 plant disease and healthy-leaf categories.
- Transfer Learning using MobileNetV2.
- Fine-tuning of pretrained model layers.
- Display prediction confidence scores.
- Show Top 3 predictions with probabilities.
- Evaluate model performance using multiple classification metrics.
- Support individual image inference.

---

## 📸 Application Preview

### Home Page

![Home Page](images/home_page.png)

### Disease Prediction

![Disease Prediction](images/prediction.png)

### Top 3 Predictions

![Top 3 Predictions](images/top_3_predictions.png)

---

## 🛠 Technologies Used

- Python
- TensorFlow
- Keras
- MobileNetV2
- Streamlit
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Pillow (PIL)
- Google Colab (GPU-based model training)

---

## 🧠 Model Architecture

The project uses MobileNetV2 pretrained on ImageNet as the feature extraction backbone.

### Architecture

1. **Input Layer:** 224 × 224 × 3 RGB image.
2. **MobileNetV2:** Pretrained ImageNet backbone.
3. **GlobalAveragePooling2D:** Converts feature maps into a feature vector.
4. **Dense Layer:** 128 neurons with ReLU activation.
5. **Dropout:** 0.3 dropout rate to reduce overfitting.
6. **Output Layer:** 15 neurons with Softmax activation.

### Training Strategy

The model was trained in two phases.

**Phase 1 – Transfer Learning**

- Loaded MobileNetV2 with ImageNet pretrained weights.
- Removed the original classification layer.
- Froze the pretrained backbone.
- Trained the custom classification layers.

**Phase 2 – Fine-Tuning**

- Unfroze the final 30 layers of MobileNetV2.
- Kept Batch Normalization layers frozen.
- Used a lower learning rate of 0.00001.
- Fine-tuned the model to adapt pretrained features to plant disease classification.

The Adam optimizer and Sparse Categorical Crossentropy loss function were used.

Early Stopping, ReduceLROnPlateau, and ModelCheckpoint callbacks were used during training.

---

## 📊 Model Performance

The improved MobileNetV2 model achieved the following results on the PlantVillage test dataset.

| Metric | Result |
|---|---:|
| Validation Accuracy | 95.80% |
| Test Accuracy | 95.77% |
| Test Loss | 0.1491 |
| Macro Precision | 95.88% |
| Macro Recall | 94.41% |
| Macro F1-Score | 95.08% |
| Weighted F1-Score | 95.76% |

### Evaluation Techniques

The model was evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Classification Report
- Confusion Matrix
- Individual Image Predictions

The test dataset was kept separate from model training and validation.

---

## 📋 Disease Classes

The model identifies 15 classes across three plant types.

### Pepper

- Pepper Bell Bacterial Spot
- Pepper Bell Healthy

### Potato

- Potato Early Blight
- Potato Late Blight
- Potato Healthy

### Tomato

- Tomato Bacterial Spot
- Tomato Early Blight
- Tomato Late Blight
- Tomato Leaf Mold
- Tomato Septoria Leaf Spot
- Tomato Spider Mites
- Tomato Target Spot
- Tomato Yellow Leaf Curl Virus
- Tomato Mosaic Virus
- Tomato Healthy

---

## 📁 Project Structure

```text
plant-disease-detection/
│
├── app.py
├── plant_weights.weights.h5
├── requirements.txt
├── README.md
│
├── PlantDiseaseDetection.ipynb
├── Plant_Disease_Detection_Improved.ipynb
│
└── images/
    ├── home_page.png
    ├── prediction.png
    └── top_3_predictions.png
```

---

## ▶️ How to Run Locally

### 1. Clone the Repository

```bash
git clone https://github.com/SwathiAdireddy/plant-disease-detection.git

cd plant-disease-detection
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit Application

```bash
streamlit run app.py
```

### 4. Open in Browser

Streamlit will provide a local URL similar to:

```text
http://localhost:8501
```

Open the URL in your browser and upload a plant leaf image to receive a prediction.

---

## ⚠️ Limitations

- The model was trained on the PlantVillage dataset, which contains relatively controlled leaf images.
- Performance may decrease on real-world images with different lighting, backgrounds, camera angles, and image quality.
- The dataset contains class imbalance, particularly in the Potato Healthy category.
- High prediction confidence does not necessarily guarantee a correct classification.
- The model should be treated as an educational classification system, not a replacement for professional agricultural diagnosis.

---

## 🔬 Future Improvements

- Address class imbalance using class weighting and data augmentation.
- Evaluate performance on real-world plant leaf images.
- Investigate high-confidence misclassifications.
- Explore explainability techniques such as Grad-CAM.
- Experiment with alternative CNN architectures.
- Improve generalization to images captured in natural environments.

---

## 👩‍💻 Author

**Swathi**

Deep Learning and Computer Vision project focused on plant disease classification using TensorFlow, Keras, MobileNetV2, and Streamlit.
