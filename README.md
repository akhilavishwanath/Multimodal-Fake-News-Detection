# 📰 Multimodal Fake News Detection
### Fake News Classification Using BERT and ResNet-18

<p align="center">
  <b>An AI-powered multimodal deep learning system combining textual and visual information for fake news detection.</b>
</p>

<p align="center">
  <a href="https://github.com/akhilavishwanath/Multimodal-Fake-News-Detection">💻 GitHub Repository</a>
</p>

---

## 🌟 Overview

**Multimodal Fake News Detection** is a deep learning-based research project that aims to identify and classify misleading or unreliable news by analyzing both textual and visual information.

Unlike traditional fake news detection systems that rely only on text, this project combines:

- **BERT (Bidirectional Encoder Representations from Transformers)** for extracting contextual text features.
- **ResNet-18 (Residual Neural Network)** for extracting visual features from images.

The extracted features are fused using feature concatenation and passed through a fully connected neural network for six-class news classification.

The project uses the **Fakeddit dataset** for multimodal fake news classification.

## ❗ Problem Statement

The spread of fake news and misinformation across digital platforms has become a major challenge.

Traditional text-only detection systems may overlook misleading images, while image-only systems cannot understand the complete context of news content.

Major challenges include:

- Misleading textual headlines and descriptions.
- Manipulated or misleading visual content.
- Inconsistency between text and associated images.
- Difficulty identifying different categories of misinformation.
- Need for more comprehensive automated classification approaches.

## 💡 Proposed Solution

This project proposes a multimodal deep learning framework that analyzes text and image information together.

The system extracts features from both modalities independently and combines them to improve the representation of news content.

### Main Processing Components

1. Text feature extraction using BERT.
2. Image feature extraction using ResNet-18.
3. Feature projection and dimensional alignment.
4. Multimodal feature concatenation.
5. Fully connected classification network.
6. Six-class prediction.

## 🎯 Objectives

- Develop a multimodal fake news detection framework.
- Extract meaningful contextual features from news text.
- Extract visual representations from associated images.
- Combine textual and visual information.
- Classify news content into six categories.
- Evaluate the model using standard classification metrics.

## 🏗️ Proposed Model Architecture

The proposed architecture consists of two parallel processing branches.

### 1. Text Feature Extraction – BERT

- Model: BERT-base-uncased.
- Tokenization using the BERT tokenizer.
- Maximum sequence length: 128 tokens.
- Extracted CLS representation: 768 dimensions.
- Linear projection: 768 → 512 dimensions.

### 2. Image Feature Extraction – ResNet-18

- Model: Pretrained ResNet-18.
- Input image size: 224 × 224 pixels.
- Images converted to RGB format.
- ImageNet normalization applied.
- Extracted visual representation: 512 dimensions.
- Visual projection: 512 → 128 → 512 dimensions.

### 3. Multimodal Feature Fusion

The text and image representations are concatenated to create a combined feature vector.

```text
Text Features: 512 dimensions
Image Features: 512 dimensions
                  |
                  ▼
          Concatenation
                  |
                  ▼
        1024-D Feature Vector
```

### 4. Classification Network

The fused feature vector is passed through the following classifier:

```text
Input: 1024 dimensions
          |
          ▼
     Linear Layer
       1024 → 512
          |
          ▼
         ReLU
          |
          ▼
     Dropout (0.3)
          |
          ▼
     Linear Layer
        512 → 6
          |
          ▼
    Six-Class Prediction
```

## 📊 Dataset

**Dataset:** Fakeddit – A New Multimodal Benchmark Dataset for Fine-Grained Fake News Detection.

Fakeddit provides multimodal news-related information containing textual and image-based content.

### Dataset Information

- News text and titles.
- Associated image information.
- Multimodal training examples.
- Multiple classification categories.

### Data Preprocessing

**Text preprocessing:**
- Loading news text.
- Handling missing textual values.
- Tokenization using BERT.
- Padding and truncation.
- Generating contextual embeddings.

**Image preprocessing:**
- Loading associated images.
- Converting images to RGB.
- Resizing to 224 × 224.
- Converting images into tensors.
- Applying ImageNet normalization.

## 🛠️ Technology Stack

| Component | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| NLP Model | BERT-base-uncased |
| Computer Vision Model | ResNet-18 |
| NLP Library | Hugging Face Transformers |
| Image Processing | PIL, Torchvision |
| Data Processing | Pandas, NumPy |
| Model Evaluation | Scikit-learn |
| Development Environment | Jupyter Notebook |
| Dataset | Fakeddit |

## ⚙️ Model Training

The model is trained using textual and visual representations of news samples.

Training workflow:

1. Load and preprocess the dataset.
2. Tokenize news text using BERT.
3. Process associated images using ResNet-18.
4. Extract text and image features.
5. Project and concatenate the features.
6. Train the classification network.
7. Validate model performance.
8. Evaluate the selected checkpoint on the test dataset.

## 📈 Experimental Results

The selected model checkpoint achieved the following results on the held-out test subset.

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | **80.25%** |
| Macro Precision | 73.81% |
| Macro Recall | 63.29% |
| Macro F1-Score | 66.38% |
| Weighted Precision | 80.45% |
| Weighted Recall | 80.25% |
| Weighted F1-Score | 79.69% |
| Test Samples | 1,894 |
| Test Loss | 1.1034 |

### Validation Accuracy

| Epoch | Validation Accuracy |
|---|---:|
| Epoch 1 | 76.87% |
| Epoch 2 | 78.55% |
| Epoch 3 | 79.60% |

### Performance Analysis

The model achieved 80.25% test accuracy on the evaluated subset.

The weighted F1-score of 79.69% indicates good overall classification performance, while the lower macro F1-score of 66.38% highlights differences in performance across classes.

These results demonstrate the potential of combining textual and visual representations for multimodal news classification.

## 📋 Evaluation Metrics

The model is evaluated using:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion matrix.
- Classification report.
- Test loss.

These metrics help evaluate the classification performance across all six output classes.

## 📂 Project Structure

```text
Multimodal-Fake-News-Detection/
│
├── final multimodel.ipynb
│
├── README.md
│
└── .gitignore
```

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/akhilavishwanath/Multimodal-Fake-News-Detection.git
```

### 2. Navigate to the Project Directory

```bash
cd Multimodal-Fake-News-Detection
```

### 3. Create a Virtual Environment

```bash
python3 -m venv venv
```

Activate it on macOS:

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install torch torchvision transformers pandas numpy scikit-learn pillow matplotlib jupyter
```

### 5. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open:

```text
final multimodel.ipynb
```

**Note:** Download and configure the Fakeddit dataset separately according to the dataset source and notebook requirements. Pretrained model weights and dataset files may also need to be downloaded.

## 🔬 Research Significance

This project explores the combination of natural language processing and computer vision for misinformation classification.

By integrating BERT-based contextual text representations with ResNet-18 visual representations, the proposed framework considers multiple information sources rather than relying on text alone.

The experimental evaluation provides insights into the effectiveness and challenges of multimodal classification, particularly when class distributions are imbalanced.

## 🔮 Future Enhancements

- Experiment with advanced transformer architectures.
- Explore cross-modal attention mechanisms.
- Improve classification performance on minority classes.
- Integrate explainable AI techniques.
- Develop a real-time fake news detection interface.
- Evaluate the framework on additional datasets.
- Improve robustness against missing or misleading images.

## 👩‍💻 Author

**Akhila Vishwanath**

B.Tech – Artificial Intelligence and Machine Learning

GitHub: [@akhilavishwanath](https://github.com/akhilavishwanath)

## 📜 Dataset & References

- Dataset: [Fakeddit – A New Multimodal Benchmark Dataset for Fine-Grained Fake News Detection](https://github.com/entitize/Fakeddit)
- BERT: [Google Research – BERT](https://github.com/google-research/bert)
- ResNet: [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- Transformers: [Hugging Face Documentation](https://huggingface.co/docs/transformers)

## 📄 License

This project is developed for academic, educational, and research purposes.

---

<p align="center">
  <b>📰 Multimodal Fake News Detection</b>
  <br>
  Combining NLP and Computer Vision to explore more reliable news classification.
  <br><br>
  ❤️ Developed by Akhila Vishwanath
</p>
