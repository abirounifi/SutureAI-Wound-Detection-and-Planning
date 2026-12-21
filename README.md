# 🩺 SutureAI: Deep Learning-Based Wound Detection and Suture Planning

### Automated Wound Detection, Deep Learning Model Comparison, and Computer-Assisted Suture Point Planning

SutureAI is a biomedical engineering project exploring the application of Deep Learning and Computer Vision to automatic wound detection and geometric suture point planning.

The project combines seven neural network architectures with image processing techniques to identify simulated wounds and calculate potential suture entry and exit locations.

The experimental pipeline was developed using Python, PyTorch, and Google Colab.

> **Disclaimer:** This is an educational research prototype using synthetic wound images. It is not a clinically validated medical device and must not be used to guide real surgical procedures.

---

## 1. Project Overview

Accurate wound identification and suture placement are important aspects of surgical procedures.

This project investigates how Artificial Intelligence can support wound analysis and geometric suture planning.

The proposed system consists of two main components:

### Deep Learning-Based Wound Detection

Seven neural network architectures are trained and compared to classify image patches into two categories:

- Wound
- Healthy skin

### Automatic Suture Point Planning

The selected classification model is applied to complete synthetic images to identify potential wound regions.

Image processing algorithms then analyze the detected wound geometry and calculate proposed suture entry and exit points.

The project demonstrates how Deep Learning and classical Computer Vision can be combined in a biomedical engineering application.

---

## 2. Project Objectives

The main objectives are:

- Generate synthetic wound images and corresponding segmentation masks.
- Prepare a balanced dataset for wound classification.
- Develop and train seven Deep Learning architectures.
- Compare classification performance using standard evaluation metrics.
- Automatically select the best-performing model.
- Detect wound regions using sliding-window classification.
- Generate binary wound segmentation masks.
- Extract wound geometry using skeletonization.
- Calculate proposed suture entry and exit points.
- Visualize wound detection and suture planning results.

---

## 3. Technologies and Tools

| Technology | Application |
|---|---|
| Python | Main programming language |
| Google Colab | Model development and experimentation |
| PyTorch | Deep Learning model implementation |
| OpenCV | Image processing and wound detection |
| NumPy | Numerical operations |
| Pandas | Experimental results and model comparison |
| Matplotlib | Data visualization |
| Scikit-learn | Classification evaluation |
| Scikit-image | Skeletonization and image processing |
| CUDA | GPU acceleration when available |

---

## 4. Synthetic Dataset Generation

The experimental dataset is generated programmatically using Python and OpenCV.

Synthetic images simulate wound-like structures on artificial skin surfaces.

Different wound geometries are generated, including:

- Linear incisions
- Curved incisions
- V-shaped wounds
- Y-shaped wounds

To increase the difficulty of the classification task, the image generator introduces several visual variations:

- Nonuniform illumination
- Artificial skin texture
- Image noise
- Blurring
- Variable wound contrast
- Skin-like background colors
- Artificial folds and visual distractors
- JPEG compression artifacts

Each generated image is associated with a binary ground-truth mask identifying the simulated wound regions.

### Dataset Configuration

| Parameter | Value |
|---|---|
| Original image resolution | 640 × 480 pixels |
| Training images | 1,500 |
| Validation images | 300 |
| Test images | 400 |
| Classification patch size | 32 × 32 pixels |
| Classes | Wound / Healthy skin |
| Label noise | 15% |
| Random seed | 42 |

The dataset is generated separately for training, validation, and testing.

### Synthetic Dataset Examples

![Synthetic Wound Dataset](./synthetic_dataset.png)

*Figure 1. Examples of synthetic wound images and their corresponding ground-truth segmentation masks.*

---
### SutureBot2: Robotic Suturing Dataset

SutureBot2 is a publicly available robotic suturing dataset
designed to support research in autonomous wound closure
and robot-assisted surgical procedures.

The dataset provides:

- 20 hours of robotic wound closure demonstrations.
- 853 annotated wound images with segmentation masks.
- 7 hours of annotated needle insertion and exit points.
- Surgical video recordings acquired using the da Vinci Research Kit.
- Demonstrations performed on ex vivo biological tissue.

**Dataset:** [SutureBot2 on Hugging Face](https://huggingface.co/datasets/jhaworth/SutureBot2)

**License:** CC BY 4.0

### Relevance to SutureAI

SutureBot2 is particularly relevant to the long-term objective
of integrating the SutureAI vision and planning system into
a robotic prototype capable of performing automated suturing.

Its wound annotations and insertion/exit point labels provide
a potential foundation for future model training, validation,
and robotic suturing research.

### Current Implementation

The experiments presented in this repository use synthetically
generated wound images for training and evaluation.

SutureBot2 is identified as a relevant external dataset for
future experimentation and robotic integration.
## 5. Data Preprocessing

Before training, the generated images are processed to extract small image patches.

Each patch has a resolution of 32 × 32 pixels.

The classification task consists of distinguishing between two categories.

### Class 0: Healthy Skin

Image patches that do not contain wound pixels.

### Class 1: Wound

Image patches sampled around simulated wound regions.

The preprocessing pipeline includes:

1. Synthetic image generation.
2. Ground-truth mask generation.
3. Extraction of positive and negative patches.
4. Conversion to PyTorch tensors.
5. Pixel normalization.
6. Preparation of training, validation, and test datasets.

Data augmentation is applied during training using:

- Horizontal flipping
- Vertical flipping
- Brightness variation

A controlled amount of label noise is introduced to simulate annotation errors and make the classification task more challenging.

---

## 6. Deep Learning Architectures

Seven Deep Learning architectures were implemented and compared.

### 6.1 Convolutional Neural Network (CNN)

The CNN architecture uses convolutional layers to extract spatial features from image patches.

Its main components include:

- Convolutional layers
- Batch normalization
- ReLU activation
- Max pooling
- Dropout
- Fully connected classification layer

The CNN serves as a baseline for evaluating more complex architectures.

### 6.2 Long Short-Term Memory (LSTM)

The LSTM model processes image patches as sequences.

Each 32 × 32 RGB patch is represented as a sequence of image rows.

The network learns relationships between different regions of the patch using recurrent connections.

### 6.3 Bidirectional LSTM (BiLSTM)

The BiLSTM extends the LSTM architecture by processing image sequences in both directions.

This allows the network to capture contextual information from different parts of the input patch.

### 6.4 Gated Recurrent Unit (GRU)

The GRU architecture uses recurrent units to learn relationships between image rows.

Compared with LSTM, GRU uses a simplified gating mechanism.

### 6.5 Bidirectional GRU (BiGRU)

The BiGRU combines forward and backward recurrent processing.

It is designed to extract contextual information from both directions of the image-row sequence.

### 6.6 Encoder-Decoder Network

The Encoder-Decoder architecture combines feature extraction, reconstruction, and classification.

**Encoder**

Extracts compact representations of image patches using convolutional layers.

**Latent Representation**

Compresses the extracted information into a lower-dimensional feature vector.

**Decoder**

Reconstructs the input image from the latent representation.

**Classification Head**

Predicts whether the input patch represents a wound or healthy skin.

The model is trained using a combination of classification loss and reconstruction loss.

### 6.7 Transformer Network

The Transformer architecture uses self-attention mechanisms to analyze relationships between image regions.

The input image is divided into smaller patches and transformed into feature tokens.

The network uses:

- Patch embedding
- Positional embeddings
- Transformer encoder layers
- Multi-head attention
- Classification head

This architecture investigates the potential of attention-based models for wound classification.

---

## 7. Model Training

All seven architectures are trained using a common experimental framework.

### Training Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Optimizer | AdamW |
| Initial learning rate | 0.001 |
| Maximum epochs | 100 |
| Early stopping patience | 12 |
| Training batch size | 128 |
| Validation batch size | 256 |
| Classification loss | Cross-Entropy |
| Weight decay | 0.01 |

For the Encoder-Decoder architecture, an additional reconstruction loss is used.

A learning-rate scheduler adjusts the learning rate according to validation performance.

The best model state is retained based on validation F1-score.

---

## 8. Model Evaluation

The seven architectures are evaluated using four classification metrics.

### Accuracy

Measures the proportion of correctly classified image patches.

### Precision

Measures the proportion of predicted wound patches that are correctly classified.

### Recall

Measures the proportion of actual wound patches successfully detected.

### F1-Score

Combines precision and recall into a single metric.

The F1-score is used as the main criterion for comparing the models.

### Model Comparison

![Deep Learning Model Comparison](./model_comparison.png)

*Figure 2. Comparison of classification performance across the seven Deep Learning architectures.*

### Training and Validation Curves

![Training and Validation Curves](./training_curves.png)

*Figure 3. Model performance comparison and validation F1-score evolution during training.*

The best-performing model is selected according to its test F1-score, followed by recall and accuracy.

---

## 9. Experimental Results

The Encoder-Decoder architecture achieved the highest F1-score among the seven evaluated models.

### Best Classification Results

| Metric | Result |
|---|---|
| Best architecture | Encoder-Decoder |
| Accuracy | 82.99% |
| Precision | 82.13% |
| Recall | 84.10% |
| F1-score | 83.10% |

These results correspond to patch-level wound classification on synthetic data.

They should not be interpreted as clinical wound-detection accuracy.

### Confusion Matrix

The confusion matrix provides a detailed representation of the classification results obtained using the Encoder-Decoder model.

![Encoder-Decoder Confusion Matrix](./confusion_matrix.png)

*Figure 4. Confusion matrix of the best-performing Encoder-Decoder model.*

The model correctly classified:

- 3,292 healthy-skin patches.
- 3,347 wound patches.

The results demonstrate the model's ability to distinguish between simulated wound regions and healthy-skin regions.

---

## 10. Automatic Wound Detection

After model comparison, the selected classifier is applied to complete synthetic wound images.

The detection procedure consists of:

1. Loading an input image.
2. Extracting overlapping 32 × 32 patches.
3. Predicting the wound probability for each patch.
4. Reconstructing a spatial probability map.
5. Applying a confidence threshold.
6. Generating a binary wound mask.
7. Removing small detected regions.

### Detection Configuration

| Parameter | Value |
|---|---|
| Sliding-window patch size | 32 × 32 pixels |
| Stride | 8 pixels |
| Default confidence threshold | 0.60 |
| Minimum detected region | 250 pixels |

The resulting binary mask represents the image regions classified as wounds.

### Wound Detection and Dashboard Results

![SutureAI Wound Detection Resultsprovides a visual representation of the wound analysis results.

---

## 11. Automatic Suture Point Planning

Once wound regions have been detected, the system applies geometric image processing to calculate proposed suture locations.

The algorithm does not directly predict suture coordinates using a neural network.

Instead, it uses the geometry of the detected wound mask.

### Step 1: Wound Segmentation

The selected Deep Learning classifier generates a binary wound mask.

### Step 2: Skeletonization

The wound mask is converted into a thin representation of the detected wound structure.

This skeleton approximates the central path of the wound.

### Step 3: Branch Extraction

The algorithm analyzes the skeleton and separates it into branches.

This allows the processing of different wound geometries.

### Step 4: Suture Point Distribution

Candidate suture locations are distributed along each detected branch.

The default spacing parameter is 28 pixels.

### Step 5: Entry and Exit Point Calculation

For each selected location:

- The local wound direction is estimated.
- A perpendicular direction is calculated.
- Two points are positioned on opposite sides of the wound.
- The coordinates of the entry and exit points are recorded.

### Step 6: Visualization

The resulting plan is displayed on the original image.

The visualization uses:

- Green: detected wound contours
- Blue: proposed entry points
- Red: proposed exit points
- Yellow: connections between corresponding points

### Suture Planning Results

./suture_planning.png

*Figure 6. Comparison between ground-truth wound regions and predicted wounds with automatically generated suture entry and exit points.*

The results illustrate the system's ability to identify simulated wounds and generate geometric suture plans.

**Note:** These points are geometric estimates in image coordinates, not validated surgical recommendations.

---

## 12. SutureAI Visualization Interface

The project includes a SutureAI web-interface demonstration for visualizing model predictions and suture planning results.

The interface illustrates the following workflow:

1. Upload a wound image.
2. Select detection parameters.
3. Run wound analysis.
4. Display detected wound regions.
5. Visualize the proposed suture points.
6. Review the calculated coordinates.

### SutureAI Dashboard

./dashboard.jpeg

*Figure 7. SutureAI dashboard presenting the selected Encoder-Decoder model, classification metrics, and comparison of the seven Deep Learning architectures.*

The interface provides a visual representation of the model evaluation results.

---

## 13. Final Experimental Results

The complete SutureAI pipeline combines Deep Learning-based
wound detection with automatic geometric suture point planning.

### Ground Truth vs Predicted Wounds

The following figure presents the experimental results obtained
using the Encoder-Decoder architecture on four synthetic wound images.

![Ground Truth vs Predicted Wounds and Suture Planning](./suture_planning.png)

*Figure 8. Comparison between ground-truth wound regions
(top row) and predicted wound regions with automatically
generated suture points (bottom row).*

### Quantitative Results

| Test Image | IoU Score | Proposed Suture Points |
|------------|-----------|------------------------|
| Image 1 | 0.51 | 24 |
| Image 2 | 0.45 | 34 |
| Image 3 | 0.38 | 31 |
| Image 4 | 0.50 | 20 |
| **Average** | **0.46** | **27.25** |

### Results Interpretation

The experimental results demonstrate that the proposed system
can identify several simulated wound structures and generate
corresponding suture entry and exit points.

The Encoder-Decoder model successfully detects several
wound regions, including linear, curved, and branching structures.

However, some false-positive detections and inaccurate wound
boundaries remain visible.

The IoU scores range from 0.38 to 0.51, indicating that further
improvements are necessary to achieve more accurate wound
segmentation.

![Final wound detection and suture planning results](./wound_detection.png)
*Figure 9. Final results displayed in the SutureAI web interface, showing detected wound contours, automatically generated suture entry and exit points, and their corresponding pixel coordinates.*

### Visualization Details

- 🟢 **Green:** Detected wound contours
- 🔵 **Blue:** Proposed suture entry points
- 🔴 **Red:** Proposed suture exit points
- 🟡 **Yellow:** Connections between entry and exit points

These results demonstrate the feasibility of combining
Deep Learning and Computer Vision for automated wound
analysis and geometric suture planning.

**Note:** All experiments were performed on synthetic wound
images. The proposed suture points are illustrative and have
not been clinically validated.


## Source Code and Implementation

The complete project was developed using Python, PyTorch,
and Google Colab.

The notebook includes:
- Synthetic wound dataset generation
- Implementation of seven Deep Learning architectures
- Model training and evaluation
- Performance comparison
- Automatic wound detection
- Suture point planning
- Visualization of experimental results

### Google Colab Notebook

[View the Complete Implementation](./SutureAI_Wound_Detection.ipynb)
