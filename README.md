# 🧠 Neural Networks & Signal Processing (From Scratch)

## 📌 Overview
This repository contains a full implementation of Artificial Neural Networks (ANN) and Image Processing algorithms built entirely from scratch using Python and NumPy. This project bypasses high-level frameworks (like TensorFlow or PyTorch) to demonstrate a deep, foundational understanding of backpropagation, gradient descent optimization, and convolutional math.

## 🚀 Technical Highlights & Achievements

### 1. Custom Gradient Descent & Optimization
- [cite_start]**Adaptive Learning Rate:** Implemented a custom optimization function (`training_opt`) that dynamically reduces the learning rate when entropy oscillates, preventing divergence and escaping local minima[cite: 163, 164].
- [cite_start]**Loss Function:** Implementation of Categorical Cross-Entropy to handle complex classification tasks[cite: 382]:
  $$J = -\sum_{n=1}^{N}\sum_{k=1}^{K}t_{nk}\ln(y_{nk})$$

### 2. Architectural Study & Hyperparameter Tuning
- [cite_start]**Bottleneck Analysis:** Conducted empirical studies proving that placing layers with fewer neurons towards the end of the network improves feature extraction and convergence stability (e.g., comparing a $[2, 3, 15, 15, 1]$ vs $[2, 15, 15, 3, 1]$ architecture)[cite: 189, 241, 267].
- [cite_start]**Neuron Distribution:** Demonstrated that distributing neurons across multiple layers (e.g., two layers of 20) yields better optimization landscapes than a single massive layer (e.g., one layer of 40) for non-linear boundaries[cite: 270, 305].

### 3. Multi-Class Non-Linear Classification
- Upgraded the binary classifier to a $K$-class model using Softmax activation.
- [cite_start]Successfully resolved highly non-linear classification problems (up to 6 distinct, intertwined classes) where standard logistic regression fails[cite: 526].

### 4. Computer Vision & Convolutions
- [cite_start]**1D & 2D Convolutions:** Manual mathematical implementation of convolution and cross-correlation operations without external CV libraries[cite: 636].
- [cite_start]**Kernel Engineering:** Application of custom feature extraction kernels, including Gaussian blur, Edge detection, Sharpening, and Embossing[cite: 666, 718, 822].
- [cite_start]**Complexity Reduction:** Theoretical and practical comparison showcasing how Convolutional layers drastically reduce the weight parameter count compared to fully connected Dense layers for image processing[cite: 881, 882].

## 💻 Tech Stack
* **Language:** Python 3
* **Libraries:**
  * `NumPy` (Core matrix operations, forward/backward passes)
  * `Matplotlib` (Decision boundary visualization, loss curves)
  * `PIL` (Image data handling)

## 📁 Repository Structure

* **`Exercice_1.py`**: Binary classification. Contains the core MLP architecture and the adaptive learning rate logic (`training_opt`).
* **`Exercice_2.py`**: Multi-class classification. Extends the logic to $K \ge 3$ classes with advanced architectures to solve non-linear spatial data mapping.
* **`Exercice_3.py`**: Signal and Image processing. Contains `convolution1D` and `convolution2D` algorithms and applies various mathematical filters to images.

## ⚙️ How to Run

1. Clone the repository:
   ```bash
   git clone [https://github.com/your-username/neural-nets-from-scratch.git](https://github.com/your-username/neural-nets-from-scratch.git)
   cd neural-nets-from-scratch
