# CNN vs SNN for Handwritten Digit Classification

A simple deep learning project comparing a traditional Convolutional Neural Network (CNN) with a Spiking Neural Network (SNN) on the MNIST handwritten digit dataset using PyTorch and snnTorch.

---

# Project Overview

This project explores the differences between:

- **CNNs (Convolutional Neural Networks)**  
  Standard deep learning models using continuous activations.

- **SNNs (Spiking Neural Networks)**  
  Neuromorphic-inspired models that process information through spikes over time.

The goal is to compare their:
- Classification accuracy
- Training behavior
- Computational characteristics

---

# Technologies Used

- Python
- PyTorch
- torchvision
- snnTorch
- matplotlib
- tqdm

---

# Dataset

The project uses the MNIST handwritten digit dataset.

Dataset details:
- 60,000 training images
- 10,000 test images
- 28×28 grayscale images
- 10 digit classes (0–9)

---

# Project Structure

```text
cnn-vs-snn-mnist/
│
├── data/
├── models/
│   ├── cnn.py
│   └── snn.py
│
├── train_cnn.py
├── train_snn.py
├── predict_and_plot.py
├── predict_snn.py
│
├── cnn_model.pth
├── snn_model.pth
│
├── cnn_predictions.png
├── snn_predictions.png
│
├── requirements.txt
└── README.md
```

---

# CNN Architecture

The CNN consists of:
- 2 convolutional layers
- ReLU activations
- Max pooling
- Fully connected layers

CNNs process continuous numerical activations and are highly effective for image classification tasks.

---

# SNN Architecture

The SNN consists of:
- Fully connected layers
- Leaky Integrate-and-Fire (LIF) neurons
- Temporal spike-based processing

The network processes information across multiple time steps using spikes instead of continuous activations.

---

# Results

| Model | Accuracy |
|---|---|
| CNN | 99.25% |
| SNN | 97.29% |

---

# Key Observations

- CNN achieved higher accuracy and faster convergence.
- SNN required temporal spike processing across time steps.
- SNNs are inspired by biological neural systems and neuromorphic computing.

---

# Sample Predictions

## CNN Predictions

![alt text](cnn_predictions.png)

## SNN Predictions

![alt text](snn_predictions.png)

---

# Installation

Clone the repository:

```bash
git clone https://github.com/sh051/CNNvsSNN.git
cd CNNvsSNN
```

Create virtual environment:

## Windows

```bash
python -m venv venv
venv\Scripts\activate
```

## Linux/Mac

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# Training

## Train CNN

```bash
python train_cnn.py
```

## Train SNN

```bash
python train_snn.py
```

---

# Generate Predictions

## CNN Predictions

```bash
python predict_and_plot_cnn.py
```

## SNN Predictions

```bash
python predict_and_plot_snn.py
```

---

# References

- PyTorch: https://pytorch.org/
- snnTorch: https://snntorch.readthedocs.io/
- MNIST Dataset: http://yann.lecun.com/exdb/mnist/

---
