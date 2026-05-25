# Deep Learning Algorithms with PyTorch

A collection of clean, beginner-friendly deep learning implementations using PyTorch.

---

## Algorithm Covered

| # | Algorithm | Dataset | File |
|---|-----------|---------|------|
| 1 | CNN (Convolutional Neural Network) | MNIST | `cnn_mnist.py` |

---

## Installation

Install the required libraries:

```bash
pip install torch torchvision
```

---

## Run the CNN Model

```bash
python cnn_mnist.py
```

Expected Result:

- ~99% accuracy on the MNIST test dataset after 5 epochs.

---

## What is a CNN?

A CNN (Convolutional Neural Network) is a deep learning model designed mainly for image processing and computer vision tasks.

### CNN Architecture Flow

```text
Input Image (28×28)
      ↓
Conv Layer 1 → learns edges & basic patterns
      ↓
ReLU + MaxPooling
      ↓
Conv Layer 2 → learns shapes & advanced features
      ↓
Flatten
      ↓
Fully Connected Layer
      ↓
Output Classes (0–9)
```

---

## Features

- Clean and simple PyTorch implementation
- Beginner-friendly code structure
- Well-commented source code
- Automatic dataset download
- GPU support using CUDA (if available)

---

## Project Structure

```text
cnn/
├── README.md
├── cnn_mnist.py
└── data/
```

---

## Technologies Used

- Python
- PyTorch
- Torchvision

---

## Future Improvements

- Save and load trained models
- Add prediction visualization
- Support custom datasets
- Add more CNN architectures

---

## License

This project is open-source and free to use for educational purposes.