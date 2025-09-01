# PyTorch Flower Classifier

This project implements a flower image classifier using PyTorch and a pre-trained MobileNetV2 model for transfer learning. It classifies images into five categories: daisy, dandelion, rose, sunflower, and tulip.

## Dataset

The dataset consists of images of five different flower types. A subset of 100 images from each class is used for training and validation.

## Setup

1.  **Clone the repository (if applicable):**
    ```bash
    git clone <repository_url>
    cd flowers
    ```

2.  **Create a virtual environment (recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: `venv\Scripts\activate`
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## Usage

To run the flower classifier, execute the `flower_classifier.py` script:

```bash
python flower_classifier.py
```

The script will train the model and print the validation accuracy per epoch. After training, it will display a plot of sample predictions from the validation set.

## Dependencies

The required Python packages are listed in `requirements.txt`.
