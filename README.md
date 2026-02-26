# OCR Insurance Document Classification Model

This project implements an Optical Character Recognition (OCR) and document classification model using PyTorch. The model combines image features extracted via a Convolutional Neural Network (CNN) with a categorical feature (document type) to predict the label of synthetic document images.

## Project Structure

- `OCRModel.ipynb`: A Jupyter Notebook containing the definition of the PyTorch model (`OCRModel`), data loading, visualization, and the training loop for the neural network.
- `project_utils.py`: Contains the `ProjectDataset` class which is crucial for data generation and loading.
- `ocr_insurance_dataset.pkl`: A serialized pickle file containing the pre-generated dataset instances.

## What is `project_utils.py` and why do we need it?

The `project_utils.py` file is essential to run this project perfectly. It defines the `ProjectDataset` class (inheriting from `torch.utils.data.Dataset`), which handles:

1. **Synthetic Data Generation**: It dynamically generates synthetic data for training. It creates random alphanumeric strings and renders them into 64x64 pixel images using PIL (Python Imaging Library).
2. **Feature Engineering**: It converts the document type (e.g., 'home', 'life', 'auto', 'health', 'other') into a one-hot encoded tensor.
3. **Data Pipeline**: It provides the standard `__len__` and `__getitem__` methods required by PyTorch's `DataLoader`. 

**Why we need it:** 
Without `project_utils.py`, the `OCRModel.ipynb` notebook would not be able to load the training data. The notebook directly imports the `ProjectDataset` class from this script to parse the `ocr_insurance_dataset.pkl` file and feed the images and document type vectors into the PyTorch training loop in batches.

## How to Run

1. Ensure you have the necessary dependencies installed (`torch`, `torchvision`, `matplotlib`, `numpy`, `Pillow`).
2. Open `OCRModel.ipynb` in Jupyter Notebook or JupyterLab.
3. Run the cells sequentially to visualize the dataset, initialize the OCR model, and watch the training loss decrease over the epochs.
