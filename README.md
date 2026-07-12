# Face Recognition Project

This project implements a simple face recognition pipeline using PyTorch, OpenCV, and a ResNet-18 model. It includes:

- Training a classifier on face images stored in folder-based class directories
- Saving the trained model weights
- Running real-time recognition from a webcam

## Project Structure

- `training.py` - trains the model on the dataset and saves the best weights
- `real.py` - loads the saved model and performs live face recognition from the webcam
- `dataset/` - expected local folder for your own training and testing images
- `saved_models/` - contains the trained model file
- `requirements.txt` - Python dependencies

## Requirements

Install the required packages:

```bash
pip install -r requirements.txt
```

## Dataset Organization

The dataset folder is not included in this repository because it contains private family face images. You should create your own local dataset folder before training.

Place images inside folders named after the person or class under:

- `dataset/train/<person_name>/`
- `dataset/test/<person_name>/`

Each folder should contain face images for that class.

## Training the Model

Run:

```bash
python training.py
```

This will:

1. Load the training and test datasets
2. Train a ResNet-18 model with image augmentation
3. Evaluate accuracy on the test set
4. Save the best model to `saved_models/resnet_face.pth`

## Running Real-Time Recognition

After training, run:

```bash
python real.py
```

This opens your webcam and detects faces, then predicts the identity for each detected face.

Press `q` to quit the webcam window.

## Notes

- The dataset folder is intentionally not uploaded to the repository.
- The model expects face images sized to 224x224 pixels.
- A webcam is required for the live recognition script.
- The current setup uses OpenCV Haar cascades for face detection.

## Example Workflow

```bash
pip install -r requirements.txt
python training.py
python real.py
```
