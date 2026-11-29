# Facial Expression Recognition with CNNs

A facial expression recognition project developed by two students using PyTorch and OpenCV. The goal was to train a CNN from scratch on FER2013 and use it to classify facial expressions in real time through a webcam.

Our model achieved **73% test accuracy** on a 5-class subset of FER2013.

## Dataset

We used FER2013, a dataset of 48×48 grayscale facial images. Although the original dataset contains seven expression classes, we decided to work with five:

- Angry
- Happy
- Sad
- Surprise
- Neutral

We excluded fear and disgust because of the difficulties associated with their representation and annotation in the dataset.

## Model architecture

We implemented a CNN consisting of four convolutional blocks followed by three fully connected layers.

Each convolutional block contains two convolutions with batch normalization and ReLU activations, followed by max pooling and dropout.

| Block | Filters | Dropout |
|-------|---------|---------|
| 1 | 64 | 0.25 |
| 2 | 128 | 0.25 |
| 3 | 256 | 0.35 |
| 4 | 512 | 0.40 |

The resulting 512×3×3 feature map is flattened and passed through the fully connected layers, with a dropout rate of 0.5.

![CNN Model Architecture](CNN%20Model%20Architecture.png)

We initially experimented with a smaller network containing two convolutional blocks before progressively increasing its depth. We also experimented with different dropout rates to reduce overfitting.

## Training

The model was trained from scratch using:

- **Framework:** PyTorch
- **Loss function:** Cross-Entropy
- **Optimizer:** Adam with weight decay
- **Data augmentation:** Random horizontal flips and small rotations
- **Normalization:** Dataset mean and standard deviation

We kept data augmentation relatively simple given the low resolution of the input images.

## Results

The model achieved **73% accuracy on the test set**.

During our experiments, we noticed that happy and surprised expressions were generally easier to recognize, while the model struggled more with distinguishing sadness from neutral expressions.

Angry expressions were also sometimes misclassified as sad.

## Real-time facial expression recognition

Once the model was trained, we integrated it into a real-time webcam application using OpenCV.

The pipeline is fairly simple:

1. Detect faces using Haar cascades.
2. Crop and preprocess each detected face.
3. Feed the image into the trained CNN.
4. Display the predicted expression and class probabilities on the video feed.

The application runs on CPU without requiring a GPU.

## Limitations and possible improvements

The model is sensitive to lighting conditions, head orientation and partial facial occlusion. The low resolution and annotation quality of FER2013 are also important limitations.

If we were to continue this project, some directions worth exploring would be:

- Using a more recent face detector, such as MTCNN or RetinaFace.
- Comparing our CNN with pretrained architectures.
- Experimenting with spatial attention mechanisms.
- Evaluating the model on other facial expression datasets.

## Running the project

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/i-chenene/Emotion-recognition/blob/main/emotion_rec.ipynb)

The notebook contains the training and inference pipeline. The first cell automatically downloads the dataset and trained model weights from Google Drive.

To run the project without retraining the model, execute cells **1, 2, 3, 6, 7, 9, 14 and 15**.

## References

- Zhang et al. (2016). [Joint Face Detection and Alignment Using Multitask Cascaded Convolutional Networks](https://arxiv.org/abs/1604.02878).
- [FER2013 dataset](https://www.kaggle.com/datasets/msambare/fer2013).
- Białek et al. (2023). [An Efficient Approach to Face Emotion Recognition with Convolutional Neural Networks](https://www.mdpi.com/2079-9292/12/12/2707).
