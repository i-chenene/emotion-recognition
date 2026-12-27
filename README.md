# Facial Expression Recognition with CNNs

![A smiling face goes through a CNN. Four blocks shrink it to a 3 by 3 grid, and the happy face lights up among the five outputs.](facial-emotion-recognition.png)

*Our network, with its real dimensions. The face is a drawing, not a prediction.*

Can a CNN trained from scratch read an expression from a 48×48 face? Maxime Clere-Hamelin and I trained one on FER2013, then ran it live on a webcam. It reaches **73.2% accuracy** on the test set. Always answering "happy", the most frequent class, would give 29.4%.

## Data

[FER2013](https://www.kaggle.com/datasets/ananthu017/emotion-detection-fer) contains 48×48 grayscale faces labeled with seven expressions. We kept five of them: angry, happy, neutral, sad and surprised. We left out fear and disgust, which are poorly represented or inconsistently labeled. That leaves 24,176 images for training and 6,043 for testing.

## Architecture

The network has four convolutional blocks. Each one applies two 3×3 convolutions, with batch normalization and ReLU, then 2×2 max pooling and dropout.

| Block | Channels | Output | Receptive field | Dropout |
| :---: | ---: | ---: | ---: | ---: |
| 1 | 64 | 24×24 | 6×6 | 0.25 |
| 2 | 128 | 12×12 | 16×16 | 0.25 |
| 3 | 256 | 6×6 | 36×36 | 0.35 |
| 4 | 512 | 3×3 | 76×76 | 0.40 |

We started with two blocks and made the network deeper step by step. The receptive field shows why depth matters here. After two blocks, a unit sees a 16×16 patch, about the size of an eye. But an expression involves the eyes, the eyebrows and the mouth together. It takes the fourth block for every unit to see practically the whole face.

The 512×3×3 output is flattened and goes through three hidden layers of 1024, 512 and 128 units, with a dropout of 0.5 after the first two, then a layer with five outputs. The network has 10 million parameters, almost half of them in the first fully connected layer.

## Training

We trained it for 50 epochs with Adam (learning rate 0.001, weight decay 0.0001), a cross-entropy loss and batches of 16. The images are normalized with the mean and standard deviation of the training set. They are too small for heavy augmentation, so we only used random horizontal flips and contrast jitter.

At the last epoch, the loss is 0.68 on the training set (with dropout on) and 0.72 on the test set, so there is little overfitting.

## Results

The overall accuracy hides large differences between expressions.

| Expression | Test images | Recall |
| --- | ---: | ---: |
| Happy | 1,774 | 88.0% |
| Surprised | 831 | 79.9% |
| Neutral | 1,233 | 74.6% |
| Sad | 1,247 | 59.4% |
| Angry | 958 | 56.4% |
| Mean over the classes | 6,043 | 71.7% |

Class frequency only explains part of this. Happy is both the most frequent class and the best recognized, but surprised is the rarest and still comes second. What seems to matter more is how much an expression changes the face. A wide smile or an open mouth is still visible at 48×48. Sadness and anger rely on subtler cues: the network confuses sad and neutral faces, and takes some angry faces for sad ones.

## Live demo

On every frame, OpenCV detects faces with a Haar cascade. We keep the largest one, turn it into a normalized 48×48 grayscale crop and pass it to the network. The predicted class and its softmax probability are drawn above the face. It runs without a GPU.

The demo struggles with bad lighting, turned heads and partly hidden faces.

## Limits and next steps

- FER2013 is noisy and low resolution, which limits any model trained on it.
- We followed the test loss during training. We report the last epoch, not the best one, but a separate validation split would be cleaner.
- Next, we'd replace the Haar cascade with MTCNN or RetinaFace, compare our network with pretrained backbones, try spatial attention and evaluate on other datasets.

## Run it

You need PyTorch, torchvision and Matplotlib. Open [`emotion_rec.ipynb`](emotion_rec.ipynb) and run code cell 1 first. It installs OpenCV 4 and downloads FER2013 and our trained weights. Then run the cells you need. Only code cells are counted.

| Goal | Code cells |
| --- | --- |
| Try the webcam demo with our weights | 3, 7, 14, 15 |
| Train the network | 3, then 6 to 11 |
| Measure the recall of each class after training | 12, 13 |

The webcam demo has to run on your own computer. For training, you can also use Colab.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/i-chenene/emotion-recognition/blob/main/emotion_rec.ipynb)

## References

- Zhang et al. (2016). [Joint Face Detection and Alignment Using Multitask Cascaded Convolutional Networks](https://arxiv.org/abs/1604.02878).
- [FER2013 dataset](https://www.kaggle.com/datasets/ananthu017/emotion-detection-fer).
- Białek et al. (2023). [An Efficient Approach to Face Emotion Recognition with Convolutional Neural Networks](https://www.mdpi.com/2079-9292/12/12/2707).
