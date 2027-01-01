# Cauliflower and Onion Classifier

We have built a convolutional neural network (CNN) that classifies an image as **cauliflower**, **onion** or **unknown**. It works on uploaded images through a web app, or live through a camera.

Built for **ET0732: Machine Learning & Artificial Intelligence**, AY2022/2023 Semester 2, Singapore Polytechnic

## Features

- Three classes, with "unknown" for anything that is not a cauliflower or onion
- Web app that classifies one or more uploaded images and shows the probability of each class
- Live camera detection with the predicted class shown on the video
- Juypter Notebook covering data preparation, training and evaluation

## Demo

### Live Camera


| Onion | Cauliflower | Unknown |
|:---:|:---:|:---:|
| ![Live detection of onions](images/demo-onion.gif) | ![Live detection of cauliflowers](images/demo-cauliflower.gif) | ![Live detection of other objects](images/demo-unknown.gif) |


### Web App

| Onion | Cauliflower | Unknown |
|:---:|:---:|:---:|
| ![Web app predicting onion](images/website-onion.png) | ![Web app predicting cauliflower](images/website-cauliflower.png) | ![Web app predicting unknown](images/website-unknown.png) |

## Dataset

Download: [dataset.zip](https://github.com/weiliang8/ET0732_Computer_Vision/releases/tag/model_and_dataset)

The dataset has 10,406 images, split about 80/10/10. We took most of the pictures ourselves and some from internet, with different angles, backgrounds, lighting, types and cutting

| Class | Train | Validation | Test |
|---|---|---|---|
| Cauliflower | 2,320 | 351 | 350 |
| Onion | 3,019 | 441 | 447 |
| Unknown | 2,667 | 407 | 404 |
| **Total** | **8,006** | **1,199** | **1,201** |

Another 42 images in `online_img_test` are used to try the model on new pictures.

## Trained model

Download: [Model35_best_model_Cauliflower_Onion.h5](https://github.com/weiliang8/ET0732_Computer_Vision/releases/tag/model_and_dataset)

| Dataset | Accuracy | Loss |
|---|---|---|
| Validation | 97.6% | 0.124 |
| Test | 98.7% | 0.088 |

![Training and validation accuracy and loss for each epoch](images/learning-curve.png)


## Model

Input images are resized to 128 x 128 RGB and scaled from 0-255 to 0-1 for training

| Layer | Details |
|---|---|
| Conv2D + max pooling | 32 filters, 3x3, ReLU |
| Conv2D + max pooling | 64 filters, 3x3, ReLU |
| Conv2D + max pooling | 128 filters, 3x3, ReLU |
| Dropout | 0.4 |
| Dense | 128 units, ReLU, L2 (1e-4) |
| Dropout | 0.4 |
| Dense (output) | 3 units, softmax, L2 (1e-4) |

We arrived at this final model after several rounds of hyperparameter tuning.

- **Convolutional layers:** three layers with an increasing number of filters (32, 64, 128) extract features from the image. Each is followed by a max pooling layer, which reduces the size of the feature maps.
- **Dense layers:** the output of the convolutional layers is flattened and passed to the dense layers. The last one uses softmax because this is a multiclass problem, giving a probability for each of the 3 classes.
- **Reducing overfitting:** dropout is applied before each dense layer, and both dense layers use L2 regularization. Training images are also augmented with random rotation, shift, shear, zoom and flips.
- **Training:** the model uses the Adam optimizer with a learning rate of 1e-4, categorical cross-entropy loss and a batch size of 32.
- **Tuning:** grid search over dropout, learning rate and batch size.
- **Early stopping:** training stops when validation loss has not improved for 2 epochs, and the model with the lowest validation loss is saved.

## Repository Structure

```
MLAI_Project_Final.ipynb     Data preparation, training and evaluation
website_detect.py            Streamlit web app
detect.py                    Live camera detection
dataset/                     Not in the repo, download separately
  train/                     Training images
  val/                       Validation images
  test/                      Test images
  online_img_test/           Extra images from the internet
images/                      README images
```


## Getting Started

### 1. Install

Use Python 3.9, which the project was built with.

```
pip install "tensorflow<2.16" "pillow<10" "scikit-learn<1.6" scikeras streamlit split-folders opencv-python matplotlib notebook
```

The version limits matter: the code uses Keras and Pillow features that newer versions removed.

### 2. Get the Model

Download the trained model from the [Releases page](https://github.com/weiliang8/ET0732_Computer_Vision/releases/tag/model_and_dataset) and put it in the project folder.

To train your own instead:

1. Download `dataset.zip` from the same page and extract it into the project folder, so that the images are in `dataset/train`, `dataset/val` and `dataset/test`.
2. Open `MLAI_Project_Final.ipynb` in Jupyter from the project folder.
3. Run the cells in order. You can skip the grid search cell, which is slow and not needed to train the final model.
4. Training saves the model as `Model<Model_Number>_best_model_Cauliflower_Onion.h5`. The evaluation cell loads `Model35_best_model_Cauliflower_Onion.h5`, so change that name to match.

### 3. Run the Web App

1. In `website_detect.py`, change the path in `load_model(...)` to your model file
2. Start the app:

   ```
   streamlit run website_detect.py
   ```

3. Upload one or more JPG or PNG images

### 4. Run the Live Camera

1. In `detect.py`, change the path in `load_model(...)` to your model file.
2. Set the camera in `cv2.VideoCapture(1)`: `0` for a built-in webcam, `1` for an external camera, or a web address for a phone camera.
3. Run `python detect.py`. Press `q` in the video window to quit.

## Contribution

This was a team project of 2. I worked together with my teammate on the dataset and the model:

- Built the dataset by taking photos of cauliflowers, onions and other objects for the "unknown" class
- Built and trained the CNN model to classify images into the three classes
- Tuned dropout, learning rate and batch size using grid search and further manual testing
