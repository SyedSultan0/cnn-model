# ♻️ Waste Classifier

A deep learning image classifier that identifies waste/trash categories, built with [fastai](https://www.fast.ai/) and deployed as an interactive web app using [Streamlit](https://streamlit.io/).

🔗 **Live demo:** [https://wasteclassifier0.streamlit.app/](https://wasteclassifier0.streamlit.app/)

![Demo screenshot](assets/a.png)

---

## 📌 Overview

This project trains a convolutional neural network to classify images of waste into distinct categories (cardboard, glass, metal, paper, plastic, trash), using transfer learning via fastai's `vision_learner`. The trained model is exported and served through a lightweight Streamlit web interface where users can upload an image and get an instant prediction.

## 🗂️ Dataset

- **Source:** [TrashNet dataset on Kaggle](https://www.kaggle.com/datasets/feyzazkefe/trashnet)
- **Classes:** cardboard, glass, metal, paper, plastic, trash
- **Size:** ~2,500 images total

## 🧠 Model

- **Architecture:** `resnet18`
- **Framework:** fastai (built on PyTorch)
- **Training:** transfer learning with fine-tuning (`fine_tune()`)
- **Export format:** `.pkl` via `learn.export()`

### Training snippet

python
from fastai.vision.all import *

path = Path("trashnet_data")
dls = ImageDataLoaders.from_folder(
    path, valid_pct=0.2, seed=42, item_tfms=Resize(224)
)

learn = vision_learner(dls, resnet18, metrics=accuracy)
learn.fine_tune(10)

learn.export("waste_classifier18.pkl")


## 📊 Visualizing Model Performance

fastai's built-in interpretation tools were used to evaluate the model:

python
interp = ClassificationInterpretation.from_learner(learn)
interp.plot_confusion_matrix(figsize=(7,7))
interp.plot_top_losses(9, nrows=3)
interp.most_confused(min_val=2)
learn.recorder.plot_loss()
learn.show_results(max_n=9, figsize=(8,8))


### Sample Outputs

![Confusion Matrix](assets/confusion_matrix.png)

![Sample Predictions](assets/sample_predictions.png)

## 📈 Results

Trained for 10 epochs using fine-tuning; validation accuracy climbed steadily and the model showed no signs of overfitting.

| Metric | Value |
|---|---|
| Final Validation Accuracy | **90.89%** |
| Final Validation Loss | 0.3509 |
| Training epochs | 10 |
| Backbone | `resnet18` |

<details>
<summary>Full training log</summary>

| epoch | train_loss | valid_loss | accuracy | time |
|---|---|---|---|---|
| 0 | 0.757422 | 0.560991 | 0.833663 | 00:12 |
| 1 | 0.641660 | 0.456786 | 0.851485 | 00:12 |
| 2 | 0.504233 | 0.475110 | 0.851485 | 00:12 |
| 3 | 0.396041 | 0.437073 | 0.871287 | 00:12 |
| 4 | 0.299656 | 0.461066 | 0.881188 | 00:12 |
| 5 | 0.224125 | 0.403203 | 0.889109 | 00:12 |
| 6 | 0.169434 | 0.380131 | 0.904950 | 00:12 |
| 7 | 0.131749 | 0.369670 | 0.900990 | 00:12 |
| 8 | 0.098138 | 0.349394 | 0.904950 | 00:12 |
| 9 | 0.081478 | 0.350877 | 0.908911 | 00:12 |

</details>

## 🚀 Running Locally

bash
git clone https://github.com/SyedSultan0/cnn-model.git
cd cnn-model
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py


## 📦 Requirements
fastai
streamlit
torch
torchvision
pillow

## 🌐 Deployment

This app is deployed on [Streamlit Community Cloud](https://wasteclassifier0.streamlit.app/). Models exported on Windows and loaded on Linux (as Streamlit Cloud does) can hit a `WindowsPath`/`PosixPath` pickle error — this is handled at the top of `streamlit_app.py`:


import pathlib
import platform

if platform.system() != "Windows":
    pathlib.WindowsPath = pathlib.PosixPath


##  Acknowledgments

- [TrashNet dataset](https://www.kaggle.com/datasets/feyzazkefe/trashnet) creators
- [fast.ai](https://www.fast.ai/) for the deep learning library
- [Streamlit](https://streamlit.io/) for the deployment framework

## 📄 License

MIT
