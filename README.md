# Image Forgery Detection Using Deep Learning (LBPNet) - Web App

Detects fake face images. Local Binary Pattern (LBP) texture images are fed to a
CNN (LBPNet) that classifies a face as **real** or **forgery**.
Follows the project report: Python, OpenCV, HTML/CSS front end, MySQL database.

## Screenshots

![Classification result with heat map](docs/screenshot.png)

## Dataset

This project uses the **Real and Fake Face Detection** dataset from Kaggle
(2,041 face images: 960 fake, 1,081 real). The images are not included in this
repository because of their size, which is why the `dataset/real` and
`dataset/fake` folders are empty. To retrain the model, download the dataset
from Kaggle and place the images in those two folders.

## Pre-trained model

A model trained on Kaggle (`models/lbpnet.h5`) is included, so the app works
without retraining. Just run `pip install -r requirements.txt`, then
`python app.py`, and open http://127.0.0.1:5000

## Results

Test set: 409 images (70/10/20 train/validation/test split).

| Method | Test accuracy | Fake recall |
|---|---|---|
| LBP histogram + SVM | 65.5% | 57.3% |
| LBPNet CNN 48x48 | 57.7% | 45.8% |
| LBPNet CNN 96x96 | 58.9% | 39.1% |
| LBPNet CNN 128x128 | 57.7% | 12.0% |

The CNN on raw LBP codes is only a few points above always guessing "real" (53.1%).
With 409 test images, scores can move by about 5 points.

## Pages / modules (same as the report's four buttons)
| Report button | Web app |
|---|---|
| Generate Image Train & Test Model | Section 1: trains LBPNet, shows accuracy, precision, recall, F1 and confusion matrix |
| Upload Test Image | Section 2: drag & drop or choose an image |
| Classify Picture In Image | Automatic after upload: verdict, confidence and the LBP image |
| (added) History | Section 3: every classification stored in MySQL / SQLite, with CSV export |

## Interactive features
- **Probability bars:** animated real / fake confidence for each image
- **Compare slider:** drag between the grayscale face and its LBP texture image (what the CNN sees)
- **"Why this result?" heat map:** occlusion analysis; hides patches of the image one by one and shows which regions the decision depended on. Strength slider included
- **Webcam capture, paste (Ctrl+V), drag & drop, or choose files**
- **Batch mode:** drop up to 20 images, see a result grid and summary, click any image to inspect it
- **Live training charts:** accuracy and loss per epoch while the model trains
- **History** table with CSV export

## Setup
```bash
pip install -r requirements.txt
```
1. Put images in `dataset/real/` and `dataset/fake/`.
2. `python app.py`, open http://127.0.0.1:5000
3. Click **Generate Train & Test Model** (optional if you use the included model) (80/20 split, 10 epochs by default), then upload an image.
   Or train on Kaggle/Colab and copy `lbpnet.h5` (or `lbpnet.keras`) and `metrics.json` into `models/`.

## MySQL (optional)
Without settings the app uses a local SQLite file (`history.db`). For MySQL create a database and set:
```
CREATE DATABASE forgery_db;
set MYSQL_HOST=localhost
set MYSQL_USER=root
set MYSQL_PASSWORD=yourpassword
set MYSQL_DB=forgery_db
```
(use `export` instead of `set` on Linux/macOS). The table is created automatically.

## Files
```
app.py       Flask routes (train, status, classify, history)
lbp.py       LBP feature extraction + face crop (Haar cascade)
model.py     LBPNet CNN, training, metrics, prediction
db.py        MySQL / SQLite history
templates/ static/   front end
```

## How it works
1. Face is detected and cropped (falls back to the whole image), converted to grayscale, resized to 48x48.
2. Each pixel is compared with its 8 neighbours -> 8-bit LBP code -> LBP image.
3. The CNN (Conv-Pool-Conv-Pool-Dense-Softmax) classifies it: class 0 = fake, 1 = real.
4. Metrics treat "fake" as the positive class.

## Note
Accuracy depends entirely on your dataset. Keep the test split unseen during training and report the
metrics shown in Section 1 in your results chapter.