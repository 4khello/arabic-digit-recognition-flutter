# Arabic Handwritten Digit Recognition Flutter App

A mobile machine learning project that trains a CNN model to classify Arabic handwritten digits, exports it to TensorFlow Lite, and integrates it into a Flutter app for on-device prediction from camera or gallery images.

## Project Highlights

- Trained a Convolutional Neural Network on the Arabic Handwritten Digits Dataset / MADBase CSV files.
- Preprocessed 28×28 grayscale digit images and fixed dataset orientation using transpose after visual inspection.
- Used data augmentation, batch normalization, dropout, validation split, and EarlyStopping to reduce overfitting.
- Achieved **98.74% test accuracy** on the test set.
- Exported the trained model to TensorFlow Lite for mobile deployment.
- Built a Flutter app that loads the `.tflite` model, accepts images from camera or gallery, preprocesses the digit image, and displays predicted class probabilities.

## Demo Flow

1. Open the app.
2. Choose **Open Camera** or **Gallery**.
3. Select/take an image containing one handwritten Arabic digit.
4. The app preprocesses the image into a 28×28 model input.
5. The app displays the predicted digit, confidence score, and class probabilities.

## Model Summary

| Item | Value |
|---|---|
| Task | Arabic handwritten digit classification |
| Classes | 10 digits: 0–9 |
| Input shape | 28×28×1 grayscale image |
| Model type | CNN |
| Output | Softmax probabilities for 10 classes |
| Test accuracy | 98.74% |
| Mobile format | TensorFlow Lite `.tflite` |

## Tech Stack

### Machine Learning

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- OpenCV
- Matplotlib
- Scikit-learn
- Jupyter / Google Colab

### Mobile App

- Flutter
- Dart
- TensorFlow Lite Flutter
- image_picker
- image package

## Repository Structure

```text
arabic-digit-recognition-flutter/
│
├── lib/
│   └── main.dart
│
├── assets/
│   └── models/
│       └── arabic_digit_model.tflite
│
├── notebooks/
│   └── arabic_digit_model_training.ipynb
│
├── images/
│   └── notebook_output_1_sample_digits.png
│
├── screenshots/
│   └── .gitkeep
│
├── pubspec.yaml
├── analysis_options.yaml
├── requirements.txt
├── .gitignore
├── CV_SNIPPET.md
└── README.md
```

## Dataset

This project uses the Arabic Handwritten Digits Dataset / MADBase CSV files:

- `csvTrainImages 60k x 784.csv`
- `csvTrainLabel 60k x 1.csv`
- `csvTestImages 10k x 784.csv`
- `csvTestLabel 10k x 1.csv`

The dataset files are not included in this repository because they are large. To reproduce training, download the dataset and upload the ZIP file in Google Colab when running the notebook.

## Model Training

Open the notebook:

```text
notebooks/arabic_digit_model_training.ipynb
```

The notebook covers:

- Loading and extracting the dataset ZIP
- Reading train/test CSV files
- Normalizing image pixel values
- Reshaping images to 28×28×1
- Correcting orientation
- Training a CNN with augmentation and regularization
- Evaluating test accuracy
- Plotting results and confusion matrix
- Exporting the model to TensorFlow Lite

## Flutter Setup

Install dependencies:

```bash
flutter pub get
```

Run the app:

```bash
flutter run
```

The model is already registered in `pubspec.yaml`:

```yaml
flutter:
  assets:
    - assets/models/arabic_digit_model.tflite
```

## Important Note About Flutter Platform Folders

This repository contains the core Flutter source files and ML assets. If your local project does not already include the generated Flutter platform folders such as `android/`, `ios/`, `web/`, `windows/`, `macos/`, or `linux/`, run this command inside the project folder:

```bash
flutter create .
```

Then run:

```bash
flutter pub get
flutter run
```

## Future Improvements

- Add app screenshots and demo GIF to the README.
- Improve real-world image preprocessing for shadows and different writing colors.
- Add error messages in the UI when no digit is detected.
- Add model quantization to reduce app size.
- Add a canvas drawing mode so users can draw a digit directly in the app.
- Add unit tests for preprocessing steps.

## License

This project is for educational and portfolio purposes.
