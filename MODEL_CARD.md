# Model Card: Arabic Digit CNN

## Model

Convolutional Neural Network trained with TensorFlow/Keras for Arabic handwritten digit classification.

## Intended Use

Educational/mobile demo for recognizing a single handwritten Arabic digit from an image.

## Input

- 28×28 grayscale image
- Pixel values normalized to 0–1
- Shape used by the Flutter app: `[1, 28, 28, 1]`

## Output

- 10 softmax probabilities
- Predicted class is the index with the highest probability

## Evaluation

- Test accuracy: 98.74%
- Dataset: Arabic Handwritten Digits Dataset / MADBase CSV files

## Limitations

- Works best with a single clear digit in the image.
- Real-world camera images may be affected by shadows, background noise, crop quality, and writing color.
- The included app uses local preprocessing, so predictions depend heavily on image quality.
