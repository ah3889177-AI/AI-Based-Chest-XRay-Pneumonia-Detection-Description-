# AI-Based Chest X-Ray Analysis and Pneumonia Detection Using Deep Learning and Explainable AI

An educational deep-learning project that classifies chest X-ray images into **NORMAL** and **PNEUMONIA** categories using a Convolutional Neural Network (CNN). The project also demonstrates **Grad-CAM** to visualize image regions that influence the model's output and provides an interactive **Gradio** interface.

> **Important:** This is an educational/research prototype, not a medical diagnostic system. It must not be used to diagnose, treat, or make healthcare decisions. Model outputs and Grad-CAM visualizations require expert interpretation.

## Project Features

- Binary chest X-ray classification: `NORMAL` or `PNEUMONIA`
- Image resizing to 224 × 224 pixels
- CNN built with TensorFlow/Keras
- Training callbacks: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, and CSVLogger
- Evaluation using accuracy, precision, recall, AUC, confusion matrix, and classification report
- Validation-based decision-threshold selection
- Grad-CAM heatmap and overlay visualization
- Interactive Gradio application

## Repository Structure

```text
AI-Based-Chest-XRay-Pneumonia-Detection/
├── Chest_XRay_Pneumonia_Detection.ipynb
├── README.md
├── requirements.txt
├── .gitignore
└── LICENSE
```

The trained model, downloaded dataset, and generated result files are not bundled in this repository. They are created locally when the notebook is run.

## Dataset

This project uses the publicly available **Chest X-Ray Images (Pneumonia)** dataset by Paul Mooney:

- Kaggle: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
- Dataset labels used here: `NORMAL` and `PNEUMONIA`

The notebook downloads the dataset through the Kaggle API. You must have permission to access the dataset and comply with its terms.

### Kaggle setup

1. Sign in to Kaggle and create an API token from your Kaggle account settings.
2. In Google Colab, run the notebook's Kaggle upload/configuration cell.
3. Upload your Kaggle API token file when prompted.
4. Never commit the token file, API credentials, or any secret to GitHub.

## Run in Google Colab

1. Open the notebook in Google Colab.
2. Run the setup and Kaggle authentication cells.
3. Download and extract the dataset using the notebook.
4. Run the preprocessing, model-building, training, evaluation, and Grad-CAM sections.
5. Run the Gradio cells to create and launch the interface.

[Open this notebook in Google Colab](https://colab.research.google.com/)

## Model and Evaluation

The notebook defines a CNN with 456,385 parameters and uses:

- Input image size: 224 × 224 × 3
- Optimizer: Adam
- Learning rate: 0.0001
- Loss: Binary cross-entropy
- Metrics: Accuracy, Precision, Recall, and AUC

The notebook's recorded evaluation output reports:

| Evaluation | Recorded result |
|---|---:|
| Baseline test accuracy (threshold 0.5) | 73.08% |
| Validation-selected threshold | 0.5559 |
| Test accuracy at selected threshold | 73.88% |
| Test confusion matrix at selected threshold | `[[75, 159], [4, 386]]` |

These are results from the recorded notebook execution, not a guarantee of performance on other data. The test results show a substantial difference in class-wise behavior; in particular, NORMAL-class recall is limited. Accuracy alone should not be treated as evidence of clinical reliability.

## Explainable AI — Grad-CAM

Grad-CAM generates a heatmap and an overlay to illustrate image regions that contributed to a model prediction. These visualizations are exploratory explanations, not proof that the model has identified disease-specific findings or clinically meaningful regions.

## Gradio Interface

The notebook builds a Gradio interface where a user can upload an X-ray image and view:

- Predicted class
- Model confidence
- Original X-ray
- Grad-CAM heatmap
- Grad-CAM overlay

The interface includes an educational-use disclaimer. Do not upload identifiable or private medical images to a publicly shared demo.

## Requirements

See [`requirements.txt`](requirements.txt). The notebook is designed for Google Colab; package versions available in Colab may differ over time.

## Limitations

- Binary classification only; the dataset used here does not support bacterial-versus-viral subtype classification.
- Results depend on the dataset, preprocessing, split, and runtime.
- The recorded test evaluation has limited NORMAL-class recall.
- Grad-CAM is an approximate visualization and can be misleading.
- This project has not been clinically validated and is not intended for real-world diagnosis.

## Future Improvements

- Evaluate on larger, independent, and more diverse datasets.
- Improve class-wise performance and assess calibration.
- Add external validation and robust error analysis.
- Explore transfer learning and additional explainability methods.
- Improve reproducibility with versioned environments and saved experiment metadata.

## Author

Add your name and profile links here before publishing.

## License

This project is provided for educational and research purposes. See the `LICENSE` file.
