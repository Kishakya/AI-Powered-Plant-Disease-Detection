# Plant Disease Detection System

Computer vision based plant disease detection project for an AI/ML module. The model is trained with TensorFlow/Keras using MobileNetV2 transfer learning and exposed through a Streamlit upload interface.

## Supported Classes

- Pepper Bell - Bacterial Spot
- Pepper Bell - Healthy
- Potato - Early Blight
- Potato - Healthy
- Tomato Early Blight
- Tomato Healthy

## Project Structure

```text
.
├── app.py
├── app/
│   ├── __init__.py
│   └── plant_disease_predictor.py
├── models/
│   └── .gitkeep
├── Model_Training_Pipeline.ipynb
├── Preprocessing_Final_project_pipeline.ipynb
├── requirements.txt
└── README.md
```

## Setup

1. Create and activate a virtual environment.

```bash
python -m venv .venv
.venv\Scripts\activate
```

2. Install dependencies.

```bash
pip install -r requirements.txt
```

3. Add your trained model file to the `models/` folder.

Recommended filenames:

```text
models/modelD_best.h5
models/modelB_best.h5
models/plant_disease_model.keras
```

The app automatically loads the first `.keras` or `.h5` file it finds in `models/`.

## Run The App

```bash
streamlit run app.py
```

Then open the local Streamlit URL shown in the terminal.

## Model Notes

The training notebook uses:

- MobileNetV2 pretrained on ImageNet
- Input size: `224 x 224 x 3`
- Keras preprocessing inside the model: `Rescaling(1./127.5, offset=-1)`
- Softmax output for six classes

Because the model already includes resizing and rescaling layers, the interface only converts uploaded images to RGB, resizes them to `224 x 224`, and sends them to the Keras model.

## GitHub Note

Trained model files are ignored by default because they are often too large for normal GitHub commits. Upload the model as a GitHub Release asset or use Git LFS if you want it versioned with the repository.
