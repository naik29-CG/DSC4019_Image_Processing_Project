# DSC4019 – AI-Based Intelligent Image Processing and Analysis System

## Dataset
The supplied `data/mnist_dataset.zip` contains the MNIST handwritten digit dataset in IDX format:
- 60,000 training images and labels
- 10,000 test images and labels
- 28 × 28 grayscale images
- Ten classes (digits 0–9)

The app reads the IDX files directly from the ZIP. Do not extract or rename them.

## Features mapped to the Excel workflow
1. Image acquisition and validation
2. Grayscale conversion, histogram equalization, CLAHE, denoising and sharpening
3. 2D FFT frequency spectrum
4. Otsu thresholding, Canny edges and morphology
5. Histogram, HOG and Hu-moment feature demonstrations
6. HOG + Linear SVM handwritten-digit classifier
7. Streamlit dashboard and PNG/CSV export
8. Held-out test accuracy, precision, recall, F1 and confusion matrix

## Run on Windows (VS Code / PowerShell)
1. Extract the project ZIP to a simple folder, for example `C:\DSC4019_Image_Processing_Project`.
2. Open that folder in VS Code: **File → Open Folder**.
3. Open **Terminal → New Terminal** and run these commands one at a time:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run app.py
```

If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```
Then continue with installation and run commands.

If `py -3.11` is not available, install Python 3.11 (64-bit) and select it in VS Code. Avoid running Python commands from inside the Python `>>>` prompt.

## Run on macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run app.py
```

## Deployment (Streamlit Community Cloud)
1. Create a GitHub repository and upload `app.py`, `requirements.txt`, and the `data/mnist_dataset.zip` file.
2. In Streamlit Community Cloud, create an app from that repository.
3. Set the main file path to `app.py`, then deploy.
4. Keep the dataset archive in `data/mnist_dataset.zip` with the same spelling and path.

If GitHub rejects the dataset file due to size, use Git LFS or deploy on a host that supports the archive size. Never commit the virtual environment.

## Notes
- First classifier/evaluation run trains and caches the model. It may take a few minutes.
- Model training uses a deterministic subset of up to 12,000 training examples; evaluation uses the full 10,000-image test set.
- Report the measured accuracy shown by the running app. Do not claim 100% accuracy.
- This is an educational MNIST digit-recognition system, not a general-purpose medical or object-recognition system.
