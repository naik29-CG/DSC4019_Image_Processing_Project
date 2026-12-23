import io, os, zipfile, struct, hashlib, warnings
from functools import lru_cache
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image, ImageOps, ImageEnhance, ImageFilter
import cv2
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from skimage.feature import hog, graycomatrix, graycoprops

st.set_page_config(page_title="Intelligent Image Processing System", page_icon="🖼️", layout="wide")
st.title("🖼️ AI-Based Intelligent Image Processing and Analysis System")
st.caption("DSC4019 • Digital Image Processing Mini Project • MNIST handwritten-digit demonstration")

DATA_ZIP = os.path.join(os.path.dirname(__file__), "data", "mnist_dataset.zip")
MODEL_LIMIT = 12000

def read_idx_images(blob):
    if len(blob) < 16:
        raise ValueError("Invalid MNIST image file: header is incomplete.")
    magic, count, rows, cols = struct.unpack(">IIII", blob[:16])
    if magic != 2051 or rows <= 0 or cols <= 0:
        raise ValueError("Invalid MNIST image IDX header.")
    arr = np.frombuffer(blob, dtype=np.uint8, offset=16)
    expected = count * rows * cols
    if arr.size != expected:
        raise ValueError(f"MNIST image data size mismatch: expected {expected}, found {arr.size}.")
    return arr.reshape(count, rows, cols).copy()

def read_idx_labels(blob):
    if len(blob) < 8:
        raise ValueError("Invalid MNIST label file: header is incomplete.")
    magic, count = struct.unpack(">II", blob[:8])
    if magic != 2049:
        raise ValueError("Invalid MNIST label IDX header.")
    arr = np.frombuffer(blob, dtype=np.uint8, offset=8)
    if arr.size != count:
        raise ValueError("MNIST label count does not match its header.")
    return arr.copy()

@st.cache_data(show_spinner=False)
def load_mnist(zip_path, file_size, modified):
    if not os.path.exists(zip_path):
        raise FileNotFoundError("Dataset archive is missing. Keep data/mnist_dataset.zip in the project folder.")
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        def find(suffix):
            matches = [n for n in names if n.endswith(suffix)]
            if not matches:
                raise FileNotFoundError(f"Could not find {suffix} inside the dataset ZIP.")
            # Prefer the shortest path (the archive contains duplicate copies).
            return min(matches, key=len)
        x_train = read_idx_images(z.read(find("train-images.idx3-ubyte")))
        y_train = read_idx_labels(z.read(find("train-labels.idx1-ubyte")))
        x_test = read_idx_images(z.read(find("t10k-images.idx3-ubyte")))
        y_test = read_idx_labels(z.read(find("t10k-labels.idx1-ubyte")))
    if len(x_train) != len(y_train) or len(x_test) != len(y_test):
        raise ValueError("Image and label counts do not match.")
    return x_train, y_train, x_test, y_test

def to_gray(image):
    arr = np.asarray(image)
    if arr.ndim == 2:
        gray = arr
    elif arr.ndim == 3:
        if arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    else:
        raise ValueError("Unsupported image dimensions.")
    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return gray

def process_image(gray, mode, strength):
    if mode == "Original":
        return gray
    if mode == "Histogram equalization":
        return cv2.equalizeHist(gray)
    if mode == "CLAHE contrast":
        return cv2.createCLAHE(clipLimit=float(strength), tileGridSize=(8,8)).apply(gray)
    if mode == "Gaussian denoising":
        return cv2.GaussianBlur(gray, (5,5), 0)
    if mode == "Median denoising":
        return cv2.medianBlur(gray, 3)
    if mode == "Sharpening":
        blur = cv2.GaussianBlur(gray, (0,0), 2)
        return cv2.addWeighted(gray, 1.7, blur, -0.7, 0)
    return gray

def extract_features(gray):
    resized = cv2.resize(gray, (28,28), interpolation=cv2.INTER_AREA)
    hog_vec = hog(resized, orientations=9, pixels_per_cell=(7,7),
                  cells_per_block=(2,2), block_norm="L2-Hys", feature_vector=True)
    hist = cv2.calcHist([gray], [0], None, [16], [0,256]).flatten()
    hist = hist / max(hist.sum(), 1)
    moments = cv2.moments(gray)
    hu = cv2.HuMoments(moments).flatten()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
    return hog_vec, hist, hu

@st.cache_resource(show_spinner="Training the digit classifier on the supplied MNIST training set…")
def train_model(zip_path, file_size, modified):
    xtr, ytr, xte, yte = load_mnist(zip_path, file_size, modified)
    # Deterministic stratified-like selection: take an equal cap from each class.
    rng = np.random.default_rng(42)
    chosen = []
    per_class = max(1, MODEL_LIMIT // 10)
    for cls in range(10):
        ids = np.flatnonzero(ytr == cls)
        chosen.extend(rng.choice(ids, min(per_class, len(ids)), replace=False).tolist())
    chosen = np.array(sorted(chosen))
    def batch_hog(images):
        out = []
        for im in images:
            out.append(hog(im, orientations=9, pixels_per_cell=(7,7),
                           cells_per_block=(2,2), block_norm="L2-Hys", feature_vector=True))
        return np.asarray(out, dtype=np.float32)
    train_features = batch_hog(xtr[chosen])
    test_features = batch_hog(xte)
    model = make_pipeline(StandardScaler(), LinearSVC(C=2.0, dual="auto", random_state=42, max_iter=6000))
    model.fit(train_features, ytr[chosen])
    pred = model.predict(test_features)
    return model, accuracy_score(yte, pred), yte, pred, len(chosen)

def fig_to_placeholder(fig):
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with st.sidebar:
    st.header("Navigation")
    page = st.radio("Open module", ["Dashboard", "Image Processing Lab", "MNIST Classifier", "Evaluation & Metrics", "About & Workflow"])
    st.divider()
    st.caption("Dataset: MNIST • 60,000 training + 10,000 test images")
    st.caption("Model: HOG features + Linear SVM")

try:
    x_train, y_train, x_test, y_test = load_mnist(DATA_ZIP, os.path.getsize(DATA_ZIP), os.path.getmtime(DATA_ZIP))
    data_ok = True
except Exception as e:
    data_ok = False
    data_error = str(e)

if not data_ok:
    st.error("Dataset could not be loaded.")
    st.code(data_error)
    st.info("Check that data/mnist_dataset.zip exists and is the supplied MNIST archive.")
    st.stop()

if page == "Dashboard":
    st.subheader("Project dashboard")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Training images", f"{len(x_train):,}")
    c2.metric("Test images", f"{len(x_test):,}")
    c3.metric("Image dimensions", f"{x_train.shape[1]} × {x_train.shape[2]}")
    c4.metric("Digit classes", "10 (0–9)")
    left,right = st.columns([1.2,1])
    with left:
        st.markdown("**Sample MNIST images**")
        fig, axes = plt.subplots(2,5,figsize=(10,4))
        for i,ax in enumerate(axes.flat):
            ax.imshow(x_train[i], cmap="gray")
            ax.set_title(f"Label: {y_train[i]}")
            ax.axis("off")
        fig.tight_layout()
        fig_to_placeholder(fig)
    with right:
        st.markdown("**Training class distribution**")
        counts = pd.Series(y_train).value_counts().sort_index()
        fig,ax=plt.subplots(figsize=(7,4))
        ax.bar(counts.index.astype(str),counts.values)
        ax.set_xlabel("Digit"); ax.set_ylabel("Number of images")
        ax.set_title("MNIST training labels")
        fig_to_placeholder(fig)
        st.info("Use the Image Processing Lab to enhance and analyse any image, or open MNIST Classifier to predict a handwritten digit.")

elif page == "Image Processing Lab":
    st.subheader("Image acquisition, enhancement and analysis")
    upload = st.file_uploader("Upload an image", type=["png","jpg","jpeg","bmp","tif","tiff"])
    sample_idx = st.slider("Or select a supplied MNIST sample", 0, min(999, len(x_test)-1), 0)
    if upload is not None:
        try:
            pil = Image.open(upload).convert("RGB")
            source = np.asarray(pil)
            st.caption(f"Uploaded image: {pil.width} × {pil.height} pixels")
        except Exception as e:
            st.error(f"Could not read the uploaded image: {e}")
            st.stop()
    else:
        source = x_test[sample_idx]
        st.caption(f"MNIST test sample #{sample_idx} • true label: {int(y_test[sample_idx])}")
    try:
        gray = to_gray(source)
    except Exception as e:
        st.error(str(e)); st.stop()
    mode = st.selectbox("Enhancement operation", ["Original","Histogram equalization","CLAHE contrast","Gaussian denoising","Median denoising","Sharpening"])
    strength = st.slider("CLAHE clip limit", 1.0, 5.0, 2.0, 0.5)
    processed = process_image(gray, mode, strength)
    a,b = st.columns(2)
    with a:
        st.markdown("**Input image**"); st.image(source, clamp=True, use_container_width=True)
    with b:
        st.markdown(f"**Processed image — {mode}**"); st.image(processed, clamp=True, use_container_width=True)
    st.divider()
    t1,t2,t3,t4 = st.tabs(["Histogram","Frequency (FFT)","Segmentation & edges","Feature extraction"])
    with t1:
        fig,ax=plt.subplots(figsize=(9,3))
        ax.hist(gray.ravel(), bins=256, range=(0,256), alpha=.55, label="Input")
        ax.hist(processed.ravel(), bins=256, range=(0,256), alpha=.55, label="Processed")
        ax.set_xlabel("Pixel intensity"); ax.set_ylabel("Frequency"); ax.legend()
        fig_to_placeholder(fig)
        st.write({"Input mean": round(float(gray.mean()),2), "Processed mean": round(float(processed.mean()),2),
                  "Input standard deviation": round(float(gray.std()),2), "Processed standard deviation": round(float(processed.std()),2)})
    with t2:
        spectrum = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(processed))))
        fig,ax=plt.subplots(figsize=(6,4)); ax.imshow(spectrum,cmap="magma"); ax.set_title("Log magnitude of centred 2D FFT"); ax.axis("off")
        fig_to_placeholder(fig)
        st.caption("The centred Fourier magnitude shows the image's spatial-frequency content.")
    with t3:
        threshold, binary = cv2.threshold(processed, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        edges = cv2.Canny(processed, 50, 150)
        kernel=np.ones((3,3),np.uint8)
        morph=cv2.morphologyEx(binary,cv2.MORPH_OPEN,kernel)
        q1,q2,q3=st.columns(3)
        q1.image(binary,caption=f"Otsu threshold ({threshold:.0f})",clamp=True,use_container_width=True)
        q2.image(edges,caption="Canny edges",clamp=True,use_container_width=True)
        q3.image(morph,caption="Morphological opening",clamp=True,use_container_width=True)
    with t4:
        hfeat,hist,hu=extract_features(processed)
        st.write("**HOG descriptor**")
        st.write(f"Length: {len(hfeat)} values")
        st.write("**Intensity histogram (16 bins)**")
        st.bar_chart(pd.DataFrame({"Normalized frequency":hist}))
        st.write("**Hu shape moments**")
        st.dataframe(pd.DataFrame({"Hu moment":range(1,8),"Value":hu}),use_container_width=True)
    buf=io.BytesIO(); Image.fromarray(processed).save(buf,format="PNG")
    st.download_button("Download processed image (PNG)",data=buf.getvalue(),file_name="processed_image.png",mime="image/png")

elif page == "MNIST Classifier":
    st.subheader("Intelligent handwritten-digit classification")
    st.write("Upload a handwritten digit image or classify one of the MNIST test samples.")
    upload=st.file_uploader("Upload digit image",type=["png","jpg","jpeg","bmp"],key="classifier_upload")
    sample=st.slider("MNIST test sample index",0,min(999,len(x_test)-1),12)
    if upload:
        try:
            pil=Image.open(upload).convert("L")
            gray=np.asarray(pil)
        except Exception as e:
            st.error(f"Invalid image: {e}"); st.stop()
    else:
        gray=x_test[sample]
    # Fit MNIST-style white digit on black background to 28x28, robustly.
    resized=cv2.resize(gray,(28,28),interpolation=cv2.INTER_AREA)
    if resized.mean()>127:
        resized=255-resized
    model,acc,truth,pred,ntrain=train_model(DATA_ZIP,os.path.getsize(DATA_ZIP),os.path.getmtime(DATA_ZIP))
    feat=hog(resized,orientations=9,pixels_per_cell=(7,7),cells_per_block=(2,2),block_norm="L2-Hys",feature_vector=True).reshape(1,-1)
    digit=int(model.predict(feat)[0])
    st.image(resized,caption="28 × 28 classifier input",width=180,clamp=True)
    st.metric("Predicted digit",str(digit))
    if not upload:
        st.write(f"Actual label: **{int(y_test[sample])}**")
        st.write("Prediction: ", "Correct" if digit==int(y_test[sample]) else "Different from ground truth")
    st.caption(f"Model trained on {ntrain:,} training examples. Test accuracy: {acc*100:.2f}%.")

elif page == "Evaluation & Metrics":
    st.subheader("Quantitative model evaluation")
    st.write("The model is evaluated on the complete MNIST test split, which is kept separate from model training.")
    with st.spinner("Training and evaluating the HOG + Linear SVM model (first run may take a few minutes)…"):
        model,acc,truth,pred,ntrain=train_model(DATA_ZIP,os.path.getsize(DATA_ZIP),os.path.getmtime(DATA_ZIP))
    c1,c2,c3=st.columns(3)
    c1.metric("Test accuracy",f"{acc*100:.2f}%")
    c2.metric("Training subset",f"{ntrain:,}")
    c3.metric("Unseen test images",f"{len(truth):,}")
    report=classification_report(truth,pred,output_dict=True,zero_division=0)
    st.markdown("**Per-class precision, recall and F1-score**")
    df=pd.DataFrame(report).T
    st.dataframe(df.round(4),use_container_width=True)
    cm=confusion_matrix(truth,pred)
    fig,ax=plt.subplots(figsize=(8,6)); im=ax.imshow(cm,cmap="Blues")
    ax.set_xlabel("Predicted label"); ax.set_ylabel("True label"); ax.set_title("Confusion matrix")
    ax.set_xticks(range(10)); ax.set_yticks(range(10)); fig.colorbar(im,ax=ax)
    fig_to_placeholder(fig)
    st.download_button("Download classification report (CSV)",df.to_csv().encode("utf-8"),"classification_report.csv","text/csv")
    st.download_button("Download predictions (CSV)",pd.DataFrame({"actual":truth,"predicted":pred}).to_csv(index=False).encode("utf-8"),"mnist_predictions.csv","text/csv")
    st.caption("Accuracy is dataset- and configuration-dependent. It is not a guarantee of performance on arbitrary real-world handwriting.")

else:
    st.subheader("Project workflow and implementation")
    workflow=[
        ("1. Image acquisition","Upload/read images; validate format, dimensions and colour channels."),
        ("2. Preprocessing and enhancement","Grayscale conversion, histogram equalization, CLAHE, Gaussian/median denoising and sharpening."),
        ("3. Frequency analysis","2D FFT magnitude spectrum and frequency-domain visualization."),
        ("4. Segmentation","Otsu thresholding, Canny edge detection and morphological opening."),
        ("5. Feature extraction","Histogram descriptors, HOG features and Hu shape moments."),
        ("6. Intelligent analytics","HOG feature representation with a Linear Support Vector Classifier for digits 0–9."),
        ("7. Integration and interface","Streamlit dashboard with image upload, visualizations, prediction and CSV/PNG export."),
        ("8. Final evaluation","Held-out MNIST test split, accuracy, precision, recall, F1-score and confusion matrix.")
    ]
    for title,desc in workflow:
        with st.expander(title,expanded=True): st.write(desc)
    st.markdown("**Limitations**")
    st.write("- The supplied dataset is MNIST (28×28 grayscale handwritten digits); it does not represent general natural images.")
    st.write("- The classifier is trained specifically for digits 0–9. Predictions on arbitrary photographs or non-digit images are not meaningful.")
    st.write("- HOG and Hu moments are complementary descriptors; the classifier uses HOG, while the lab displays histogram and Hu features.")
    st.write("- Evaluation accuracy is measured on the MNIST test split and should not be described as perfect accuracy.")
    st.markdown("**Technology stack**")
    st.write("Python • Streamlit • OpenCV • NumPy • Pandas • Matplotlib • scikit-learn • scikit-image • Pillow")
