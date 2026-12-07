# 🎭 LatentFace Studio — CelebA DCGAN Face Synthesis & Morphing

**LatentFace Studio** is a Deep Convolutional Generative Adversarial Network (DCGAN) project trained on the **CelebA** face dataset (`64×64×3`), paired with an interactive **Streamlit** application for real-time latent-space exploration, smooth face morphing interpolation, and batch face synthesis.

---

## ✨ Features

- **Latent-Space Explorer**: Tune latent vector dimensions (`z₁`, `z₂`, `z₃`) on a `100`-dimensional Gaussian noise vector and generate faces on demand.
- **Smooth Face Morphing**: Linearly interpolate between two random latent vectors across 8 frames (`α ∈ [0.0, 1.0]`) to visualize smooth facial transitions.
- **Random 4-Face Gallery**: Sample and display a 2×2 grid of newly synthesized faces from `N(0, 1)`.
- **One-Click PNG Download**: Export any generated face directly as `generated_face.png`.
- **Reproducible Training Notebook**: Full Google Colab / TensorFlow training workflow in `CelebA_GANs_DL.ipynb`.

---

## 🏗️ Model Architecture (`CelebA_GANs_DL.ipynb`)

- **Generator** (`noise_dim = 100` → `64×64×3`):
  `Dense(8×8×256)` → `BatchNormalization` → `LeakyReLU` → `Reshape(8, 8, 256)` → 3× `Conv2DTranspose` upsampling blocks (`128 → 64 → 32` filters, `stride=(2, 2)`) → `Conv2DTranspose(3, tanh)`.
- **Discriminator** (`64×64×3` → real/fake logit):
  3× `Conv2D` (`64 → 128 → 256` filters, `stride=(2, 2)`) + `LeakyReLU` + `Dropout(0.3)` → `Flatten` → `Dense(1)`.
- **Training**:
  - Dataset: [CelebA (`img_align_celeba`)](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html), resized to `64×64` and normalized to `[-1, 1]`.
  - Loss & Optimizers: `BinaryCrossentropy(from_logits=True)`, `Adam(1e-4)`, `BATCH_SIZE = 256`.

---

## 📁 Project Structure

```text
LatentFace-Studio/
├── app.py                        # Interactive Streamlit UI (Sliders, Morphing, Gallery, Download)
├── generator_model_final.keras   # Trained CelebA DCGAN generator weights
├── CelebA_GANs_DL.ipynb          # Colab training & checkpointing notebook
├── requirements.txt              # Python dependencies
└── .gitignore
```

---

## 🚀 Quick Start

1. **Clone the repository**
   ```bash
   git clone https://github.com/Sagar9576/LatentFace-Studio.git
   cd LatentFace-Studio
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit Studio**
   ```bash
   streamlit run app.py
   ```

---

## 🛠️ Tech Stack

- **Deep Learning**: TensorFlow / Keras (`tf.keras`)
- **Web App**: Streamlit
- **Image & Array Processing**: NumPy, Pillow, Matplotlib
- **Training Environment**: Google Colab (`kaggle` dataset download)
