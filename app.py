# def tensor_to_image(tensor):
#     image = ((tensor + 1) / 2.0).numpy()
#     image = np.clip(image, 0, 1)
#     return image

import streamlit as st
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import io

st.set_page_config(page_title="LatentFace Studio", page_icon="🎭")

# ----------------------------------
# Load Generator
# ----------------------------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "generator_model_final.keras"
    )

generator = load_model()
st.title("LatentFace Studio")
st.write(
    "Generate and morph synthetic 64×64 human faces using a CelebA-trained DCGAN"
)
st.caption(f"Generator Output Shape: {generator.output_shape}")

# ----------------------------------
# LATENT SPACE CONTROLS
# ----------------------------------

st.subheader("Latent Space Exploration")

z1 = st.slider(
    "Latent Dimension 1",
    -3.0,
    3.0,
    0.0,
    0.1
)

z2 = st.slider(
    "Latent Dimension 2",
    -3.0,
    3.0,
    0.0,
    0.1
)

z3 = st.slider(
    "Latent Dimension 3",
    -3.0,
    3.0,
    0.0,
    0.1
)

# ----------------------------------
# GENERATE FACE
# ----------------------------------

if st.button("Generate Face"):

    noise = np.random.normal(
        0,
        1,
        (1,100)
    )

    noise[0,0] = z1
    noise[0,1] = z2
    noise[0,2] = z3

    generated_image = generator(
        noise,
        training=False
    )

    generated_image = (
        generated_image[0] + 1
    ) / 2.0

    generated_image = generated_image.numpy()

    st.image(
        generated_image,
        caption="Generated Face",
        use_container_width=True
    )

    # ------------------------------
    # DOWNLOAD BUTTON
    # ------------------------------

    img = (
        generated_image * 255
    ).astype(np.uint8)

    pil_img = Image.fromarray(img)

    buffer = io.BytesIO()

    pil_img.save(
        buffer,
        format="PNG"
    )

    st.download_button(
        label="Download Face",
        data=buffer.getvalue(),
        file_name="generated_face.png",
        mime="image/png"
    )

# ----------------------------------
# FACE MORPHING
# ----------------------------------

st.subheader("Face Morphing")

if st.button("Generate Morphing Sequence"):

    z_start = tf.random.normal([1,100])
    z_end = tf.random.normal([1,100])

    frames = []

    alphas = np.linspace(
        0,
        1,
        8
    )

    cols = st.columns(4)

    for idx, alpha in enumerate(alphas):

        z = (
            (1 - alpha) * z_start
            + alpha * z_end
        )

        img = generator(
            z,
            training=False
        )

        img = ((img[0] + 1) / 2.0).numpy()

        frames.append(img)

        cols[idx % 4].image(
            img,
            caption=f"{alpha:.2f}",
            use_container_width=True
        )

    st.success(
        "Morphing sequence generated successfully!"
    )

# ----------------------------------
# RANDOM FACE GALLERY
# ----------------------------------

st.subheader("Random Face Gallery")

if st.button("Generate 4 Faces"):

    noise = tf.random.normal([4,100])

    images = generator(
        noise,
        training=False
    )

    row1 = st.columns(2)
    row2 = st.columns(2)

    img0 = ((images[0] + 1) / 2.0).numpy()
    img1 = ((images[1] + 1) / 2.0).numpy()
    img2 = ((images[2] + 1) / 2.0).numpy()
    img3 = ((images[3] + 1) / 2.0).numpy()

    row1[0].image(img0)
    row1[1].image(img1)
    row2[0].image(img2)
    row2[1].image(img3)