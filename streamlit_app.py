import pathlib
import platform

if platform.system() != "Windows":
    pathlib.WindowsPath = pathlib.PosixPath

from fastai.vision.all import *
import streamlit as st
from PIL import Image
import os

st.set_page_config(
    page_title="Waste Classifier",
    page_icon="♻️",
    layout="centered"
)

@st.cache_resource
def load_model():
    return load_learner("waste_classifier18.pkl")

learn = load_model()


classes = [
    "Cardboard",
    "Glass",
    "Metal",
    "Paper",
    "Plastic",
    "Trash"
]


st.markdown(
"""
<div align="center">

# ♻️ Waste Classifier

### AI-powered Waste Classification using **FastAI & ResNet18**

Upload a waste image or try one of the examples below.

</div>
""",
unsafe_allow_html=True
)


def classify(img):

    pred, pred_idx, probs = learn.predict(img)

    results = {
        classes[i]: float(probs[i])
        for i in range(len(classes))
    }

    return pred, results



# Store selected example image
if "selected_image" not in st.session_state:
    st.session_state.selected_image = None



# Upload image
uploaded = st.file_uploader(
    "📤 Upload an image",
    type=["jpg", "jpeg", "png"]
)


if uploaded:
    st.session_state.selected_image = Image.open(uploaded)



# Prediction section
if st.session_state.selected_image:

    st.image(
        st.session_state.selected_image,
        caption="Selected Image",
        use_container_width=True
    )


    if st.button("🔍 Classify", type="primary"):

        prediction, results = classify(
            st.session_state.selected_image
        )

        st.success(
            f"Prediction: {prediction}"
        )


        st.subheader("Confidence")

        for label, probability in sorted(
            results.items(),
            key=lambda x: x[1],
            reverse=True
        ):

            st.write(
                f"**{label}: {probability:.2%}**"
            )

            st.progress(probability)



# Examples BELOW
st.markdown("---")

st.subheader("🖼 Try Examples")


examples = [
    "cardboard.jpg",
    "glass.jpg",
    "metal.jpg",
    "paper.jpg",
    "plastic.jpg",
    "trash.jpg"
]


cols = st.columns(3)


for i, example in enumerate(examples):

    path = os.path.join(
        "examples",
        example
    )


    if os.path.exists(path):

        with cols[i % 3]:

            st.image(
                path,
                caption=example.replace(".jpg","").title()
            )


            if st.button(
                f"Use {example.replace('.jpg','').title()}",
                key=example
            ):

                st.session_state.selected_image = Image.open(path)

                st.rerun()



st.markdown("---")


st.markdown(
"""
## 🗂 Waste Categories

📦 **Cardboard** — Boxes, cartons and corrugated packaging.

🍾 **Glass** — Bottles, jars and glass containers.

🥫 **Metal** — Beverage cans and metal objects.

📄 **Paper** — Newspapers, office paper and magazines.

🧴 **Plastic** — Plastic bottles, containers and packaging.

🗑 **Trash** — Non-recyclable waste.
"""
)


st.markdown("---")


st.markdown(
"""
<div align="right">

Made by **Syed Sultan Mohiuddin Quadri**

<a href="https://www.linkedin.com/in/syed-sultan-mohiuddin-quadri-a03868244/" target="_blank">
LinkedIn
</a>

&nbsp; | &nbsp;

<a href="https://github.com/SyedSultan0" target="_blank">
GitHub
</a>

</div>
""",
unsafe_allow_html=True
)