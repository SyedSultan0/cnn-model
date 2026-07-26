from fastai.vision.all import *
import gradio as gr

# Load the trained model
learn = load_learner("waste_classifier.pkl")


def classify_image(img):
    pred, pred_idx, probs = learn.predict(img)

    return {
        "Cardboard": float(probs[0]),
        "Glass": float(probs[1]),
        "Metal": float(probs[2]),
        "Paper": float(probs[3]),
        "Plastic": float(probs[4]),
        "Trash": float(probs[5]),
    }


with gr.Blocks(theme=gr.themes.Monochrome(), title="Waste Classifier") as demo:
    gr.Markdown(
        """
        <div align="center">

        # ♻️ Waste Classifier

        ### AI-powered Waste Classification using **FastAI** & **ResNet50**

        Upload an image of a waste item or choose one of the examples below.

        </div>
        """
    )

    with gr.Row():
        image = gr.Image(
            type="pil",
            label="📤 Upload an Image"
        )

        output = gr.Label(
            label="Prediction",
            num_top_classes=6
        )

    predict_btn = gr.Button("🔍 Classify", variant="primary")

    predict_btn.click(
        fn=classify_image,
        inputs=image,
        outputs=output
    )

    gr.Examples(
        examples=[
            ["examples/cardboard.jpg"],
            ["examples/glass.jpg"],
            ["examples/metal.jpg"],
            ["examples/paper.jpg"],
            ["examples/plastic.jpg"],
            ["examples/trash.jpg"],
        ],
        inputs=image,
    )

    gr.Markdown(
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

    gr.Markdown(
        """
        ---
        <div align="center">

        Made by **Syed Sultan Mohiuddin Quadri**

        <br><br>

        <a href="https://www.linkedin.com/in/syed-sultan-mohiuddin-quadri-a03868244/" target="_blank">
        🔗 LinkedIn
        </a>

        &nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;

        <a href="https://github.com/SyedSultan0" target="_blank">
        💻 GitHub
        </a>

        </div>
        """
    )

import os

demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 7860))
)