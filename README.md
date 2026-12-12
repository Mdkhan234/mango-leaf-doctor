# Mango Leaf Doctor – Web App

Live demo: https://mdkhan234.github.io/mango-leaf-doctor/

A browser-based mango leaf disease detector. It uses the fine-tuned ResNet50V2 model
(99.73% test accuracy on MangoLeafBD) converted to TensorFlow.js, so the model runs on the
user's own device (GPU via WebGL); no server is needed and no photo is uploaded.

Team: Md. Gaddafi (232-35-678), Shreestha Hossain (232-35-668), Md. Rafsan (232-35-676)
Department of Software Engineering, Daffodil International University

## Features
- Upload, drag-and-drop or pick one of 8 example leaves
- Predicted class (English + Bangla), confidence and probability bars for all 8 classes
- Grad-CAM heatmap overlay with Photo/Heatmap toggle and strength slider
- Care advice for each disease, low-confidence warning
- Works on phones and desktops

## Run locally
    cd mango-leaf-doctor
    python -m http.server 8000
Then open http://localhost:8000 in Chrome/Edge/Firefox.
(The page works offline once served: TensorFlow.js is bundled as tf.min.js; only the Google Fonts are optional.)
(Opening index.html directly as a file will not work, because the browser blocks loading the model from file://.)

## How the model was converted (convert_model_to_tfjs.py)
1. Load best_model_ResNet50V2.keras (trained in the Colab notebook).
2. Export a SavedModel with two outputs: class probabilities and Grad-CAM maps for all 8 classes.
   For a GAP -> Dense head, Grad-CAM equals ReLU(sum_k W[k,c] * A_k), so it is computed inside the graph.
3. Convert with tensorflowjs_converter (tfjs_graph_model, float16 weights, 46 MB).
4. Weight shards are stored as base64 .txt files (the hosting service does not serve .bin files)
   and decoded in the browser.

## Files
- index.html               – the whole app (HTML + CSS + JavaScript)
- theme.css                – visual theme
- tf.min.js                – TensorFlow.js 4.22.0 (local copy of the CDN build)
- model/                   – TensorFlow.js model (model.json + 12 weight shards)
- examples/                – 8 example leaves from MangoLeafBD
- convert_model_to_tfjs.py – Keras -> SavedModel export script

Educational project. Always confirm a diagnosis with an agriculture extension officer.
