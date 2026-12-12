import numpy as np, tensorflow as tf, keras
m = keras.models.load_model("mango_resnet50v2.keras", compile=False)
resc, base, gap, dense = m.layers[1], m.layers[2], m.layers[3], m.layers[5]
W, b = dense.kernel.numpy(), dense.bias.numpy()          # (2048, 8), (8,)
print("dense", W.shape)

@tf.function(input_signature=[tf.TensorSpec([None, 224, 224, 3], tf.float32, name="image")])
def serve(image):
    feat = base(resc(image), training=False)              # (N,7,7,2048)
    logits = tf.reduce_mean(feat, axis=[1, 2]) @ W + b
    probs = tf.nn.softmax(logits)
    # For GAP -> Dense heads, Grad-CAM weights are W[:,c]/49 for every location,
    # so Grad-CAM equals ReLU(sum_k W[k,c] A^k) up to a positive scale (exact).
    cams = tf.nn.relu(tf.einsum("nhwk,kc->nhwc", feat, W))  # (N,7,7,8)
    return {"probs": probs, "cams": cams}

mod = tf.Module(); mod.base = base; mod.resc = resc; mod.serve = serve
tf.saved_model.save(mod, "saved", signatures={"serving_default": serve})

# sanity check vs original Keras model
x = np.random.default_rng(0).uniform(0, 255, (2, 224, 224, 3)).astype("float32")
p_ref = m.predict(x, verbose=0); p_new = serve(tf.constant(x))["probs"].numpy()
print("max prob diff vs keras:", np.abs(p_ref - p_new).max())
