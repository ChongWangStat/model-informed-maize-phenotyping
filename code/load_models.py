"""Rebuild the two published Keras-2.1.6 models in Keras 3 and load their weights verbatim."""
import os, importlib.util; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ.setdefault("KERAS_BACKEND", "tensorflow" if importlib.util.find_spec("tensorflow") else "torch")
import h5py, numpy as np, keras
from paths import weight, sscnn_weights
from keras import layers

def _weights(h5path):
    out = {}
    with h5py.File(h5path) as h:
        g = h["model_weights"]
        for name in g.attrs["layer_names"]:
            name = name.decode() if isinstance(name, bytes) else name
            wn = g[name].attrs.get("weight_names", [])
            out[name] = [np.array(g[name][w.decode() if isinstance(w, bytes) else w]) for w in wn]
    return out

def kat4ia_model(path=None):
    path = path or weight("kat4ia")
    m = keras.Sequential([layers.Input((27,)), layers.Dense(1024, activation="relu"), layers.Dropout(0.45),
                          layers.Dense(512, activation="relu"), layers.Dropout(0.35), layers.Dense(1, activation="sigmoid")])
    W = _weights(path); dense = [v for k, v in W.items() if v]
    for layer, w in zip([l for l in m.layers if l.weights], dense): layer.set_weights(w)
    return m

def sscnn_model(path=None):
    path = path or sscnn_weights()
    m = keras.Sequential([layers.Input((33, 33, 3)),
                          layers.Conv2D(32, 3, padding="same", activation="relu"), layers.Conv2D(32, 3, padding="same", activation="relu"), layers.MaxPooling2D(2),
                          layers.Conv2D(64, 3, padding="same", activation="relu"), layers.Conv2D(64, 3, padding="same", activation="relu"), layers.MaxPooling2D(2),
                          layers.Flatten(), layers.Dropout(0.3), layers.Dense(128, activation="relu"), layers.Dropout(0.3), layers.Dense(2, activation="sigmoid")])
    W = _weights(path); ws = [v for k, v in W.items() if v]
    for layer, w in zip([l for l in m.layers if l.weights], ws): layer.set_weights(w)
    return m

if __name__ == "__main__":
    k = kat4ia_model(); s = sscnn_model()
    print("KAT4IA params", k.count_params(), "| SS-CNN params", s.count_params())
    print("KAT4IA probe on a green pixel patch:", float(k.predict(np.tile([[0.2, 0.6, 0.2]], (1, 9)).reshape(1, 27)[..., :27], verbose=0)[0, 0]))
