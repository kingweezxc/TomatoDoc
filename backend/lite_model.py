"""Load a model for the server: .tflite files use the small LiteRT runtime
(no TensorFlow needed); .keras files use Keras. The returned object has
predict(), input_shape and output_shape like a Keras model."""
from pathlib import Path
import threading
import numpy as np


def load(path):
    path = Path(path)
    if path.suffix == ".tflite":
        return LiteModel(path)
    from tensorflow import keras
    return keras.models.load_model(path)


class LiteModel:
    def __init__(self, path):
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            from tensorflow.lite import Interpreter
        self._it = Interpreter(model_path=str(path))
        self._it.allocate_tensors()
        self._in = self._it.get_input_details()[0]
        self._out = self._it.get_output_details()[0]
        self.input_shape = (None,) + tuple(int(d) for d in self._in["shape"][1:])
        self.output_shape = (None,) + tuple(int(d) for d in self._out["shape"][1:])
        self._lock = threading.Lock()

    def predict(self, array, verbose=0):
        array = np.asarray(array, dtype=np.float32)
        rows = []
        with self._lock:
            for row in array:
                self._it.set_tensor(self._in["index"], row[None, ...])
                self._it.invoke()
                rows.append(self._it.get_tensor(self._out["index"])[0].copy())
        return np.stack(rows)
