"""Runs the Keras export snippet shipped in src/cnn/upload.ts on a small CNN and records reference
probabilities (spec §20.7). Run: python tools/cnn_keras_fixture.py"""
import os, json, re
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import numpy as np, keras
keras.utils.set_random_seed(7)
src = open('src/cnn/upload.ts').read()
snippet = re.search(r"CNN_SNIPPET_KERAS = `(.*?)`;", src, re.S).group(1)
ns = {}; exec(snippet, ns)
model = keras.Sequential([keras.Input((8, 8, 1)),
    keras.layers.Conv2D(3, 3, padding='same', activation='relu'), keras.layers.MaxPooling2D(2),
    keras.layers.Conv2D(2, 3, padding='valid', activation='tanh'), keras.layers.Flatten(),
    keras.layers.Dense(5, activation='relu'), keras.layers.Dense(3, activation='softmax')])
for l in model.layers:   # make biases non-zero so the parity check covers them
    w = l.get_weights()
    if w: l.set_weights([w[0], np.random.default_rng(1).normal(0, 0.3, w[1].shape).astype(w[1].dtype)])
ns['export_cnn'](model, classes=['a', 'b', 'c'], path='fixtures/keras_cnn.json', name='keras_cnn')
x = np.random.default_rng(3).random((1, 8, 8, 1)).astype('float32')
p = model(x).numpy()[0]
json.dump({'generator': 'tools/cnn_keras_fixture.py', 'keras': keras.__version__, 'x': x[0, :, :, 0].tolist(), 'p': p.tolist()},
          open('fixtures/keras_cnn_ref.json', 'w'))
print('ok', p)
