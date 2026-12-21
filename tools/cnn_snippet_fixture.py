"""Runs the PyTorch export snippet shipped in src/cnn/upload.ts on a small CNN and records float64
reference logits + gradients (spec §20.7). Run: python tools/cnn_snippet_fixture.py"""
import json, re, torch, torch.nn as nn
torch.set_default_dtype(torch.float64); torch.manual_seed(5)
src = open('src/cnn/upload.ts').read()
snippet = re.search(r"CNN_SNIPPET_TORCH = `(.*?)`;", src, re.S).group(1)
ns = {}; exec(snippet, ns)
model = nn.Sequential(nn.Conv2d(1, 3, 3, padding=1), nn.ReLU(), nn.AvgPool2d(2), nn.Conv2d(3, 2, 3, stride=1), nn.Tanh(),
                      nn.Flatten(), nn.Linear(8, 5), nn.ReLU(), nn.Linear(5, 3))
ns['export_cnn'](model, (1, 8, 8), classes=['a', 'b', 'c'], path='fixtures/torch_cnn.json', name='torch_cnn')
x = torch.rand(1, 1, 8, 8); y = 2
z = model(x); loss = nn.functional.cross_entropy(z, torch.tensor([y])); loss.backward()
grads = [p.grad.tolist() for p in model.parameters()]
json.dump({'generator': 'tools/cnn_snippet_fixture.py', 'torch': torch.__version__, 'x': x[0].tolist(), 'y': y, 'z': z[0].tolist(), 'loss': loss.item(), 'grads': grads},
          open('fixtures/torch_cnn_ref.json', 'w'))
print('ok', loss.item())
