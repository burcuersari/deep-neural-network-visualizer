"""PyTorch float64 reference for one stripes_cnn training step (spec §15.7). Run: python tools/stripes_fixture.py"""
import json, re, torch
torch.set_default_dtype(torch.float64)
src = open('src/cnn/presets.ts').read()
W = json.loads(re.search(r"activation: 'relu',\s*W: (\[\[\[\[.*?\]\]\]\]), b: (\[.*?\])", src, re.S).group(1))
b = json.loads(re.search(r"activation: 'relu',\s*W: \[\[\[\[.*?\]\]\]\], b: (\[.*?\])", src, re.S).group(1))
dW = json.loads(re.search(r"softmax: true,\s*W: (\[\[.*?\]\]), b: (\[.*?\])", src, re.S).group(1))
db = json.loads(re.search(r"softmax: true,\s*W: \[\[.*?\]\], b: (\[.*?\])", src, re.S).group(1))
conv = torch.nn.Conv2d(1, 2, 3); lin = torch.nn.Linear(8, 2)
with torch.no_grad(): conv.weight.copy_(torch.tensor(W)); conv.bias.copy_(torch.tensor(b)); lin.weight.copy_(torch.tensor(dW)); lin.bias.copy_(torch.tensor(db))
cases = []
for i, (row, y) in enumerate([(2, 0), (6, 1), (None, 1)]):
    x = torch.zeros(1, 1, 6, 6)
    if row is not None and y == 0: x[0, 0, row - 0, :] = 1
    elif row is not None: x[0, 0, :, row - 6] = 1
    else: x[0, 0, 1:5, 1] = 1
    for p in (conv.weight, conv.bias, lin.weight, lin.bias): p.grad = None
    z4 = lin(torch.nn.functional.max_pool2d(torch.relu(conv(x)), 2).flatten(1))
    loss = torch.nn.functional.cross_entropy(z4, torch.tensor([y])); loss.backward()
    cases.append({'x': x[0].tolist(), 'y': y, 'loss': loss.item(), 'z4': z4[0].tolist(), 'dWconv': conv.weight.grad.tolist(), 'dbconv': conv.bias.grad.tolist(), 'dWdense': lin.weight.grad.tolist(), 'dbdense': lin.bias.grad.tolist()})
json.dump({'generator': 'tools/stripes_fixture.py', 'torch': torch.__version__, 'dtype': 'float64', 'cases': cases}, open('fixtures/stripes_cnn_step.json', 'w'))
print('ok', [round(c['loss'], 4) for c in cases])
