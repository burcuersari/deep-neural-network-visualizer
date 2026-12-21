"""Offline training + parity fixtures for digits_cnn (spec §12.5, §15.7).
Pinned: torch 2.15.0, scikit-learn 1.9.1, numpy. Run: python tools/train_digits_cnn.py
Data: UCI "Optical Recognition of Handwritten Digits" (Alpaydin & Kaynak, 1998), CC BY 4.0,
via sklearn.datasets.load_digits (8x8, values 0..16). Inputs are scaled by 1/16."""
import json, torch, numpy as np
from sklearn.datasets import load_digits
torch.manual_seed(7); np.random.seed(7)
torch.set_default_dtype(torch.float64)
d = load_digits(); X = torch.tensor(d.images / 16.0).unsqueeze(1); Y = torch.tensor(d.target)
perm = torch.randperm(len(X)); tr, te = perm[:1500], perm[1500:]
net = torch.nn.Sequential(torch.nn.Conv2d(1, 4, 3), torch.nn.ReLU(), torch.nn.MaxPool2d(2), torch.nn.Flatten(), torch.nn.Linear(36, 10))
opt = torch.optim.Adam(net.parameters(), lr=0.01)
for ep in range(60):
    for i in range(0, 1500, 32):
        idx = tr[i:i + 32]; opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(net(X[idx]), Y[idx]); loss.backward(); opt.step()
# literal weights: rounded to 4 decimals, then re-evaluated with exactly those values
with torch.no_grad():
    for p in net.parameters(): p.copy_(torch.round(p * 1e4) / 1e4)
    acc = (net(X[te]).argmax(1) == Y[te]).double().mean().item()
    print('held-out accuracy', acc, 'params', sum(p.numel() for p in net.parameters()))
    conv, lin = net[0], net[4]
    model = {'conv': {'W': conv.weight.tolist(), 'b': conv.bias.tolist()}, 'dense': {'W': lin.weight.tolist(), 'b': lin.bias.tolist()}, 'heldOutAccuracy': round(acc, 4)}
    # example gallery: 2 held-out images per digit
    gal = []
    for k in range(10):
        ids = [int(i) for i in te if int(Y[i]) == k][:2]
        gal += [{'label': k, 'pixels': d.images[i].astype(int).tolist()} for i in ids]
    model['gallery'] = gal
    json.dump(model, open('src/cnn/digits_model.json', 'w'))
    # parity fixtures (float64 forward of the literal model)
    g = torch.Generator().manual_seed(3)
    probes = [torch.tensor(np.array(x['pixels']) / 16.0) for x in gal] + [torch.rand(8, 8, generator=g) for _ in range(5)]
    fx = []
    for x in probes:
        inp = x.reshape(1, 1, 8, 8); z1 = conv(inp); a1 = torch.relu(z1); a2 = net[2](a1); z4 = lin(a2.flatten(1)); p = torch.softmax(z4, 1)
        fx.append({'x': x.tolist(), 'z1': z1[0].tolist(), 'a2': a2[0].tolist(), 'z4': z4[0].tolist(), 'p': p[0].tolist()})
    json.dump({'generator': 'tools/train_digits_cnn.py', 'torch': torch.__version__, 'dtype': 'float64', 'cases': fx}, open('fixtures/digits_cnn_parity.json', 'w'))
