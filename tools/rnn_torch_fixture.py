"""PyTorch parity fixture for the RNN family (spec §13.2, §13.6): nn.RNN (tanh) and nn.LSTM with the committed
preset weights, float64, one sequence each. Our single bias maps to bias_ih (bias_hh = 0); PyTorch's LSTM gate order
is (i, f, g, o). Run: python tools/rnn_torch_fixture.py"""
import json, torch, torch.nn as nn
torch.set_default_dtype(torch.float64)
W = json.load(open('src/rnn/preset_weights.json'))
T = lambda v: torch.tensor(v, dtype=torch.float64)
def run(name, m, x, y, mask):
    V, H, K = m['V'], m['H'], m['K']
    if m['cell'] == 'rnn':
        net = nn.RNN(V, H, nonlinearity='tanh', batch_first=True)
        a = m['rnn']; net.weight_ih_l0.data = T(a['Wx']); net.weight_hh_l0.data = T(a['Wh']); net.bias_ih_l0.data = T(a['b']); net.bias_hh_l0.data = torch.zeros(H)
    else:
        net = nn.LSTM(V, H, batch_first=True)
        L = m['lstm']; order = ['i', 'f', 'g', 'o']
        net.weight_ih_l0.data = torch.cat([T(L[q]['Wx']) for q in order]); net.weight_hh_l0.data = torch.cat([T(L[q]['Wh']) for q in order])
        net.bias_ih_l0.data = torch.cat([T(L[q]['b']) for q in order]); net.bias_hh_l0.data = torch.zeros(4 * H)
    head = nn.Linear(H, K); head.weight.data = T(m['Why']); head.bias.data = T(m['by'])
    xs = nn.functional.one_hot(torch.tensor(x), V).double().unsqueeze(0)
    hs, _ = net(xs); logits = head(hs)[0]
    idx = [t for t in range(len(x)) if mask[t]]
    loss = nn.functional.cross_entropy(logits[idx], torch.tensor([y[t] for t in idx]))
    loss.backward()
    g = {'Why': head.weight.grad.tolist(), 'by': head.bias.grad.tolist()}
    if m['cell'] == 'rnn': g['rnn'] = {'Wx': net.weight_ih_l0.grad.tolist(), 'Wh': net.weight_hh_l0.grad.tolist(), 'b': net.bias_ih_l0.grad.tolist()}
    else:
        gi, gh, gb = net.weight_ih_l0.grad, net.weight_hh_l0.grad, net.bias_ih_l0.grad
        g['lstm'] = {q: {'Wx': gi[k * H:(k + 1) * H].tolist(), 'Wh': gh[k * H:(k + 1) * H].tolist(), 'b': gb[k * H:(k + 1) * H].tolist()} for k, q in enumerate(order)}
    return {'preset': name, 'x': x, 'y': y, 'mask': mask, 'logits': logits.tolist(), 'loss': loss.item(), 'grads': g}
out = {'generator': 'tools/rnn_torch_fixture.py', 'torch': torch.__version__, 'cases': [
    run('rnn_cycle', W['rnn_cycle'], [0, 1, 2, 0, 1, 2, 0, 1], [1, 2, 0, 1, 2, 0, 1, 2], [False, False, True, True, True, True, True, True]),
    run('lstm_memory', W['lstm_memory'], [1, 2, 3, 3, 2, 2, 3, 2, 3, 3], [0] * 9 + [1], [False] * 9 + [True]),
    run('rnn_vanishing_demo', W['rnn_vanishing_demo'], [0, 3, 2, 2, 3, 2, 3, 3, 2, 2], [0] * 10, [False] * 9 + [True]),
]}
json.dump(out, open('fixtures/rnn_torch_ref.json', 'w'))
print('ok', [c['loss'] for c in out['cases']])
