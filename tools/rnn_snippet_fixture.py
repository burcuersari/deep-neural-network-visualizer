# Runs the RNN_SNIPPET_TORCH export on a random nn.RNN and nn.LSTM (with bias_hh != 0) and saves the files plus PyTorch's logits.
import json, re, sys, torch, torch.nn as nn
src = open('src/rnn/upload.ts').read()
code = re.search(r'RNN_SNIPPET_TORCH = `(.*?)`;', src, re.S).group(1)
exec(code)
torch.manual_seed(0); torch.set_default_dtype(torch.float64)
out = {}
for cell, mk in [('rnn', lambda: nn.RNN(5, 6, batch_first=True)), ('lstm', lambda: nn.LSTM(5, 6, batch_first=True))]:
    rnn, head = mk(), nn.Linear(6, 3)
    vocab = list('ABCDE'); classes = ['x', 'y', 'z']
    path = f'/tmp/snip_{cell}.json'
    export_rnn(rnn, head, vocab, classes, path=path, name=f'torch_{cell}')
    seq = [0, 3, 1, 4, 2, 2]
    x = torch.nn.functional.one_hot(torch.tensor(seq), 5).double().unsqueeze(0)
    hs, _ = rnn(x)
    out[cell] = {'file': json.load(open(path)), 'seq': seq, 'logits': head(hs)[0].tolist()}
json.dump(out, open('fixtures/rnn_snippet_ref.json', 'w'))
print('ok')
