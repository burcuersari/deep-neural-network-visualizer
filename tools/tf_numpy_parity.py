# Runs the NumPy code shown in the Transformer Code view (npCode in src/ui/tf/TfMicro.tsx) on an exported model
# and compares its probabilities with the engine's (fixtures/tf_numpy_in.json).
import json, os, re, numpy as np
src = open('src/ui/tf/TfMicro.tsx').read()
tpl = re.search(r'return `(import json, numpy as np.*?)`;\n}', src, re.S).group(1)
ref = json.load(open('fixtures/tf_numpy_in.json'))
import shutil, tempfile
m = json.load(open('fixtures/tf_numpy_model.json'))['model']
tmp = tempfile.mkdtemp(); shutil.copy('fixtures/tf_numpy_model.json', tmp + '/model.json')
code = (tpl.replace('${m.blocks.length}', str(len(m['blocks']))).replace('${m.d}', str(m['dModel'])).replace('${m.heads}', str(m['heads'])).replace('${m.dff}', str(m['dff']))
        .replace('${JSON.stringify(s.x)}', json.dumps(ref['x'])).replace("${s.x.map(k => sim.vocab[k]).join(' ')}", ''))
assert '${' not in code, re.findall(r'\$\{[^}]*\}', code)
os.chdir(tmp); g = {}; exec(code.replace('print(p.argmax(1))', ''), g)
err = np.abs(g['p'] - np.array(ref['p'])).max()
print(('PASS' if err < 1e-10 else 'FAIL') + f' NumPy code view matches the engine: max |dp| = {err:.2e}')
