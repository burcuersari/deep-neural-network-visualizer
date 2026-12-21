import { createRoot } from 'react-dom/client';
import { useState } from 'react';
import 'katex/dist/katex.min.css';
import './styles.css';
import { Sim } from './sim.ts';
import { CnnSim } from './cnn/sim.ts';
import { RnnSim } from './rnn/sim.ts';
import { TfSim } from './tf/sim.ts';
import { SimCtx, CnnCtx, RnnCtx, TfCtx, ActiveCtx, FamilyCtx } from './ui/common.tsx';
import type { Family } from './ui/common.tsx';
import { App } from './ui/App.tsx';
import { CnnApp } from './ui/cnn/CnnApp.tsx';
import { RnnApp } from './ui/rnn/RnnApp.tsx';
import { TfApp } from './ui/tf/TfApp.tsx';

const sim = new Sim('xor_convergence');
const cnn = new CnnSim('stripes_cnn');
const rnn = new RnnSim('rnn_cycle');
const tf = new TfSim('tiny_lm_cycle');
const q = location.search, h = location.hash;
const bench = /devBenchmark=cnn16x16/.test(q) || h === '#devbenchmark-cnn16x16';
const rbench = /devBenchmark=lstm16x12/.test(q) || h === '#devbenchmark-lstm16x12';
if (bench) cnn.loadPreset('cnn_benchmark');
if (rbench) rnn.loadPreset('rnn_benchmark');
const tbench = /devBenchmark=tf2x12/.test(q) || h === '#devbenchmark-tf2x12';
if (tbench) tf.loadPreset('tf_benchmark');
Object.assign(window as unknown as Record<string, unknown>, { sim, cnn, rnn, tf });
const initial: Family = tbench || /family=transformer/.test(q) || h === '#transformer' ? 'transformer' : rbench || /family=rnn/.test(q) || h === '#rnn' ? 'rnn' : bench || /family=cnn/.test(q) || h === '#cnn' ? 'cnn' : 'mlp';

function Root() {
  const [family, setFam] = useState<Family>(initial);
  // Switching family behaves like Switch Preset (§9.1): the family's remembered preset, in IDLE; disabled while playing.
  const setFamily = (f: Family) => {
    if (f === family || sim.playing || cnn.playing || rnn.playing || tf.playing) return;
    if (f === 'cnn') cnn.loadPreset(cnn.presetId); else if (f === 'rnn') rnn.loadPreset(rnn.presetId); else if (f === 'transformer') tf.loadPreset(tf.presetId); else sim.loadPreset(sim.presetId);
    setFam(f);
  };
  return <FamilyCtx.Provider value={{ family, setFamily }}>
    <SimCtx.Provider value={sim}><CnnCtx.Provider value={cnn}><RnnCtx.Provider value={rnn}><TfCtx.Provider value={tf}>
      <ActiveCtx.Provider value={family === 'cnn' ? cnn : family === 'rnn' ? rnn : family === 'transformer' ? tf : sim}>{family === 'cnn' ? <CnnApp /> : family === 'rnn' ? <RnnApp /> : family === 'transformer' ? <TfApp /> : <App />}</ActiveCtx.Provider>
    </TfCtx.Provider></RnnCtx.Provider></CnnCtx.Provider></SimCtx.Provider>
  </FamilyCtx.Provider>;
}
createRoot(document.getElementById('root')!).render(<Root />);
