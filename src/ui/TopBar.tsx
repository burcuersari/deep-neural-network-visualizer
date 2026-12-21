import { useContext } from 'react';
import { useActive, Toggle, FamilyCtx } from './common.tsx';
import type { Family } from './common.tsx';
import { PRESETS, PRESET_IDS } from '../presets.ts';
import { CNN_PRESETS, CNN_PRESET_IDS } from '../cnn/presets.ts';
import type { CnnPresetId } from '../cnn/presets.ts';
import { CnnSim } from '../cnn/sim.ts';
import { RnnSim } from '../rnn/sim.ts';
import { RNN_PRESETS } from '../rnn/presets.ts';
import type { RnnPresetId } from '../rnn/presets.ts';
import { TfSim } from '../tf/sim.ts';
import { TF_PRESETS } from '../tf/presets.ts';
import type { TfPresetId } from '../tf/presets.ts';
import type { Sim } from '../sim.ts';
import type { PresetId } from '../presets.ts';
import type { PlaySpeed } from '../sim.ts';
import { stepPhase, back, canBack, next, nextMove, finishWalk, walkInfo, unitName } from './walk.ts';

const LOG_MIN = -3, LOG_MAX = Math.log10(5);
export function TopBar({ crumb, onZoomOut, openDialog }: { crumb: string | null; onZoomOut: () => void; openDialog: (d: 'arch' | 'json' | 'guide' | 'upload') => void }) {
  const sim = useActive();
  const { family, setFamily } = useContext(FamilyCtx);
  const cnn = sim instanceof CnnSim ? sim : null;
  const rnn = sim instanceof RnnSim ? sim : null;
  const tf = sim instanceof TfSim ? sim : null;
  const mlp = !cnn && !rnn && !tf ? sim as Sim : null;
  const infer = !!cnn && !cnn.trainable;
  const s = sim.state, playing = sim.playing;
  const walkNow = walkInfo(sim);
  // Next / Back keep the current view (main canvas or the open layer); the canvas frames the current layer
  const goNext = () => { next(sim); };
  const goBack = () => { back(sim); };
  const hasDense = mlp ? mlp.layers.length > 0 : true;
  const noTrain = infer ? 'This preset is pretrained and inference-only: draw or pick an input, then press Forward' : undefined;
  return <header className="top" role="toolbar" aria-label="Controls">
    <div className="row">
      <label className="chip"><small>Model</small>
        <select aria-label="Model family" value={family} onChange={e => setFamily(e.target.value as Family)} disabled={playing}>
          <option value="mlp">MLP</option>
          <option value="cnn">CNN</option>
          <option value="rnn">RNN</option>
          <option value="transformer">Transformer</option>
        </select></label>
      <label className="chip"><small>Preset</small>
        {cnn ? <select aria-label="Preset" value={cnn.presetId} disabled={playing} onChange={e => cnn.switchPreset(e.target.value as CnnPresetId | 'custom')}>
          {CNN_PRESET_IDS.map(id => <option key={id} value={id}>{CNN_PRESETS[id].name}</option>)}
          {cnn.customPreset && <option value="custom">{cnn.customPreset.name}</option>}
          {cnn.presetId === 'cnn_benchmark' && <option value="cnn_benchmark">Dev benchmark 16×16</option>}
        </select> : rnn ? <select aria-label="Preset" value={rnn.presetId} disabled={playing} onChange={e => rnn.switchPreset(e.target.value as RnnPresetId | 'custom')}>
          {(Object.keys(RNN_PRESETS) as RnnPresetId[]).map(id => <option key={id} value={id}>{RNN_PRESETS[id].name}</option>)}
          {rnn.customPreset && <option value="custom">{rnn.customPreset.name}</option>}
          {rnn.presetId === 'rnn_benchmark' && <option value="rnn_benchmark">Dev benchmark LSTM 16 × 12</option>}
        </select> : tf ? <select aria-label="Preset" value={tf.presetId} disabled={playing} onChange={e => tf.switchPreset(e.target.value as TfPresetId | 'custom')}>
          {(Object.keys(TF_PRESETS) as TfPresetId[]).map(id => <option key={id} value={id}>{TF_PRESETS[id].name}</option>)}
          {tf.customPreset && <option value="custom">{tf.customPreset.name}</option>}
          {tf.presetId === 'tf_benchmark' && <option value="tf_benchmark">Dev benchmark 2 blocks × T 12</option>}
          <option value="gpt2" disabled title="Phase 5b: needs a separate model download">GPT-2 Small Explorer (Phase 5b)</option>
        </select> : <select aria-label="Preset" value={mlp!.presetId} disabled={playing} onChange={e => mlp!.switchPreset(e.target.value as PresetId)}>
          {PRESET_IDS.map(id => <option key={id} value={id}>{PRESETS[id].name}</option>)}
          {mlp!.customPreset && <option value="custom">{mlp!.customPreset.name}</option>}
        </select>}</label>
      <div className="seg">
        <button className={`btn ${(!walkNow && (s === 'IDLE' || s === 'UPDATED')) ? 'next' : ''}`} disabled={!(s === 'IDLE' || s === 'UPDATED')} onClick={() => stepPhase(sim, 'forward')} title="Step 1: forward pass on the active sample">Forward</button>
        <button className={`btn ${(!walkNow && (s === 'FORWARDED' && !infer)) ? 'next' : ''}`} disabled={s !== 'FORWARDED' || infer} onClick={() => stepPhase(sim, 'loss')} title={noTrain ?? 'Step 2: compute the loss (after Forward)'}>Loss</button>
        <button className={`btn bwd ${(!walkNow && (s === 'LOSS_COMPUTED')) ? 'next' : ''}`} disabled={s !== 'LOSS_COMPUTED'} onClick={() => stepPhase(sim, 'backward')} title={noTrain ?? 'Step 3: backpropagation (after Loss)'}>Backward</button>
        <button className={`btn ${(!walkNow && (s === 'BACKWARDED')) ? 'next' : ''}`} disabled={s !== 'BACKWARDED'} onClick={() => stepPhase(sim, 'update')} title={noTrain ?? 'Step 4: apply gradient descent (after Backward)'}>Update Weights</button>
      </div>
      {playing ? <button className="btn primary" onClick={() => sim.pause()}>❚❚ Pause</button>
        : <button className="btn primary" disabled={s === 'DIVERGED' || !hasDense || infer} title={noTrain} onClick={() => { if (sim.playSpeed === 'layer') goNext(); else { finishWalk(sim); sim.play(); } }}>▶ Play</button>}
      <div className="seg" role="radiogroup" aria-label="Speed">
        {(['layer', '10x', 'fast'] as PlaySpeed[]).map(sp => <button key={sp} role="radio" aria-checked={sim.playSpeed === sp} className={`btn ${sim.playSpeed === sp ? 'on' : ''}`} disabled={playing && sp === 'layer'} onClick={() => sim.setSpeed(sp)} title={sp === 'layer' ? `Play computes one ${rnn ? 'timestep' : 'layer'} and stops; press Next for the next one` : sp === '10x' ? 'Ten training steps per frame' : 'As many training steps as fit in each frame (up to 100)'}>{sp === 'layer' ? (rnn ? 'By step' : 'By layer') : sp === 'fast' ? 'Fast' : sp}</button>)}
      </div>
      <span className="grow" />
      <label className="chip"><small>Loss</small>
        {!mlp ? <select aria-label="Loss function" value="cce" disabled title={tf ? 'The Transformer predicts the next token at every position: Softmax over the vocabulary and categorical cross-entropy, averaged over the scored positions' : rnn ? 'RNN presets end in Dense + Softmax at every step and use categorical cross-entropy, averaged over the scored steps' : 'CNN presets end in Dense + Softmax and use categorical cross-entropy'}><option value="cce">cce</option></select>
          : <select aria-label="Loss function" value={mlp.lossFunction} disabled={playing} onChange={e => mlp.setLoss(e.target.value as 'mse' | 'bce')}>
          <option value="mse">MSE</option><option value="bce">BCE</option>
        </select>}</label>
    </div>
    <div className="row">
      <span className="eta"><label htmlFor="eta" style={{ fontStyle: 'italic', fontFamily: 'Times New Roman, serif', fontSize: 16 }}>η</label>
        <input id="eta" type="range" min={LOG_MIN} max={LOG_MAX} step={0.001} list="etaTicks" value={Math.log10(sim.learningRate)}
          aria-valuetext={`learning rate ${sim.learningRate}`} onChange={e => sim.setLearningRate(+Math.pow(10, +e.target.value).toPrecision(3))} />
        <datalist id="etaTicks"><option value={Math.log10(0.5)} /></datalist>
        <output htmlFor="eta">{sim.learningRate < 0.01 ? sim.learningRate.toFixed(4) : sim.learningRate.toFixed(3)}</output></span>
      {rnn ? <span title="Global-norm clipping: if the gradient's overall size is above 5, scale every gradient down so it is exactly 5"><Toggle on={rnn.gradClip !== null} disabled={playing} onClick={() => rnn.toggleClip()}>Gradient clipping (5.0)</Toggle></span>
        : tf ? null : <Toggle on={sim.pauseOnFirstDeadNeuron} disabled={infer} onClick={() => sim.togglePauseDead()}>Pause on first Dead {cnn ? 'filter' : 'neuron'}</Toggle>}
      <Toggle on={sim.backwardOverlayEnabled} onClick={() => sim.toggleOverlay()}>Backward overlay</Toggle>
      <button className="btn" disabled={infer || playing} onClick={() => sim.resetWeights()} title={cnn || rnn || tf ? 'Restore the preset\'s literal weights' : sim.matchesPreset ? 'Restore the preset\'s literal weights' : 'Re-draw weights from the seed'}>Reset Weights</button>
      <button className="btn" disabled={sim.pristine || playing} onClick={() => sim.restorePreset()}>Restore Preset</button>
      <span className="grow" />
      <button className="btn" disabled={playing} onClick={() => openDialog('upload')}>Upload…</button>
      <button className="btn" disabled={playing} onClick={() => openDialog('arch')}>Architecture…</button>
      <button className="btn" disabled={playing} onClick={() => openDialog('json')}>Export / Import</button>
      <button className="btn" onClick={() => openDialog('guide')}>Guide</button>
    </div>
    <div className="row" style={{ height: 20 }}>
      <span className="hint grow" title={sim.preset.whatToTry}>What to try: {sim.preset.whatToTry}</span>
      <span className="nextstep" aria-live="polite">{walkNow ? `Current ${rnn ? 'timestep' : 'layer'}: ${unitName(sim, walkNow.k)}. Press Next for the next one` : infer ? 'Inference only: draw a digit or pick an example' : ({ IDLE: 'Next step: press Forward', FORWARDED: 'Next step: press Loss', LOSS_COMPUTED: 'Next step: press Backward', BACKWARDED: 'Next step: press Update Weights', UPDATED: 'Step done. Press Forward for the next sample', PLAYING: 'Training: Forward → Loss → Backward → Update run on every step', DIVERGED: 'Training diverged: press Reset Weights' } as Record<string, string>)[s]}</span>
      <span className={`state ${s}`}>{s}</span>
      {(() => {
        const mv = nextMove(sim);
        return <div className="seg lnav" role="group" aria-label="Train one layer at a time">
          <button className="btn" disabled={!canBack(sim)} onClick={goBack} title="Undo the last move">◀ Back</button>
          <button className={`btn ${mv ? 'next' : ''}`} disabled={!mv} onClick={goNext} title={mv ? (mv.kind === 'sample' ? 'Score this sample, backpropagate and update the weights, then start the next sample at the input' : `Move to ${mv.label} and calculate it`) : noTrain ?? 'Pause first'}>Next{mv ? `: ${mv.label}` : ''} ▶</button>
        </div>;
      })()}
      <nav className="crumb" aria-label="Breadcrumb">{crumb ? <>{cnn && 'CNN › '}{rnn && 'RNN › '}{tf && 'Transformer › '}<button onClick={onZoomOut}>Full Network</button> › <b>{crumb}</b></> : <>{cnn && 'CNN › '}{rnn && 'RNN › '}{tf && 'Transformer › '}<b>Full Network</b></>}</nav>
    </div>
  </header>;
}
