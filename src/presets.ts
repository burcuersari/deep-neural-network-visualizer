import type { ActivationType, DataSample, DenseLayer, LossType } from './engine.ts';
export type BuiltinPresetId = 'xor_convergence' | 'dying_relu_demo' | 'linear_regression';
export type PresetId = BuiltinPresetId | 'custom';

export interface DatasetMeta { columns?: { inputs: string[]; targets: string[] }; classes?: string[]; scaling?: { inputs?: [number, number][]; targets?: [number, number][] } }
export interface DatasetConfig { id: PresetId | 'custom'; name: string; samples: DataSample[]; meta?: DatasetMeta }
export interface PresetDefinition {
  id: PresetId; name: string; whatToTry: string;
  defaultLearningRate: number; defaultLossFunction: LossType; defaultPauseOnFirstDead: boolean;
  defaultSeed: number; convergenceLoss: number; dataset: DatasetConfig;
  inputDim: number; initialLayers: DenseLayer[]; phase: 1 | 2;
  modelName?: string;
}
const dense = (id: string, name: string, kind: 'hidden' | 'output', inputDim: number, activation: ActivationType, biasInit: number | 'auto', weights: number[][], biases: number[]): DenseLayer =>
  ({ id, name, kind, inputDim, outputDim: weights.length, activation, initialization: 'auto', biasInit, weights, biases });

const XOR: DataSample[] = [{ x: [0, 0], y: [0] }, { x: [0, 1], y: [1] }, { x: [1, 0], y: [1] }, { x: [1, 1], y: [0] }];

// Literal weights verified by tests/gates.ts (seed search in tests/search.ts):
//  xor_convergence: Full-Dataset Loss < 0.01 at epoch 159 (gate: ≤ 4,000)
//  dying_relu_demo: Layer 1 neuron 3 dies at update #56 (epoch 14) (gate: ≤ 200), no divergence before
export const PRESETS: Record<BuiltinPresetId, PresetDefinition> = {
  xor_convergence: {
    id: 'xor_convergence', name: 'XOR Convergence', phase: 1,
    whatToTry: 'Press Play (10x), watch the loss chart drop below 0.01, then click Layer 1.',
    defaultLearningRate: 0.5, defaultLossFunction: 'mse', defaultPauseOnFirstDead: false, defaultSeed: 27, convergenceLoss: 0.01,
    dataset: { id: 'xor_convergence', name: 'XOR', samples: XOR }, inputDim: 2,
    initialLayers: [
      dense('L1', 'Layer 1', 'hidden', 2, 'relu', 0.1, [[1.002, 0.167], [0.101, 0.181], [0.113, 1.883], [0.665, 0.434]], [0.1, 0.1, 0.1, 0.1]),
      dense('L2', 'Layer 2', 'output', 4, 'sigmoid', 0, [[-0.711, -0.085, -0.628, -0.059]], [0]),
    ],
  },
  dying_relu_demo: {
    id: 'dying_relu_demo', name: 'Dying ReLU Demo', phase: 1,
    whatToTry: 'Press Play — it auto-pauses the instant a ReLU neuron dies so you can inspect the exact ΔW update that killed it.',
    defaultLearningRate: 3.5, defaultLossFunction: 'mse', defaultPauseOnFirstDead: true, defaultSeed: 123, convergenceLoss: 0.01,
    dataset: { id: 'dying_relu_demo', name: 'XOR', samples: XOR }, inputDim: 2,
    initialLayers: [
      dense('L1', 'Layer 1', 'hidden', 2, 'relu', 0, [[0.764, 1.585], [0.137, 1.161], [0.486, -0.841], [1.802, -0.86]], [0, 0, 0, 0]),
      dense('L2', 'Layer 2', 'output', 4, 'sigmoid', 0, [[-0.932, 0.599, 0.872, -0.051]], [0]),
    ],
  },
  linear_regression: {
    id: 'linear_regression', name: '2D Linear Regression', phase: 2,
    whatToTry: 'One linear neuron learns y = 2·a₁ − a₂ + 0.5. Press Play, then open Layer 1 and watch W and b approach 2, −1 and 0.5.',
    defaultLearningRate: 0.05, defaultLossFunction: 'mse', defaultPauseOnFirstDead: false, defaultSeed: 7, convergenceLoss: 0.001,
    dataset: {
      id: 'linear_regression', name: 'Plane y = 2a₁ − a₂ + 0.5',
      samples: [[0, 0], [1, 0], [0, 1], [1, 1], [-1, 0.5], [0.5, -1]].map(x => ({ x, y: [Math.round((2 * x[0] - x[1] + 0.5) * 1000) / 1000] })),
    }, inputDim: 2,
    initialLayers: [dense('L1', 'Layer 1', 'output', 2, 'linear', 0, [[0.312, -0.457]], [0])],
  },
};
export const PRESET_IDS: BuiltinPresetId[] = ['xor_convergence', 'dying_relu_demo', 'linear_regression'];
