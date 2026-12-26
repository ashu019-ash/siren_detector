export type DirectionMode = 'left' | 'center' | 'right';
export type MotionMode = 'approaching' | 'receding' | 'flat';

export const PIPELINE_CONFIG = {
  sampleRateHz: 22050,
  windowSeconds: 2.0,
  hopSeconds: 0.5,
  nMels: 128,
  nMfcc: 40,
  bandpassHz: '400–3000 Hz',
  warnConfidence: 0.8,
  warnConsecutiveWindows: 3,
  motionThresholdDbPerS: 0.5,
  ambientGateDbfs: -44.35,
} as const;

export const TEST_FOLD_METRICS = {
  model: 'keras_nn (v1)',
  accuracy: 0.9571,
  precision: 0.8667,
  recall: 0.9286,
  f1: 0.8966,
  falseAlarmRate: 0.0357,
  trafficWindows: 224,
  sirenWindows: 56,
  confusionMatrix: {
    tn: 216,
    fp: 8,
    fn: 4,
    tp: 52,
  },
} as const;

export const VALIDATION_COMPARISON = [
  {
    model: 'Random Forest (baseline)',
    accuracy: 0.9357,
    precision: 0.7714,
    recall: 0.9643,
    f1: 0.8571,
    falseAlarmRate: 0.0714,
    selected: false,
  },
  {
    model: 'Keras NN (selected)',
    accuracy: 0.9429,
    precision: 0.7857,
    recall: 0.9821,
    f1: 0.8730,
    falseAlarmRate: 0.0670,
    selected: true,
  },
] as const;

export const SYNTHETIC_BENCHMARKS = {
  motion: {
    totalClips: 90,
    overall: 0.9889,
    approaching: 1.0,
    receding: 1.0,
    flat: 0.9667,
  },
  direction: {
    totalClips: 90,
    overall: 1.0,
    left: 1.0,
    right: 1.0,
    center: 1.0,
  },
  latency: {
    windowsEvaluated: 1080,
    meanMs: 25.82,
    p95Ms: 26.73,
  },
} as const;

export const MODEL_EXPERIMENTS = [
  {
    version: 'v1 (final)',
    trafficWindows: 224,
    sirenWindows: 56,
    precision: 0.8667,
    recall: 0.9286,
    f1: 0.8966,
    far: 0.0357,
    note: 'Highest recall & F1 on held-out ESC-50 Fold 5',
  },
  {
    version: 'v2 (wider negative)',
    trafficWindows: 1120,
    sirenWindows: 56,
    precision: 0.5741,
    recall: 0.5536,
    f1: 0.5636,
    far: 0.0205,
    note: 'Broader negative class reduced siren recall',
  },
  {
    version: 'v3',
    trafficWindows: 952,
    sirenWindows: 56,
    precision: 0.8444,
    recall: 0.6786,
    f1: 0.7525,
    far: 0.0074,
    note: 'Lowest false-alarm rate, lower recall than v1',
  },
] as const;

export const PIPELINE_STAGES = [
  {
    step: '01',
    title: 'CircularBuffer & Bandpass',
    module: 'src/buffers.py · src/preprocessing.py',
    description:
      'Maintains a rolling 2.0 s stereo window every 0.5 s at 22,050 Hz, applying a 400–3000 Hz bandpass filter and extracting 128 Mel bands + 40 MFCCs.',
    badge: '400–3000 Hz',
  },
  {
    step: '02',
    title: 'Keras NN Siren Classifier',
    module: 'src/model.py · models/siren_nn.keras',
    description:
      'Distinguishes emergency sirens from urban traffic (car horn, engine, train, helicopter) with 95.71% test accuracy and 25.82 ms mean window latency.',
    badge: '92.86% Recall',
  },
  {
    step: '03',
    title: 'Radial Motion & Stereo Direction',
    module: 'src/motion.py · src/direction.py',
    description:
      'Tracks RMS energy slope (dB/s) across >= 4 consecutive siren windows (±0.5 dB/s) and computes stereo ILD + GCC-PHAT ITD for left/right/center localization.',
    badge: 'ILD + GCC-PHAT',
  },
  {
    step: '04',
    title: 'Calibrated Warning Gate',
    module: 'src/pipeline.py · models/live_calibration.json',
    description:
      'EmergencyDetector raises an alert only when confidence > 0.8 for >= 3 consecutive windows while approaching, gated above the -44.35 dBFS ambient floor.',
    badge: 'Conf > 0.8 × 3',
  },
] as const;
