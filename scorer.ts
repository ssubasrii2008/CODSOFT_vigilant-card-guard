import model from "@/data/model.json";

export type ModelInput = Record<string, number>;

export function scoreTransaction(input: ModelInput): { probability: number; isFraud: boolean; logit: number } {
  const { feature_names, scaler_mean, scaler_scale, lr_coef, lr_intercept, threshold } = model;
  let logit = lr_intercept;
  for (let i = 0; i < feature_names.length; i++) {
    const name = feature_names[i];
    const raw = input[name] ?? 0;
    const scaled = (raw - scaler_mean[i]) / scaler_scale[i];
    logit += scaled * lr_coef[i];
  }
  const probability = 1 / (1 + Math.exp(-logit));
  return { probability, isFraud: probability >= threshold, logit };
}

export const featureNames = model.feature_names as string[];