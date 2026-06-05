import { createFileRoute } from "@tanstack/react-router";
import { useMemo, useState } from "react";
import metrics from "@/data/metrics.json";
import { featureNames, scoreTransaction } from "@/lib/scorer";

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "FraudGuard — Credit Card Fraud Detection" },
      { name: "description", content: "ML-powered fraud detection: logistic regression + random forest trained on PCA features with SMOTE oversampling. Score transactions live." },
      { property: "og:title", content: "FraudGuard — Credit Card Fraud Detection" },
      { property: "og:description", content: "Live fraud scoring with logistic regression, random forest, SMOTE, precision/recall/F1/AUPRC." },
    ],
  }),
  component: Index,
});

type Sample = Record<string, number> & { _actual: number };
const samples = metrics.samples as Sample[];
const lr = metrics.models.logistic_regression;
const rf = metrics.models.random_forest;
const ds = metrics.dataset;

function fmt(n: number, d = 4) { return n.toFixed(d); }
function fmtInt(n: number) { return n.toLocaleString(); }
function pct(n: number) { return (n * 100).toFixed(3) + "%"; }

function MetricCard({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="rounded-xl border border-border bg-card p-5" style={{ background: "var(--gradient-card)" }}>
      <div className="text-xs uppercase tracking-wider text-muted-foreground">{label}</div>
      <div className="mt-2 text-3xl font-semibold text-foreground tabular-nums">{value}</div>
      {sub && <div className="mt-1 text-xs text-muted-foreground">{sub}</div>}
    </div>
  );
}

function ConfusionMatrix({ cm, title }: { cm: number[][]; title: string }) {
  const max = Math.max(...cm.flat());
  const labels = [["TN", "FP"], ["FN", "TP"]];
  return (
    <div className="rounded-xl border border-border bg-card p-5">
      <div className="mb-3 text-sm font-medium text-foreground">{title}</div>
      <div className="grid grid-cols-[auto_1fr_1fr] gap-1 text-xs">
        <div />
        <div className="text-center text-muted-foreground">Pred Genuine</div>
        <div className="text-center text-muted-foreground">Pred Fraud</div>
        {cm.map((row, i) => (
          <>
            <div key={`l${i}`} className="flex items-center text-muted-foreground">
              {i === 0 ? "Actual Genuine" : "Actual Fraud"}
            </div>
            {row.map((v, j) => {
              const intensity = v / max;
              return (
                <div
                  key={`${i}-${j}`}
                  className="flex flex-col items-center justify-center rounded-md py-4"
                  style={{
                    background: `color-mix(in oklab, var(--primary) ${intensity * 70}%, var(--card))`,
                  }}
                >
                  <div className="text-lg font-semibold tabular-nums text-foreground">{fmtInt(v)}</div>
                  <div className="text-[10px] text-muted-foreground">{labels[i][j]}</div>
                </div>
              );
            })}
          </>
        ))}
      </div>
    </div>
  );
}

function PRCurveChart() {
  const series = [
    { name: "Logistic Regression", color: "oklch(0.7 0.18 155)", data: lr.pr_curve, auprc: lr.auprc },
    { name: "Random Forest", color: "oklch(0.62 0.2 295)", data: rf.pr_curve, auprc: rf.auprc },
  ];
  const W = 520, H = 280, PAD = 36;
  const xs = (r: number) => PAD + r * (W - PAD - 10);
  const ys = (p: number) => H - PAD - p * (H - PAD - 10);
  return (
    <div className="rounded-xl border border-border bg-card p-5">
      <div className="mb-3 flex items-center justify-between">
        <div className="text-sm font-medium text-foreground">Precision–Recall Curves</div>
        <div className="flex gap-3 text-xs">
          {series.map((s) => (
            <div key={s.name} className="flex items-center gap-1.5 text-muted-foreground">
              <span className="inline-block h-2 w-3 rounded-sm" style={{ background: s.color }} />
              {s.name} <span className="tabular-nums text-foreground">{fmt(s.auprc, 3)}</span>
            </div>
          ))}
        </div>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full">
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t}>
            <line x1={xs(t)} y1={PAD} x2={xs(t)} y2={H - PAD} stroke="oklch(0.3 0.025 260)" strokeDasharray="2 4" />
            <line x1={PAD} y1={ys(t)} x2={W - 10} y2={ys(t)} stroke="oklch(0.3 0.025 260)" strokeDasharray="2 4" />
            <text x={xs(t)} y={H - PAD + 14} fontSize="10" fill="oklch(0.7 0.02 255)" textAnchor="middle">{t}</text>
            <text x={PAD - 6} y={ys(t) + 3} fontSize="10" fill="oklch(0.7 0.02 255)" textAnchor="end">{t}</text>
          </g>
        ))}
        {series.map((s) => {
          const pts = s.data.recall.map((r: number, i: number) => `${xs(r)},${ys(s.data.precision[i])}`).join(" ");
          return <polyline key={s.name} fill="none" stroke={s.color} strokeWidth="2" points={pts} />;
        })}
        <text x={W / 2} y={H - 4} fontSize="11" fill="oklch(0.7 0.02 255)" textAnchor="middle">Recall</text>
        <text x={10} y={H / 2} fontSize="11" fill="oklch(0.7 0.02 255)" transform={`rotate(-90 12 ${H / 2})`}>Precision</text>
      </svg>
    </div>
  );
}

function Scorer() {
  const [input, setInput] = useState<Record<string, number>>(() => {
    const init: Record<string, number> = {};
    featureNames.forEach((f) => (init[f] = 0));
    init["Amount"] = 100;
    init["Time"] = 50000;
    return init;
  });
  const [actualLabel, setActualLabel] = useState<number | null>(null);
  const result = useMemo(() => scoreTransaction(input), [input]);

  const loadSample = (s: Sample) => {
    const next: Record<string, number> = {};
    featureNames.forEach((f) => (next[f] = s[f] ?? 0));
    setInput(next);
    setActualLabel(s._actual);
  };

  const reset = () => {
    const next: Record<string, number> = {};
    featureNames.forEach((f) => (next[f] = 0));
    next["Amount"] = 100; next["Time"] = 50000;
    setInput(next); setActualLabel(null);
  };

  const pct100 = (result.probability * 100).toFixed(2);
  return (
    <div className="rounded-2xl border border-border bg-card p-6" style={{ background: "var(--gradient-card)" }}>
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="text-xl font-semibold text-foreground">Live Transaction Scorer</h2>
          <p className="mt-1 text-sm text-muted-foreground">
            Logistic regression model runs in your browser using exported coefficients & StandardScaler.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          {samples.map((s, i) => (
            <button
              key={i}
              onClick={() => loadSample(s)}
              className="rounded-md border border-border bg-secondary px-3 py-1.5 text-xs text-secondary-foreground transition hover:border-primary hover:text-primary"
            >
              {s._actual === 1 ? "⚠ Fraud" : "✓ Genuine"} sample {i + 1}
            </button>
          ))}
          <button onClick={reset} className="rounded-md border border-border px-3 py-1.5 text-xs text-muted-foreground hover:text-foreground">Reset</button>
        </div>
      </div>

      <div className="mt-6 grid gap-6 lg:grid-cols-[1fr_320px]">
        <div>
          <div className="grid max-h-[420px] grid-cols-2 gap-3 overflow-y-auto pr-2 sm:grid-cols-3 md:grid-cols-4">
            {featureNames.map((f) => (
              <label key={f} className="flex flex-col gap-1">
                <span className="text-[11px] uppercase tracking-wider text-muted-foreground">{f}</span>
                <input
                  type="number"
                  step="0.01"
                  value={Number.isFinite(input[f]) ? input[f] : 0}
                  onChange={(e) => setInput({ ...input, [f]: parseFloat(e.target.value) || 0 })}
                  className="rounded-md border border-border bg-input/40 px-2 py-1.5 text-sm text-foreground tabular-nums outline-none focus:border-primary"
                />
              </label>
            ))}
          </div>
        </div>

        <div className="flex flex-col gap-4">
          <div
            className="rounded-xl border p-5 text-center"
            style={{
              borderColor: result.isFraud ? "var(--destructive)" : "var(--success)",
              background: `color-mix(in oklab, ${result.isFraud ? "var(--destructive)" : "var(--success)"} 12%, var(--card))`,
            }}
          >
            <div className="text-xs uppercase tracking-wider text-muted-foreground">Prediction</div>
            <div className="mt-2 text-2xl font-bold" style={{ color: result.isFraud ? "var(--destructive)" : "var(--success)" }}>
              {result.isFraud ? "FRAUDULENT" : "GENUINE"}
            </div>
            <div className="mt-3 text-xs text-muted-foreground">Fraud probability</div>
            <div className="text-3xl font-semibold tabular-nums text-foreground">{pct100}%</div>
            <div className="mt-3 h-2 overflow-hidden rounded-full bg-secondary">
              <div
                className="h-full transition-all"
                style={{
                  width: `${pct100}%`,
                  background: result.isFraud ? "var(--destructive)" : "var(--success)",
                }}
              />
            </div>
            {actualLabel !== null && (
              <div className="mt-3 text-xs text-muted-foreground">
                Ground truth: <span className="font-medium text-foreground">{actualLabel === 1 ? "Fraud" : "Genuine"}</span>
                {" · "}
                <span style={{ color: (actualLabel === 1) === result.isFraud ? "var(--success)" : "var(--destructive)" }}>
                  {(actualLabel === 1) === result.isFraud ? "correct" : "incorrect"}
                </span>
              </div>
            )}
          </div>
          <div className="rounded-xl border border-border bg-card/60 p-4 text-xs text-muted-foreground">
            <div>Logit: <span className="tabular-nums text-foreground">{fmt(result.logit, 3)}</span></div>
            <div>Threshold: 0.50</div>
            <div className="mt-2">For full ensemble accuracy use the Random Forest (AUPRC {fmt(rf.auprc, 3)}) trained offline.</div>
          </div>
        </div>
      </div>
    </div>
  );
}

function ModelSection({ name, m, accent }: { name: string; m: typeof lr; accent: string }) {
  return (
    <div className="rounded-2xl border border-border bg-card p-6">
      <div className="flex items-center justify-between">
        <h3 className="text-lg font-semibold text-foreground">{name}</h3>
        <span className="rounded-full px-2.5 py-0.5 text-[10px] uppercase tracking-wider"
          style={{ background: `color-mix(in oklab, ${accent} 20%, transparent)`, color: accent }}>
          {name === "Random Forest" ? "200 trees · depth 12" : "SMOTE + L2"}
        </span>
      </div>
      <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-5">
        {[
          ["Precision", m.precision],
          ["Recall", m.recall],
          ["F1", m.f1],
          ["AUPRC", m.auprc],
          ["ROC-AUC", m.roc_auc],
        ].map(([k, v]) => (
          <div key={k as string} className="rounded-lg border border-border bg-secondary/40 p-3">
            <div className="text-[10px] uppercase tracking-wider text-muted-foreground">{k}</div>
            <div className="mt-1 text-lg font-semibold tabular-nums text-foreground">{fmt(v as number, 4)}</div>
          </div>
        ))}
      </div>
      <div className="mt-4">
        <ConfusionMatrix cm={m.confusion_matrix} title="Confusion Matrix (test set)" />
      </div>
    </div>
  );
}

function Index() {
  return (
    <div className="min-h-screen bg-background">
      {/* Hero */}
      <header className="border-b border-border">
        <div className="mx-auto max-w-6xl px-6 py-12">
          <div className="flex items-center gap-2 text-xs uppercase tracking-widest text-muted-foreground">
            <span className="inline-block h-1.5 w-1.5 rounded-full" style={{ background: "var(--primary)" }} />
            FraudGuard ML Pipeline
          </div>
          <h1 className="mt-3 text-4xl font-bold tracking-tight text-foreground sm:text-5xl">
            Credit card fraud detection,
            <span className="block bg-clip-text text-transparent" style={{ backgroundImage: "var(--gradient-hero)" }}>
              trained, evaluated, and live.
            </span>
          </h1>
          <p className="mt-4 max-w-2xl text-base text-muted-foreground">
            Preprocessed and normalized with StandardScaler, balanced via SMOTE oversampling, and trained with
            Logistic Regression and Random Forest. Evaluated on a held-out test set with precision, recall, F1, and AUPRC.
          </p>
          <div className="mt-6 flex flex-wrap gap-2 text-xs">
            {["StandardScaler", "SMOTE", "Logistic Regression", "Random Forest", "Stratified split"].map((c) => (
              <span key={c} className="rounded-full border border-border bg-card px-3 py-1 text-muted-foreground">{c}</span>
            ))}
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl space-y-8 px-6 py-10">
        {/* Dataset stats */}
        <section>
          <h2 className="mb-4 text-sm font-medium uppercase tracking-wider text-muted-foreground">Dataset</h2>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <MetricCard label="Transactions" value={fmtInt(ds.total)} sub="2-day window" />
            <MetricCard label="Fraudulent" value={fmtInt(ds.fraud)} sub={pct(ds.fraud_rate) + " of total"} />
            <MetricCard label="Train / Test" value={`${fmtInt(ds.train_size)} / ${fmtInt(ds.test_size)}`} sub="Stratified 75/25" />
            <MetricCard label="After SMOTE" value={fmtInt(ds.after_smote.fraud)} sub="balanced with genuine" />
          </div>
        </section>

        {/* Scorer */}
        <section><Scorer /></section>

        {/* PR curves */}
        <section><PRCurveChart /></section>

        {/* Per-model details */}
        <section className="grid gap-6 lg:grid-cols-2">
          <ModelSection name="Logistic Regression" m={lr} accent="oklch(0.7 0.18 155)" />
          <ModelSection name="Random Forest" m={rf} accent="oklch(0.62 0.2 295)" />
        </section>

        <section className="rounded-2xl border border-border bg-card p-6 text-sm text-muted-foreground">
          <h3 className="text-base font-semibold text-foreground">Pipeline summary</h3>
          <ol className="mt-3 list-decimal space-y-1 pl-5">
            <li>Load transactions (Time, V1–V28 PCA features, Amount, Class).</li>
            <li>Stratified train/test split preserves the fraud ratio.</li>
            <li>StandardScaler fit on train, applied to both splits.</li>
            <li>SMOTE oversampling on training data only — never on the test set.</li>
            <li>Train Logistic Regression and Random Forest; predict probabilities.</li>
            <li>Evaluate with precision, recall, F1, AUPRC, ROC-AUC (AUPRC is the headline metric for this imbalance).</li>
          </ol>
        </section>

        <footer className="pt-6 text-center text-xs text-muted-foreground">
          Demo synthetic dataset mimicking the Kaggle ULB credit-card fraud schema. Trained offline in scikit-learn; LR coefficients exported for in-browser scoring.
        </footer>
      </main>
    </div>
  );
}
