/**
 * مصنّف KNN بسيط (بدون مكتبات). بيتخزن في assets/model/knn-samples.json بالشكل:
 * { "version": 1, "k": 5, "labels": ["مرحبا", ...], "samples": [[63 رقم], ...] }
 */

function distance(a, b) {
  let sum = 0;
  const length = Math.min(a.length, b.length);
  for (let i = 0; i < length; i++) {
    const diff = a[i] - b[i];
    sum += diff * diff;
  }
  return Math.sqrt(sum);
}

export class KnnClassifier {
  constructor(k = 5) {
    this.k = k;
    this.samples = [];
    this.labels = [];
  }

  get size() {
    return this.samples.length;
  }

  add(features, label) {
    this.samples.push(Array.from(features));
    this.labels.push(label);
  }

  load(data) {
    this.k = (data && data.k) || this.k;
    this.samples = ((data && data.samples) || []).map((sample) => Array.from(sample));
    this.labels = ((data && data.labels) || []).slice();
  }

  counts() {
    const counts = {};
    this.labels.forEach((label) => {
      counts[label] = (counts[label] || 0) + 1;
    });
    return counts;
  }

  removeLabel(label) {
    const samples = [];
    const labels = [];
    this.labels.forEach((current, index) => {
      if (current !== label) {
        samples.push(this.samples[index]);
        labels.push(current);
      }
    });
    this.samples = samples;
    this.labels = labels;
  }

  clear() {
    this.samples = [];
    this.labels = [];
  }

  predict(features) {
    if (!this.size) return null;

    const neighbors = this.samples
      .map((sample, index) => ({ d: distance(sample, features), label: this.labels[index] }))
      .sort((a, b) => a.d - b.d)
      .slice(0, Math.min(this.k, this.size));

    const tally = new Map();
    neighbors.forEach(({ d, label }) => {
      const entry = tally.get(label) || { count: 0, nearest: Infinity };
      entry.count += 1;
      entry.nearest = Math.min(entry.nearest, d);
      tally.set(label, entry);
    });

    let best = null;
    tally.forEach((entry, label) => {
      if (!best || entry.count > best.count || (entry.count === best.count && entry.nearest < best.nearest)) {
        best = { label, count: entry.count, nearest: entry.nearest };
      }
    });

    return { label: best.label, confidence: best.count / neighbors.length, distance: best.nearest };
  }

  toJSON() {
    const round = (n) => Math.round(n * 10000) / 10000;
    return {
      version: 1,
      k: this.k,
      labels: this.labels,
      samples: this.samples.map((sample) => sample.map(round))
    };
  }
}