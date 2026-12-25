import type {Detection} from "./types";

export type Example = {name: string; vector: number[]};
export type Match = {name: string; similarity: number};

export function similarity(a: number[], b: number[]) {
  // The worker returns L2-normalized descriptors. The dot product is cosine similarity.
  let score = 0;
  for (let i = 0; i < a.length; i++) score += a[i] * b[i];
  return Math.min(1, score);
}

export function matchItem(vector: number[], examples: Example[]): Match | null {
  let negative = -1;
  const groups = new Map<string, number[]>();
  for (const example of examples) {
    const score = similarity(example.vector, vector);
    if (!example.name) negative = Math.max(negative, score);
    else {
      const scores = groups.get(example.name) ?? [];
      scores.push(score);
      groups.set(example.name, scores);
    }
  }
  if (negative < 0 || !Number.isFinite(negative)) return null;
  let best: Match | null = null;
  let runnerUp = negative;
  for (const [name, scores] of groups) {
    scores.sort((a, b) => b - a);
    // Incomplete sets can veto ambiguous matches, but cannot win.
    if (scores.length < 3) {
      runnerUp = Math.max(runnerUp, scores[0]);
      continue;
    }
    const score = (scores[0] + scores[1]) / 2;
    if (!best || score > best.similarity) {
      if (best) runnerUp = Math.max(runnerUp, best.similarity);
      best = {name, similarity: score};
    } else runnerUp = Math.max(runnerUp, score);
  }
  // Conservative starting rules, not calibrated probabilities.
  return best && best.similarity >= 0.8 && best.similarity - runnerUp >= 0.07 ? best : null;
}

function overlap(a: number[], b: number[]) {
  const x = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const y = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const area = (r: number[]) => (r[2] - r[0]) * (r[3] - r[1]);
  return x * y / (area(a) + area(b) - x * y);
}

export function stableBoxes(previous: Detection[], current: Detection[]) {
  const remaining = previous.slice();
  return current.filter(d => {
    const index = remaining.findIndex(p => p.label === d.label && p.track === d.track &&
      (d.track != null || overlap(p.box, d.box) >= 0.35));
    if (index < 0) return false;
    remaining.splice(index, 1);
    return true;
  });
}

export type ClassVote = {label: string; score: number; margin: number};

// A user-selected target is a constraint, never a label to apply automatically.
export function namedMatch(target: string, previous?: ClassVote, current?: ClassVote) {
  const name = target.trim().toLowerCase();
  return name !== "" && [previous, current].every(p => p &&
    p.label.toLowerCase() === name && p.score >= 0.25 && p.margin >= 0.1);
}
