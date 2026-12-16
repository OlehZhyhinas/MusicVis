// Genetic operators: random genes, crossover, mutation. Every operator returns
// a repaired (valid, in-range) genome.

import {
  CARRIER_KINDS, CARRIER_SCHEMA, TONE_SCHEMA, PALETTE_KINDS, PALETTE_SCHEMAS, COST_BUDGET_MS, DEFORM_KINDS, DRAW_OPS, EMIT_KINDS, FLAME_VARIATIONS,
  FOLD_OPS, FUSE_SCHEMA, LOCI, LOCUS_KINDS, MATERIAL_KINDS, MAX_CHAIN, MAX_CHILD_BODIES, MAX_DRAW, MAX_REACTIONS,
  MAX_XFORMS, MOTION_KINDS, FEEL_SCHEMAS, REACTION_SCHEMA, MOTION_OPS, OP_KINDS, OP_SCHEMAS, PLACE_KINDS, SCHEMES, SHAPE_CLASS, SHAPE_KINDS,
  SHAPE_SCHEMAS, SIGNALS, UNIQUE_SHAPES, XFORM_DRIFT, XFORM_SPIN, BODY_GROUPS,
  cloneBody, cloneGenome, countKey, defaultParams, estimateCost, isDrawOp, isFoldPlace, isVarOp, locusSchema, reactable,
  repair, repairBody, repairXform, schemaFor, sdfCapable, stageFree,
  type BodyGene, type FlameVar, type FlameXformGene, type Gene, type GeneGroup, type Genome, type Locus, type OpGene,
  type OpKind, type ParamSpec, type Params, type ReactionGene, type Schema, type ShapeGene, type ShapeKind,
} from './genome';
import { crossChoreo, jitterChoreo, randomChoreo } from './genes/choreo';
import { repairRibbonPath, ribbonExtent, sampleRibbon } from './genes/ribbon';
import { compoundExtent, crossParts, jitterParts, randomParts, restructureParts } from './genes/compound';
import { crossAccent, jitterAccent, randomAccent } from './genes/accent';
import { crossDrift, jitterDrift, randomDrift } from './genes/drift';
import { crossHarmony, jitterHarmony, randomHarmony } from './genes/harmony';
import { crossGroove, jitterGroove, randomGroove } from './genes/groove';
import { crossTimbre, jitterTimbre, randomTimbre } from './genes/timbre';
import { crossDejaVu, jitterDejaVu, randomDejaVu } from './genes/dejavu';
import { crossLyrics, jitterLyrics, randomLyrics } from './genes/lyrics';

export type Rng = () => number;

export function mulberry32(seed: number): Rng {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const pick = <T>(rng: Rng, xs: readonly T[]): T => xs[Math.floor(rng() * xs.length) % xs.length];
const randInt = (rng: Rng, lo: number, hi: number) => lo + Math.floor(rng() * (hi - lo + 1));
function gauss(rng: Rng): number {
  const u = Math.max(1e-9, rng());
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
}

// ------------------------------------------------------------ params

function randomValue(s: ParamSpec, rng: Rng): number {
  if (s.choices) return pick(rng, s.choices);
  // genMin/genMax (e.g. a chain op's centre): random genomes draw from the narrower, tamer range;
  // min/max stay the wider range repair accepts from a hand-authored seed or an explicit edit.
  const lo = s.genMin ?? s.min, hi = s.genMax ?? s.max;
  let v: number;
  if (s.log && lo > 0) v = lo * Math.pow(hi / lo, rng());
  else v = lo + (hi - lo) * rng();
  return s.int ? Math.round(v) : v;
}

function jitterValue(v: number, s: ParamSpec, rng: Rng, amt: number): number {
  if (s.choices) {
    const i = Math.max(0, s.choices.indexOf(v));
    const j = Math.min(s.choices.length - 1, Math.max(0, i + (rng() < 0.5 ? -1 : 1)));
    return s.choices[j];
  }
  // genMin/genMax (e.g. a chain op's centre): mutation both steps and clamps within the narrower,
  // tamer range, same as random generation. min/max are only the range repair accepts unclamped
  // from a hand-authored value (a seed or an explicit edit), which mutation does not special-case.
  const gLo = s.genMin ?? s.min, gHi = s.genMax ?? s.max;
  if (s.int) return Math.round(Math.min(gHi, Math.max(gLo, v + (rng() < 0.5 ? -1 : 1) * Math.max(1, Math.round((gHi - gLo) * 0.15 * amt)))));
  let out: number;
  if (s.log && gLo > 0) out = Math.exp(Math.log(Math.max(v, gLo)) + gauss(rng) * 0.35 * amt * Math.log(gHi / gLo) * 0.3);
  else out = v + gauss(rng) * (gHi - gLo) * 0.12 * amt;
  return Math.min(gHi, Math.max(gLo, out));
}

/** Params that mutate only rarely (a placement's static turn changes the look wholesale). */
const RARE_KEYS = new Set(['angle', 'rings']);

function jitterParams(p: Params, schema: Schema, rng: Rng, amt: number, frac = 0.4): boolean {
  const keys = Object.keys(schema);
  if (!keys.length) return false;
  let touched = false;
  for (const k of keys) {
    if (rng() < (RARE_KEYS.has(k) ? frac * 0.15 : frac)) {
      p[k] = jitterValue(p[k] ?? schema[k].def, schema[k], rng, amt);
      touched = true;
    }
  }
  if (!touched) {
    const k = pick(rng, keys);
    p[k] = jitterValue(p[k] ?? schema[k].def, schema[k], rng, amt);
  }
  return true;
}

/** Blend two param sets: each key picked from either parent or interpolated. */
function mixParams(a: Params, b: Params, schema: Schema, rng: Rng): Params {
  const out: Params = {};
  for (const k of Object.keys(schema)) {
    const s = schema[k];
    const x = a[k] ?? s.def;
    const y = b[k] ?? s.def;
    const r = rng();
    if (s.choices || r < 0.5) out[k] = r < 0.25 || (s.choices && r < 0.5) ? x : y;
    else {
      const t = rng();
      out[k] = s.int ? Math.round(x + (y - x) * t) : x + (y - x) * t;
    }
  }
  return out;
}

function randomParams(schema: Schema, rng: Rng, spread = 0.6): Params {
  const out: Params = {};
  for (const k of Object.keys(schema)) {
    const s = schema[k];
    out[k] = rng() < spread ? randomValue(s, rng) : s.def;
  }
  return out;
}

/** Interpolation weight per gene, peaked at 0.5 (0.1..0.9). */
const midT = (rng: Rng) => 0.5 + (rng() + rng() - 1) * 0.4;

/** Same-kind morph of two param sets: numbers interpolate, switches come from either parent. */
export function morphParams(a: Params, b: Params, schema: Schema, rng: Rng): Params {
  const out: Params = {};
  for (const k of Object.keys(schema)) {
    const s = schema[k];
    const x = a[k] ?? s.def;
    const y = b[k] ?? s.def;
    if (s.choices) {
      out[k] = rng() < 0.5 ? x : y;
      continue;
    }
    const t = midT(rng);
    let v = s.log && s.min > 0 ? Math.exp(Math.log(Math.max(x, s.min)) * (1 - t) + Math.log(Math.max(y, s.min)) * t) : x + (y - x) * t;
    if (s.int) v = Math.round(v);
    out[k] = Math.min(s.max, Math.max(s.min, v));
  }
  return out;
}

// -------------------------------------------------------------- genes

const MOTION_WEIGHT = 3; // motion ops are the backbone; bias random picks toward them

export function randomOpKind(rng: Rng): OpKind {
  const r = rng() * (MOTION_OPS.length * MOTION_WEIGHT + FOLD_OPS.length + 12);
  if (r < MOTION_OPS.length * MOTION_WEIGHT) return MOTION_OPS[Math.floor(r / MOTION_WEIGHT)];
  if (r < MOTION_OPS.length * MOTION_WEIGHT + FOLD_OPS.length) return FOLD_OPS[Math.floor(r - MOTION_OPS.length * MOTION_WEIGHT)];
  return `v_${pick(rng, FLAME_VARIATIONS)}` as OpKind;
}

export function randomOp(rng: Rng, kind?: OpKind): OpGene {
  const op = kind ?? randomOpKind(rng);
  const p = randomParams(OP_SCHEMAS[op], rng, 0.5);
  const stage = stageFree(op) ? (isVarOp(op) ? (rng() < 0.6 ? 'warp' : 'view') : rng() < 0.75 ? 'view' : 'warp') : 'warp';
  const w = isVarOp(op) ? (stage === 'view' ? 0.2 + 0.6 * rng() : 0.1 + 0.5 * rng()) : 0.5 + 0.5 * rng();
  return { op, stage, w, p };
}

export function randomXform(rng: Rng): FlameXformGene {
  const ang = rng() * Math.PI * 2;
  const sc = 0.3 + 0.55 * rng();
  const sk = (rng() - 0.5) * 0.4;
  const vars: Partial<Record<FlameVar, number>> = {};
  const n = randInt(rng, 1, 2);
  for (let i = 0; i < n; i++) vars[pick(rng, FLAME_VARIATIONS)] = 0.3 + 0.7 * rng();
  const alt: Partial<Record<FlameVar, number>> | undefined = rng() < 0.5 ? { [pick(rng, FLAME_VARIATIONS)]: 0.4 + 0.6 * rng() } : undefined;
  return repairXform({
    aff: [Math.cos(ang) * sc, -Math.sin(ang) * sc + sk, Math.sin(ang) * sc, Math.cos(ang) * sc, (rng() - 0.5) * 1.2, (rng() - 0.5) * 1.2],
    weight: 0.2 + 0.8 * rng(),
    color: rng(),
    vars,
    alt,
    spin: rng() < 0.6 ? 0 : pick(rng, XFORM_SPIN),
    bass: rng() < 0.5 ? 0 : 0.25 * rng(),
    drift: rng() < 0.5 ? [0, 0] : [0.2 * rng(), 0.2 * rng()],
    pulse: rng() < 0.5 ? 0 : 0.2 * rng(),
  });
}

/** Random pick weights per locus kind (the favoured kinds read well on most shapes). */
const KIND_WEIGHTS: Partial<Record<Locus, Record<string, number>>> = {
  shape: { dot: 3, polygon: 1.5, star: 1.2, segment: 0.8, solid: 1.5, bars: 1, curve: 2, plasma: 0.8, aurora: 0.8, terrain: 0.5, edge: 0.6, flame: 1, superscope: 1.5, beams: 0.7, scene: 0.6, cells: 0.7, cymatics: 0.7, landscape: 0.5, tonnetz: 0.5, notes: 0.6, compound: 0.25, branch: 1, fabric: 1, linkage: 1, shell: 1, plume: 1, lily: 1, ribbon: 1, lightning: 1, planet: 0.65, medusa: 0.65, arcade: 0.6, oracle: 0.65, mirage: 0.6, leviathan: 0.75 },
  place: { point: 3, orbit: 2, walker: 1.5, stations: 1.5, row: 0.7, float: 1.2, outline: 1.2, grid: 1.2, ring: 1.5, mirror: 1 },
  motion: { none: 1.5, spin: 2, sway: 1.5, bob: 1.2, drift: 0.8, circle: 1, hits: 1, pulse: 1, recoil: 1.2, weave: 1.2 },
  deform: { none: 3, arms: 1.2, wobble: 1.2, noise: 0.8, twist: 0.8, undulate: 1, ripple: 1 },
  material: { line: 2, fill: 1.5, glow: 2, dots: 0.8, textured: 0.8, chrome: 0.8, iridescent: 0.8 },
  emit: { none: 1.2, trail: 3, cover: 1, dye: 0.8, sparks: 0.8, slime: 0.7, flock: 0.6, ecosystem: 0.6, lightning: 0.8 },
  color: { fixed: 1, instrument: 2, pitch: 1, melody: 1.2, height: 1, age: 1, speed: 0.8 },
};

function weightedKind(locus: Locus, rng: Rng, exclude: string[] = []): string {
  const kinds = LOCUS_KINDS[locus].filter((k) => !exclude.includes(k));
  const w = KIND_WEIGHTS[locus] ?? {};
  let total = 0;
  for (const k of kinds) total += w[k] ?? 1;
  let r = rng() * total;
  for (const k of kinds) {
    r -= w[k] ?? 1;
    if (r <= 0) return k;
  }
  return kinds[kinds.length - 1];
}

/** A random gene for one locus. */
export function randomGene(locus: Locus, rng: Rng, kind?: string): Gene {
  const k = kind ?? weightedKind(locus, rng);
  const p = randomParams(locusSchema(locus, k), rng, 0.45);
  if (locus === 'material') p.gain = 0.6 + 0.8 * rng();
  // Most bodies add their light; a few blend another way (AVS effect-list modes).
  if (locus === 'material') p.blend = rng() < 0.15 ? 1 + Math.floor(rng() * 5) : 0;
  // Ring halos are a strong look: a few random materials carry them.
  if (locus === 'material') p.rings = rng() < 0.04 ? randInt(rng, 2, 5) : 0;
  // Shapes are nearly always placed as drawn; a few stand turned (upright, diagonal).
  if (locus === 'place') p.angle = rng() < 0.1 ? pick(rng, [0.25, -0.25, 0.125, -0.125]) : 0;
  if (locus === 'emit' && k === 'sparks') p.count = Math.min(p.count, 32768);
  if (locus === 'emit' && k === 'slime') p.count = Math.min(p.count, 262144);
  if (locus === 'emit' && k === 'flock') p.count = Math.min(p.count, 65536);
  if (locus === 'emit' && k === 'ecosystem') p.count = Math.min(p.count, 65536);
  if (locus === 'shape' && k === 'flame') p.count = pick(rng, [65536, 131072, 262144]);
  const g: Gene = { kind: k, p };
  if (locus === 'shape' && k === 'flame') (g as ShapeGene).xforms = Array.from({ length: randInt(rng, 2, 3) }, () => randomXform(rng));
  if (locus === 'shape' && k === 'ribbon') (g as ShapeGene).path = repairRibbonPath(Array.from({length:6},(_,i)=>({x:i*0.4-1,y:(rng()-0.5)*1.4,z:(rng()-0.5)*1.4,twist:(rng()-0.5)*2,width:0.5+rng()})));
  if (locus === 'shape' && k === 'compound') (g as ShapeGene).parts = randomParts(rng);
  return g;
}

/**
 * Makes a body's loci read well together after a locus changed hands: a dot
 * drawn with a solid material gets a visible size, shapes shrink to fit a grid
 * cell or a crowd of copies, costly shapes on a grid are evaluated once per cell.
 */
export function fitLoci(b: BodyGene): void {
  const sh = b.shape;
  const size = shapeSize(sh);
  const solidMat = b.material.kind !== 'glow';
  if (sh.kind === 'dot' && solidMat && sh.p.r < 0.012) sh.p.r = b.place.kind === 'grid' ? 0.3 / b.place.p.scale : 0.04;
  if (sh.kind === 'dot' && !solidMat && b.material.p.width < 0.004 && b.place.kind !== 'grid') b.material.p.width = 0.015;
  // A glow is a point source: a large disc glowing into a trail floods the screen.
  if (sh.kind === 'dot' && !solidMat && sh.p.r > 0.012) sh.p.r = 0.006;
  if (b.place.kind === 'grid') {
    const cell = 1 / b.place.p.scale;
    if (size > cell * 0.48) setShapeSize(sh, cell * 0.45);
    if (sh.kind === 'solid' || sh.kind === 'bars' || sh.kind === 'curve') b.place.p.jitter = Math.min(b.place.p.jitter, 0.2);
    if (sh.kind === 'dot' && b.material.kind === 'glow') b.material.p.width = Math.min(b.material.p.width, cell * 0.12);
  } else if (!isFoldPlace(b.place.kind)) {
    const ck = countKey(b.place.kind);
    const n = ck ? b.place.p[ck] : 1;
    if (n > 2 && size > 0.2) setShapeSize(sh, 0.14);
    if (b.place.kind === 'walker' && size > 0.1) setShapeSize(sh, 0.07);
  }
  if (b.place.kind === 'ring' && size > b.place.p.radius * 0.9 && b.place.p.radius > 0.05) setShapeSize(sh, Math.max(0.03, b.place.p.radius * 0.6));
}

/** Rough radius of a shape (scene units). */
export function shapeSize(s: ShapeGene): number {
  switch (s.kind) {
    case 'dot': return s.p.r;
    case 'polygon': case 'star': return s.p.r;
    case 'segment': return s.p.len * 0.5;
    case 'solid': return s.p.size * 0.5;
    case 'bars': return s.p.mode === 1 || s.p.mode === 2 ? s.p.radius + s.p.len * 0.5 : 0.5;
    case 'curve': return s.p.form === 0 ? 0.6 : s.p.radius;
    case 'superscope': return s.p.size;
    case 'ferrofluid': case 'origami': case 'fracture': return s.p.size * 2.15;
    case 'lightning': return s.p.size * 1.8;
    case 'ribbon': return s.p.size * ribbonExtent(s.path,s.p.width);
    case 'lily': return s.p.size * Math.max(1.7, s.p.stem);
    case 'oracle': return s.p.size * (s.p.eyes ? s.p.orbit + 0.4 : 1);
    case 'leviathan': return s.p.size * 2.15;
    case 'planet': return s.p.size * s.p.reach;
    case 'medusa': return s.p.size * Math.max(1.5, s.p.length - 0.5);
    case 'plume': return s.p.size;
    case 'shell': return s.p.size * (1 + s.p.width * (1 + s.p.aperture));
    case 'linkage': return s.p.size * 2.6;
    case 'fabric': return s.p.size * Math.max(s.p.aspect + 0.2, 1.6);
    case 'branch': return s.p.size * 1.6;
    case 'compound': return s.p.size * compoundExtent(s.parts);
    default: return 0.5;
  }
}
function setShapeSize(s: ShapeGene, r: number): void {
  const put = (k: string, v: number) => {
    const sp = SHAPE_SCHEMAS[s.kind][k];
    if (sp) s.p[k] = Math.min(sp.max, Math.max(sp.min, v));
  };
  switch (s.kind) {
    case 'dot': put('r', r); break;
    case 'polygon': case 'star': put('r', r); break;
    case 'segment': put('len', r * 2); break;
    case 'solid': put('size', r * 2); break;
    case 'bars': if (s.p.mode === 1 || s.p.mode === 2) { put('radius', r * 0.6); put('len', r * 0.6); } break;
    case 'curve': if (s.p.form !== 0) put('radius', r); break;
    case 'superscope': put('size', r); break;
    case 'ferrofluid': case 'origami': case 'fracture': put('size', r / 2.15); break;
    case 'lightning': put('size', r / 1.8); break;
    case 'ribbon': put('size', r / ribbonExtent(s.path,s.p.width)); break;
    case 'lily': put('size', r / Math.max(1.7, s.p.stem)); break;
    case 'oracle': put('size', r / (s.p.eyes ? s.p.orbit + 0.4 : 1)); break;
    case 'leviathan': put('size', r / 2.15); break;
    case 'planet': put('size', r / s.p.reach); break;
    case 'medusa': put('size', r / Math.max(1.5, s.p.length - 0.5)); break;
    case 'plume': put('size', r); break;
    case 'shell': put('size', r / (1 + s.p.width * (1 + s.p.aperture))); break;
    case 'linkage': put('size', r / 2.6); break;
    case 'fabric': put('size', r / Math.max(s.p.aspect + 0.2, 1.6)); break;
    case 'branch': put('size', r / 1.6); break;
    case 'compound': put('size', r / compoundExtent(s.parts)); break;
  }
}

export function randomBody(rng: Rng, shapeKind?: ShapeKind): BodyGene {
  const shape = randomGene('shape', rng, shapeKind) as ShapeGene;
  const b: BodyGene = {
    shape,
    place: randomGene('place', rng) as BodyGene['place'],
    motion: randomGene('motion', rng) as BodyGene['motion'],
    deform: randomGene('deform', rng) as BodyGene['deform'],
    material: randomGene('material', rng) as BodyGene['material'],
    emit: randomGene('emit', rng) as BodyGene['emit'],
    feel: randomGene('feel', rng) as BodyGene['feel'],
    color: randomGene('color', rng) as BodyGene['color'],
  };
  fitLoci(b);
  return repairBody(b);
}

function randomReaction(g: Genome, rng: Rng): ReactionGene | null {
  const groups: GeneGroup[] = [];
  if (g.chain.length) groups.push('op', 'op');
  groups.push('ma', 'ma', 'sh', 'pl', 'de', 'col');
  const group = pick(rng, groups);
  const i = group === 'op' ? randInt(rng, 0, g.chain.length - 1) : group === 'col' ? 0 : randInt(rng, 0, g.bodies.length - 1);
  const keys = reactable(schemaFor(g, group, i) ?? {});
  if (!keys.length) return null;
  return { src: pick(rng, SIGNALS), g: group, i, k: pick(rng, keys), gain: (rng() < 0.75 ? 1 : -1) * (0.15 + 0.6 * rng()), ...randomCurve(rng) };
}

/** A reaction's response curve and clock: mostly smooth (musical), sometimes raw or quantised. */
export function randomCurve(rng: Rng): Pick<ReactionGene, 'atk' | 'rel' | 'thr' | 'q' | 'div'> {
  const r = rng();
  const atk = r < 0.25 ? 0.005 : 0.01 + 0.2 * rng() * rng();
  const rel = r < 0.25 ? 0.005 : 0.08 + 1.2 * rng() * rng();
  return { atk, rel, thr: rng() < 0.6 ? 0 : 0.3 * rng(), q: rng() < 0.15 ? 1 : 0, div: pick(rng, [1, 2, 4, 4, 8]) };
}

/** A palette: mostly the classic schemes, sometimes three free slots. */
export function randomPalette(rng: Rng): Genome['palette'] {
  const kind = rng() < 0.15 ? 'free' : pick(rng, SCHEMES);
  const p = randomParams(PALETTE_SCHEMAS[kind], rng, 0.6);
  // Colour follows the song key by design: only about one palette in ten sits (partly) off the key.
  p.key = rng() < KEY_OFF_RATE ? rng() : 1;
  return { kind, p };
}
/** Share of random palettes that do not fully follow the song key. */
export const KEY_OFF_RATE = 0.1;
/** Mutation moves a palette's key rarely, and only a small step. */
export const KEY_MUTATE_RATE = 0.05;
export const KEY_MUTATE_STEP = 0.1;

export function randomGenome(rng: Rng): Genome {
  const chain = Array.from({ length: randInt(rng, 1, 4) }, () => randomOp(rng));
  const bodies: BodyGene[] = [randomBody(rng)];
  if (rng() < 0.3) bodies.push(randomBody(rng));
  const g: Genome = {
    v: 5, chain, bodies,
    carrier: { kind: pick(rng, ['warp', 'warp', 'fluid', 'flow', 'none'] as const), p: randomParams(CARRIER_SCHEMA, rng, 0.5) },
    palette: randomPalette(rng),
    tone: { p: randomParams(TONE_SCHEMA, rng, 0.4) },
    reactions: [],
    energy: [rng() * 0.5, 0.5 + rng() * 0.5],
  };
  // Sharpening and the border are strong looks: most random genomes leave them off.
  g.carrier.p.sharpen = rng() < 0.12 ? 0.1 + 0.3 * rng() : 0;
  g.carrier.p.border = rng() < 0.12 ? 0.3 + 0.7 * rng() : 0;
  g.carrier.p.water = rng() < 0.08 ? 0.3 + 0.7 * rng() : 0;
  // Relief (emboss lighting) is a strong look too.
  g.tone.p.relief = rng() < 0.1 ? 0.4 + 0.6 * rng() : 0;
  // So are hue maps and solarizing.
  g.tone.p.huemap = rng() < 0.08 ? 0.5 + 0.5 * rng() : 0;
  g.tone.p.solar = rng() < 0.05 ? 0.3 + 0.7 * rng() : 0;
  const nr = randInt(rng, 1, 3);
  for (let i = 0; i < nr; i++) {
    const r = randomReaction(g, rng);
    if (r) g.reactions.push(r);
  }
  return repair(g);
}

// --------------------------------------------------- structure transfer
// Flame xforms and chain ops share the variation vocabulary, and rotate / zoom /
// translate ops are affine maps, so structure can cross over in both directions.

/** A chain op re-expressed as a flame transform. */
export function opToXform(o: OpGene, rng: Rng): FlameXformGene {
  const x = randomXform(rng);
  if (isVarOp(o.op)) {
    const v = o.op.slice(2) as FlameVar;
    x.vars = { [v]: 0.5 + 0.5 * o.w, linear: 0.3 * rng() };
  } else if (o.op === 'inversion') {
    x.vars = { spherical: 0.65, julia: 0.35 };
  } else if (o.op === 'mosaic') {
    x.vars = { linear: 0.6, handkerchief: 0.4 };
  } else if (o.op === 'tunnel') {
    x.vars = { spherical: 0.6, polar: 0.4 };
  } else if (o.op === 'rotate' || o.op === 'swirl' || o.op === 'twist' || o.op === 'kaleido' || o.op === 'polar') {
    const a = (o.op === 'rotate' ? (o.p.lock || 0.0625) : 0.1) * Math.PI * 2 * (rng() < 0.5 ? 1 : -1) + rng() * 0.4;
    const s = 0.55 + 0.3 * rng();
    x.aff = [Math.cos(a) * s, -Math.sin(a) * s, Math.sin(a) * s, Math.cos(a) * s, x.aff[4], x.aff[5]];
    x.vars = o.op === 'rotate' ? { linear: 0.7, swirl: 0.3 } : o.op === 'polar' ? { polar: 0.8 } : { swirl: 0.7, linear: 0.3 };
    x.spin = o.op === 'rotate' ? o.p.lock : x.spin;
  } else if (o.op === 'zoom' || o.op === 'translate') {
    const s = 0.4 + 0.3 * rng();
    x.aff = [s, 0, 0, s, (o.p.cx ?? o.p.vx ?? 0) + (rng() - 0.5) * 0.8, (o.p.cy ?? o.p.vy ?? 0) + (rng() - 0.5) * 0.8];
    x.vars = { linear: 0.6, spherical: 0.4 };
  } else if (o.op === 'quad') {
    x.vars = { horseshoe: 0.8, linear: 0.2 };
  } else if (o.op === 'mirror' || o.op === 'tile') {
    const s = 0.5;
    x.aff = [-s, 0, 0, s, 0.3, 0];
    x.vars = { linear: 1 };
  } else {
    x.vars = { sinusoidal: 0.6, [pick(rng, FLAME_VARIATIONS)]: 0.4 };
  }
  return repairXform(x);
}

/** A flame transform re-expressed as a chain op (its dominant variation). */
export function xformToOp(x: FlameXformGene, rng: Rng): OpGene {
  let best: FlameVar = 'linear';
  let bw = -1;
  for (const [k, w] of Object.entries(x.vars)) {
    if (k !== 'linear' && (w ?? 0) > bw) {
      best = k as FlameVar;
      bw = w ?? 0;
    }
  }
  if (bw < 0) {
    const o = randomOp(rng, 'rotate');
    o.p.lock = x.spin || 0.0625;
    return o;
  }
  const o = randomOp(rng, `v_${best}` as OpKind);
  o.w = Math.min(1, 0.15 + 0.4 * (bw ?? 0.5));
  return o;
}

function lerpVars(x: Partial<Record<FlameVar, number>> | undefined, y: Partial<Record<FlameVar, number>> | undefined, t: number): Partial<Record<FlameVar, number>> {
  const out: Partial<Record<FlameVar, number>> = {};
  for (const v of FLAME_VARIATIONS) {
    const w = (x?.[v] ?? 0) * (1 - t) + (y?.[v] ?? 0) * t;
    if (w > 0.02) out[v] = Math.min(1, w);
  }
  return out;
}

/** Flame morph: transforms paired by weight rank; unpaired ones join half the time. */
export function morphXforms(xa: FlameXformGene[], xb: FlameXformGene[], rng: Rng): FlameXformGene[] {
  const A = xa.slice().sort((p, q) => q.weight - p.weight);
  const B = xb.slice().sort((p, q) => q.weight - p.weight);
  const out: FlameXformGene[] = [];
  for (let i = 0; i < Math.max(A.length, B.length); i++) {
    const x = A[i];
    const y = B[i];
    if (x && y) {
      const t = midT(rng);
      const L = (p: number, q: number) => p + (q - p) * t;
      const alt = x.alt || y.alt ? lerpVars(x.alt ?? x.vars, y.alt ?? y.vars, t) : undefined;
      const xf: FlameXformGene = {
        aff: x.aff.map((v, k) => L(v, y.aff[k])),
        weight: L(x.weight, y.weight),
        color: L(x.color, y.color),
        vars: lerpVars(x.vars, y.vars, t),
        spin: rng() < 0.5 ? x.spin : y.spin,
        bass: L(x.bass, y.bass),
        drift: [L(x.drift[0], y.drift[0]), L(x.drift[1], y.drift[1])],
        pulse: L(x.pulse, y.pulse),
      };
      if (alt && Object.keys(alt).length) xf.alt = alt;
      out.push(xf);
    } else if (rng() < 0.5) out.push((x ?? y)!);
  }
  if (!out.length) out.push(A[0] ?? B[0] ?? randomXform(rng));
  return out.slice(0, MAX_XFORMS).map(repairXform);
}

/** Two genes of the same locus and kind become one with interpolated params. */
function morphGene<G extends Gene>(locus: Locus, a: G, b: G, rng: Rng): G {
  const out = { ...a, p: morphParams(a.p, b.p, locusSchema(locus, a.kind), rng) } as G;
  if (locus === 'shape' && a.kind === 'flame') (out as unknown as ShapeGene).xforms = morphXforms((a as unknown as ShapeGene).xforms ?? [], (b as unknown as ShapeGene).xforms ?? [], rng);
  if (locus === 'shape' && a.kind === 'ribbon') {
    (out as unknown as ShapeGene).display = cloneGene(((rng()<0.5?a:b) as unknown as ShapeGene).display ?? null) ?? undefined;
    const ap=repairRibbonPath((a as unknown as ShapeGene).path), bp=repairRibbonPath((b as unknown as ShapeGene).path), mix=rng();
    (out as unknown as ShapeGene).path=ap.map((p,i)=>{const q=sampleRibbon(bp,i/(ap.length-1),b.p.closed>0.5);return {x:p.x*(1-mix)+q.x*mix,y:p.y*(1-mix)+q.y*mix,z:p.z*(1-mix)+q.z*mix,width:p.width*(1-mix)+q.width*mix,twist:p.twist*(1-mix)+q.twist*mix};});
  }
  if (locus === 'shape' && a.kind === 'compound') (out as unknown as ShapeGene).parts = crossParts((a as unknown as ShapeGene).parts ?? [], (b as unknown as ShapeGene).parts ?? [], rng);
  return out;
}

const cloneGene = <G>(g: G): G => JSON.parse(JSON.stringify(g)) as G;

/** Would this body keep `locus` at the given kind (renderer rules)? */
function keeps(b: BodyGene, locus: Locus, kind: string): boolean {
  return repairBody(b)[locus].kind === kind;
}

// ------------------------------------------------------------ crossover
// A child is ONE picture built from ideas of both parents. Every body locus
// (shape, placement, motion, deformation, material, emission) is a separate
// gene with a homologous slot, so the dominant parent's shape can walk the
// other parent's path, wear its material, leave its kind of trail. On top:
//   morph   both parents have the same shape kind: one shape with interpolated
//           params (flames: paired transforms, blended variations);
//   merged  the other parent's shape fuses into this one through their distance
//           fields (smooth union, music-driven morph, or a region it lights up);
//   fused   the default: one parent's shape, the other parent's ideas shape it;
//   layered a rare mutation adds the other parent's body as a second layer.

export type CrossTag = 'fused' | 'morph' | 'merged' | 'layered';
export interface CrossResult {
  genome: Genome;
  tag: CrossTag;
}
/** Chance that a crossover child gets a second body as a separate layer. */
export const LAYER_CHANCE = 0.08;
/** Chance per linkage group that the recessive parent's genes are taken (when they fit the child's shape). */
export const LOCUS_SWAP = 0.45;
/**
 * Linkage groups: loci that usually travel together (a shape and the way it is bent, a placement and
 * the motion of its copies, a material and its colour mapping); with LINK_SPLIT a group splits and
 * each of its loci is inherited on its own. The dominant parent's shape is the body, so the recessive
 * deformation crosses mostly when its group splits (the moon's arms on a flame).
 */
export const LINKAGE: Locus[][] = [['shape', 'deform'], ['place', 'motion'], ['material', 'color'], ['emit'], ['feel']];
export const LINK_SPLIT = 0.2;

/** Can this shape fuse the other one in? */
export function canFuse(a: BodyGene, s: ShapeGene): boolean {
  if (a.fuse || s.kind === a.shape.kind || s.kind === 'compound' || !sdfCapable(s)) return false;
  return !(UNIQUE_SHAPES.includes(s.kind) && s.kind === a.shape.kind);
}

/**
 * The other parent's shape fused into this body (smooth union, music-driven
 * morph, or the region this body lights up inside). Both shapes share the
 * body's placement, so they are always one figure.
 */
export function makeFuse(b: BodyGene, s: ShapeGene, rng: Rng, mode?: number): BodyGene | null {
  if (!canFuse(b, s)) return null;
  const out = cloneBody(b);
  const both = sdfCapable(out.shape);
  let m: number;
  if (mode !== undefined) m = both ? mode : 2;
  else if (both) {
    const r = rng();
    m = r < 0.5 ? 0 : r < 0.82 ? 1 : 2;
  } else m = 2;
  const shape = cloneGene(s);
  // Open curves read as separate strokes: close them into a ring or spiral.
  if (shape.kind === 'curve' && shape.p.form === 0 && rng() < 0.6) shape.p.form = rng() < 0.7 ? 1 : 2;
  if (out.shape.kind === 'curve' && (out.shape.p.form === 3 || out.shape.p.form === 5)) out.shape.p.form = 1;
  // Fit the two into one figure.
  const sa = shapeSize(out.shape);
  const sb = shapeSize(shape);
  if (sb > sa * 2.2 && sa < 0.3) setShapeSize(shape, sa * 1.6);
  if (sb < sa * 0.3) setShapeSize(shape, sa * 0.7);
  const p = defaultParams(FUSE_SCHEMA);
  p.mode = m;
  p.k = 0.05 + 0.12 * rng();
  p.t = 0.3 + 0.4 * rng();
  p.drive = m === 1 ? pick(rng, [1, 1, 2, 3, 4, 5]) : pick(rng, [0, 1, 2, 4]);
  p.depth = m === 1 ? 0.6 + 0.4 * rng() : 0.3 + 0.5 * rng();
  p.rate = pick(rng, [4, 8, 8, 16]);
  p.inside = shape.kind === 'curve' || shape.kind === 'segment' || shape.kind === 'solid' ? 0 : 1;
  out.fuse = { shape, p };
  if (out.material.kind === 'glow' && both && m !== 2) out.material = { kind: 'fill', p: { ...defaultParams(locusSchema('material', 'fill')), gain: Math.min(3, out.material.p.gain * 2), hue: out.material.p.hue, soft: 0.3 } };
  fitLoci(out);
  const r = repairBody(out);
  return r.fuse ? r : null;
}

/** Adds a second body as its own layer (the other parent's, or a random one). */
export function addLayer(g: Genome, rng: Rng, from?: BodyGene[], strict = false): boolean {
  if (g.bodies.length >= MAX_CHILD_BODIES) return false;
  const used = new Set(g.bodies.flatMap((b) => [b.shape.kind, ...(b.fuse ? [b.fuse.shape.kind] : [])]));
  const cands = (from ?? []).filter((b) => !(UNIQUE_SHAPES.includes(b.shape.kind) && used.has(b.shape.kind)) && !g.bodies.some((x) => JSON.stringify(x) === JSON.stringify(b)));
  if (strict && !cands.length) return false;
  const b = cands.length ? cloneBody(pick(rng, cands)) : randomBody(rng, pick(rng, SHAPE_KINDS.filter((k) => !(UNIQUE_SHAPES.includes(k) && used.has(k)))));
  g.bodies.push(b);
  return true;
}

/** Plain crossover (the genome only). */
export function crossover(aIn: Genome, bIn: Genome, rng: Rng, bias = 0): Genome {
  return crossoverTagged(aIn, bIn, rng, bias).genome;
}

/** A body's loci recombined with a homologous body of the other parent. */
/** Chance that a parent's silent allele is expressed in the child (when the child's shape can show it). */
export const RESURFACE = 0.12;
/** Chance that a child carries a silent allele for a locus where one is available. */
export const CARRY = 0.35;

/** A parent body with, sometimes, a silent allele expressed in place of its gene (which goes silent). */
function resurface(b: BodyGene, rng: Rng): BodyGene {
  if (!b.alt) return b;
  const out = cloneBody(b);
  for (const locus of Object.keys(b.alt) as Locus[]) {
    if (locus === 'shape' || rng() >= RESURFACE) continue;
    const trial = cloneBody(out);
    const silent = trial.alt![locus]!;
    trial.alt![locus] = (out as unknown as Record<string, Gene>)[locus];
    (trial as unknown as Record<string, Gene>)[locus] = silent;
    if (keeps(trial, locus, silent.kind)) Object.assign(out, trial);
  }
  return out;
}

/**
 * The child's silent alleles: per locus, the gene of the other parent that was not expressed, or a
 * parent's own silent allele, each carried with CARRY (only when it differs from the expressed kind).
 */
function silentAlleles(child: BodyGene, d: BodyGene, r: BodyGene, rng: Rng): Partial<Record<Locus, Gene>> | undefined {
  const alt: Partial<Record<Locus, Gene>> = {};
  for (const locus of LOCI) {
    const shown = (child[locus] as Gene).kind;
    const pool = [d[locus] as Gene, r[locus] as Gene, d.alt?.[locus], r.alt?.[locus]].filter((g): g is Gene => !!g && g.kind !== shown && g.kind !== 'flame');
    if (!pool.length || rng() >= CARRY) continue;
    alt[locus] = cloneGene(pick(rng, pool));
  }
  return Object.keys(alt).length ? alt : undefined;
}

function recombineBody(d0: BodyGene, r0: BodyGene, rng: Rng): { body: BodyGene; morph: boolean; took: Locus[] } {
  const d = resurface(d0, rng);
  const r = resurface(r0, rng);
  const body = cloneBody(d);
  let morph = false;
  const took: Locus[] = [];
  for (const group of LINKAGE) {
    const withShape = group.includes('shape');
    const groupTake = rng() < (withShape ? LOCUS_SWAP * 0.3 : LOCUS_SWAP);
    const split = rng() < LINK_SPLIT;
    for (const locus of group) {
      const dg = body[locus] as Gene;
      const rg = r[locus] as Gene;
      if (dg.kind === rg.kind) {
        // Same idea in both parents: blend (the shape nearly always, other loci half the time).
        if (rng() < (locus === 'shape' ? 0.9 : 0.5)) {
          (body as unknown as Record<string, Gene>)[locus] = morphGene(locus, dg, rg, rng);
          if (locus === 'shape') morph = true;
        } else if ((split ? rng() < 0.5 : groupTake) && locus !== 'shape') (body as unknown as Record<string, Gene>)[locus] = cloneGene(rg);
        continue;
      }
      if (locus === 'shape') continue; // the dominant parent's shape is the body
      if (!(split ? rng() < LOCUS_SWAP : groupTake)) continue;
      const trial = cloneBody(body);
      (trial as unknown as Record<string, Gene>)[locus] = cloneGene(rg);
      if (locus === 'deform' && d.deform.ops && !trial.deform.ops) trial.deform.ops = d.deform.ops.map((o) => ({ ...o, p: { ...o.p } }));
      if (!keeps(trial, locus, rg.kind)) continue;
      Object.assign(body, trial);
      took.push(locus);
    }
  }
  // A moving parent should not give a frozen child: when the recombined body would sit still (a fixed
  // placement, no motion, no deformation), it keeps the dominant parent's placement and motion.
  if (isStill(body) && !isStill(d)) {
    body.place = cloneGene(d.place);
    body.motion = cloneGene(d.motion);
    for (const l of ['place', 'motion'] as const) {
      const i = took.indexOf(l);
      if (i >= 0) took.splice(i, 1);
    }
  }
  const alt = silentAlleles(body, d, r, rng);
  if (alt) body.alt = alt;
  else delete body.alt;
  fitLoci(body);
  return { body: repairBody(body), morph, took };
}

/** A body that sits still apart from its own shape's animation. */
function isStill(b: BodyGene): boolean {
  const fixed = b.place.kind === 'point' || b.place.kind === 'mirror' || b.place.kind === 'ring' || b.place.kind === 'grid';
  const cls = SHAPE_CLASS[b.shape.kind];
  return fixed && b.motion.kind === 'none' && b.deform.kind === 'none' && (cls === 'sdf') && b.shape.kind !== 'solid' && b.shape.kind !== 'bars';
}

/** A chain op re-expressed as a deform op (motion rates keep their params). */
function toDrawOp(o: OpGene): OpGene | null {
  if (!isDrawOp(o.op)) return null;
  return { op: o.op, stage: 'warp', w: o.w, p: { ...o.p } };
}

/**
 * Remapped reactions: chain targets by op kind, body-locus targets onto the
 * child's body when that locus is still the same kind there.
 */
function remapReactions(parent: Genome, child: Genome, pBody: number, cBody: number): ReactionGene[] {
  const out: ReactionGene[] = [];
  const groupLocus = Object.fromEntries(Object.entries(BODY_GROUPS).map(([l, g]) => [g, l])) as Record<string, Locus>;
  for (const r of parent.reactions) {
    if (r.g === 'op') {
      const op = parent.chain[r.i]?.op;
      const j = child.chain.findIndex((o) => o.op === op);
      if (j >= 0) out.push({ ...r, i: j });
    } else if (r.g === 'car' || r.g === 'col') out.push({ ...r });
    else if (r.i === pBody) {
      const locus = groupLocus[r.g];
      const pb = parent.bodies[pBody];
      const cb = child.bodies[cBody];
      if (!pb || !cb) continue;
      if (locus && (pb[locus] as Gene).kind === (cb[locus] as Gene).kind) out.push({ ...r, i: cBody });
      else if ((r.g === 'fu' && cb.fuse) || (r.g === 'fs' && cb.fuse && pb.fuse?.shape.kind === cb.fuse.shape.kind)) out.push({ ...r, i: cBody });
    }
  }
  return out;
}

/**
 * Reactions paired by their target (the homologous slot: the same parameter of the same locus). A
 * target both parents drive takes one parent's reaction (blended when both use the same source); a
 * target only one parent drives is kept most of the time from the dominant parent, about half the time
 * from the recessive one.
 */
function homologousReactions(dr: ReactionGene[], rr: ReactionGene[], rng: Rng): ReactionGene[] {
  const slots = new Map<string, { d?: ReactionGene; r?: ReactionGene }>();
  for (const [list, side] of [[dr, 'd'], [rr, 'r']] as const) {
    for (const x of list) {
      const k = `${x.g}${x.i}.${x.k}`;
      const e = slots.get(k) ?? {};
      if (!e[side]) e[side] = x;
      slots.set(k, e);
    }
  }
  const out: ReactionGene[] = [];
  for (const { d, r } of slots.values()) {
    if (d && r) {
      if (d.src === r.src && rng() < 0.6) {
        const t = midT(rng);
        const L = (a: number, b: number) => a + (b - a) * t;
        out.push({ ...d, gain: L(d.gain, r.gain), atk: L(d.atk, r.atk), rel: L(d.rel, r.rel), thr: L(d.thr, r.thr), q: rng() < 0.5 ? d.q : r.q, div: rng() < 0.5 ? d.div : r.div });
      } else out.push({ ...(rng() < 0.6 ? d : r) });
    } else if (d && rng() < 0.9) out.push({ ...d });
    else if (r && rng() < 0.55) out.push({ ...r });
  }
  return out.sort(() => rng() - 0.5);
}

/**
 * Crossover with the outcome tag. bias > 0 makes `a` the likelier dominant
 * parent (pass the fitness difference); the dominant is still random.
 */
export function crossoverTagged(aIn: Genome, bIn: Genome, rng: Rng, bias = 0): CrossResult {
  const a = cloneGenome(aIn);
  const b = cloneGenome(bIn);
  const pa = 0.5 + 0.3 * Math.max(-1, Math.min(1, bias));
  const [D, R] = rng() < pa ? [a, b] : [b, a];

  // The dominant parent's main body, recombined with the recessive parent's homologous body.
  const di = D.bodies.length > 1 && rng() < 0.3 ? 1 : 0;
  const ri = Math.min(di, R.bodies.length - 1);
  const rb = rng() < 0.75 ? R.bodies[ri] : pick(rng, R.bodies);
  const rec = recombineBody(D.bodies[di], rb, rng);
  let body = rec.body;
  let tag: CrossTag = rec.morph ? 'morph' : 'fused';

  // Cross-kind fusion through distance fields.
  const plain = body;
  const rShapes = R.bodies.flatMap((x) => [x.shape, ...(x.fuse ? [x.fuse.shape] : [])]);
  if (tag === 'fused' && !body.fuse) {
    const cands = rShapes.filter((s) => canFuse(body, s));
    if (cands.length && rng() < (rec.took.length >= 2 ? 0.3 : 0.55)) {
      const m = makeFuse(body, pick(rng, cands), rng);
      if (m) {
        body = m;
        tag = 'merged';
      }
    }
  }

  const build = (main: BodyGene): Genome => {
    const bodies = [main];
    const chain = D.chain.map((o) => ({ ...o, p: { ...o.p } }));
    // The recessive parent's motion ops bend the drawing (deform ops), or enter the flame transforms.
    const rMotion = R.chain.filter((o) => isDrawOp(o.op));
    const shaping = rMotion.slice().sort(() => rng() - 0.5).slice(0, rng() < 0.5 ? 1 : 0);
    for (const o of shaping) {
      const d = toDrawOp(o);
      const ops = main.deform.ops ?? [];
      if (main.shape.kind === 'flame' && main.shape.xforms) {
        const xs = main.shape.xforms;
        if (xs.length < MAX_XFORMS && rng() < 0.6) xs.push(opToXform(o, rng));
        else if (isVarOp(o.op)) pick(rng, xs).vars[o.op.slice(2) as FlameVar] = 0.3 + 0.5 * o.w;
        else xs[randInt(rng, 0, xs.length - 1)] = opToXform(o, rng);
      } else if (d && ops.length < MAX_DRAW && !ops.some((x) => x.op === d.op)) main.deform.ops = [...ops, d];
    }
    // Folds of the displayed picture and, sometimes, the recessive carrier motion.
    const weak = tag === 'fused' && rec.took.length === 0;
    for (const o of R.chain) {
      if (o.stage === 'view' && !chain.some((x) => x.op === o.op) && rng() < (weak ? 0.8 : 0.35)) chain.push({ ...o, p: { ...o.p } });
    }
    const motion = R.chain.filter((o) => o.stage === 'warp' && !chain.some((x) => x.op === o.op));
    if (motion.length && rng() < (weak ? 0.5 : 0.2)) chain.push({ ...pick(rng, motion) });
    while (chain.length > MAX_CHAIN) chain.splice(randInt(rng, D.chain.length ? Math.min(D.chain.length, chain.length - 1) : 0, chain.length - 1), 1);

    // Carrier: per gene. Trails need a feedback carrier.
    const src = rng() < 0.6 ? D : R;
    let carrier = { kind: src.carrier.kind, p: D.carrier.kind === R.carrier.kind ? mixParams(D.carrier.p, R.carrier.p, CARRIER_SCHEMA, rng) : { ...src.carrier.p } };
    if (carrier.kind === 'none' && (D.carrier.kind !== 'none' || main.emit.kind !== 'none')) carrier = { kind: D.carrier.kind === 'none' ? R.carrier.kind : D.carrier.kind, p: { ...(D.carrier.kind === 'none' ? R.carrier.p : D.carrier.p) } };
    if (carrier.kind === 'none' && main.emit.kind !== 'none') carrier = { kind: 'warp', p: { ...carrier.p, halfLife: Math.max(0.3, carrier.p.halfLife) } };
    if (src === R && D.carrier.kind !== R.carrier.kind && rng() < 0.5) carrier.p.halfLife = D.carrier.p.halfLife;
    // Dye wants the fluid.
    if (main.emit.kind === 'dye' && carrier.kind !== 'fluid' && rng() < 0.7) carrier = { kind: 'fluid', p: { ...carrier.p, floor: Math.max(carrier.p.floor, 1), halfLife: Math.max(carrier.p.halfLife, 1) } };

    // Colour in parts: the palette from either parent (blended when both use the same scheme), the
    // tone mixed per setting; each body's colour mapping travelled with its locus above.
    const ps = rng() < 0.5 ? D.palette : R.palette;
    const palette = D.palette.kind === R.palette.kind && rng() < 0.5
      ? { kind: D.palette.kind, p: morphParams(D.palette.p, R.palette.p, PALETTE_SCHEMAS[D.palette.kind], rng) }
      : { kind: ps.kind, p: { ...ps.p } };
    const tone = { p: mixParams(D.tone.p, R.tone.p, TONE_SCHEMA, rng) };
    const hasFlame = main.shape.kind === 'flame';
    const flameParent = [D, R].find((x) => x.bodies.some((q) => q.shape.kind === 'flame'));
    if (hasFlame && flameParent && rng() < 0.75) tone.p.tonemap = flameParent.tone.p.tonemap;
    else if (!hasFlame) tone.p.tonemap = D.tone.p.tonemap;

    const child: Genome = { v: 5, chain, bodies, carrier, palette, tone, reactions: [], energy: [0, 1] };
    const t = rng();
    child.energy = [D.energy[0] + (R.energy[0] - D.energy[0]) * t, D.energy[1] + (R.energy[1] - D.energy[1]) * t];
    const choreo = crossChoreo(D.choreo, R.choreo, rng);
    if (choreo) child.choreo = choreo;
    const drift = crossDrift(D.drift, R.drift, rng);
    if (drift) child.drift = drift;
    const harmony = crossHarmony(D.harmony, R.harmony, rng);
    if (harmony) child.harmony = harmony;
    const groove = crossGroove(D.groove, R.groove, rng);
    if (groove) child.groove = groove;
    const timbre = crossTimbre(D.timbre, R.timbre, rng);
    if (timbre) child.timbre = timbre;
    const dejavu = crossDejaVu(D.dejavu, R.dejavu, rng);
    if (dejavu) child.dejavu = dejavu;
    const lyrics = crossLyrics(D.lyrics, R.lyrics, rng);
    if (lyrics) child.lyrics = lyrics;
    const accent = crossAccent(D.accent, R.accent, rng);
    if (accent) child.accent = accent;
    const reactions = homologousReactions(remapReactions(D, child, di, 0), remapReactions(R, child, R.bodies.indexOf(rb), 0), rng);
    if (main.fuse && rng() < 0.6) {
      // The fused shape breathes with the music: the blend radius or the morph follows a stem.
      reactions.unshift({ src: pick(rng, ['bass', 'drums', 'loud', 'surge'] as const), g: 'fu', i: 0, k: main.fuse.p.mode === 1 ? 't' : 'k', gain: 0.3 + 0.4 * rng(), atk: 0.03, rel: 0.4, thr: 0, q: 0, div: 4 });
    }
    child.reactions = reactions.slice(0, MAX_REACTIONS);
    let out = repair(child);
    // Over the GPU budget: the ops the recessive parent added to the chain go first (costliest first).
    while (estimateCost(out) > COST_BUDGET_MS * 0.95) {
      const added = out.chain.map((o, i) => ({ o, i })).filter(({ o }) => !D.chain.some((x) => x.op === o.op));
      if (!added.length) break;
      added.sort((x, y) => (y.o.op === 'noise' ? 1 : 0) - (x.o.op === 'noise' ? 1 : 0));
      out.chain.splice(added[0].i, 1);
      out = repair(out);
    }
    // Then the carrier blur and any remaining noise op.
    if (estimateCost(out) > COST_BUDGET_MS * 0.95) out.carrier.p.blur = 0;
    while (estimateCost(out) > COST_BUDGET_MS * 0.95 && out.chain.some((o) => o.op === 'noise')) {
      out.chain.splice(out.chain.findIndex((o) => o.op === 'noise'), 1);
      out = repair(out);
    }
    return out;
  };

  let child = build(body);
  if (tag === 'merged' && (estimateCost(child) > COST_BUDGET_MS * 0.95 || !child.bodies[0].fuse)) {
    tag = rec.morph ? 'morph' : 'fused';
    child = build(plain);
  }
  if (estimateCost(child) > COST_BUDGET_MS * 0.95) {
    // Still over the budget: the dominant body keeps its own (affordable) loci.
    tag = 'fused';
    child = build(repairBody(cloneBody(D.bodies[di])));
  }
  // Rare: the other parent's body as a separate second layer.
  // Tried on a copy, so a rejected layer leaves the child exactly as it was.
  if (rng() < LAYER_CHANCE) {
    const trial = cloneGenome(child);
    if (addLayer(trial, rng, R.bodies, true)) {
      const layered = repair(trial);
      if (estimateCost(layered) <= COST_BUDGET_MS * 0.95 && layered.bodies.length > 1) return { genome: layered, tag: 'layered' };
    }
  }
  return { genome: child, tag };
}

// ------------------------------------------------------------- mutation

type Mutator = (g: Genome, rng: Rng, amt: number) => boolean;

/** Replace one locus of a random body with a new kind (keeping what still applies). */
function swapLocus(locus: Locus): Mutator {
  return (g, rng) => {
    const bi = randInt(rng, 0, g.bodies.length - 1);
    const b = g.bodies[bi];
    const cur = (b[locus] as Gene).kind;
    for (let tries = 0; tries < 6; tries++) {
      const gene = randomGene(locus, rng, weightedKind(locus, rng, [cur]));
      if (locus === 'material') gene.p.gain = b.material.p.gain;
      const trial = cloneBody(b);
      (trial as unknown as Record<string, Gene>)[locus] = gene;
      if (locus === 'shape' && UNIQUE_SHAPES.includes(gene.kind as ShapeKind) && g.bodies.some((x, j) => j !== bi && (x.shape.kind === gene.kind || x.fuse?.shape.kind === gene.kind))) continue;
      if (!keeps(trial, locus, gene.kind)) continue;
      fitLoci(trial);
      g.bodies[bi] = repairBody(trial);
      return true;
    }
    return false;
  };
}

const MUTATORS: [number, string, Mutator][] = [
  [5, 'jitter-op', (g, rng, amt) => {
    if (!g.chain.length) return false;
    const o = pick(rng, g.chain);
    jitterParams(o.p, OP_SCHEMAS[o.op], rng, amt);
    if (rng() < 0.3) o.w = Math.min(1, Math.max(0, o.w + gauss(rng) * 0.15 * amt));
    return true;
  }],
  [6, 'jitter-locus', (g, rng, amt) => {
    const b = pick(rng, g.bodies);
    const locus = pick(rng, LOCI);
    const gene = b[locus] as Gene;
    return jitterParams(gene.p, locusSchema(locus, gene.kind), rng, amt);
  }],
  [2, 'jitter-carrier', (g, rng, amt) => jitterParams(g.carrier.p, CARRIER_SCHEMA, rng, amt, 0.3)],
  [2, 'jitter-tone', (g, rng, amt) => jitterParams(g.tone.p, TONE_SCHEMA, rng, amt, 0.3)],
  [2, 'jitter-palette', (g, rng, amt) => {
    const key = g.palette.p.key ?? 1;
    jitterParams(g.palette.p, PALETTE_SCHEMAS[g.palette.kind], rng, amt, 0.5);
    g.palette.p.key = rng() < KEY_MUTATE_RATE ? Math.min(1, Math.max(0, key + gauss(rng) * KEY_MUTATE_STEP)) : key;
    if (rng() < 0.4) g.palette.p.hue = (g.palette.p.hue + gauss(rng) * 0.15 + 1) % 1;
    return true;
  }],
  [0.9, 'swap-mapping', swapLocus('color')],
  [2, 'insert-op', (g, rng) => {
    if (g.chain.length >= MAX_CHAIN) return false;
    g.chain.splice(randInt(rng, 0, g.chain.length), 0, randomOp(rng));
    return true;
  }],
  [1.5, 'delete-op', (g, rng) => {
    if (!g.chain.length) return false;
    g.chain.splice(randInt(rng, 0, g.chain.length - 1), 1);
    return true;
  }],
  [1, 'reorder-op', (g, rng) => {
    if (g.chain.length < 2) return false;
    const i = randInt(rng, 0, g.chain.length - 1);
    let j = randInt(rng, 0, g.chain.length - 2);
    if (j >= i) j++;
    [g.chain[i], g.chain[j]] = [g.chain[j], g.chain[i]];
    return true;
  }],
  [1.5, 'replace-op', (g, rng) => {
    if (!g.chain.length) return false;
    g.chain[randInt(rng, 0, g.chain.length - 1)] = randomOp(rng);
    return true;
  }],
  [0.8, 'toggle-stage', (g, rng) => {
    const free = g.chain.filter((o) => stageFree(o.op));
    if (!free.length) return false;
    const o = pick(rng, free);
    o.stage = o.stage === 'warp' ? 'view' : 'warp';
    return true;
  }],
  // Sub-gene structural mutations: one idea replaced, the rest of the body kept.
  [1, 'swap-shape', swapLocus('shape')],
  [1.4, 'swap-place', swapLocus('place')],
  [1.4, 'swap-motion', swapLocus('motion')],
  [1.1, 'swap-deform', swapLocus('deform')],
  [1.2, 'swap-material', swapLocus('material')],
  [1, 'swap-emit', swapLocus('emit')],
  // Feel: how the body responds (flow / step), its clock, a reaction's source or curve.
  [0.8, 'swap-feel', swapLocus('feel')],
  // Silent alleles: one is expressed (the other goes silent), or forgotten.
  [0.5, 'express-allele', (g, rng) => {
    const b = pick(rng, g.bodies);
    const keys = Object.keys(b.alt ?? {}).filter((k) => k !== 'shape') as Locus[];
    if (!keys.length) return false;
    const locus = pick(rng, keys);
    const trial = cloneBody(b);
    const silent = trial.alt![locus]!;
    trial.alt![locus] = (b as unknown as Record<string, Gene>)[locus];
    (trial as unknown as Record<string, Gene>)[locus] = silent;
    if (!keeps(trial, locus, silent.kind)) return false;
    fitLoci(trial);
    Object.assign(b, repairBody(trial));
    return true;
  }],
  [0.3, 'drop-allele', (g, rng) => {
    const b = pick(rng, g.bodies);
    const keys = Object.keys(b.alt ?? {}) as Locus[];
    if (!keys.length) return false;
    delete b.alt![pick(rng, keys)];
    if (!Object.keys(b.alt!).length) delete b.alt;
    return true;
  }],
  [1.2, 'change-clock', (g, rng) => {
    const b = pick(rng, g.bodies);
    const divs = FEEL_SCHEMAS.flow.div.choices!;
    if (rng() < 0.25) b.feel.p.lock = b.feel.p.lock > 0.5 ? 0 : 1;
    else {
      const i = divs.indexOf(b.feel.p.div);
      b.feel.p.div = divs[Math.min(divs.length - 1, Math.max(0, i + (rng() < 0.5 ? -1 : 1)))];
    }
    return true;
  }],
  [1, 'rewire-reaction', (g, rng) => {
    if (!g.reactions.length) return false;
    const r = pick(rng, g.reactions);
    r.src = pick(rng, SIGNALS.filter((x) => x !== r.src));
    return true;
  }],
  [1, 'reaction-curve', (g, rng, amt) => {
    if (!g.reactions.length) return false;
    const r = pick(rng, g.reactions) as unknown as Params;
    jitterParams(r, { atk: REACTION_SCHEMA.atk, rel: REACTION_SCHEMA.rel, thr: REACTION_SCHEMA.thr, q: REACTION_SCHEMA.q, div: REACTION_SCHEMA.div }, rng, amt, 0.5);
    return true;
  }],
  // Layering is rare: a second, separate body, never more than two.
  [0.6, 'add-layer', (g, rng) => addLayer(g, rng)],
  [1, 'remove-body', (g, rng) => {
    if (g.bodies.length <= 1) return false;
    g.bodies.splice(randInt(rng, 0, g.bodies.length - 1), 1);
    return true;
  }],
  [1, 'change-carrier', (g, rng) => {
    const kinds = CARRIER_KINDS.filter((k) => k !== g.carrier.kind);
    g.carrier.kind = pick(rng, kinds);
    return true;
  }],
  [0.7, 'change-palette', (g, rng) => {
    const kind = pick(rng, PALETTE_KINDS.filter((k) => k !== g.palette.kind));
    g.palette = { kind, p: { ...randomParams(PALETTE_SCHEMAS[kind], rng, 0.3), hue: g.palette.p.hue, key: g.palette.p.key ?? 1 } };
    return true;
  }],
  [2, 'flame-variation', (g, rng) => {
    const f = g.bodies.find((b) => b.shape.kind === 'flame')?.shape;
    if (f?.xforms) {
      const x = pick(rng, f.xforms);
      const keys = Object.keys(x.vars) as FlameVar[];
      const drop = pick(rng, keys);
      const w = x.vars[drop] ?? 0.5;
      if (keys.length > 1 && rng() < 0.6) delete x.vars[drop];
      x.vars[pick(rng, FLAME_VARIATIONS)] = Math.min(1, w * (0.6 + 0.8 * rng()));
      return true;
    }
    const vo = g.chain.filter((o) => isVarOp(o.op));
    if (!vo.length) return false;
    const o = pick(rng, vo);
    o.op = `v_${pick(rng, FLAME_VARIATIONS)}` as OpKind;
    return true;
  }],
  [1.5, 'flame-affine', (g, rng, amt) => {
    const f = g.bodies.find((b) => b.shape.kind === 'flame')?.shape;
    if (!f?.xforms) return false;
    const x = pick(rng, f.xforms);
    x.aff = x.aff.map((v) => v + gauss(rng) * 0.12 * amt);
    if (rng() < 0.3) x.weight = Math.min(1, Math.max(0.05, x.weight + gauss(rng) * 0.2));
    if (rng() < 0.3) x.color = (x.color + gauss(rng) * 0.2 + 1) % 1;
    return true;
  }],
  [1.2, 'flame-motion', (g, rng) => {
    const f = g.bodies.find((b) => b.shape.kind === 'flame')?.shape;
    if (!f?.xforms) return false;
    const x = pick(rng, f.xforms);
    const r = rng();
    if (r < 0.3) x.alt = rng() < 0.2 ? undefined : { [pick(rng, FLAME_VARIATIONS)]: 0.4 + 0.6 * rng() };
    else if (r < 0.5) x.drift = [Math.min(XFORM_DRIFT, Math.max(0, x.drift[0] + gauss(rng) * 0.08)), Math.min(XFORM_DRIFT, Math.max(0, x.drift[1] + gauss(rng) * 0.08))];
    else if (r < 0.7) x.pulse = Math.min(0.3, Math.max(0, x.pulse + gauss(rng) * 0.08));
    else if (r < 0.85) f.p.flow = Math.min(2, Math.max(0, f.p.flow + gauss(rng) * 0.25));
    else f.p.breathe = Math.min(0.4, Math.max(0, f.p.breathe + gauss(rng) * 0.1));
    return true;
  }],
  [0.8, 'flame-xform-count', (g, rng) => {
    const f = g.bodies.find((b) => b.shape.kind === 'flame')?.shape;
    if (!f?.xforms) return false;
    const xs = f.xforms;
    if (xs.length < MAX_XFORMS && (xs.length <= 1 || rng() < 0.5)) xs.push(g.chain.length && rng() < 0.4 ? opToXform(pick(rng, g.chain), rng) : randomXform(rng));
    else if (xs.length > 1) xs.splice(randInt(rng, 0, xs.length - 1), 1);
    return true;
  }],
  [0.6, 'xform-to-chain', (g, rng) => {
    const f = g.bodies.find((b) => b.shape.kind === 'flame')?.shape;
    if (!f?.xforms || g.chain.length >= MAX_CHAIN) return false;
    g.chain.splice(randInt(rng, 0, g.chain.length), 0, xformToOp(pick(rng, f.xforms), rng));
    return true;
  }],
  // Compound shapes: parts nudged in small steps; rarely a part added, removed, reordered, re-joined or re-shaped.
  [2, 'ribbon-path', (g, rng, amt) => {
    const bs=g.bodies.filter(b=>b.shape.kind==='ribbon' && b.shape.path?.length);
    if(!bs.length) return false;
    const path=pick(rng,bs).shape.path!, point=pick(rng,path);
    const axis=pick(rng,['x','y','z','twist','width'] as const);
    point[axis]+=(rng()-0.5)*amt*0.6;
    return true;
  }],
  [2, 'compound-parts', (g, rng, amt) => {
    const bs = g.bodies.filter((b) => b.shape.kind === 'compound' && b.shape.parts?.length);
    if (!bs.length) return false;
    jitterParts(pick(rng, bs).shape.parts!, rng, amt);
    return true;
  }],
  [0.4, 'compound-structure', (g, rng) => {
    const bs = g.bodies.filter((b) => b.shape.kind === 'compound' && b.shape.parts?.length);
    if (!bs.length) return false;
    return restructureParts(pick(rng, bs).shape.parts!, rng);
  }],
  // Deform ops: bend the drawing itself.
  [1.5, 'jitter-deform-op', (g, rng, amt) => {
    const b = pick(rng, g.bodies);
    if (!b.deform.ops?.length) return false;
    const o = pick(rng, b.deform.ops);
    jitterParams(o.p, OP_SCHEMAS[o.op], rng, amt);
    if (rng() < 0.4) o.w = Math.min(1, Math.max(0, o.w + gauss(rng) * 0.2 * amt));
    return true;
  }],
  [0.7, 'insert-deform-op', (g, rng) => {
    const b = pick(rng, g.bodies);
    if ((b.deform.ops?.length ?? 0) >= MAX_DRAW || b.shape.kind === 'flame') return false;
    const own = g.chain.filter((o) => isDrawOp(o.op));
    const src = own.length && rng() < 0.5 ? { ...pick(rng, own) } : randomOp(rng, pick(rng, DRAW_OPS));
    (b.deform.ops ??= []).push({ op: src.op, stage: 'warp', w: src.w, p: { ...src.p } });
    return true;
  }],
  [0.6, 'delete-deform-op', (g, rng) => {
    const b = pick(rng, g.bodies);
    if (!b.deform.ops?.length) return false;
    b.deform.ops.splice(randInt(rng, 0, b.deform.ops.length - 1), 1);
    if (!b.deform.ops.length) delete b.deform.ops;
    return true;
  }],
  // Fused shapes stay breedable: blend mode, music driver, the other shape swapped.
  [1, 'fuse-mode', (g, rng) => {
    const b = g.bodies.find((x) => x.fuse);
    if (!b?.fuse) return false;
    const modes = sdfCapable(b.shape) ? [0, 1, 2].filter((x) => x !== b.fuse!.p.mode) : [];
    if (!modes.length) return false;
    b.fuse.p.mode = pick(rng, modes);
    if (b.fuse.p.mode === 2) b.fuse.p.inside = rng() < 0.5 ? 0 : 1;
    return true;
  }],
  [1, 'fuse-drive', (g, rng, amt) => {
    const b = g.bodies.find((x) => x.fuse);
    if (!b?.fuse) return false;
    const r = rng();
    if (r < 0.4) b.fuse.p.drive = pick(rng, FUSE_SCHEMA.drive.choices!);
    else if (r < 0.6) b.fuse.p.rate = pick(rng, FUSE_SCHEMA.rate.choices!);
    else jitterParams(b.fuse.p, { depth: FUSE_SCHEMA.depth, t: FUSE_SCHEMA.t, k: FUSE_SCHEMA.k }, rng, amt, 0.6);
    return true;
  }],
  [0.7, 'fuse-shape', (g, rng) => {
    const bi = randInt(rng, 0, g.bodies.length - 1);
    const b = g.bodies[bi];
    if (b.fuse && rng() < 0.3) {
      delete b.fuse;
      return true;
    }
    const used = g.bodies.flatMap((x) => [x.shape.kind, ...(x.fuse ? [x.fuse.shape.kind] : [])]);
    const kinds = SHAPE_KINDS.filter((k) => SHAPE_CLASS[k] === 'sdf' && k !== b.shape.kind && k !== 'compound' && !(UNIQUE_SHAPES.includes(k) && used.includes(k)));
    const s = randomGene('shape', rng, pick(rng, kinds)) as ShapeGene;
    const base = cloneBody(b);
    delete base.fuse;
    const m = makeFuse(base, s, rng, b.fuse?.p.mode);
    if (!m) return false;
    g.bodies[bi] = m;
    return true;
  }],
  [1.5, 'reaction', (g, rng) => {
    const r = rng();
    if (r < 0.4 && g.reactions.length < MAX_REACTIONS) {
      const x = randomReaction(g, rng);
      if (!x) return false;
      g.reactions.push(x);
    } else if (r < 0.6 && g.reactions.length) g.reactions.splice(randInt(rng, 0, g.reactions.length - 1), 1);
    else if (g.reactions.length) {
      const x = pick(rng, g.reactions);
      if (rng() < 0.5) x.gain = Math.min(1, Math.max(-1, x.gain + gauss(rng) * 0.3));
      else x.src = pick(rng, SIGNALS);
    } else return false;
    return true;
  }],
  [0.8, 'energy', (g, rng) => {
    const d = gauss(rng) * 0.12;
    g.energy = [g.energy[0] + d, g.energy[1] + d + gauss(rng) * 0.05];
    return true;
  }],
  // Choreography over the song timeline: rarely gained (or lost), nudged when present.
  [0.6, 'choreo', (g, rng) => {
    if (!g.choreo) g.choreo = randomChoreo(rng);
    else if (rng() < 0.3) delete g.choreo;
    else jitterChoreo(g.choreo, rng);
    return true;
  }],
  // Deja vu (returning sections recall their first appearance): rarely gained (or lost), nudged when present.
  [0.5, 'dejavu', (g, rng) => {
    if (!g.dejavu) g.dejavu = randomDejaVu(rng);
    else if (rng() < 0.3) delete g.dejavu;
    else jitterDejaVu(g.dejavu, rng);
    return true;
  }],
  [1.2, 'jitter-dejavu', (g, rng, amt) => {
    if (!g.dejavu) return false;
    jitterDejaVu(g.dejavu, rng, amt);
    return true;
  }],
  [1.5, 'jitter-choreo', (g, rng, amt) => {
    if (!g.choreo) return false;
    jitterChoreo(g.choreo, rng, amt);
    return true;
  }],
  // Drift through gene space over the song: rarely gained (or lost), nudged when present.
  [0.4, 'drift', (g, rng) => {
    if (!g.drift) g.drift = randomDrift(rng);
    else if (rng() < 0.3) delete g.drift;
    else jitterDrift(g.drift, rng);
    return true;
  }],
  [1, 'jitter-drift', (g, rng, amt) => {
    if (!g.drift) return false;
    jitterDrift(g.drift, rng, amt);
    return true;
  }],
  // Harmony (chord progression -> symmetry): rarely gained (or lost), nudged when present.
  [0.5, 'harmony', (g, rng) => {
    if (!g.harmony) g.harmony = randomHarmony(rng);
    else if (rng() < 0.3) delete g.harmony;
    else jitterHarmony(g.harmony, rng);
    return true;
  }],
  [1.2, 'jitter-harmony', (g, rng, amt) => {
    if (!g.harmony) return false;
    jitterHarmony(g.harmony, rng, amt);
    return true;
  }],
  // Groove (motion takes the music's timing feel): rarely gained (or lost), nudged when present.
  [0.5, 'groove', (g, rng) => {
    if (!g.groove) g.groove = randomGroove(rng);
    else if (rng() < 0.3) delete g.groove;
    else jitterGroove(g.groove, rng);
    return true;
  }],
  [1, 'jitter-groove', (g, rng, amt) => {
    if (!g.groove) return false;
    jitterGroove(g.groove, rng, amt);
    return true;
  }],
  // Timbre as material: rarely gained (or lost), nudged when present.
  [0.5, 'timbre', (g, rng) => {
    if (!g.timbre) g.timbre = randomTimbre(rng);
    else if (rng() < 0.3) delete g.timbre;
    else jitterTimbre(g.timbre, rng);
    return true;
  }],
  [1, 'jitter-timbre', (g, rng, amt) => {
    if (!g.timbre) return false;
    jitterTimbre(g.timbre, rng, amt);
    return true;
  }],
  // Lyrics (the sung words steer the picture): rarely gained (or lost), nudged when present.
  [0.5, 'lyrics', (g, rng) => {
    if (!g.lyrics) g.lyrics = randomLyrics(rng);
    else if (rng() < 0.3) delete g.lyrics;
    else jitterLyrics(g.lyrics, rng);
    return true;
  }],
  [1, 'jitter-lyrics', (g, rng, amt) => {
    if (!g.lyrics) return false;
    jitterLyrics(g.lyrics, rng, amt);
    return true;
  }],  // Accents (the built-in hook gesture, section framing...): a tuned copy is rarely gained (or dropped back to the defaults), nudged when present.
  [0.3, 'accent', (g, rng) => {
    if (!g.accent) g.accent = randomAccent(rng);
    else if (rng() < 0.3) delete g.accent;
    else jitterAccent(g.accent, rng);
    return true;
  }],
  [0.5, 'jitter-accent', (g, rng, amt) => {
    if (!g.accent) return false;
    jitterAccent(g.accent, rng, amt);
    return true;
  }],
];
export const MUTATION_NAMES = MUTATORS.map((m) => m[1]);
/** Mutations that change what a preset is, damped for light (post-crossover) mutation. */
const STRUCTURAL = new Set(['compound-structure', 'swap-shape', 'remove-body', 'add-layer', 'change-carrier', 'replace-op', 'swap-emit', 'fuse-shape']);
/** Mutations that replace or add what a crossover child draws. */
const BODY = new Set(['swap-shape', 'remove-body', 'add-layer', 'fuse-shape']);

/** 1-3 random mutations (more for larger `amt`). Returns a repaired copy. */
export function mutate(gIn: Genome, rng: Rng, amt = 1, log?: string[], keepBody = false): Genome {
  const g = cloneGenome(gIn);
  const n = Math.max(1, Math.min(4, Math.round(1 + rng() * 2 * amt)));
  // keepBody: polish a crossover child without replacing or adding what it draws.
  const weight = (x: (typeof MUTATORS)[number]) => (keepBody && BODY.has(x[1]) ? 0 : amt < 0.6 && STRUCTURAL.has(x[1]) ? x[0] * 0.25 : x[0]);
  const total = MUTATORS.reduce((s, m) => s + weight(m), 0);
  let done = 0;
  for (let tries = 0; done < n && tries < 30; tries++) {
    let r = rng() * total;
    let m = MUTATORS[0];
    for (const x of MUTATORS) {
      r -= weight(x);
      if (r <= 0) {
        m = x;
        break;
      }
    }
    if (m[2](g, rng, amt)) {
      done++;
      log?.push(m[1]);
    }
  }
  return repair(g);
}

/** Checks two genomes differ (used to reject no-op children). */
export function sameGenome(a: Genome, b: Genome): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

export { OP_KINDS, PLACE_KINDS, MOTION_KINDS, DEFORM_KINDS, MATERIAL_KINDS, EMIT_KINDS };
