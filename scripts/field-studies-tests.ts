import { oracle } from '../src/v2/genes/oracle';
import { mirage } from '../src/v2/genes/mirage';
import { INVERSION_SCHEMA, packInversion } from '../src/v2/genes/inversion';
import { LEVIATHAN_SCHEMA, LeviathanSimulation } from '../src/v2/genes/leviathan';
import { MESH_STRIDE } from '../src/v2/genes/meshGeometry';
import { buildSources } from '../src/v2/glsl';
import { planet } from '../src/v2/genes/planet';
import { medusa } from '../src/v2/genes/medusa';
import { arcade } from '../src/v2/genes/arcade';
import { packRipple, RIPPLE_SCHEMA } from '../src/v2/genes/ripple';
import { defaultParams, repair, validate } from '../src/v2/genome';
import { crossover, mulberry32, mutate } from '../src/v2/ops';
import { Population } from '../src/v2/population';
import { SEEDS, SEED_VERSION } from '../src/v2/seeds';

type Check = (name: string, ok: boolean, detail: string) => void;

export function fieldStudiesTests(check: Check): void {
  for (const [name, field] of Object.entries({ planet, medusa, arcade, oracle, mirage })) {
    const p = defaultParams(field.schema);
    const E = new Float32Array(20).fill(-19);
    const mem: Record<string, number> = {};
    const step = (dt: number, beat: number) => field.pack(E, 2, k => p[k], mem, k => name + k, dt, 1, beat);
    step(0.1, 1);
    const travel = E[4], peak = E[5];
    p.speed = 0;
    step(0.25, 0);
    check(name + '.clock', travel > 0 && E[4] === travel && peak > E[5] && E[5] > 0,
      'zero speed holds position while the beat decays');
    const controls = Object.keys(p).filter(k => k !== 'speed');
    const packed = controls.every((k, i) => E[6+i] === Math.fround(p[k]));
    check(name + '.packing', packed && E.slice(0,4).every(v => v === -19) && E[18] === -19,
      'field parameters stay within their slots and preserve gain and hue');
  }

  const p = defaultParams(RIPPLE_SCHEMA);
  const E = new Float32Array(8).fill(-1);
  p.x = -0.21;
  p.y = 0.16;
  const pack = (t: number) => packRipple(E, 1, k => p[k], t);
  let periodic = true;
  for (const rate of RIPPLE_SCHEMA.rate.choices!) {
    p.rate = rate;
    pack(0.38);
    const phase = E[3];
    pack(4.38);
    periodic &&= Math.abs(phase - E[3]) < 1e-6;
  }
  check('ripple.clock', periodic && E[0] === -1 && E[7] === -1 && E[5] === Math.fround(p.x)
    && E[6] === Math.fround(p.y) && Math.abs(E[2]*p.span-2*Math.PI) < 1e-5,
    'both travel directions close on the bar clock and pack the focus after the wave');

  const lens = defaultParams(INVERSION_SCHEMA);
  const a = new Float32Array(12).fill(-1), b = a.slice(), memory = {};
  const stepLens = (dt: number, beat: number) => packInversion(a, b, 4, k => lens[k], memory, 'lens', dt, beat);
  stepLens(0.1, 1);
  const angle = b[4], size = a[4];
  lens.spin *= -1;
  stepLens(0.1, 0);
  check('inversion.motion', angle > 0 && Math.abs(b[4]) < 1e-6 && size > a[4] && a[4] > lens.size
    && a[3] === -1 && a[8] === -1 && b[3] === -1 && b[8] === -1,
    'reversing rotation retraces the orbit as the beat decays without overwriting adjacent ops');
  const source = repair(SEEDS.find(s => s.origin === 'X126')!.genome);
  const view = buildSources(source);
  source.chain[0].stage = 'warp';
  source.carrier.kind = 'warp';
  const warp = buildSources(source);
  check('inversion.stages', view.composite.includes('float footprint=') && warp.feedback.includes('float footprint=')
    && !view.feedback.includes('float footprint=') && !warp.composite.includes('float footprint='),
    'the recursive mapping only runs in its selected stage');

  const music = { hit: false, onset: 0, noteOn: 0, held: 0, legato: 0, bass: 0, vocals: 0, pitch: 60 };
  for (const form of [0, 1, 2]) {
    const params = { ...defaultParams(LEVIATHAN_SCHEMA), form, bones: 96, speed: 0 };
    const simulation = new LeviathanSimulation();
    const base = simulation.step(params, music, 0).slice();
    // Compare the wave at the first and middle vertebrae. The last vertex
    // attribute carries the same arrival time used to open the corresponding fins.
    const stride = 24 * 3 * MESH_STRIDE;
    const hit = simulation.step(params, { ...music, noteOn: 1 }, 0.01).slice();
    for (let i = 0; i < 6; i++) simulation.step(params, music, 0.1);
    const middle = simulation.step(params, music, 0);
    const k = 48 * stride + MESH_STRIDE - 1;
    check('leviathan.wave.' + form, hit[10] > 0.6 && hit[k] < 0.01 && middle[10] < 0.01 && middle[k] > 0.6
      && middle.length === params.bones * stride && middle.every(Number.isFinite)
      && middle.some((x, i) => i % MESH_STRIDE < 3 && Math.abs(x-base[i]) > 0.05),
      'a note fans the fins in sequence on a finite mesh with the maximum bone count');
    for (let i = 0; i < 10; i++) simulation.step(params, music, 0.1);
    check('leviathan.rest.' + form, simulation.step(params, music, 0).every((v, i) => v === base[i]),
      'a stopped spine returns exactly to its resting geometry after the impulse');
  }

  const pop = Population.seeded(1);
  const ids = Array.from({ length: 24 }, (_, i) => 'X' + (105+i));
  for (const id of ids) pop.members.delete('G0-' + id);
  pop.seedVersion = SEED_VERSION - 1;
  const changed = pop.upgradeSeeds(2);
  check('field-studies.upgrade', changed.length === ids.length && ids.every(id => changed.includes('G0-' + id)),
    'upgrading an existing population adds both sets of twelve studies without changing earlier seeds');

  const rng = mulberry32(105116);
  for (const [j, kind] of ['planet', 'medusa', 'arcade', 'ripple', 'oracle', 'mirage', 'leviathan', 'inversion'].entries()) {
    const parents = ids.slice(j*3, j*3+3).map(id => pop.get('G0-' + id)!.genome);
    const carries = (g: typeof parents[number]) => kind === 'inversion'
      ? g.chain.some(op => op.op === kind)
      : g.bodies.some(b => b[kind === 'ripple' ? 'deform' : 'shape'].kind === kind);
    let kept = 0, valid = true;
    for (let i = 0; i < 60; i++) {
      const child = mutate(crossover(parents[i%3], SEEDS[i].genome, rng), rng);
      if (carries(child)) kept++;
      valid &&= validate(child).length === 0 && JSON.stringify(child) === JSON.stringify(repair(child));
    }
    check(kind + '.breeding', kept > 0 && valid && parents.every(carries),
      kept + '/60 crosses retained the gene after mutation, with valid and stable children');
  }
}
