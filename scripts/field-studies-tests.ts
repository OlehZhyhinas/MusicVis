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
  for (const [name, field] of Object.entries({ planet, medusa, arcade })) {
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

  const pop = Population.seeded(1);
  const ids = Array.from({ length: 12 }, (_, i) => 'X' + (105+i));
  for (const id of ids) pop.members.delete('G0-' + id);
  pop.seedVersion = SEED_VERSION - 1;
  const changed = pop.upgradeSeeds(2);
  check('field-studies.upgrade', changed.length === ids.length && ids.every(id => changed.includes('G0-' + id)),
    'upgrading an existing population adds all twelve studies without changing earlier seeds');

  const rng = mulberry32(105116);
  for (const [j, kind] of ['planet', 'medusa', 'arcade', 'ripple'].entries()) {
    const parents = ids.slice(j*3, j*3+3).map(id => pop.get('G0-' + id)!.genome);
    const locus = kind === 'ripple' ? 'deform' : 'shape';
    let kept = 0, valid = true;
    for (let i = 0; i < 60; i++) {
      const child = mutate(crossover(parents[i%3], SEEDS[i].genome, rng), rng);
      if (child.bodies.some(b => b[locus].kind === kind)) kept++;
      valid &&= validate(child).length === 0 && JSON.stringify(child) === JSON.stringify(repair(child));
    }
    check(kind + '.breeding', kept > 0 && valid && parents.every(g => g.bodies[0][locus].kind === kind),
      kept + '/60 crosses retained the gene after mutation, with valid and stable children');
  }
}
