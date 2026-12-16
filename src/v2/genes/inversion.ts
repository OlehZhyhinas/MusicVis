import type { Schema } from '../genome';
import { range } from './fieldClock';

export const INVERSION_SCHEMA: Schema = {
  size: range(0.15, 1.25, 0.59), n: { ...range(3, 12, 7), int: true },
  zoom: range(0.1, 0.95, 0.43), lens: range(-0.65, 1.2, 0.38),
  spin: range(-0.18, 0.18, 0.018), orbit: range(-0.42, 0.42, 0.13),
  rim: range(0, 1, 0.38), pulse: range(0, 1, 0.28),
};

// Circle inversions fill the gaps between tangent lenses. The two possible
// inversion circles are orthogonal to the three discs surrounding each gap.
// Fold into one sector per step, carrying the local orientation back out.
export const INVERSION_GLSL = /* glsl */ `{
  float angle=PI/OA.y, sn=sin(angle), cs=cos(angle);
  float belt=1.0/(1.0+sn), core=(1.0-sn)*belt;
  vec2 point=rot2(-OB.x)*p/OA.x;
  float shift=OB.y;
  point+=shift*vec2(sin(OB.x*2.0),cos(OB.x*2.0));
  // Propagate the screen pixel footprint through each inversion. Once a
  // whole lens spans only a handful of pixels, fade it into dark glass.
  float footprint=px()/OA.x, orientation=0.0, depth=0.0;
  vec2 lens=vec2(0.0);
  for (int k=0;k<8;k++) {
    float rr=dot(point,point);
    if(rr>1.0) { point/=rr; footprint/=rr; }
    if(length(point)<=core) { lens=point/core; footprint/=core; break; }
    float sector=2.0*angle*floor(atan(point.y,point.x)/(2.0*angle)+0.5);
    point=rot2(-sector)*point;
    orientation+=sector;
    vec2 local=(point-vec2(belt,0.0))/(belt*sn);
    if(dot(local,local)<=1.0) { lens=local; footprint/=(belt*sn); break; }
    float reach=length(point)<sqrt(core)?core:1.0;
    vec2 center=vec2(reach,point.y<0.0?-reach*sn/cs:reach*sn/cs);
    vec2 delta=point-center;
    float factor=center.y*center.y/max(1e-7,dot(delta,delta));
    point=center+delta*factor;
    footprint*=factor;
    depth+=1.0;
  }
  float r=length(lens);
  float rim=glow(r-0.973,0.016)+0.24*glow(r-0.93,0.06);
  vec3 light=pal(0.15*depth+0.12*orientation);
  vAdd+=OB.z*(light*rim+vec3(0.45)*glow(length(lens-vec2(-0.31,0.47)),0.093));
  lensVisibility*=exp(-0.13*depth)*(1.0-smoothstep(0.055,0.24,footprint))*(1.0-step(8.0,depth));
  p=rot2(orientation+OB.x)*lens*OA.z*(1.0+OA.w*(r*r-0.5));
}`;

export function packInversion(a: Float32Array, b: Float32Array, j: number, P: (k: string) => number,
  mem: Record<string, number>, key: string, dt: number, beat: number): void {
  const phase = mem[key] = ((mem[key] ?? 0) + dt * P('spin')) % 1;
  const decay = Math.exp(-12 * dt);
  const pulse = mem[key+'.pulse'] = (mem[key+'.pulse'] ?? 0) * decay + beat * (1-decay);
  a[j] = P('size') * (1+0.23*pulse*P('pulse'));
  a[j+1] = P('n');
  a[j+2] = P('zoom');
  a[j+3] = P('lens');
  b[j] = phase * Math.PI * 2;
  b[j+1] = P('orbit');
  b[j+2] = P('rim');
}
