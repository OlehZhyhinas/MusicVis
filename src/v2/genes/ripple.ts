import type { Schema } from '../genome';

// A travelling angular shear. Radius stays invariant so the inverse for
// distance fields exactly undoes the forward map used by curve vertices.
export const RIPPLE_SCHEMA: Schema = {
  amp: { min: 0, max: 1.4, def: 0.42 },
  span: { min: 0.08, max: 1.2, def: 0.32 },
  rate: { min: -2, max: 2, def: 0.5, choices: [-2,-1,-0.5,-0.25,0,0.25,0.5,1,2] },
  decay: { min: 0, max: 8, def: 1.4 },
  x: { min: -0.5, max: 0.5, def: 0 },
  y: { min: -0.5, max: 0.5, def: 0 },
};

export function packRipple(E: Float32Array, o: number, P: (k: string) => number, bars: number): void {
  E[o] = P('amp');
  E[o + 1] = 2 * Math.PI / P('span');
  E[o + 2] = 2 * Math.PI * ((bars * P('rate')) % 1);
  E[o + 3] = P('decay');
  E[o + 4] = P('x');
  E[o + 5] = P('y');
}

export const RIPPLE_GLSL = /* glsl */ `
vec2 rippleMap(vec2 q, vec4 D, vec2 center, float direction, out float k) {
  vec2 v = q-center;
  float r = length(v), phase = r*D.y-D.z;
  float a = D.x*exp(-r*D.w);
  float shear = r*a*abs(D.y*cos(phase)-D.w*sin(phase));
  k = 2.0/(sqrt(4.0+shear*shear)+shear);
  return center + rot2(direction*a*sin(phase))*v;
}
`;
