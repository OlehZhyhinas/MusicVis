// EA.xy are the engine's gain and hue. EA.zw carry integrated travel and a
// softened beat. EB..ED hold each field's controls in declaration order.
import type { ParamSpec, Schema } from '../genome';

export const range = (min: number, max: number, def: number): ParamSpec => ({ min, max, def });

export function fieldControls(speed: ParamSpec, controls: Schema) {
  const keys = Object.keys(controls);
  if (keys.length > 12) throw new Error('Field exceeds EB..ED');
  const schema: Schema = { speed, ...controls };
  function pack(E: Float32Array, o: number, P: (k: string) => number, mem: Record<string, number>,
    key: (k: string) => string, dt: number, tempo: number, beat: number): void {
    // Integrate rate changes so a reaction or a live speed edit never jumps the scene.
    const t = key('travel'), b = key('beat');
    E[o + 2] = mem[t] = (mem[t] ?? 0) + dt * tempo * P('speed');
    const prev = mem[b] ?? 0;
    E[o + 3] = mem[b] = prev + (beat - prev) * (1 - Math.exp(-dt * (beat > prev ? 20 : 6)));
    for (let i = 0; i < keys.length; i++) E[o + 4 + i] = P(keys[i]);
  }
  return { schema, pack };
}
