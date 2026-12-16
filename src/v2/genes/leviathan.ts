import type { Params, Schema } from '../genome';
import type { SculptureMusic } from './fracture';
import { range } from './fieldClock';
import { add, sub, mul, cross, unit, rotateAxis, MESH_STRIDE, type V3 } from './meshGeometry';

export const LEVIATHAN_SCHEMA: Schema = {
  size: range(0.08, 0.58, 0.36), form: { ...range(0, 2, 0), choices: [0, 1, 2] },
  bones: { ...range(16, 96, 62), int: true }, fins: range(0.05, 0.72, 0.45),
  armor: range(0.03, 0.19, 0.11), fold: range(0, 1, 0.55), twist: range(-2, 2, 0.6),
  speed: range(-2, 2, 0.7), surge: range(0, 1, 0.85), turn: range(-0.06, 0.06, 0.014),
  tilt: range(-0.32, 0.32, 0.08), prism: range(0, 1, 0.45), clarity: range(0, 1, 0.68),
};

const TAU = Math.PI * 2;
function spine(u: number, form: number, t: number): V3 {
  const a = u * TAU;
  if (form === 1) {
    return [(u-0.5)*3.1, 0.49*Math.sin(1.55*a-t), 0.46*Math.cos(1.55*a-t)];
  }
  if (form === 2) {
    // A trefoil with a nonzero depth separation at each apparent crossing.
    const r=0.83+0.32*Math.cos(3*a+t);
    return [r*Math.cos(2*a), r*Math.sin(2*a), 0.49*Math.sin(3*a+t)];
  }
  const r=0.88+0.12*Math.cos(5*a-1.2*t);
  return [r*Math.cos(a), r*Math.sin(a), 0.28*Math.sin(3*a+t)];
}

/** An armored spine and two banks of counter-sweeping vanes. Each transient
 * travels along the animal in elapsed seconds, independent of frame rate. */
export class LeviathanSimulation {
  time = 0;
  private phase = 0;
  private previous = 0;
  private waves: number[] = [];
  private buffer = new Float32Array(0);
  private cursor = 0;

  private triangle(a: V3, b: V3, c: V3, u: number, light: number): void {
    const n=unit(cross(sub(b,a),sub(c,a)));
    const data=this.buffer;
    for (let k=0;k<3;k++) {
      const v=k===0?a:k===1?b:c, i=this.cursor;
      data[i]=v[0]; data[i+1]=v[1]; data[i+2]=v[2];
      data[i+3]=n[0]; data[i+4]=n[1]; data[i+5]=n[2];
      data[i+6]=+(k===0); data[i+7]=+(k===1); data[i+8]=+(k===2);
      data[i+9]=u; data[i+10]=light;
      this.cursor+=MESH_STRIDE;
    }
  }

  step(p: Params, music: SculptureMusic, dt: number): Float32Array {
    const h=Math.max(0, Math.min(0.1,dt));
    this.time+=h;
    this.phase+=h*p.speed*(1+0.48*music.bass);
    const impulse=Math.max(music.onset,music.noteOn);
    if (music.hit || (impulse>0.45 && this.previous<=0.45)) {
      const last=this.waves.at(-1) ?? -1;
      if (this.time-last>0.12) this.waves.push(this.time);
    }
    this.previous=impulse;
    while (this.waves.length && this.time-this.waves[0]>1.5) this.waves.shift();

    const count=p.bones, t=this.phase, stride=1/count;
    // Two pyramids per joint and one double-sided blade on each flank.
    const length=count*24*3*MESH_STRIDE;
    if (this.buffer.length<length) this.buffer=new Float32Array(length);
    this.cursor=0;
    for(let i=0;i<count;i++) {
      const u=(i+0.5)*stride, a=TAU*u, center=spine(u,p.form,t);
      const prev=spine(u-0.5*stride,p.form,t), next=spine(u+0.5*stride,p.form,t);
      const tangent=unit(sub(next,prev));
      const side=rotateAxis(unit(cross(tangent,[0,0,1])),tangent,
        p.twist*Math.sin(a*3-t)+0.36*Math.cos(a*2+t));
      const normal=unit(cross(side,tangent));
      const envelope=p.form===1?0.1+0.9*Math.pow(Math.sin(u*Math.PI),0.55):1;
      let pulse=0;
      for(const start of this.waves) {
        const d=(this.time-start)*0.86-u;
        pulse+=Math.exp(-d*d*190);
      }
      pulse=Math.min(pulse,1)*p.surge;
      const radius=p.armor*envelope*(1+0.36*pulse);
      const axis=[add(center,mul(side,radius)),add(center,mul(normal,radius*1.25)),
        add(center,mul(side,-radius)),add(center,mul(normal,-radius))];
      for(let k=0;k<4;k++) {
        const l=axis[k], r=axis[(k+1)%4];
        this.triangle(prev,l,r,u,pulse);
        this.triangle(next,r,l,u,pulse);
      }
      for(const sign of [-1,1]) {
        const flap=0.5+0.5*Math.sin(4*a-3*t+0.5*sign);
        const lift=0.15+p.fold*1.35*flap-0.86*pulse;
        const ray=add(mul(side,sign*Math.cos(lift)),mul(normal,Math.sin(lift)));
        const span=p.fins*envelope*(0.79+0.2*Math.sin(5*a-t)+0.46*pulse+0.1*music.held);
        const root=axis[sign===1?0:2];
        const mid=add(root,add(mul(ray,span*0.54),mul(tangent,-0.08*span)));
        const tip=add(root,add(mul(ray,span),mul(tangent,-0.52*span)));
        const ridge=add(mid,mul(normal,0.08*span));
        const left=add(mid,mul(tangent,-0.13*span)), right=add(mid,mul(tangent,0.13*span));
        const keel=add(mid,mul(normal,-0.04*span));
        for (const edge of [ridge,keel]) {
          this.triangle(root,left,edge,u,pulse);
          this.triangle(root,edge,right,u,pulse);
          this.triangle(edge,left,tip,u,0.32+pulse);
          this.triangle(edge,tip,right,u,0.32+pulse);
        }
      }
    }
    return this.buffer.subarray(0,this.cursor);
  }
}
