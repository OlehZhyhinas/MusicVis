import { fieldControls, range } from './fieldClock';

export const oracle = fieldControls(range(0, 2, 0.72), {
  size: range(0.09, 0.54, 0.32), open: range(0.12, 1, 0.78), pupil: range(0.12, 0.8, 0.36), slit: range(0, 1, 0.15),
  gaze: range(0, 1, 0.75), blink: range(0, 1, 0.8), fibers: range(0, 1, 0.85), crown: range(0, 1, 0.65),
  eyes: { ...range(0, 16, 8), int: true }, orbit: range(1.1, 2.1, 1.45), rays: range(0, 1, 0.48), gild: range(0, 1, 0.74),
});

// Almond-shaped lids clip the whole cornea, including its moving reflections.
// The radial noise is sampled on a circle, so the iris closes without a seam.
export const ORACLE_GLSL = /* glsl */ `
vec3 oracleEye(vec2 q, float aa, float phase, float h, vec4 A, vec4 B, vec4 C, float gild) {
  vec3 jewel=pal(h), deep=pal(h+0.333), gold=pal(h+0.667);
  float t=A.z, blink=pow(max(0.0,cos(t*1.74+phase)),64.0)*C.y;
  float lid=(1.0-q.x*q.x)*B.y*(0.86-0.8*blink);
  float sd=abs(q.y)-lid;
  float cover=1.0-smoothstep(-aa,aa,sd);
  vec2 look=C.x*vec2(0.25*sin(t*1.83+phase),0.1*cos(t*2.34-phase));
  vec2 uv=(q-look)/0.56;
  float r=length(uv);
  vec2 dir=uv/max(0.0001,r);
  float inner=B.z*(1.0+0.36*A.w+0.07*sin(3.1*t));
  float v=(r-inner)/max(0.08,1.0-inner);
  vec2 fiberUV=rot2(t*0.13+0.04*sin(r*11.0-t))*dir;
  float vein=fbm2(fiberUV*38.0+vec2(r*2.8,0.0));
  float fine=vnoise(fiberUV*102.0+vein*1.1);
  // Fade the finest spokes as the satellite eyes approach pixel size.
  float resolution=1.0-smoothstep(0.014,0.09,aa);
  float iris=mix(0.6,vein*0.95+0.4*mix(0.5,fine,resolution),C.z*(0.32+0.68*resolution));
  vec3 pigment=mix(deep,jewel,smoothstep(0.28,0.86,iris+0.16*sin(v*6.0)));
  pigment=mix(pigment,gold,0.8*glow(v-0.1-0.35*vein,0.19));
  pigment*=0.13+1.35*iris*iris*(1.0-smoothstep(0.69,1.0,r));
  float irisEdge=glow(r-0.96,0.014+aa);
  vec3 pearl=mix(deep,vec3(1.0),0.32+0.2*q.y)*(0.22+0.73*sqrt(max(0.0,1.0-dot(q,q))));
  vec3 col=mix(pigment,pearl,smoothstep(0.98,1.03,r))+jewel*irisEdge*0.55;
  float pupil=length(uv*vec2(1.0+3.4*B.w,1.0-0.3*B.w))-inner;
  col=col*smoothstep(-aa,aa,pupil)+gold*glow(pupil,0.015+aa)*0.7;
  vec2 shine=(uv+vec2(0.32,-0.39)+look*0.7);
  col+=vec3(1.0,0.97,0.89)*(1.9*glow(length(shine),0.088)+0.27*glow(length(shine),0.24)
    +1.3*glow(length(shine-vec2(0.16,0.1)),0.036));
  col*=cover*(0.4+0.6*smoothstep(0.0,0.21,-sd));
  // Parallel wire rims, with an enamel bead at each corner.
  float edge=glow(sd,0.014+aa)+0.6*glow(sd-0.072,0.007+aa)+0.13*glow(sd,0.095);
  col+=gold*gild*edge*(0.62+0.35*cos(q.x*9.0+t))*(1.0-smoothstep(1.0,1.055,abs(q.x)));
  col+=jewel*glow(length(vec2(abs(q.x)-1.0,q.y)),0.047);
  return col;
}
vec3 FLD(vec2 p) {
  vec4 A=EA, B=EB, C=EC, D=ED;
  float fit=B.x*min(1.0,0.16+0.84*uAspect), aa=px()/fit;
  vec2 q=p/fit;
  float r=length(q), t=A.z, a=r>0.0001?atan(q.y,q.x):0.0;
  float turn=a-t*0.23;
  vec3 metal=pal(A.y+0.667), ink=pal(A.y+0.333), jewel=pal(A.y);
  float petal=0.5+0.5*cos(16.0*turn+0.7*sin(8.0*a+t));
  float filigree=abs(fract(0.5+5.0*r+0.72*petal)-0.5);
  float ring=glow(r-1.14,0.009+aa)+0.5*glow(r-1.09,0.004+aa);
  float bead=length(vec2(r-1.17,0.057*sin(40.0*turn)));
  float etch=glow(filigree,0.04+aa)*smoothstep(0.72,1.05,r)*(1.0-smoothstep(1.32,1.83,r));
  float spoke=96.0*a+3.0*sin(12.0*a+t)+2.8*r;
  float ray=mix(pow(0.5+0.5*cos(spoke),9.0),0.045,smoothstep(1.4,3.1,fwidth(spoke)));
  float sound=specAt(0.04+0.66*abs(sin(4.0*turn)));
  float tail=1.38+0.5*petal+sound*1.45;
  vec3 col=ink*(0.025+0.11*petal)*glow(r-1.1,0.6);
  col+=C.w*(metal*(ring*0.6+glow(bead,0.021+aa))+mix(jewel,metal,petal)*etch*0.35);
  col+=D.z*jewel*ray*smoothstep(0.82,1.16,r)*(1.0-smoothstep(1.22,tail,r))*(0.32+sound);
  if (D.x>0.5 && abs(r-D.y)<0.68) {
    // Only the nearest eye in the wheel can cover this pixel.
    float stepA=TAU/D.x, i=floor(turn/stepA+0.5);
    float s=min(0.5,0.87*D.y*sin(PI/max(2.0,D.x)));
    vec2 loc=rot2(-i*stepA-0.23*t)*q-vec2(D.y,0.0);
    vec2 eye=vec2(loc.y,-loc.x)/s;
    float phase=TAU*mod(i,D.x)/D.x;
    col*=smoothstep(0.64,1.1,length(eye));
    col+=oracleEye(eye,aa/s,phase,A.y+0.16*sin(phase),A,B,C,D.w)*(1.0-smoothstep(1.0,1.12,abs(eye.x)));
  }
  col*=smoothstep(0.0,0.14,abs(q.y)-(1.0-q.x*q.x)*B.y*0.9);
  col+=oracleEye(q,aa,2.1,A.y,A,B,C,D.w);
  return col*A.x*uLayerK;
}`;
