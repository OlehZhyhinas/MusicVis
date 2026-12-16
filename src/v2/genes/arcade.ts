import { fieldControls, range } from './fieldClock';

export const arcade = fieldControls(range(-2.5, 3, 0.9), {
  form: { ...range(0, 2, 0), choices: [0, 1, 2] }, width: range(0.55, 1.9, 1), height: range(0.4, 1.8, 1), spacing: range(0.55, 2.4, 1.25),
  bend: range(-1, 1, 0.32), spectrum: range(0, 1, 0.75), chase: range(0, 1, 0.6), haze: range(0, 1, 0.45),
  wet: range(0, 1, 0.8), rough: range(0, 1, 0.45), trim: range(0, 1, 0.65), pool: range(0, 1, 0.5),
});

// Intersect the viewing ray with a stack of evenly spaced portals. Each
// projects its own mirror image below the floor, clipped at its feet.
export const ARCADE_GLSL = /* glsl */ `
vec3 FLD(vec2 p) {
  vec4 A=EA, B=EB, C=EC, D=ED;
  float travel=A.z, t=uPhase, h=0.65;
  p.y-=0.045;
  vec3 sky=pal(A.y+0.6667);
  float horizon=length(p*vec2(0.95,1.3));
  vec3 col=sky*C.w*(0.065*exp(-horizon*2.7)+1.8*exp(-horizon*29.0));
  float water=fbm2(vec2(p.x*13.0,p.y*210.0+t*1.6))-0.5;
  if (p.y<0.0) {
    float z=h/(-p.y+0.0001);
    float lane=abs(fract(p.x*z*2.0+0.5)-0.5);
    float slab=abs(fract(z/B.w+travel+0.5)-0.5);
    col+=sky*(0.042*glow(lane,0.021*z)+0.035*glow(slab,0.025*z))*exp(-0.19*z);
    col+=sky*D.w*glow(p.x+water*0.06,0.08-0.17*p.y)*0.28;
  }
  for (int i=11; i>=0; i--) {
    float index=floor(travel)+float(i);
    float z=(float(i)+1.0-fract(travel))*B.w;
    float fade=smoothstep(0.18,0.8,z)*(1.0-smoothstep(9.0,12.0,z/B.w))*exp(-0.095*z);
    vec2 q=p*z;
    q.x-=C.x*(sin(index*0.62)-sin((travel-1.0)*0.62))*0.52;
    bool refl=q.y< -h;
    if (refl) {
      q.y=-2.0*h-q.y;
      q.x+=D.y*water*0.16;
      fade*=D.x*(0.52+0.7*water);
    }
    float bin=mod(index,12.0)/12.0;
    float level=specAt(0.035+0.7*bin)*C.y;
    float x=abs(q.x)/B.y, y=max(0.0,q.y/B.z-0.25);
    float shape=B.x<0.5?length(vec2(x,y)):B.x<1.5?max(x,0.65*x+y):max(x,y);
    float d=shape-1.0;
    float aa=max(0.002,px()*z);
    float chase=0.5+0.5*cos(index*1.57-uBeats*1.57);
    vec3 ink=pal(A.y+bin);
    float glowK=0.42+level*1.7+C.z*chase*chase*(0.55+0.85*A.w);
    // A dark structural rib separates the two neon edges.
    float rib=1.0-smoothstep(0.042,0.042+aa,abs(d-0.046));
    col*=1.0-rib*min(1.0,fade*1.6);
    float strip=glow(d,0.009+aa)+0.28*glow(d,0.038+aa)+0.095*glow(d,0.14);
    float outer=glow(d-0.094,0.006+aa);
    float ticks=0.5+0.5*cos((x-y+q.y*0.6)*52.0);
    vec3 light=ink*(strip+outer*D.z)*(0.4+0.6*glowK);
    light+=mix(ink,vec3(1.0),0.4)*glow(d,0.004+aa)*0.46*glowK;
    light+=sky*D.z*glow(d-0.05,0.018+aa)*pow(ticks,6.0)*0.48;
    float meter=1.0-smoothstep(0.0,0.04,q.y+h-0.08-level*1.45);
    light+=mix(ink,sky,0.4)*meter*glow(x-0.91,0.024+aa)*(0.5+0.5*sin(q.y*80.0))*1.6;
    float base=length(vec2(x-1.0,q.y+h));
    light+=ink*D.w*(0.75+level)*(glow(base,0.16)+2.0*glow(base,0.039));
    col+=light*fade;
  }
  return col*A.x*uLayerK;
}`;
