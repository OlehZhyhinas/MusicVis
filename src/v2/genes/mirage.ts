import { fieldControls, range } from './fieldClock';

export const mirage = fieldControls(range(-2, 2, 0.65), {
  sun: range(0.055, 0.44, 0.245), altitude: range(-0.06, 0.36, 0.145), melt: range(0, 1, 0.8), stripes: range(0, 1, 0.42),
  peaks: range(0, 1, 0.55), shards: range(0, 1, 0.68), float: range(0, 1, 0.55), tide: range(-0.32, 0.05, -0.13),
  chop: range(0, 1, 0.48), mirror: range(0, 1, 0.8), stars: range(0, 1, 0.62), eclipse: range(0, 1, 0.35),
});

// Each layer is an elevation profile at a different depth. Reflect the ray
// *before* evaluating the skyline to share the exact silhouettes with the sea.
export const MIRAGE_GLSL = /* glsl */ `
vec3 FLD(vec2 p) {
  vec4 A=EA, B=EB, C=EC, D=ED;
  float t=A.z, aa=px(), sea=C.w, below=max(0.0,sea-p.y);
  vec3 blaze=pal(A.y), dusk=pal(A.y+0.333), moon=pal(A.y+0.667);
  float ripple=0.0;
  if(below>0.0) {
    float z=1.0/(0.065+below);
    ripple=fbm2(vec2(p.x*9.0*z,12.0*z+t*2.4))-0.48;
    p.x+=ripple*D.x*(0.052+0.52*below);
    p.y=sea+below*(1.0+ripple*0.5*D.x);
  }
  float y=p.y-sea;
  float mist=exp(-y*5.0);
  vec3 col=dusk*(0.055+0.29*mist)+blaze*0.27*mist;
  vec2 sky=p*45.0+vec2(t*0.24,0.0);
  float seed=hash12(floor(sky));
  vec2 st=fract(sky)-0.15-0.7*hash22(floor(sky));
  col+=mix(moon,vec3(1.0),0.65)*D.z*smoothstep(0.8,1.0,seed)*glow(length(st),0.049)*(0.55+0.35*sin(420.0*seed+t));
  vec2 q=(p-vec2(0.0,B.y))/B.x;
  float r=length(q), e=aa/B.x;
  // Independent columns of viscous light pull the lower limb down.
  float strand=vnoise(vec2(36.0*q.x,5.0));
  float drip=pow(strand,3.0)*(0.65+0.35*sin(7.0*strand+t*1.9));
  float drag=B.z*(0.06+1.2*drip+0.12*pow(vnoise(vec2(q.x*83.0,9.0)),3.0))*(1.0+0.65*A.w);
  float edge=length(vec2(q.x,min(0.0,q.y+drag)+max(0.0,q.y)))-1.0;
  float disk=1.0-smoothstep(-e,e,edge);
  float line=0.5+0.5*cos((q.y+0.4*drag)*42.0+t);
  float bands=1.0-B.w*smoothstep(0.58,0.98,line)*(1.0-smoothstep(-0.9,0.45,q.y));
  vec3 sun=mix(blaze,moon,smoothstep(-0.65,1.1,q.y));
  col+=blaze*(0.3*exp(-2.8*abs(r-1.0))+0.11*exp(-abs(r-1.0)));
  col=mix(col,sun*(1.0+0.5*A.w)*bands,disk);
  col+=moon*glow(edge,0.012+e)*0.58;
  float cover=length(q-vec2(1.9-1.65*D.w+0.22*sin(t*0.57),0.43))-0.75*D.w;
  col*=1.0-0.975*smoothstep(0.0,0.05,D.w)*(1.0-smoothstep(-e,e,cover));
  col+=moon*glow(cover,0.007+e)*0.55*D.w;
  // Backlit mountain silhouettes with glancing side light on the ridges.
  for(int i=0;i<4;i++){
    float layer=float(i), x=p.x*(4.0+layer*3.4)+t*(0.14+0.19*layer)+layer*16.3;
    float hill=fbm2(vec2(x,layer))+0.19*fbm2(vec2(x*5.0,8.0))+0.045*vnoise(vec2(x*23.0,2.0));
    float slope=0.16+0.84*smoothstep(0.07,0.75,abs(p.x));
    float ridge=(0.035+0.44*C.x)*slope*hill*(1.0-0.18*layer)+0.045-0.017*layer;
    vec3 rock=mix(dusk,blaze,0.15)*(0.12+mist*0.25)*exp(-layer*0.92);
    rock+=moon*glow(y-ridge,0.002+aa)*0.16;
    col=mix(col,rock,1.0-smoothstep(ridge-aa,ridge+aa,y));
  }
  // Each suspended crystal is two unequal pyramids sharing a rotating girdle.
  float cell=0.26, id=floor(p.x/cell)+0.5;
  float n=hash11(id+28.7);
  float size=C.y*(0.023+0.075*n);
  if(size>0.001) {
    vec2 v=(p-vec2(id*cell,sea+0.21+0.28*n+0.064*C.z*sin(t*1.9+id*3.7)))/size;
    v=rot2(0.14*sin(t+id))*v;
    float cap=v.y>0.0?0.83:1.68;
    float dist=abs(v.x)+abs(v.y)/cap-0.64;
    float a=aa/size, seam=v.x-0.44*sin(t+id)*(0.64-abs(v.y)/cap);
    vec3 facet=mix(dusk*0.045,moon*0.26,smoothstep(-a,a,seam));
    if(v.y<0.0) facet=facet*0.28+blaze*0.024;
    facet+=moon*(0.4*glow(seam,0.018+a)+0.36*glow(v.y,0.024+a));
    col=mix(col,facet,1.0-smoothstep(-a,a,dist));
    col+=blaze*glow(dist,0.02+a)*(0.25+0.6*A.w);
  }
  if(below>0.0){
    col*=D.y*(0.62+0.62*ripple)*exp(-below*2.5);
    col+=moon*glow(p.x,0.075+below*0.62)*pow(max(0.0,ripple+0.53),6.0)*(0.65+A.w)*D.y;
  }
  col+=moon*glow(y,0.001+aa)*0.32;
  return col*A.x*uLayerK;
}`;
