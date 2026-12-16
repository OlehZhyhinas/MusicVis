import { fieldControls, range } from './fieldClock';

export const planet = fieldControls(range(-2, 2, 0.7), {
  size: range(0.06, 0.55, 0.26), tilt: range(0.07, 0.95, 0.32), reach: range(1.4, 3.5, 2.45), opacity: range(0, 1, 0.9),
  light: range(-1, 1, 0.35), bands: range(2, 24, 8), storm: range(0, 1, 0.5), air: range(0, 1, 0.6),
  stars: range(0, 1, 0.6), flare: range(0, 1, 0.5), orbit: range(0, 1, 0.6), spectrum: range(0, 1, 0.7),
});

// Orthographic sphere and a tilted equatorial plane, both in planet radii.
// The visible ring and the shadow it casts share the same radial density.
export const PLANET_GLSL = /* glsl */ `
float planetDust(float r, float reach, float aa) {
  float u = (r - 1.16) / (reach - 1.16);
  float edge = smoothstep(-aa, aa, r-1.16) * (1.0-smoothstep(-aa, aa, r-reach));
  float gap = smoothstep(0.022, 0.035+aa, abs(u-0.66)) * smoothstep(0.004, 0.011+aa, abs(u-0.84));
  float grain = fbm2(vec2(u*148.0, 5.0));
  return edge * gap * (0.32 + 0.42*vnoise(vec2(u*18.0, 2.0)) + 0.26*grain);
}
vec3 FLD(vec2 p) {
  vec4 A=EA, B=EB, C=EC, D=ED;
  float t=A.z, scale=B.x*min(1.0, 0.34+0.66*uAspect);
  vec2 q=p/scale;
  float r=length(q), aa=px()/scale;
  float s=B.y, c=sqrt(1.0-s*s);
  vec3 pole=vec3(0.0,c,s), sun=normalize(vec3(-0.82,0.64,C.x*1.65));
  vec3 a=pal(A.y), b=pal(A.y+0.3333), ice=pal(A.y+0.6667);
  vec3 col=vec3(0.0);
  for (int j=0; j<2; j++) {
    vec2 st=p*(j==0?32.0:76.0)+vec2(t*(j==0?0.09:0.035),float(j)*7.5);
    vec2 id=floor(st);
    float h=hash12(id+31.2);
    vec2 d=fract(st)-0.16-0.68*hash22(id);
    float spark=glow(length(d),j==0?0.042:0.075);
    col+=D.x*mix(ice,vec3(1.0),h)*spark*smoothstep(0.84,1.0,h)*(0.36+0.19*sin(t*2.0+h*340.0));
  }
  float sky=fbm2(p*3.2+vec2(0.02*t,0.0));
  col+=D.x*(ice*0.023+b*0.01)*sky*sky;
  float lit=clamp(dot(q/max(r,0.001),sun.xy)*0.65+0.38,0.0,1.0);
  float air=C.w*(0.55+0.75*lit+D.y*A.w);
  col+=ice*air*(0.35*exp(-abs(r-1.0)*24.0)+0.07*exp(-abs(r-1.0)*4.0));
  float z=sqrt(max(0.0,1.0-r*r));
  if (r<1.0+aa) {
    vec3 n=vec3(q,z);
    float lat=dot(n,pole);
    vec2 xz=rot2(t*0.23)*vec2(q.x,z*c-q.y*s);
    vec2 uv=vec2(xz.x+0.37*xz.y,lat)*vec2(2.6,7.0);
    float wind=fbm2(uv+vec2(0.15*t,0.0));
    float cloud=fbm2(uv*2.4+wind*3.2+vec2(xz.y,0.0));
    float v=lat+0.16*C.z*(wind+0.55*cloud-0.75);
    float band=0.5+0.5*sin(v*C.y*PI+wind*2.0);
    float fine=fbm2(vec2(v*C.y*5.0,xz.y*0.85));
    fine=mix(fine,0.5,smoothstep(0.35,1.6,aa*C.y*5.0));
    vec3 gas=mix(a,b,smoothstep(0.16,0.94,0.68*band+0.32*cloud));
    gas=mix(gas,mix(ice,vec3(1.0),0.35),smoothstep(0.57,0.94,fine)*0.82);
    float diffuse=max(0.0,dot(n,sun));
    float elev=dot(sun,pole);
    float h=abs(elev)>0.001 ? -lat/elev : -1.0;
    float shadow=h>0.0?planetDust(length(n+h*sun),B.z,aa*2.0)*B.w:0.0;
    vec3 face=gas*(0.05+diffuse*(0.55+fine*0.9))*(1.0-0.88*shadow);
    face+=ice*air*pow(1.0-z,3.0)*(0.2+lit*1.6);
    col=mix(col,face,1.0-smoothstep(1.0-aa,1.0+aa,r));
  }
  vec3 hit=vec3(q,-q.y*c/s);
  float rr=length(hit);
  if (rr>1.1 && rr<B.z+aa/s && (r>=1.0 || hit.z>z)) {
    float u=clamp((rr-1.16)/(B.z-1.16),0.0,1.0);
    float alpha=planetDust(rr,B.z,aa/s)*B.w;
    float shade=smoothstep(0.94,1.06,length(hit+sun*max(0.0,-dot(hit,sun))));
    float angle=atan(-q.y/s,q.x);
    float wave=0.5+0.5*cos(3.0*angle-3.0*t/pow(rr,1.5)+u*5.0);
    float energy=D.w*specAt(0.025+u*0.78);
    vec3 dust=mix(b,ice,0.5+0.5*cos(u*12.0));
    float glint=D.z*pow(wave,7.0)*(0.8+energy+2.3*A.w);
    vec3 ring=(dust*(0.4+energy*1.6)+mix(dust,vec3(1.0),0.45)*glint)*(0.12+shade*0.88);
    col=mix(col,ring,alpha);
  }
  return col*A.x*uLayerK;
}`;
