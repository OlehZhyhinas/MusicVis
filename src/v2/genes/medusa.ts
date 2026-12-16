import { fieldControls, range } from './fieldClock';

export const medusa = fieldControls(range(0, 2.5, 0.9), {
  size: range(0.06, 0.42, 0.24), dome: range(0.4, 1.55, 1), pulse: range(0, 1, 0.7), ribs: { ...range(4, 28, 14), int: true },
  strands: { ...range(3, 24, 16), int: true }, length: range(0.6, 3.8, 2.4), curl: range(0, 1, 0.5), drift: range(0, 1, 0.6),
  lace: range(0, 1, 0.65), spark: range(0, 1, 0.6), mist: range(0, 1, 0.5), depth: range(0, 1, 0.7),
});

// Sample the bell in its own spherical coordinates. Trailing filaments
// follow earlier phases of the swim cycle the farther they are from the rim.
export const MEDUSA_GLSL = /* glsl */ `
vec3 FLD(vec2 p) {
  vec4 A=EA, B=EB, C=EC, D=ED;
  float t=A.z, size=B.x*min(1.0,0.55+0.45*uAspect), aa=px()/size;
  vec3 rim=pal(A.y), silk=pal(A.y+0.3333), fire=pal(A.y+0.6667);
  vec2 q=p/size;
  float swim=sin(t*2.4), kick=B.z*(0.32*swim+0.68*A.w);
  q.y-=0.52+0.21*kick;
  q.x-=C.w*0.25*sin(t*0.86+min(q.y,0.0)*1.8);
  float w=1.0-0.23*kick, height=B.y*(0.94+0.24*kick);
  vec3 col=D.z*(rim*0.018+silk*0.01)*exp(-0.55*length(q));
  vec2 uv=p*18.0-vec2(0.09*sin(t+p.y*4.0),t*0.32);
  float mote=hash12(floor(uv));
  float d=length(fract(uv)-0.2-0.6*hash22(floor(uv)));
  col+=D.z*rim*smoothstep(0.74,1.0,mote)*(0.32*glow(d,0.027)+0.035*glow(d,0.1));
  if (q.y<0.25 && q.y>-C.y-0.25 && abs(q.x)<2.7) {
    for (int i=0; i<24; i++) {
      if (float(i)>=C.x) break;
      float fi=float(i), seed=hash11(fi+11.0);
      float angle=TAU*(fi+0.25)/C.x;
      float root=cos(angle), z=sin(angle);
      float len=C.y*(0.57+0.43*seed)*(1.0-0.23*abs(root));
      float y=-q.y-0.14*z, u=clamp(y/len,0.0,1.0);
      float ph=t*2.4-y*4.2+seed*4.0;
      float x=root*w*(0.93-0.35*sin(u*PI)-0.08*u);
      x+=C.z*(0.12*sin(ph)+0.21*sin(y*3.0-t*1.8+angle)+0.055*sin(ph*2.4))*smoothstep(0.0,0.42,u);
      float wide=(0.008+0.012*seed)*(1.0-0.78*u);
      float dx=abs(q.x-x);
      float filament=glow(dx,wide+aa)*wide/(wide+aa)+0.065*glow(dx,wide*4.0+aa);
      float bead=pow(0.5+0.5*cos(y*24.0-t*5.0+fi),12.0);
      float fade=(1.0-smoothstep(0.72,1.0,u))*smoothstep(-0.11,0.08,y);
      vec3 tint=mix(silk,rim,0.5+0.5*z);
      float light=0.5+0.32*z+D.y*bead*(0.65+1.4*A.w);
      col+=mix(tint,fire,u)*filament*fade*light;
      // Broad, translucent oral arms ride between the thinner threads.
      if (abs(root)<0.36) {
        float ruffle=sin(33.0*y+3.0*ph+3.0*sin(10.0*y+t));
        float edge=dx-0.09*(1.0-u)*(1.1+0.5*ruffle);
        col+=mix(silk,fire,0.5+0.5*ruffle)*fade*D.x*(0.14*glow(edge,0.018+aa)+0.055*glow(dx,0.09));
      }
    }
  }
  vec2 b=q/vec2(w,height);
  float lip=0.16*sqrt(max(0.0,1.0-b.x*b.x));
  float a=asin(clamp(b.x,-1.0,1.0));
  float scallop=D.x*0.032*cos(a*B.w*2.0+swim)*smoothstep(0.0,0.075,lip);
  float edge=b.y+lip+scallop;
  float r=length(vec2(b.x,max(0.0,b.y)));
  float mask=(1.0-smoothstep(1.0-aa,1.0+aa,r))*smoothstep(-aa,aa,edge);
  float z=sqrt(max(0.0,1.0-r*r));
  float theta=atan(b.x,max(0.0001,z))+0.12*sin(4.0*b.y-t);
  float rib=theta*B.w;
  float veins=pow(0.5+0.5*cos(rib),9.0);
  float silkWave=0.5+0.5*cos(rib*3.0+sin(9.0*b.y+t)*2.0);
  float comb=veins*(0.24+0.76*pow(silkWave,2.0));
  float dots=pow(silkWave,8.0)*pow(0.5+0.5*cos(60.0*b.y+sin(rib)*2.0),5.0);
  float flick=pow(0.5+0.5*cos(16.0*b.y+t*4.0),6.0);
  float fresnel=pow(1.0-z,2.0);
  vec3 tissue=mix(silk,rim,clamp(0.3+0.5*b.y+0.25*cos(rib),0.0,1.0));
  float light=0.08+0.12*veins+0.62*comb+0.62*fresnel+D.y*flick*veins;
  col+=tissue*mask*light*(0.72+0.8*kick);
  col+=mix(fire,vec3(1.0),0.32)*mask*dots*D.x*(0.13+0.5*flick);
  col+=fire*D.w*(0.25+0.45*A.w)*glow(length(b-vec2(0.0,0.2)),0.44);
  col+=rim*(0.24*glow(r-1.0,0.045)+0.09*glow(r-1.0,0.18))*smoothstep(-0.1,0.12,b.y);
  col+=mix(rim,vec3(1.0),0.32)*glow(r-1.0,0.009+aa)*smoothstep(-0.02,0.14,b.y);
  if (abs(b.x)<1.0) {
    col+=mix(fire,vec3(1.0),0.2)*(0.36+0.6*veins)*(glow(edge,0.016+aa)+0.21*glow(edge,0.07));
    col+=silk*0.28*glow(b.y-lip-scallop,0.018+aa);
  }
  return col*A.x*uLayerK;
}`;
