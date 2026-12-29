import { useEffect, useRef, useState } from "react";

type V = [number, number, number];
type RGB = [number, number, number];
type Face = { points: V[]; normal: V; color: RGB };
type Part = "Elbow" | "Wrist" | "Palm" | "Finger";
type Props = { selected: string[]; onToggle: (channel: string) => void; disabled?: boolean; feminine?: boolean };

const add = (a: V, b: V): V => [a[0]+b[0],a[1]+b[1],a[2]+b[2]];
const sub = (a: V, b: V): V => [a[0]-b[0],a[1]-b[1],a[2]-b[2]];
const mul = (p: V, s: number): V => [p[0]*s,p[1]*s,p[2]*s];
const dot = (a: V, b: V) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const cross = (a: V,b: V):V=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const unit = (v:V):V => mul(v,1/(Math.hypot(...v)||1));
const mean = (points:V[]):V => mul(points.reduce(add,[0,0,0] as V),1/points.length);
const mix = (a:RGB,b:RGB,t:number):RGB=>a.map((v,i)=>v+(b[i]-v)*t) as RGB;
const parts:Part[] = ["Elbow","Wrist","Palm","Finger"];
const stations = [0.27,0.43,0.59,0.75];
const base:RGB=[179,197,211], joint:RGB=[139,166,187], arm:RGB=[163,185,203];
const light=unit([-0.52,0.72,0.84]), rim=unit([0.92,0.06,-0.34]);
const axes = {x:[1,0,0] as V,y:[0,1,0] as V,z:[0,0,1] as V};

function surface(faces:Face[], center:V, rings:V[][], color:RGB){
  for(let r=0;r<rings.length-1;r++) for(let j=0;j<rings[r].length;j++){
    const k=(j+1)%rings[r].length;
    const points=[rings[r][j],rings[r][k],rings[r+1][k],rings[r+1][j]];
    const p=mean(points); let n=unit(cross(sub(points[1],points[0]),sub(points[3],points[0])));
    if(Math.hypot(...n)<.001) n=unit(sub(p,center));
    if(dot(n,sub(p,center))<0)n=mul(n,-1);
    faces.push({points,normal:n,color});
  }
}

// A real three-dimensional mesh (orthographic projection and local lighting),
// rendered on a normal canvas. No Three.js, model download or GPU dependency.
function ellipsoid(faces:Face[],center:V,radii:V,color:RGB,basis=[axes.x,axes.y,axes.z],lat=16,lon=24){
  const rings:V[][]=[];
  for(let i=0;i<=lat;i++){
    const phi=-Math.PI/2+(Math.PI*i/lat), ring:V[]=[];
    for(let j=0;j<lon;j++){
      const theta=2*Math.PI*j/lon;
      const x=Math.cos(phi)*Math.cos(theta)*radii[0],y=Math.sin(phi)*radii[1],z=Math.cos(phi)*Math.sin(theta)*radii[2];
      ring.push(add(center,add(mul(basis[0],x),add(mul(basis[1],y),mul(basis[2],z)))));
    }
    rings.push(ring);
  }
  surface(faces,center,rings,color);
}
function limb(faces:Face[],a:V,b:V,r0:number,r1:number,color:RGB){
  const y=unit(sub(b,a)),x=unit(cross(y,axes.z)),z=unit(cross(x,y));
  const center=mul(add(a,b),.5),len=Math.hypot(...sub(b,a));
  const rings:V[][]=[];
  for(let i=0;i<=16;i++){
    const t=i/16, pos=add(a,mul(sub(b,a),t));
    const taper=Math.sin(Math.PI*t)**.30, radius=(r0+(r1-r0)*t)*taper;
    const ring:V[]=[];
    for(let j=0;j<24;j++){
      const q=j*Math.PI/12;
      ring.push(add(pos,add(mul(x,radius*Math.cos(q)),mul(z,radius*.88*Math.sin(q)))));
    }
    rings.push(ring);
  }
  if(len>.001)surface(faces,center,rings,color);
}

function buildModel(selected:string[], accent:RGB){
  const faces:Face[]=[];
  const points:Record<string,V>={};
  const color=(key:string,c:RGB):RGB=>selected.includes(key)?mix(c,accent,.78):c;
  // Rounded anatomical upper-body mannequin, with independent joint zones.
  const torsoRings:[number,number,number,number][]=[
    [-1.08,.43,.23,0],[-1.01,.56,.27,0],[-.77,.58,.30,0],[-.45,.53,.27,0],
    [-.13,.58,.31,0],[.14,.69,.35,0],[.42,.75,.34,0],[.68,.77,.29,0],
    [.81,.62,.25,0],[.96,.37,.21,0],[1.05,.24,.18,0]
  ];
  surface(faces,[0,-.05,0],torsoRings.map(([y,rx,rz,z])=>Array.from({length:40},(_,i)=>{
    const a=i*Math.PI/20;return [rx*Math.cos(a),y,z+rz*Math.sin(a)] as V;
  })),base);
  ellipsoid(faces,[0,1.05,0],[.20,.27,.18],joint);
  // Continuous stylized neck and head, deliberately non-identifying.
  const headRings:[number,number,number,number][]=[
    [1.13,.06,.07,.04],[1.20,.19,.19,.04],[1.34,.27,.251,.03],[1.51,.322,.285,.015],
    [1.73,.335,.301,-.01],[1.91,.292,.270,-.03],[2.00,.176,.171,-.025],[2.05,.01,.01,0]
  ];
  surface(faces,[0,1.65,0],headRings.map(([y,rx,rz,z])=>Array.from({length:40},(_,i)=>{
    const a=i*Math.PI/20;return [rx*Math.cos(a),y,z+rz*Math.sin(a)] as V;
  })),base);
  for(const sign of [-1,1]){
    const side=sign<0?"R":"L"; // front view: patient's right is at viewer's left
    const shoulder:V=[sign*.73,.72,0],elbow:V=[sign*1.02,.18,.015],
      wrist:V=[sign*1.23,-.50,.085],palm:V=[sign*1.30,-.70,.115];
    ellipsoid(faces,shoulder,[.255,.285,.25],arm);
    limb(faces,[sign*.71,.84,0],[sign*1.045,.09,.02],.235,.16,arm);
    ellipsoid(faces,elbow,[.152,.17,.145],color(side+" Elbow",joint));
    limb(faces,[sign*1.015,.25,.015],[sign*1.245,-.55,.09],.169,.112,arm);
    ellipsoid(faces,wrist,[.12,.125,.095],color(side+" Wrist",joint));
    const handAxis=unit(sub(palm,wrist)), across=unit(cross(handAxis,axes.z));
    ellipsoid(faces,palm,[.135,.19,.085],color(side+" Palm",base),[across,handAxis,axes.z]);
    // Four articulated fingers and a thumb. The index is the control channel.
    for(let i=0;i<4;i++){
      const offset=(i-1.5)*.061;
      const origin=add(palm,add(mul(handAxis,.13),mul(across,offset)));
      const len=[.24,.28,.255,.195][i];
      const end=add(origin,add(mul(handAxis,len),mul(across,(i-1.5)*.018)));
      const c=i===0?color(side+" Finger",base):base;
      ellipsoid(faces,mul(add(origin,end),.5),[.035,len*.60,.035],c,[across,unit(sub(end,origin)),axes.z],9,12);
      if(i===0)points[side+" Finger"]=end;
    }
    const thumb:V=add(palm,[sign*-.147,-.015,.025]);
    ellipsoid(faces,thumb,[.045,.106,.045],base,[across,unit([sign*-.45,-.89,0]),axes.z],10,14);
    points[side+" Elbow"]=elbow;points[side+" Wrist"]=wrist;points[side+" Palm"]=palm;
  }
  return {faces,points};
}

export default function CapabilityModel3D({selected,onToggle,disabled=false,feminine=false}:Props){
  const canvas=useRef<HTMLCanvasElement|null>(null),stage=useRef<HTMLDivElement|null>(null);
  const [angle,setAngle]=useState(-12);
  useEffect(()=>{
    const target=canvas.current,host=stage.current;if(!target||!host)return;
    const accent:RGB=feminine?[239,149,225]:[54,235,213];
    const {faces,points}=buildModel(selected,accent);
    const paint=()=>{
      const w=host.clientWidth,h=host.clientHeight;if(!w||!h)return;
      const dpr=Math.min(window.devicePixelRatio||1,2);
      target.width=Math.round(w*dpr);target.height=Math.round(h*dpr);
      const ctx=target.getContext("2d");if(!ctx)return;
      ctx.scale(dpr,dpr);ctx.clearRect(0,0,w,h);
      const a=angle*Math.PI/180,c=Math.cos(a),s=Math.sin(a);
      const rotate=(v:V):V=>[v[0]*c+v[2]*s,v[1],-v[0]*s+v[2]*c];
      // Reserve the real width of the enlarged joint buttons at both sides.
      const buttonWidth=host.querySelector<HTMLButtonElement>(".pc-joint")?.offsetWidth||112;
      const sideInset=buttonWidth+8;
      const scale=Math.max(10,Math.min((w-2*(sideInset+12))/3.5,(h-84)/3.5));
      const project=(p:V):V=>{const v=rotate(p);return [w*.5+v[0]*scale,h*.48-(v[1]-.43)*scale,v[2]];};
      // Subtle viewing platform and light bloom behind the mannequin.
      const glow=ctx.createRadialGradient(w/2,h*.49,10,w/2,h*.49,w*.42);
      glow.addColorStop(0,feminine?"rgba(125,73,142,.25)":"rgba(22,145,163,.22)");glow.addColorStop(1,"rgba(7,20,34,0)");
      ctx.fillStyle=glow;ctx.fillRect(0,0,w,h);
      ctx.save();ctx.translate(w/2,h*.92);ctx.scale(1,.24);
      ctx.strokeStyle="rgba(116,204,216,.17)";ctx.lineWidth=1;
      for(let i=1;i<=3;i++){ctx.beginPath();ctx.ellipse(0,0,scale*(.64+i*.25),scale*(.64+i*.25),0,0,2*Math.PI);ctx.stroke();}
      ctx.restore();
      const sorted=faces.map(f=>({f,p:f.points.map(project),n:rotate(f.normal)})).sort((x,y)=>mean(x.p)[2]-mean(y.p)[2]);
      for(const {f,p,n} of sorted){
        if(n[2]<-.035)continue;
        const diffuse=Math.max(0,dot(n,light)),edge=Math.max(0,dot(n,rim));
        const half=unit([light[0],light[1],light[2]+1]);
        const spec=.25*Math.max(0,dot(n,half))**18;
        const luminance=.36+.68*diffuse+.11*edge;
        const shade=f.color.map((v,i)=>Math.min(255,Math.round(v*luminance+spec*255+(i===2?7:0))));
        const fill="rgb("+shade.join(",")+")";
        ctx.beginPath();ctx.moveTo(p[0][0],p[0][1]);for(const v of p.slice(1))ctx.lineTo(v[0],v[1]);ctx.closePath();ctx.fillStyle=fill;ctx.strokeStyle=fill;ctx.lineWidth=.70;ctx.fill();ctx.stroke();
      }
      // Leader lines and illuminated joint markers correspond to the actual
      // 3D coordinates; the labelled HTML buttons remain easy to air-select.
      for(const side of ["R","L"])for(let i=0;i<parts.length;i++){
        const key=side+" "+parts[i],q=project(points[key]),isOn=selected.includes(key);
        const edgeX=side==="R"?sideInset:w-sideInset,elbowX=side==="R"?edgeX+14:edgeX-14,endY=h*stations[i];
        ctx.beginPath();ctx.moveTo(q[0],q[1]);ctx.lineTo(elbowX,endY);ctx.lineTo(edgeX,endY);
        ctx.strokeStyle=isOn?"rgb("+accent.join(",")+")":"rgba(164,198,219,.45)";ctx.lineWidth=isOn?1.8:1;
        ctx.setLineDash(isOn?[]:[4,4]);ctx.stroke();ctx.setLineDash([]);
        ctx.beginPath();ctx.arc(q[0],q[1],isOn?6:4,0,Math.PI*2);
        ctx.fillStyle=isOn?"rgb("+accent.join(",")+")":"#c7d9e4";ctx.fill();
        ctx.beginPath();ctx.arc(q[0],q[1],isOn?11:8,0,Math.PI*2);ctx.strokeStyle=isOn?"rgba("+accent.join(",")+",.45)":"rgba(199,217,228,.25)";ctx.stroke();
      }
    };
    paint();
    const observer=new ResizeObserver(paint);observer.observe(host);
    return()=>observer.disconnect();
  },[selected,angle,feminine]);
  return <div className="pc-model">
    <div ref={stage} className="pc-model-stage">
      <canvas ref={canvas} aria-hidden="true"/>
      <div className="pc-model-caption"><span className="pc-model-dot"/> 3D movement map</div>
      <span className="pc-model-side pc-model-right">RIGHT</span><span className="pc-model-side pc-model-left">LEFT</span>
      {(["R","L"] as const).map(side=>parts.map((part,i)=>{
        const channel=side+" "+part,active=selected.includes(channel);
        return <button key={channel} type="button" className={"pc-joint "+(side==="R"?"pc-joint-right ":"pc-joint-left ")+(active?"pc-joint-active":"")}
          style={{top:`${stations[i]*100}%`}} aria-label={(side==="R"?"Right ":"Left ")+part} aria-pressed={active} disabled={disabled}
          onClick={()=>onToggle(channel)}><span className="pc-joint-check">{active?"✓":"+"}</span>{part}</button>;
      }))}
      <div className="pc-model-footer">
        <button type="button" aria-label="Rotate model left" disabled={disabled||angle<=-48} onClick={()=>setAngle(a=>Math.max(-48,a-18))}>↶</button>
        <button type="button" disabled={disabled} onClick={()=>setAngle(0)}>Front</button>
        <button type="button" aria-label="Rotate model right" disabled={disabled||angle>=48} onClick={()=>setAngle(a=>Math.min(48,a+18))}>↷</button>
      </div>
    </div>
    <div className="pc-model-legend"><span><i/> Selected movement</span><span><i/> Available movement</span><span>Patient's anatomical sides</span></div>
  </div>;
}
