const canvas = document.querySelector("#panorama");
const context = canvas.getContext("2d");
const layer = document.querySelector("#layer");
const loadStatus = document.querySelector("#explorer-status");
const modes = [...document.querySelectorAll("button[data-mode]")];
const sceneChoice = document.querySelector("#explorer-scene");
const textures = new Map();
const globePitch=18*Math.PI/180;
const cameraDistance=4.8;
const rayScale=1/Math.sqrt(cameraDistance*cameraDistance-1);
const view = {mode:"sphere", yaw:0, pitch:globePitch, zoom:1};
let texture, activeSource, scheduled = false, mapping, frame;
const lighting=document.createElement("canvas");
const lightContext=lighting.getContext("2d");
const clamp = (v,a,b) => Math.min(b,Math.max(a,v));
const wrap = n => ((n % 1) + 1) % 1;
function redraw(geometry = true) {
  if (geometry) mapping = null;
  if (!scheduled) { scheduled = true; requestAnimationFrame(paint); }
}
// Sample the graticule in the same longitude/latitude frame as the ERP texture.
function sphereArc(latitude,longitude){
  const points=[];
  for(let degree=latitude===null?-90:-180;degree<=(latitude===null?90:180);degree+=2){
    const lat=(latitude??degree)*Math.PI/180,lon=(longitude??degree)*Math.PI/180;
    points.push([Math.cos(lat)*Math.sin(lon),Math.sin(lat),Math.cos(lat)*Math.cos(lon)]);
  }
  return points;
}
const graticule=[
  ...[-60,-30,0,30,60].map(lat=>sphereArc(lat,null)),
  ...Array.from({length:8},(_,i)=>sphereArc(null,15+45*i))
];
function drawGraticule(w,h){
  const radius=Math.min(w,h)*.48*view.zoom;
  const cy=Math.cos(view.yaw),sy=Math.sin(view.yaw),cp=Math.cos(view.pitch),sp=Math.sin(view.pitch);
  context.save();context.beginPath();
  for(const arc of graticule){
    let visible=false;
    for(const [x,y,z] of arc){
      const forward=x*sy+z*cy;
      const depth=y*sp+forward*cp;
      if(depth<=1/cameraDistance){visible=false;continue;}
      const scale=radius/(rayScale*(cameraDistance-depth));
      const px=w/2+scale*(x*cy-z*sy),py=h/2-scale*(y*cp-forward*sp);
      if(visible)context.lineTo(px,py);else context.moveTo(px,py);
      visible=true;
    }
  }
  context.lineWidth=1.75;context.strokeStyle="rgba(23,37,51,.24)";context.stroke();
  context.lineWidth=.8;context.strokeStyle="rgba(255,255,255,.60)";context.stroke();
  context.restore();
}
function paint() {
  scheduled = false;
  if (!texture) return;
  const w = Math.min(1060,Math.round(canvas.clientWidth));
  const h = Math.max(1,Math.round(w*canvas.clientHeight/canvas.clientWidth));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width=w; canvas.height=h; mapping=null; frame=null;
  }
  if (!frame) frame=context.createImageData(w,h);
  const ew=Math.min(w,h*2), eh=ew/2, ex=(w-ew)/2, ey=(h-eh)/2;
  if (!mapping) {
    mapping=new Int32Array(w*h);
    const radius=Math.min(w,h)*.48*view.zoom;
    const focal=.5*h/Math.tan((74/view.zoom)*Math.PI/360);
    const shade=view.mode==="sphere"?lightContext.createImageData(w,h):null;
    const sp=Math.sin(view.pitch), cp=Math.cos(view.pitch);
    const width=texture.width, height=texture.height;
    for(let y=0;y<h;y++) for(let x=0;x<w;x++){
      const index=y*w+x;
      let u,v;
      if(view.mode==="erp"){
        u=(x-ex)/ew; v=(y-ey)/eh;
        if(u<0||u>=1||v<0||v>=1){mapping[index]=-1;continue;}
      }else{
        const globe=view.mode==="sphere";
        const scale=globe?radius:focal;
        let a=(x+.5-w/2)/scale,b=(h/2-y-.5)/scale,c=1;
        const r=a*a+b*b;
        if(globe){
          if(r>1){mapping[index]=-1;continue;}
          const distance=(cameraDistance-Math.sqrt(1-r))/(1+rayScale*rayScale*r);
          a*=distance*rayScale;b*=distance*rayScale;c=cameraDistance-distance;
          const diffuse=Math.max(0,-.52*a+.65*b+.55*c);
          const brightness=.63+.41*diffuse+.035*Math.pow(1-c,3);
          const offset=index*4;
          const tone=brightness>1?255:0;
          shade.data[offset]=shade.data[offset+1]=shade.data[offset+2]=tone;
          shade.data[offset+3]=Math.round(255*Math.abs(1-brightness));
        }else{
          const length=Math.sqrt(1+r);a/=length;b/=length;c/=length;
        }
        u=wrap(.5+Math.atan2(a,cp*c-sp*b)/(2*Math.PI));
        v=.5-Math.asin(clamp(cp*b+sp*c,-1,1))/Math.PI;
      }
      mapping[index]=Math.min(height-1,Math.floor(v*height))*width+Math.min(width-1,Math.floor(u*width));
    }
    if(shade){
      lighting.width=w;lighting.height=h;
      lightContext.putImageData(shade,0,0);
    }
  }
  const dest=new Uint32Array(frame.data.buffer);
  const width=texture.width;
  const shift=view.mode==="erp"?0:Math.round(wrap(view.yaw/(2*Math.PI))*width)%width;
  for(let i=0;i<dest.length;i++){
    const index=mapping[i];
    dest[i]=index<0?0:texture.pixels[index+shift-(index%width+shift>=width?width:0)];
  }
  context.putImageData(frame,0,0);
  if(view.mode==="sphere"){
    context.drawImage(lighting,0,0);
    drawGraticule(w,h);
  }
  if(view.mode==="erp"){
    const x=ex+ew*wrap(.5+view.yaw/(2*Math.PI)),y=ey+eh*(.5-view.pitch/Math.PI);
    context.beginPath();context.arc(x,y,6,0,2*Math.PI);
    context.strokeStyle="#172035";context.lineWidth=4;context.stroke();context.strokeStyle="white";context.lineWidth=2;context.stroke();
  }
}
async function changeTexture(){
  const key="assets/explorer-dit360/"+sceneChoice.value+"/"+layer.value+".webp";
  activeSource=key;
  loadStatus.hidden=true;
  try{
    if(!textures.has(key)){
      const img=new Image();img.src=key;
      await img.decode();
      const buffer=document.createElement("canvas");buffer.width=img.width;buffer.height=img.height;
      const ctx=buffer.getContext("2d");ctx.drawImage(img,0,0);
      if(activeSource!==key)return;
      if(textures.size>=8)textures.delete(textures.keys().next().value);
      textures.set(key,{width:img.width,height:img.height,pixels:new Uint32Array(ctx.getImageData(0,0,img.width,img.height).data.buffer)});
    }
    if(activeSource===key){texture=textures.get(key);redraw();}
  }catch{if(activeSource===key){loadStatus.textContent="This panorama could not be loaded. Please reload the page.";loadStatus.hidden=false;}}
}
function updateSphereBounds(){
  const radius=Math.min(canvas.clientWidth,canvas.clientHeight)*.48*view.zoom;
  canvas.style.setProperty("--hit-radius",radius+"px");
}
function hitsPanorama(e){
  if(view.mode!=="sphere")return true;
  const r=canvas.getBoundingClientRect();
  return Math.hypot(e.clientX-r.left-r.width/2,e.clientY-r.top-r.height/2)<=Math.min(r.width,r.height)*.48*view.zoom;
}
function setMode(mode){
  if(mode==="sphere" && view.mode!=="sphere")view.zoom=1;
  view.mode=mode;
  canvas.dataset.mode=mode;
  updateSphereBounds();
  for(const button of modes)button.setAttribute("aria-pressed",String(button.dataset.mode===mode));
  redraw();
}
function zoom(factor){view.zoom=clamp(view.zoom*factor,.7,2.25);updateSphereBounds();redraw();}
const reducedMotion=matchMedia("(prefers-reduced-motion: reduce)");
let rotating=true, onScreen=false, spinTimer=0;
function updateSpin(){
  clearInterval(spinTimer);
  if(!rotating || !onScreen || document.hidden || reducedMotion.matches || view.mode!=="sphere")return;
  let last=performance.now();
  spinTimer=setInterval(()=>{
    const now=performance.now();
    view.yaw+=Math.min(100,now-last)*.00014;
    last=now;
    redraw(false);
  },40);
}
function pauseSpin(){rotating=false;updateSpin();}
new IntersectionObserver(([entry])=>{onScreen=entry.isIntersecting;updateSpin();}).observe(canvas);
document.addEventListener("visibilitychange",updateSpin);
reducedMotion.addEventListener("change",updateSpin);
function resetSphere(){
  Object.assign(view,{yaw:0,pitch:globePitch,zoom:1});
  setMode("sphere");rotating=true;updateSpin();
}
document.addEventListener("click",e=>{
  if(!rotating && !e.target.closest("#panorama,.explorer-bar"))resetSphere();
});
for(const button of modes)button.onclick=()=>{pauseSpin();setMode(button.dataset.mode);};
function selectScene(){
  const selectedKey="assets/explorer-dit360/"+sceneChoice.value+"/"+layer.value+".webp";
  if(activeSource!==selectedKey || !loadStatus.hidden)changeTexture();
}
sceneChoice.addEventListener("input",selectScene);
sceneChoice.addEventListener("change",selectScene);
for(const button of document.querySelectorAll("[data-scene-step]")){
  button.addEventListener("click",()=>{
    const count=sceneChoice.options.length;
    sceneChoice.selectedIndex=(sceneChoice.selectedIndex+Number(button.dataset.sceneStep)+count)%count;
    selectScene();
  });
}
layer.onchange=()=>{pauseSpin();changeTexture();};
let drag=null;
canvas.onpointerdown=e=>{
  if(!e.isPrimary||e.button!==0||!hitsPanorama(e))return;
  const wasSpinning=rotating && !reducedMotion.matches;
  pauseSpin();canvas.focus({preventScroll:true});canvas.setPointerCapture(e.pointerId);
  drag={wasSpinning,id:e.pointerId,x:e.clientX,y:e.clientY,yaw:view.yaw,pitch:view.pitch,moved:false};
};
canvas.onpointermove=e=>{
  if(!drag||drag.id!==e.pointerId)return;
  const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
  if(Math.hypot(dx,dy)>4)drag.moved=true;
  if(!drag.moved||view.mode==="erp")return;
  const speed=2.6/(canvas.clientHeight*view.zoom);
  view.yaw=drag.yaw-dx*speed;view.pitch=clamp(drag.pitch+dy*speed,-Math.PI/2,Math.PI/2);redraw();
};
canvas.onpointerup=e=>{
  if(!drag||drag.id!==e.pointerId)return;
  if(!drag.moved && !drag.wasSpinning){
    if(view.mode==="erp"){
      const r=canvas.getBoundingClientRect(),w=Math.min(r.width,r.height*2),h=w/2;
      const u=(e.clientX-r.left-(r.width-w)/2)/w,v=(e.clientY-r.top-(r.height-h)/2)/h;
      if(u>=0&&u<=1&&v>=0&&v<=1){view.yaw=(u-.5)*2*Math.PI;view.pitch=(.5-v)*Math.PI;setMode("inside");}
    }else setMode("erp");
  }
  drag=null;
};
canvas.onlostpointercapture=()=>{drag=null;};
canvas.addEventListener("wheel",e=>{if(view.mode==="erp"||!hitsPanorama(e))return;e.preventDefault();pauseSpin();zoom(Math.exp(-clamp(e.deltaY,-150,150)*.0015));},{passive:false});
canvas.onkeydown=e=>{
  const step=.12;
  switch(e.key){
    case "ArrowLeft":view.yaw-=step;break; case "ArrowRight":view.yaw+=step;break;
    case "ArrowUp":view.pitch=clamp(view.pitch+step,-Math.PI/2,Math.PI/2);break;
    case "ArrowDown":view.pitch=clamp(view.pitch-step,-Math.PI/2,Math.PI/2);break;
    case "+":case "=":zoom(1.15);break; case "-":zoom(1/1.15);break;
    case "Enter":setMode(view.mode==="erp"?"sphere":"erp");break;default:return;
  }
  e.preventDefault();pauseSpin();redraw();
};
new ResizeObserver(()=>{updateSphereBounds();redraw();}).observe(canvas);
setMode("sphere");
const textureLoader = new IntersectionObserver(([entry]) => {
  if (!entry.isIntersecting) return;
  textureLoader.disconnect();
  if (!activeSource) changeTexture();
}, {rootMargin: "250px 0px"});
textureLoader.observe(canvas);

function refreshExpand(button,expanded){
  button.textContent=expanded?"×":"⛶";
  button.title=button.ariaLabel=expanded?"Exit expanded view":"Expand comparison";
}
for(const button of document.querySelectorAll(".expand")){
  const card=button.closest(".comparison-case");
  button.onclick=async()=>{
    if(document.fullscreenElement){await document.exitFullscreen();return;}
    if(!card.classList.contains("expanded")&&card.requestFullscreen){
      try{await card.requestFullscreen();return;}catch{}
    }
    const expanded=card.classList.toggle("expanded");
    document.body.classList.toggle("has-expanded",expanded);
    refreshExpand(button,expanded);
  };
}
document.addEventListener("fullscreenchange",()=>{
  for(const b of document.querySelectorAll(".expand"))refreshExpand(b,b.closest(".comparison-case")===document.fullscreenElement);
});
document.addEventListener("keydown",e=>{
  if(e.key==="Escape")document.querySelector(".comparison-case.expanded .expand")?.click();
});
