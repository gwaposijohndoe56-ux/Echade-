/*
 * ECHO ARCADE — SHARED HAND DETECTION ENGINE
 * -----------------------------------------------------------------------------
 * One shared AI-first hand-control engine with an offline classical fallback for every Echo Arcade game.
 *
 * Detection pipeline:
 *   1. Primary: MediaPipe Gesture Recognizer (trained palm/hand model + a
 *      21-landmark hand model + trained gesture classification).
 *   2. GPU delegate is attempted first; the same model falls back to CPU when
 *      the browser/device cannot initialize the GPU delegate.
 *   3. Landmark geometry, handedness, gesture confidence, and palm position are
 *      fused into stable player tracks, rather than selecting skin-colour blobs.
 *   4. Pointing gestures move the cursor from the index fingertip; other poses
 *      use a weighted palm anchor. A One-Euro filter smooths each axis.
 *   5. Closed-fist clicks use both the model's trained gesture label and a
 *      geometry cross-check, with temporal latch/release hysteresis.
 *   6. If the AI runtime/model cannot load or repeatedly fails, the existing
 *      calibrated YCbCr + foreground classical-vision tracker takes over.
 *
 * The model runs on-device after its runtime/model assets load. The initial
 * setup fetches SDK/WASM/model files from a CDN; MediaPipe's package privacy
 * notice says it may send usage metrics, but camera frames are processed locally.
 * This is a much stronger learned detector, not a promise of perfect results
 * on every webcam, lighting condition, device, hand pose, or camera placement.
 * -----------------------------------------------------------------------------
 */
(function(){'use strict';
const PW=320,COLS=['#ff5fa2','#3aa7ff','#ffb21f','#3ecf6e'],NAMES=['P1','P2','P3','P4'];
const H=window.Hand={n:1,max:1,on:false,click:'dwell',cfg:{},S:[],dwellT:.75};
/*
 * The production path is a learned landmark + gesture model. The older
 * foreground/chroma tracker remains available as a no-network fallback.
 * Pinning the SDK version avoids a silent breaking change in a school build.
 */
const MP_VERSION='1.3.0';
const MP_CDNS=[
 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@'+MP_VERSION,
 'https://unpkg.com/@mediapipe/tasks-vision@'+MP_VERSION
];
const MP_MODEL='https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task';
const AI={lib:null,vision:null,recognizer:null,ready:false,loading:false,promise:null,
 error:'',delegate:'none',lastTimestamp:0,lastVideoTime:-1,lastInferAt:0,
 inferenceMs:0,fps:0,frames:0,lastFpsAt:0,framesInWindow:0,errors:0,
 engine:'classical',modelVersion:MP_VERSION};
let video,pc,pcv,ph=180,stream=null,prevY,raw,mask,mot,fg,lab,stack,order,xs,raf=0,lastT=0,ready=false,panel,pip,box,prevCv,pctx,status,curs=[],btns=[],frameN=0,holder=null,hovered=new Set(),bgY,bgCb,bgCr,bgFrames=0,bgReady=false,bgAccumY,bgAccumCb,bgAccumCr,globalExposure=0,calibrationMessage='',cameraSession=0,cameraRequest=false,cameraRequestSession=0;
const store={get(k){try{return localStorage.getItem(k)}catch(e){return null}},set(k,v){try{localStorage.setItem(k,v)}catch(e){}}};
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
function mkS(){
 return {
  lock:false, vis:false, x:.5, y:.5, sx:-99, sy:-99,
  lost:0, acq:0, cand:null, age:0, hist:[],
  fx:{}, fy:{}, cb:[65,140], cr:[118,190],
  modelCb:102, modelCr:150, modelCbSd:18, modelCrSd:20,
  area:0, areaS:0, areaF:0, boxW:0, boxH:0, openArea:0, openWidth:0, openHeight:0,
  lx:0, ly:0, vx:0, vy:0, lastCandidateAt:0,
  fist:0, fistOpenFrames:0, fistClosedFrames:0, fistLatched:false,
  bx:null, pt:null, quality:0,
  // Learned-model telemetry. Landmark coordinates are mirrored camera pixels.
  landmarks:[],handedness:'Unknown',handConfidence:0,
  gestureName:'Unknown',gestureConfidence:0,curlScore:0,extendedCount:0,curledCount:0,
  trackConfidence:0,lastPalmX:0,lastPalmY:0,identityAge:0,
  dw:{ax:0,ay:0,t:0,key:null,blocked:false,cool:0,el:null}
 };
}
for(let i=0;i<4;i++)H.S.push(mkS());
/* one-euro filter */
function oe(f,x,t,minC,beta){if(f.x===undefined){f.x=x;f.dx=0;f.t=t;return x}const dt=Math.max(1e-3,t-f.t);f.t=t;const a=(c)=>1/(1+(1/(2*Math.PI*c))/dt);const dx=(x-f.x)/dt;f.dx+=a(1)*(dx-f.dx);const al=a(minC+beta*Math.abs(f.dx));f.x+=al*(x-f.x);return f.x}
/* ---------- UI ---------- */
const CSS=`.hc-cur{position:fixed;left:0;top:0;z-index:99999;pointer-events:none;width:0;height:0;display:none}
.hc-cur.show{display:block}
.hc-cur .r{position:absolute;left:-26px;top:-26px;width:52px;height:52px;border-radius:50%;background:conic-gradient(var(--c) calc(var(--p,0)*1turn),#ffffff55 0);-webkit-mask:radial-gradient(circle,transparent 19px,#000 20px);mask:radial-gradient(circle,transparent 19px,#000 20px);filter:drop-shadow(0 0 4px #0008)}
.hc-cur .d{position:absolute;left:-17px;top:-17px;width:34px;height:34px;border-radius:50%;background:var(--c);opacity:.28;border:3px solid #fff;box-sizing:border-box;box-shadow:0 2px 8px #0006}
.hc-cur b{position:absolute;left:-12px;top:-14px;font-size:24px;line-height:1;filter:drop-shadow(0 2px 2px #0007)}
.hc-cur i{position:absolute;left:14px;top:14px;font:900 11px ui-rounded,system-ui,sans-serif;font-style:normal;background:var(--c);color:#fff;border-radius:8px;padding:1px 6px;box-shadow:0 1px 3px #0006}
.hc-cur.click .d{animation:hcPop .4s}
@keyframes hcPop{40%{transform:scale(1.8);opacity:.7}}
.hc-t{outline:4px solid var(--hc,#ffb21f)!important;outline-offset:2px;filter:brightness(1.08)}
.hc-ov{position:fixed;inset:0;z-index:99990;display:none;align-items:center;justify-content:center;padding:12px;background:#1b0f2acc;-webkit-backdrop-filter:blur(6px);backdrop-filter:blur(6px);overflow:auto;font-family:ui-rounded,"Trebuchet MS",system-ui,sans-serif;color:#3b1d4a}
.hc-ov.show{display:flex}
.hc-box{margin:auto;width:min(620px,100%);background:linear-gradient(#fff,#fff4fa);border-radius:28px;padding:18px 20px 16px;box-shadow:0 0 0 6px #fff,0 0 0 10px #ffc2dd,0 30px 80px #0007;text-align:center}
.hc-box h2{margin:0;font-size:clamp(22px,5vw,28px);font-weight:900}
.hc-sub{margin:4px 0 10px;font-size:13.5px;font-weight:700;opacity:.75;line-height:1.4}
.hc-prev{position:relative;width:100%;aspect-ratio:16/9;max-height:42dvh;margin:0 auto;border-radius:18px;overflow:hidden;background:#150c20;box-shadow:0 0 0 3px #19e3ff55,0 0 22px #19e3ff55}
.hc-prev canvas{position:absolute;inset:0;width:100%;height:100%;display:block}
.hc-msg{position:absolute;left:0;right:0;bottom:6px;font:800 12px ui-monospace,monospace;color:#9ff;text-shadow:0 0 6px #000;padding:0 6px}
.hc-row{display:flex;flex-wrap:wrap;align-items:center;justify-content:center;gap:6px 10px;margin:9px 0 0;font-size:13px;font-weight:800}
.hc-seg{display:inline-flex;background:#f6e3ee;border-radius:999px;padding:3px}
.hc-seg button,.hc-b{border:0;font:inherit;font-weight:800;font-size:13px;color:#3b1d4a;background:transparent;padding:7px 13px;border-radius:999px;cursor:pointer}
.hc-seg button.on{background:linear-gradient(#ff82b9,#ff4f98);color:#fff;box-shadow:0 2px 0 #d63a7d}
.hc-tips{margin:10px 0 0;padding:0 0 0 20px;text-align:left;font-size:12.5px;line-height:1.45;font-weight:600}
.hc-btns{display:flex;gap:8px;justify-content:center;margin-top:12px;flex-wrap:wrap}
.hc-b{background:#fff;box-shadow:0 3px 0 #ecc3dc;padding:10px 18px;font-size:14px}
.hc-b.pri{background:linear-gradient(#ff82b9,#ff4f98);color:#fff;box-shadow:0 3px 0 #d63a7d}
.hc-b:active{transform:translateY(2px)}
.hc-pip{position:fixed;left:max(10px,env(safe-area-inset-left));bottom:max(10px,env(safe-area-inset-bottom));z-index:99980;width:min(210px,32vw);display:none;border-radius:14px;overflow:hidden;box-shadow:0 0 0 3px #fff,0 6px 18px #0006;cursor:pointer;background:#150c20}
.hc-pip.show{display:block}
.hc-pip .hc-prev{max-height:none;border-radius:0;box-shadow:none}
.hc-btn.on{background:#9dffb8!important;color:#0a3a1a!important}
.hc-btn.hcw{display:block;margin:10px auto 0;border:2px solid currentColor;background:#ffffffa8;border-radius:999px;padding:8px 18px;font:inherit;font-weight:800;font-size:14px;color:inherit;cursor:pointer}
.hc-btn.hcw.on{border-color:#1fa458}
.hc-btn.on::after{content:"";display:inline-block;width:8px;height:8px;border-radius:50%;background:#1fa458;margin-left:4px;vertical-align:middle}
@media (prefers-reduced-motion:reduce){.hc-cur .d{animation:none}}`;
function build(){
 const st=document.createElement('style');st.textContent=CSS;document.head.appendChild(st);
 video=document.createElement('video');video.setAttribute('playsinline','');video.muted=true;
 pcv=document.createElement('canvas');pcv.width=PW;pcv.height=ph;pc=pcv.getContext('2d',{willReadFrequently:true});
 panel=document.createElement('div');panel.className='hc-ov';panel.setAttribute('role','dialog');panel.setAttribute('aria-label','Hand control');
 panel.innerHTML=`<div class="hc-box"><h2>🖐 Hand Control</h2><p class="hc-sub">AI hand landmarks + trained gesture recognition. First-time setup needs internet; camera frames stay on-device, while the library may send usage metrics.</p>
<div id="hcHost"><div class="hc-prev" id="hcPrev"><canvas id="hcCv" width="320" height="180"></canvas><div class="hc-msg" id="hcMsg">Press Start camera</div></div></div>
<div class="hc-row"><span>Players on camera</span><div class="hc-seg" id="hcN"></div></div>
<div class="hc-row"><span>Click by</span><div class="hc-seg" id="hcC"><button data-v="dwell">⏱ Hold still</button><button data-v="fist">✊ Close hand</button><button data-v="both">Both</button></div></div>
<ol class="hc-tips"><li>Use steady room lighting and keep your hand clearly visible. Avoid a bright window directly behind you.</li><li>AI mode detects a 21-point hand skeleton. Raise a hand until its colored ring appears; if the AI model cannot load, the room-calibrated vision fallback starts automatically.</li><li>Players use separate camera zones: P1 is on the left, P2 next, and so on. Keep each player in their own zone.</li><li>Move your palm to aim. Point your index finger for finer aiming; show an open palm to reset a fist-click latch. Hold still over a button to select it.</li></ol>
<div class="hc-btns"><button class="hc-b pri hc-click" id="hcStart">📷 Start camera</button><button class="hc-b hc-click" id="hcCalibrate">🎯 Recalibrate</button><button class="hc-b hc-click" id="hcStop">⏹ Stop</button><button class="hc-b hc-click" id="hcDone">✔ Done</button></div></div>`;
 document.body.appendChild(panel);
 pip=document.createElement('div');pip.className='hc-pip hc-click';pip.setAttribute('aria-label','Hand control camera, tap to open settings');document.body.appendChild(pip);
 prevCv=panel.querySelector('#hcCv');pctx=prevCv.getContext('2d');status=panel.querySelector('#hcMsg');box=panel.querySelector('#hcPrev');
 const hn=panel.querySelector('#hcN');hn.innerHTML=Array.from({length:H.max},(_,i)=>`<button data-v="${i+1}" class="hc-click">${i+1}</button>`).join('');
 const sync=()=>{[...hn.children].forEach(b=>b.classList.toggle('on',+b.dataset.v===H.n));[...panel.querySelectorAll('#hcC button')].forEach(b=>b.classList.toggle('on',b.dataset.v===H.click))};
 hn.onclick=e=>{const b=e.target.closest('button');if(!b)return;setN(+b.dataset.v,true);sync()};
 panel.querySelector('#hcC').onclick=e=>{const b=e.target.closest('button');if(!b)return;H.click=b.dataset.v;saveCfg();sync()};
 panel.querySelector('#hcStart').onclick=start;panel.querySelector('#hcCalibrate').onclick=recalibrate;panel.querySelector('#hcStop').onclick=stop;panel.querySelector('#hcDone').onclick=closePanel;
 pip.onclick=openPanel;
 panel.addEventListener('keydown',e=>{if(e.key==='Escape')closePanel()});
 panel.addEventListener('click',e=>{if(e.target===panel)closePanel()});
 for(let i=0;i<4;i++){const c=document.createElement('div');c.className='hc-cur';c.style.setProperty('--c',COLS[i]);c.innerHTML='<div class="r"></div><div class="d"></div><b>🖐</b><i>'+NAMES[i]+'</i>';document.body.appendChild(c);curs.push(c)}
 H._sync=sync;sync();
}
function saveCfg(){store.set('handCfg',JSON.stringify({n:H.n,click:H.click}))}
function loadCfg(){try{const o=JSON.parse(store.get('handCfg')||'null');if(o){if(o.n>=1&&o.n<=H.max)H.n=o.n;if(['dwell','fist','both'].includes(o.click))H.click=o.click}}catch(e){}}
function setN(n,user){H.n=clamp(n,1,H.max);for(let i=0;i<4;i++){const s=H.S[i];Object.assign(s,mkS(),{cb:s.cb,cr:s.cr});if(i>=H.n)curs[i].classList.remove('show')}
 for(let i=0;i<H.S.length;i++){H.S[i].cb=[65,140];H.S[i].cr=[118,190]}
 computeXs();saveCfg();if(user&&H.cfg.onN)H.cfg.onN(H.n)}
function computeXs(){if(!xs)xs=new Uint8Array(PW);for(let x=0;x<PW;x++)xs[x]=Math.min(H.n-1,Math.floor(x*H.n/PW))}
function openPanel(){panel.classList.add('show');pip.classList.remove('show');holder=document.getElementById('hcHost');holder.appendChild(box);setCanvasSize();H._sync();if(btns.length)btns.forEach(b=>b.blur())}
function closePanel(){panel.classList.remove('show');if(H.on){pip.appendChild(box);pip.classList.add('show')}}
function setCanvasSize(){prevCv.width=320;prevCv.height=Math.round(320*ph/PW)}
function mkBtn(cls,label){const b=document.createElement('button');b.className='hc-btn hc-click '+(cls||'');b.type='button';b.textContent=label||'🖐';b.setAttribute('aria-label','Hand control: play with your camera');b.title='Hand control';b.onclick=openPanel;btns.push(b);b.classList.toggle('on',H.on);return b}
function setOn(v){H.on=v;btns.forEach(b=>b.classList.toggle('on',v));if(!v){curs.forEach(c=>c.classList.remove('show'));clearHover()}}
/* ---------- camera ---------- */
async function start(){
 if(H.on){closePanel();return}
 if(cameraRequest)return;
 if(!navigator.mediaDevices||!navigator.mediaDevices.getUserMedia){
  status.textContent='Camera is not available here. Open this game in a browser that supports camera access.';
  return;
 }
 const session=++cameraSession;
 let acquiredStream=null;
 cameraRequest=true;cameraRequestSession=session;
 status.textContent='Waiting for camera permission…';
 try{
  acquiredStream=await navigator.mediaDevices.getUserMedia({
   video:{facingMode:{ideal:'user'},width:{ideal:640},height:{ideal:480},frameRate:{ideal:30,max:30}},
   audio:false
  });
  // A Stop action may happen while the permission prompt is still open. Do not
  // let an older request replace a newer camera stream when it eventually ends.
  if(session!==cameraSession){acquiredStream.getTracks().forEach(t=>{try{t.stop()}catch(_e){}});return}
  stream=acquiredStream;
  video.srcObject=stream;
  await video.play();
 }catch(e){
  if(acquiredStream)acquiredStream.getTracks().forEach(t=>{try{t.stop()}catch(_e){}});
  if(session===cameraSession){
   stream=null;if(video)video.srcObject=null;
   status.textContent=(e&&e.name==='NotAllowedError')
    ?'Camera permission was blocked. Allow camera access in browser settings, then press Start again.'
    :(e&&e.name==='NotFoundError')
     ?'No camera was found. Connect or enable a camera, then try again.'
     :'Could not open the camera. Close other apps using it and try again.';
  }
  if(cameraRequestSession===session){cameraRequest=false;cameraRequestSession=0}
  return;
 }
 if(session!==cameraSession){
  if(acquiredStream)acquiredStream.getTracks().forEach(t=>{try{t.stop()}catch(_e){}});
  if(stream===acquiredStream)stream=null;
  if(cameraRequestSession===session){cameraRequest=false;cameraRequestSession=0}
  return;
 }
 if(cameraRequestSession===session){cameraRequest=false;cameraRequestSession=0}
 const vw=video.videoWidth||640,vh=video.videoHeight||480;
 ph=Math.max(1,Math.round(PW*vh/vw));
 pcv.width=PW;pcv.height=ph;
 const N=PW*ph;
 prevY=new Float32Array(N).fill(-1);
 raw=new Uint8Array(N);mask=new Uint8Array(N);mot=new Uint8Array(N);fg=new Uint8Array(N);
 lab=new Int32Array(N);stack=new Int32Array(N);order=new Int32Array(N);
 bgY=new Float32Array(N);bgCb=new Float32Array(N);bgCr=new Float32Array(N);
 bgAccumY=new Float32Array(N);bgAccumCb=new Float32Array(N);bgAccumCr=new Float32Array(N);
 setN(H.n,false);setCanvasSize();setOn(true);ready=true;lastT=0;frameN=0;
 bgReady=false;AI.lastTimestamp=0;AI.lastVideoTime=-1;AI.errors=0;
 status.textContent='Loading the AI hand + gesture model…';
 cancelAnimationFrame(raf);raf=requestAnimationFrame(loop);
 // Keep the camera preview responsive while the model initializes. If network,
 // browser or GPU support is unavailable, switch cleanly to classical vision.
 initializeAIGestureEngine().then(ok=>{
  if(!ready||session!==cameraSession)return;
  if(ok){
   bgReady=true;AI.ready=true;AI.engine='mediapipe-gesture';
   resetPlayerTracks();
   status.textContent='AI model ready · raise your hand to join';
  }else{
   AI.ready=false;AI.engine='classical-fallback';
   status.textContent='AI model unavailable · starting room-calibrated fallback';
   calibrateBackground();
  }
 }).catch(err=>{
  if(!ready||session!==cameraSession)return;
  AI.error=String(err&&err.message||err||'AI initialization failed');
  AI.ready=false;AI.loading=false;AI.engine='classical-fallback';
  status.textContent='AI model unavailable · starting room-calibrated fallback';
  calibrateBackground();
 });
}

function calibrateBackground(){
 if(!ready||!pc||!video||video.readyState<2){
  if(status)status.textContent='Start the camera before recalibrating.';
  return;
 }
 bgFrames=0;bgReady=false;globalExposure=0;
 bgAccumY.fill(0);bgAccumCb.fill(0);bgAccumCr.fill(0);
 prevY.fill(-1);
 for(let i=0;i<H.S.length;i++)Object.assign(H.S[i],mkS());
 calibrationMessage='Keep hands out of view — calibrating room';
 status.textContent='Background calibration · keep hands out of view';
}
function stop(){
 cameraSession++;cameraRequest=false;cameraRequestSession=0;
 cancelAnimationFrame(raf);raf=0;
 if(stream){stream.getTracks().forEach(t=>{try{t.stop()}catch(e){}});stream=null}
 if(video)video.srcObject=null;
 ready=false;bgReady=false;AI.lastVideoTime=-1;setOn(false);pip.classList.remove('show');
 if(panel&&panel.classList.contains('show'))status.textContent='Camera stopped';
 if(pctx&&prevCv)pctx.clearRect(0,0,prevCv.width,prevCv.height);
}
document.addEventListener('visibilitychange',()=>{
 if(document.hidden){if(raf)cancelAnimationFrame(raf);raf=0;return}
 if(H.on&&ready){lastT=0;if(prevY)prevY.fill(-1);raf=requestAnimationFrame(loop)}
});
window.addEventListener('pagehide',()=>{if(H.on)stop();try{if(AI.recognizer&&AI.recognizer.close)AI.recognizer.close()}catch(_e){}AI.recognizer=null;AI.ready=false},{once:true});
/* ---------- learned hand + gesture engine ---------- */
/*
 * MediaPipe Gesture Recognizer returns, for each hand, 21 landmarks,
 * handedness and a trained gesture category. The model is loaded lazily so
 * games do not pay its network/memory cost until camera control is requested.
 * The model bundle and WASM runtime are fetched from a pinned public CDN on
 * first use. Pixel frames are passed directly to on-device inference.
 */
async function initializeAIGestureEngine(){
 if(AI.recognizer){AI.ready=true;AI.loading=false;return true}
 if(AI.promise)return AI.promise;
 AI.loading=true;AI.error='';
 AI.promise=(async()=>{
  let lastError=null;
  for(const cdn of MP_CDNS){
   let recognizer=null;
   try{
    const lib=await import(cdn+'/vision_bundle.mjs');
    const vision=await lib.FilesetResolver.forVisionTasks(cdn+'/wasm');
    const base={modelAssetPath:MP_MODEL,delegate:'GPU'};
    const options={
     baseOptions:base,runningMode:'VIDEO',numHands:H.max,
     minHandDetectionConfidence:.58,
     minHandPresenceConfidence:.55,
     minTrackingConfidence:.55
    };
    try{
     recognizer=await lib.GestureRecognizer.createFromOptions(vision,options);
     AI.delegate='GPU';
    }catch(gpuError){
     // Some mobile browsers expose WebGL/WASM but cannot create the GPU delegate.
     // CPU is a supported fallback and keeps the same learned model and outputs.
     options.baseOptions={modelAssetPath:MP_MODEL,delegate:'CPU'};
     recognizer=await lib.GestureRecognizer.createFromOptions(vision,options);
     AI.delegate='CPU';
    }
    AI.lib=lib;AI.vision=vision;AI.recognizer=recognizer;
    AI.ready=true;AI.loading=false;AI.error='';AI.engine='mediapipe-gesture';
    return true;
   }catch(error){
    lastError=error;
    try{if(recognizer&&recognizer.close)recognizer.close()}catch(_e){}
   }
  }
  AI.error=String(lastError&&lastError.message||lastError||'Unable to load MediaPipe');
  AI.ready=false;AI.loading=false;AI.engine='classical-fallback';
  return false;
 })().finally(()=>{AI.promise=null;AI.loading=false});
 return AI.promise;
}

function resetPlayerTracks(){
 for(let i=0;i<H.S.length;i++){
  Object.assign(H.S[i],mkS());
  curs[i].classList.remove('show');
 }
 clearHover();
}
function recalibrate(){
 if(AI.ready&&AI.recognizer){
  resetPlayerTracks();
  AI.lastVideoTime=-1;AI.errors=0;
  status.textContent='AI tracking reset · raise your hand to join again';
  return;
 }
 calibrateBackground();
}
function angleDegrees(a,b,c){
 const v1={x:a.x-b.x,y:a.y-b.y,z:(a.z||0)-(b.z||0)};
 const v2={x:c.x-b.x,y:c.y-b.y,z:(c.z||0)-(b.z||0)};
 const d1=Math.hypot(v1.x,v1.y,v1.z),d2=Math.hypot(v2.x,v2.y,v2.z);
 if(d1<1e-7||d2<1e-7)return 180;
 const dot=(v1.x*v2.x+v1.y*v2.y+v1.z*v2.z)/(d1*d2);
 return Math.acos(clamp(dot,-1,1))*180/Math.PI;
}
function pointDistance(a,b){return Math.hypot(a.x-b.x,a.y-b.y,(a.z||0)-(b.z||0))}
function averagePoints(points,indices){
 let x=0,y=0,z=0,n=0;
 for(const index of indices){const p=points[index];if(!p)continue;x+=p.x;y+=p.y;z+=p.z||0;n++}
 return n?{x:x/n,y:y/n,z:z/n}:{x:0,y:0,z:0};
}
function geometryFromLandmarks(screenPoints,worldPoints){
 // World coordinates are aspect-independent and depth-aware. When unavailable,
 // normalized screen points are used as a best-effort fallback.
 const points=worldPoints&&worldPoints.length>=21?worldPoints:screenPoints;
 const palm=averagePoints(points,[0,5,9,13,17]);
 const groups=[[5,6,7,8],[9,10,11,12],[13,14,15,16],[17,18,19,20]];
 const curls=[];
 for(const g of groups){
  const [mcp,pip,dip,tip]=g.map(i=>points[i]);
  const angle=angleDegrees(mcp,pip,dip);
  const tipPalm=pointDistance(tip,palm),pipPalm=pointDistance(pip,palm);
  const angleCurl=clamp((154-angle)/62,0,1);
  const foldCurl=clamp((.98-tipPalm/Math.max(.0001,pipPalm))/.48,0,1);
  curls.push(.64*angleCurl+.36*foldCurl);
 }
 const curledCount=curls.filter(v=>v>=.61).length;
 const extendedCount=curls.filter(v=>v<=.30).length;
 const curlScore=curls.reduce((a,b)=>a+b,0)/curls.length;
 const indexExtended=curls[0]<=.31;
 const otherCurled=curls.slice(1).filter(v=>v>=.52).length;
 return {curls,curledCount,extendedCount,curlScore,indexExtended,otherCurled};
}
function categoryForGesture(gestureRows){
 if(!Array.isArray(gestureRows)||!gestureRows.length)return {name:'Unknown',score:0};
 const row=gestureRows[0]||{};
 return {name:row.categoryName||row.category_name||row.category||'Unknown',score:clamp(Number(row.score)||0,0,1)};
}
function handednessForHand(rows){
 const row=Array.isArray(rows)?rows[0]||{}:{};
 return {name:row.categoryName||row.category_name||row.displayName||'Unknown',score:clamp(Number(row.score)||.72,0,1)};
}
function buildLandmarkCandidate(points,worldPoints,gestureRows,handRows,index){
 if(!Array.isArray(points)||points.length<21)return null;
 const normalized=points.slice(0,21).map(p=>({
  x:clamp(1-(Number(p.x)||0),-.15,1.15),
  y:clamp(Number(p.y)||0,-.15,1.15),
  z:Number(p.z)||0
 }));
 const xs0=normalized.map(p=>p.x),ys0=normalized.map(p=>p.y);
 const minX=Math.min(...xs0),maxX=Math.max(...xs0),minY=Math.min(...ys0),maxY=Math.max(...ys0);
 const width=maxX-minX,height=maxY-minY,span=Math.max(width,height);
 if(!Number.isFinite(span)||span<.025||span>.98)return null;
 const palm=averagePoints(normalized,[0,5,9,13,17]);
 const zone=clamp(Math.floor(palm.x*H.n),0,H.n-1);
 const gesture=categoryForGesture(gestureRows),hand=handednessForHand(handRows);
 const world=Array.isArray(worldPoints)&&worldPoints.length>=21?worldPoints:null;
 const geo=geometryFromLandmarks(normalized,world);
 const pointing=gesture.name==='Pointing_Up'&&gesture.score>=.48 ||
  (geo.indexExtended&&geo.otherCurled>=2);
 const anchor=pointing?normalized[8]:{
  x:.13*normalized[0].x+.17*normalized[5].x+.34*normalized[9].x+
    .20*normalized[13].x+.16*normalized[17].x,
  y:.13*normalized[0].y+.17*normalized[5].y+.34*normalized[9].y+
    .20*normalized[13].y+.16*normalized[17].y,
  z:0
 };
 const screenArea=width*height;
 const sizeQuality=clamp(span/.16,.30,1);
 const confidence=clamp(.72*hand.score+.18*gesture.score+.10*sizeQuality,.35,1);
 return {
  index,points:normalized,world,zone,palm,anchor,
  minX,minY,maxX,maxY,width,height,area:screenArea,
  gestureName:gesture.name,gestureConfidence:gesture.score,
  handedness:hand.name,handConfidence:hand.score,
  confidence,sizeQuality,pointing,
  curls:geo.curls,curlScore:geo.curlScore,
  curledCount:geo.curledCount,extendedCount:geo.extendedCount,
  closed:(gesture.name==='Closed_Fist'&&gesture.score>=.58)||
    (geo.curledCount>=3&&geo.curlScore>=.72),
  open:(gesture.name==='Open_Palm'&&gesture.score>=.48)||
    (geo.extendedCount>=3&&geo.curlScore<=.36)
 };
}
function pickCandidateForPlayer(candidates,S,strip,now,dt,stripWidth){
 const lane=candidates.filter(c=>c.zone===strip);
 if(!lane.length)return null;
 if(!S.lock){
  lane.sort((a,b)=>(b.confidence+.08*b.sizeQuality)-(a.confidence+.08*a.sizeQuality));
  return lane[0];
 }
 const scale=clamp(dt/.033,.5,2.5),predX=S.lx+S.vx*scale,predY=S.ly+S.vy*scale;
 const gate=Math.max(20,stripWidth*(.42+Math.min(1.2,S.lost*.11)));
 let best=null,bestScore=Infinity;
 for(const c of lane){
  const cx=c.palm.x*PW,cy=c.palm.y*ph;
  const distance=Math.hypot(cx-predX,cy-predY);
  if(distance>gate*2.1)continue;
  const continuity=distance/gate;
  const handedPenalty=(S.handedness!=='Unknown'&&c.handedness!=='Unknown'&&S.handedness!==c.handedness)?.16:0;
  const score=.78*continuity+.14*(1-c.confidence)+handedPenalty;
  if(score<bestScore){bestScore=score;best=c}
 }
 return best&&bestScore<1.75?best:null;
}
function beginLandmarkTrack(S,c,now){
 const x=c.palm.x*PW,y=c.palm.y*ph;
 S.lock=true;S.vis=true;S.lost=0;S.acq=0;S.age=1;S.identityAge=1;
 S.lx=x;S.ly=y;S.lastPalmX=x;S.lastPalmY=y;S.vx=0;S.vy=0;
 S.lastCandidateAt=now;S.fx={};S.fy={};S.hist=[];
 S.fistLatched=false;S.fist=0;S.fistOpenFrames=0;S.fistClosedFrames=0;
 S.area=c.area;S.areaS=c.area;S.areaF=c.area;
 S.boxW=c.width*PW;S.boxH=c.height*ph;
 S.handedness=c.handedness;S.handConfidence=c.handConfidence;
 S.gestureName=c.gestureName;S.gestureConfidence=c.gestureConfidence;
 S.curlScore=c.curlScore;S.extendedCount=c.extendedCount;S.curledCount=c.curledCount;
}
function updateLandmarkFistState(S,c,strip,out){
 // Prefer the trained category. Landmark geometry is an independent secondary
 // signal, and frame hysteresis prevents a one-frame classifier wobble clicking.
 const isClosed=c.closed||(c.curlScore>=.80&&c.curledCount>=3);
 const isOpen=c.open||(c.extendedCount>=3&&c.curlScore<=.42);
 if(isClosed){S.fistClosedFrames++;S.fistOpenFrames=0}
 else if(isOpen){S.fistOpenFrames++;S.fistClosedFrames=0}
 else{
  S.fistClosedFrames=Math.max(0,S.fistClosedFrames-1);
  S.fistOpenFrames=Math.max(0,S.fistOpenFrames-1);
 }
 if(S.fistOpenFrames>=3)S.fistLatched=false;
 if(!S.fistLatched&&S.fistClosedFrames>=3){
  S.fistLatched=true;S.fist=1;
  out.push({k:strip,x:S.sx,y:S.sy,fist:true,confidence:c.gestureConfidence||c.curlScore});
 }
}
function updateLandmarkTrack(S,c,strip,now,dt,stripWidth,out){
 const palmX=c.palm.x*PW,palmY=c.palm.y*ph,oldX=S.lx,oldY=S.ly;
 const frameScale=clamp(dt/.033,.45,2.5);
 S.vx=S.vx*.58+((palmX-oldX)/frameScale)*.42;
 S.vy=S.vy*.58+((palmY-oldY)/frameScale)*.42;
 S.lx=palmX;S.ly=palmY;S.lastPalmX=palmX;S.lastPalmY=palmY;
 S.lastCandidateAt=now;S.lost=0;S.vis=true;S.age++;S.identityAge++;
 const stability=clamp(1-Math.hypot(palmX-oldX,palmY-oldY)/(stripWidth+ph),.28,1);
 S.quality=clamp(.70*c.confidence+.30*stability,.20,1);
 S.trackConfidence=S.quality;
 S.area=c.area;S.areaF=S.areaF*.66+c.area*.34;S.areaS=S.areaS*.96+c.area*.04;
 S.boxW=S.boxW*.62+c.width*PW*.38;S.boxH=S.boxH*.62+c.height*ph*.38;
 const localX=clamp(c.anchor.x*H.n-strip,0,1),localY=clamp(c.anchor.y,0,1);
 S.x=oe(S.fx,localX,now,1.2,9.2);
 S.y=oe(S.fy,localY,now,1.2,9.2);
 const u=clamp((S.x-.045)/.91,0,1),v=clamp((S.y-.045)/.91,0,1);
 S.sx=u*innerWidth;S.sy=v*innerHeight;
 S.pt={x:c.anchor.x*PW,y:c.anchor.y*ph};
 S.bx=[c.minX*PW,c.minY*ph,c.maxX*PW,c.maxY*ph];
 S.landmarks=c.points.map(p=>({x:p.x*PW,y:p.y*ph,z:p.z}));
 S.handedness=c.handedness;S.handConfidence=c.handConfidence;
 S.gestureName=c.gestureName;S.gestureConfidence=c.gestureConfidence;
 S.curlScore=c.curlScore;S.extendedCount=c.extendedCount;S.curledCount=c.curledCount;
 S.hist.push([S.sx,S.sy]);if(S.hist.length>12)S.hist.shift();
 updateLandmarkFistState(S,c,strip,out);
}
function trackWithGestureModel(now,dt){
 const startedAt=performance.now();
 let result;
 const timestamp=Math.max(AI.lastTimestamp+1,Math.round(now*1000));
 try{
  result=AI.recognizer.recognizeForVideo(video,timestamp);
  AI.lastTimestamp=timestamp;AI.errors=0;
 }catch(error){
  AI.errors++;
  if(AI.errors>=3){
   AI.error=String(error&&error.message||error);
   try{AI.recognizer.close()}catch(_e){}
   AI.recognizer=null;AI.ready=false;AI.engine='classical-fallback';
   status.textContent='AI tracker paused · switching to room-calibrated fallback';
   calibrateBackground();
  }
  stepUI(dt,[]);drawPrev([]);return;
 }
 const elapsed=performance.now()-startedAt;
 AI.inferenceMs=AI.inferenceMs?AI.inferenceMs*.78+elapsed*.22:elapsed;
 AI.frames++;AI.framesInWindow++;
 if(!AI.lastFpsAt)AI.lastFpsAt=now;
 if(now-AI.lastFpsAt>=1){AI.fps=AI.framesInWindow/(now-AI.lastFpsAt);AI.framesInWindow=0;AI.lastFpsAt=now}
 const hands=result.landmarks||result.handLandmarks||[];
 const world=result.worldLandmarks||result.handWorldLandmarks||[];
 const gestures=result.gestures||[];
 const handedness=result.handedness||result.handednesses||[];
 const candidates=[];
 for(let i=0;i<hands.length;i++){
  const c=buildLandmarkCandidate(hands[i],world[i],gestures[i],handedness[i],i);
  if(c&&c.confidence>=.38)candidates.push(c);
 }
 const stripWidth=PW/H.n,out=[];
 const tracks=[];
 for(let strip=0;strip<H.n;strip++){
  const S=H.S[strip];
  const chosen=pickCandidateForPlayer(candidates,S,strip,now,dt,stripWidth);
  if(!S.lock){
   if(chosen){
    const px=chosen.palm.x*PW,py=chosen.palm.y*ph;
    const close=S.cand&&Math.hypot(S.cand.x-px,S.cand.y-py)<stripWidth*.48+12;
    if(close){S.acq++;S.cand={x:px,y:py,confidence:chosen.confidence}}
    else{S.acq=1;S.cand={x:px,y:py,confidence:chosen.confidence}}
    if(S.acq>=4){beginLandmarkTrack(S,chosen,now);updateLandmarkTrack(S,chosen,strip,now,dt,stripWidth,out)}
   }else{S.acq=Math.max(0,S.acq-1);if(!S.acq)S.cand=null}
  }else if(chosen){
   updateLandmarkTrack(S,chosen,strip,now,dt,stripWidth,out);
  }else{
   S.lost++;
   if(S.lost>3)S.vis=false;
   if(S.lost>18){
    S.lock=false;S.vis=false;S.acq=0;S.cand=null;S.fistLatched=false;
    S.landmarks=[];S.vx=0;S.vy=0;S.gestureName='Unknown';
   }
  }
  if(S.lock&&S.vis){
   tracks.push({player:strip+1,quality:S.quality,hand:S.handedness,
    gesture:S.gestureName,gestureConfidence:S.gestureConfidence,
    curl:S.curlScore,lost:S.lost,box:[S.boxW,S.boxH]});
  }
 }
 H._d={frame:frameN,engine:'MediaPipe Gesture Recognizer '+MP_VERSION,
  delegate:AI.delegate,inferenceMs:+AI.inferenceMs.toFixed(1),fps:+AI.fps.toFixed(1),
  detectedHands:hands.length,tracks,
  players:H.S.slice(0,H.n).map((S,i)=>({player:i+1,locked:S.lock,visible:S.vis,
   lost:S.lost,acquire:S.acq,gesture:S.gestureName,confidence:+S.quality.toFixed(2)}))};
 stepUI(dt,out);drawPrev(candidates);
}

function loop(t){
 if(!ready)return;
 raf=requestAnimationFrame(loop);
 if(document.hidden||video.readyState<2)return;
 if(t-lastT<30)return;
 const dt=lastT?Math.min(.12,(t-lastT)/1000):.033;
 lastT=t;
 try{track(t/1000,dt);frameN++}
 catch(e){console.error('[Echo Arcade Hand Detection]',e);if(status)status.textContent='Tracking paused after a camera frame error. Try Recalibrate.'}
}
/* ---------- tracking ---------- */
/*
 * Pixel conversion helpers. Values are kept in floating point for calibration;
 * frame masks and component labels use typed arrays to keep mobile memory use low.
 */
function rgbToYcc(r,g,b){
 return {
  y:.299*r+.587*g+.114*b,
  cb:128-.168736*r-.331264*g+.5*b,
  cr:128+.5*r-.418688*g-.081312*b
 };
}
function skinLikelihood(r,g,b,y,cb,cr,S){
 // The broad base envelope covers a wider range of natural skin chroma than
 // the original narrow fixed limits. Brightness is deliberately not a narrow gate.
 const base=cb>=62&&cb<=143&&cr>=115&&cr<=194&&y>=26&&y<=252&&
  r>=g*.86&&g>=b*.72&&(r-g)>=2;
 const dc=(cb-S.modelCb)/Math.max(10,S.modelCbSd*1.55);
 const dr=(cr-S.modelCr)/Math.max(11,S.modelCrSd*1.55);
 const learned=(dc*dc+dr*dr)<5.2&&y>=22&&y<=253&&r>=g*.84&&g>=b*.70;
 return base||learned;
}
function captureBackgroundFrame(data){
 const n=PW*ph;
 for(let p=0;p<n;p++){
  const i=p*4,r=data[i],g=data[i+1],b=data[i+2];
  const y=.299*r+.587*g+.114*b;
  const cb=128-.168736*r-.331264*g+.5*b;
  const cr=128+.5*r-.418688*g-.081312*b;
  bgAccumY[p]+=y;bgAccumCb[p]+=cb;bgAccumCr[p]+=cr;
 }
 bgFrames++;
 if(bgFrames>=18){
  const inv=1/bgFrames;
  for(let p=0;p<n;p++){
   bgY[p]=bgAccumY[p]*inv;bgCb[p]=bgAccumCb[p]*inv;bgCr[p]=bgAccumCr[p]*inv;
  }
  bgReady=true;prevY.fill(-1);
  calibrationMessage='Background ready — wave one hand to join';
  status.textContent='Background ready · wave one hand to join';
 }
}
function cleanMask(){
 // A 3×3 majority filter removes single-pixel noise while retaining thin
 // finger gaps better than the previous five-neighbour erosion.
 mask.fill(0);
 for(let y=1;y<ph-1;y++){
  let row=y*PW;
  for(let x=1;x<PW-1;x++){
   const p=row+x;
   if(!raw[p])continue;
   const count=raw[p-1]+raw[p+1]+raw[p-PW]+raw[p+PW]+
    raw[p-PW-1]+raw[p-PW+1]+raw[p+PW-1]+raw[p+PW+1];
   if(count>=3)mask[p]=1;
  }
 }
}
function extractComponents(data,n,sw){
 lab.fill(0);
 const comps=[];let orderCount=0,label=0;
 const minArea=Math.max(32,Math.round(.0018*PW*ph/n));
 const maxArea=PW*ph/n*.42;
 for(let p0=0;p0<PW*ph;p0++){
  if(!mask[p0]||lab[p0])continue;
  label++;
  const zone=xs[p0%PW];
  let sp=0,start=orderCount,area=0,sx=0,sy=0;
  let minX=PW,maxX=-1,minY=ph,maxY=-1,motionCount=0,fgCount=0;
  let sumCb=0,sumCr=0,sumCb2=0,sumCr2=0;
  stack[sp++]=p0;lab[p0]=label;
  while(sp){
   const q=stack[--sp],qx=q%PW,qy=(q/PW)|0;
   order[orderCount++]=q;area++;sx+=qx;sy+=qy;
   if(qx<minX)minX=qx;if(qx>maxX)maxX=qx;
   if(qy<minY)minY=qy;if(qy>maxY)maxY=qy;
   if(mot[q])motionCount++;if(fg[q])fgCount++;
   const i=q*4,r=data[i],g=data[i+1],b=data[i+2];
   const cb=128-.168736*r-.331264*g+.5*b;
   const cr=128+.5*r-.418688*g-.081312*b;
   sumCb+=cb;sumCr+=cr;sumCb2+=cb*cb;sumCr2+=cr*cr;
   // Eight-connected flood fill, but never allow one player's hand to enter
   // another player's strip.
   // Inline neighbour pushes avoid allocating an eight-item array for every
   // foreground pixel (important on mid-range Android devices).
   if(qx>0&&mask[q-1]&&!lab[q-1]&&xs[qx-1]===zone){lab[q-1]=label;stack[sp++]=q-1}
   if(qx<PW-1&&mask[q+1]&&!lab[q+1]&&xs[qx+1]===zone){lab[q+1]=label;stack[sp++]=q+1}
   if(qy>0&&mask[q-PW]&&!lab[q-PW]){lab[q-PW]=label;stack[sp++]=q-PW}
   if(qy<ph-1&&mask[q+PW]&&!lab[q+PW]){lab[q+PW]=label;stack[sp++]=q+PW}
   if(qx>0&&qy>0&&mask[q-PW-1]&&!lab[q-PW-1]&&xs[qx-1]===zone){lab[q-PW-1]=label;stack[sp++]=q-PW-1}
   if(qx<PW-1&&qy>0&&mask[q-PW+1]&&!lab[q-PW+1]&&xs[qx+1]===zone){lab[q-PW+1]=label;stack[sp++]=q-PW+1}
   if(qx>0&&qy<ph-1&&mask[q+PW-1]&&!lab[q+PW-1]&&xs[qx-1]===zone){lab[q+PW-1]=label;stack[sp++]=q+PW-1}
   if(qx<PW-1&&qy<ph-1&&mask[q+PW+1]&&!lab[q+PW+1]&&xs[qx+1]===zone){lab[q+PW+1]=label;stack[sp++]=q+PW+1}
  }
  if(area<minArea){orderCount=start;continue}
  const width=maxX-minX+1,height=maxY-minY+1;
  const meanCb=sumCb/area,meanCr=sumCr/area;
  const aspect=width/Math.max(1,height);
  const fill=area/Math.max(1,width*height);
  comps.push({
   zone,start,end:orderCount,area,cx:sx/area,cy:sy/area,
   minX,maxX,minY,maxY,width,height,aspect,fill,
   motionRatio:motionCount/area,foregroundRatio:fgCount/area,
   cb:meanCb,cr:meanCr,
   cbSd:Math.sqrt(Math.max(0,sumCb2/area-meanCb*meanCb)),
   crSd:Math.sqrt(Math.max(0,sumCr2/area-meanCr*meanCr))
  });
  if(area>maxArea)comps.pop();
 }
 return comps;
}
function handPoint(c){
 // Use the upper palm/finger region of the component, not the wrist/forearm.
 const limit=c.minY+.43*(c.maxY-c.minY)+1;
 let sx=0,sy=0,count=0;
 for(let i=c.start;i<c.end;i++){
  const q=order[i],y=(q/PW)|0;
  if(y<=limit){sx+=q%PW;sy+=y;count++}
 }
 return count?{x:sx/count,y:sy/count}:{x:c.cx,y:c.cy};
}
function shapeScore(c){
 const aspectScore=Math.exp(-Math.abs(Math.log(Math.max(.08,c.aspect)/.92))*.72);
 const fillScore=clamp(1-Math.abs(c.fill-.42)/.55,0,1);
 const sizeScore=clamp((c.area-28)/145,0,1);
 return .45*aspectScore+.25*fillScore+.30*sizeScore;
}
function acquisitionScore(c){
 const movement=clamp(c.motionRatio/.24,0,1);
 const changed=clamp(c.foregroundRatio/.62,0,1);
 const shape=shapeScore(c);
 const chromaSpread=clamp(1-(c.cbSd+c.crSd)/86,0,1);
 return .31*movement+.30*changed+.29*shape+.10*chromaSpread;
}
function updateColourModel(S,c){
 // Update only after a confident, continuous match, and keep the model bounded
 // so a false object cannot drag the tracker to a new colour over time.
 const rate=.035;
 S.modelCb=clamp(S.modelCb*(1-rate)+c.cb*rate,65,140);
 S.modelCr=clamp(S.modelCr*(1-rate)+c.cr*rate,118,190);
 S.modelCbSd=clamp(S.modelCbSd*.96+c.cbSd*.04,8,27);
 S.modelCrSd=clamp(S.modelCrSd*.96+c.crSd*.04,8,29);
 const cbw=clamp(1.85*S.modelCbSd,9,18),crw=clamp(1.85*S.modelCrSd,10,20);
 S.cb=[clamp(S.modelCb-cbw,62,143),clamp(S.modelCb+cbw,62,143)];
 S.cr=[clamp(S.modelCr-crw,115,194),clamp(S.modelCr+crw,115,194)];
}
function candidateForNewHand(S,candidates,stripWidth){
 let best=null,bestScore=0;
 for(const c of candidates){
  if(c.area>PW*ph/H.n*.30)continue;
  if(c.aspect<.28||c.aspect>2.7||c.fill<.10||c.fill>.96)continue;
  // A hand must show real temporal movement OR a clear foreground silhouette.
  if(c.motionRatio<.035&&c.foregroundRatio<.48)continue;
  const score=acquisitionScore(c);
  if(score>bestScore){bestScore=score;best=c}
 }
 return best&&bestScore>=.29?{component:best,score:bestScore}:null;
}
function candidateForLockedHand(S,candidates,now,dt,stripWidth){
 const horizonFrames=clamp(dt/.033,.5,2.5);
 const predictedX=S.lx+S.vx*horizonFrames;
 const predictedY=S.ly+S.vy*horizonFrames;
 const gate=Math.max(24,stripWidth*.30)*(1+Math.min(2,S.lost*.22));
 let best=null,bestScore=Infinity;
 for(const c of candidates){
  if(c.area>PW*ph/H.n*.34||c.area<Math.max(22,S.areaS*.25))continue;
  if(c.aspect<.22||c.aspect>3.0||c.fill<.07)continue;
  const p=handPoint(c),distance=Math.hypot(p.x-predictedX,p.y-predictedY);
  if(distance>gate*1.8)continue;
  const areaDelta=Math.abs(Math.log(c.area/Math.max(24,S.areaS)));
  const colourDelta=Math.hypot((c.cb-S.modelCb)/24,(c.cr-S.modelCr)/27);
  const continuity=distance/gate;
  const motionPenalty=c.motionRatio<.015&&c.foregroundRatio<.38?.34:0;
  const score=.55*continuity+.23*Math.min(2,areaDelta)+.22*Math.min(2,colourDelta)+motionPenalty;
  if(score<bestScore){bestScore=score;best=c}
 }
 return best&&bestScore<1.55?{component:best,score:bestScore}:null;
}
function beginTracking(S,c,now){
 const p=handPoint(c);
 S.lock=true;S.vis=true;S.lost=0;S.acq=0;S.age=1;
 S.area=c.area;S.areaS=c.area;S.areaF=c.area;
 S.boxW=c.width;S.boxH=c.height;S.openArea=c.area;S.openWidth=c.width;S.openHeight=c.height;
 S.lx=p.x;S.ly=p.y;S.vx=0;S.vy=0;S.lastCandidateAt=now;
 S.modelCb=c.cb;S.modelCr=c.cr;
 S.modelCbSd=clamp(c.cbSd,9,24);S.modelCrSd=clamp(c.crSd,10,26);
 S.fx={};S.fy={};S.hist=[];S.fistLatched=false;
 S.fist=0;S.fistOpenFrames=0;S.fistClosedFrames=0;
 updateColourModel(S,c);
}
function updateLockedTrack(S,c,stripIndex,now,dt,stripWidth,out){
 const p=handPoint(c),oldX=S.lx,oldY=S.ly;
 const frameScale=Math.min(2.5,Math.max(.45,dt/.033));
 S.vx=S.vx*.60+((p.x-oldX)/frameScale)*.40;
 S.vy=S.vy*.60+((p.y-oldY)/frameScale)*.40;
 S.lx=p.x;S.ly=p.y;S.lastCandidateAt=now;S.lost=0;S.age++;
 S.area=c.area;S.areaF=S.areaF*.68+c.area*.32;
 if(S.areaF>S.areaS*.68||S.age<12)S.areaS=S.areaS*.97+S.areaF*.03;
 S.boxW=S.boxW*.65+c.width*.35;S.boxH=S.boxH*.65+c.height*.35;
 S.quality=clamp(1-(Math.abs(p.x-oldX)+Math.abs(p.y-oldY))/(stripWidth+ph),.18,1);
 updateColourModel(S,c);
 const lx=(p.x-stripIndex*stripWidth)/stripWidth,ly=p.y/ph;
 S.x=oe(S.fx,clamp(lx,0,1),now,1.35,8.5);
 S.y=oe(S.fy,clamp(ly,0,1),now,1.35,8.5);
 S.pt=p;S.bx=[c.minX,c.minY,c.maxX,c.maxY];
 const u=clamp((S.x-.06)/.88,0,1),v=clamp((S.y-.06)/.86,0,1);
 S.sx=u*innerWidth;S.sy=v*innerHeight;
 S.hist.push([S.sx,S.sy]);if(S.hist.length>10)S.hist.shift();
 updateFistState(S,c,stripIndex,out);
}
function updateFistState(S,c,stripIndex,out){
 // Compare against a slowly learned OPEN-hand baseline. Keeping that baseline
 // separate from the short-term tracked area prevents it collapsing while the
 // user closes a fist (which was a weakness in the old moving-area detector).
 const areaRatio=c.area/Math.max(25,S.openArea||S.areaS);
 const widthRatio=c.width/Math.max(5,S.openWidth||S.boxW);
 const heightRatio=c.height/Math.max(5,S.openHeight||S.boxH);
 const compactShape=c.fill>.18&&c.aspect>.30&&c.aspect<2.35;
 const isClosed=areaRatio<.69&&(widthRatio<.84||heightRatio<.78)&&compactShape;
 const isOpen=areaRatio>.82&&(widthRatio>.86||heightRatio>.82);
 if(isClosed){S.fistClosedFrames++;S.fistOpenFrames=0}
 else if(isOpen){
  S.fistOpenFrames++;S.fistClosedFrames=0;
  if(!S.fistLatched&&S.fistOpenFrames>=3){
   S.openArea=S.openArea*.97+c.area*.03;
   S.openWidth=S.openWidth*.97+c.width*.03;
   S.openHeight=S.openHeight*.97+c.height*.03;
  }
 }
 else{
  S.fistClosedFrames=Math.max(0,S.fistClosedFrames-1);
  S.fistOpenFrames=0;
 }
 if(S.fistOpenFrames>=3)S.fistLatched=false;
 if(!S.fistLatched&&S.fistClosedFrames>=4){
  S.fistLatched=true;S.fist=1;
  out.push({k:stripIndex,x:S.sx,y:S.sy,fist:true});
 }
}
function track(now,dt){
 const w=PW,h=ph,n=H.n,stripWidth=w/n;
 pc.save();pc.translate(w,0);pc.scale(-1,1);pc.drawImage(video,0,0,w,h);pc.restore();
 if(AI.loading&&!AI.ready){drawPrev([]);return}
 if(AI.ready&&AI.recognizer){trackWithGestureModel(now,dt);return}
 const image=pc.getImageData(0,0,w,h),data=image.data;
 if(!bgReady){captureBackgroundFrame(data);drawPrev([]);return}

 // Estimate a global exposure shift from sparse pixels. Removing that common
 // shift makes background subtraction less sensitive to camera auto-exposure.
 let exposureSum=0,samples=0;
 for(let p=0;p<w*h;p+=23){
  const i=p*4,r=data[i],g=data[i+1],b=data[i+2];
  const y=.299*r+.587*g+.114*b;
  exposureSum+=y-bgY[p];samples++;
 }
 const measuredExposure=samples?exposureSum/samples:0;
 globalExposure=globalExposure*.88+measuredExposure*.12;

 for(let y=0,p=0;y<h;y++){
  for(let x=0;x<w;x++,p++){
   const i=p*4,r=data[i],g=data[i+1],b=data[i+2],S=H.S[xs[x]];
   const y=.299*r+.587*g+.114*b;
   const cb=128-.168736*r-.331264*g+.5*b;
   const cr=128+.5*r-.418688*g-.081312*b;
   const prevDiff=prevY[p]>=0?Math.abs(y-prevY[p]):0;
   const bgDiff=Math.abs((y-bgY[p])-globalExposure)+
    .46*Math.abs(cb-bgCb[p])+.46*Math.abs(cr-bgCr[p]);
   const motion=prevDiff>9.5;
   const foreground=bgDiff>18.5;
   mot[p]=motion?1:0;fg[p]=foreground?1:0;
   const skin=skinLikelihood(r,g,b,y,cb,cr,S);
   raw[p]=(skin&&(foreground||motion))?1:0;
   prevY[p]=y;
  }
 }
 cleanMask();
 const comps=extractComponents(data,n,stripWidth),out=[];
 const tracks=[];
 for(let strip=0;strip<n;strip++){
  const S=H.S[strip];
  const candidates=comps.filter(c=>c.zone===strip&&c.area<PW*ph/n*.40);
  let chosen=null,score=0;
  if(!S.lock){
   const found=candidateForNewHand(S,candidates,stripWidth);
   if(found){
    const p=handPoint(found.component);
    if(S.cand&&Math.hypot(S.cand.x-p.x,S.cand.y-p.y)<stripWidth*.30+18){
     S.acq++;S.cand={x:p.x,y:p.y,score:found.score};
    }else{S.acq=1;S.cand={x:p.x,y:p.y,score:found.score}}
    if(S.acq>=7){beginTracking(S,found.component,now);chosen=found.component;score=found.score}
   }else{
    S.acq=Math.max(0,S.acq-1);if(!S.acq)S.cand=null;
   }
  }else{
   const found=candidateForLockedHand(S,candidates,now,dt,stripWidth);
   if(found){chosen=found.component;score=found.score}
   else{
    S.lost++;
    if(S.lost>5){S.vis=false}
    if(S.lost>24){
     S.lock=false;S.vis=false;S.acq=0;S.cand=null;S.fistLatched=false;
     S.cb=[65,140];S.cr=[118,194];S.modelCb=102;S.modelCr=150;
     S.vx=0;S.vy=0;
    }
   }
  }
  if(chosen&&S.lock){
   updateLockedTrack(S,chosen,strip,now,dt,stripWidth,out);
   tracks.push({player:strip+1,quality:S.quality,score,area:chosen.area,box:[chosen.width,chosen.height]});
  }else if(S.lock&&S.lost<=5){
   // A short grace period prevents cursor flicker when a finger is occluded.
   S.sx=S.sx;S.sy=S.sy;
  }
 }
 H._d={
  frame:frameN,calibrated:bgReady,calibrationFrames:bgFrames,
  tracks,components:comps.length,
  players:H.S.slice(0,n).map((S,i)=>({player:i+1,locked:S.lock,visible:S.vis,lost:S.lost,acquire:S.acq}))
 };
 stepUI(dt,out);
 drawPrev(comps);
}
/* ---------- cursors, dwell, clicks ---------- */
function keyOf(el){if(el.id)return '#'+el.id;if(el.dataset&&el.dataset.i!==undefined)return 'cell'+el.dataset.i;return el}
function target(x,y,k){if(x<0||y<0||x>innerWidth||y>innerHeight)return null;let el=document.elementFromPoint(x,y);if(!el)return null;el=el.closest('button,a[href],.cell,label,summary,[role=button],.hc-click');if(!el||el.disabled||el.tagName==='SELECT')return null;if(el.tagName==='LABEL'&&el.querySelector('input[type=file]'))return null;if(H.cfg.canClick&&H.cfg.canClick(el,k)===false)return null;return el}
function clearHover(){hovered.forEach(e=>e.classList.remove('hc-t'));hovered.clear()}
function doClick(el,k,x,y){const c=curs[k];c.classList.remove('click');void c.offsetWidth;c.classList.add('click');if(H.cfg.doClick&&H.cfg.doClick(el,k,x,y)===true)return;
 if(el.classList.contains('cell')){el.dispatchEvent(new PointerEvent('pointerdown',{bubbles:true,cancelable:true,clientX:x,clientY:y,pointerId:50+k,pointerType:'mouse',isPrimary:true}));return}
 el.click()}
function stepUI(dt,fists){
 const hov=new Set();
 for(let k=0;k<H.n;k++){const S=H.S[k],c=curs[k],dw=S.dw;
  if(!(S.lock&&S.vis)){c.classList.remove('show');dw.t=0;dw.el=null;continue}
  c.classList.add('show');c.style.transform=`translate(${S.sx}px,${S.sy}px)`;
  const el=target(S.sx,S.sy,k);dw.cool=Math.max(0,dw.cool-dt);
  const key=el?keyOf(el):null;
  if(key!==dw.key){dw.key=key;dw.el=el;dw.t=0;dw.ax=S.sx;dw.ay=S.sy;dw.blocked=false}
  else if(el){dw.el=el;const tol=Math.max(30,innerWidth*.03);if(Math.hypot(S.sx-dw.ax,S.sy-dw.ay)>tol){dw.ax=S.sx;dw.ay=S.sy;dw.t=0}else if(!dw.blocked&&dw.cool<=0&&(H.click!=='fist'||el.closest('.hc-ov,.hc-pip')))dw.t+=dt}
  if(el&&dw.blocked&&H.cfg.repeat&&H.cfg.repeat(el)){dw.blocked=false}
  if(el){hov.add(el);el.style.setProperty('--hc',COLS[k])}
  let p=el&&!dw.blocked?dw.t/H.dwellT:0;
  if(p>=1){doClick(el,k,S.sx,S.sy);dw.t=0;dw.cool=.45;dw.blocked=true;p=0;dw.ax=S.sx;dw.ay=S.sy}
  c.style.setProperty('--p',p.toFixed(3))}
 for(const f of fists){if(!(H.click==='fist'||H.click==='both'))continue;const el=target(f.x,f.y,f.k);if(el){doClick(el,f.k,f.x,f.y);const dw=H.S[f.k].dw;dw.t=0;dw.cool=.45;dw.blocked=true}}
 hovered.forEach(e=>{if(!hov.has(e))e.classList.remove('hc-t')});hov.forEach(e=>e.classList.add('hc-t'));hovered=hov}
/* ---------- preview ---------- */
function drawPrev(comps){
 if(!panel.classList.contains('show')&&!pip.classList.contains('show'))return;
 const W=prevCv.width,Hh=prevCv.height,n=H.n;pctx.drawImage(pcv,0,0,W,Hh);const sc=W/PW;
 pctx.lineWidth=2;
 for(let s=0;s<n;s++){const S=H.S[s],x0=s*W/n,sw=W/n;pctx.fillStyle=S.lock?COLS[s]+'22':'#0000';pctx.fillRect(x0,0,sw,Hh);
  if(s>0){pctx.strokeStyle='#ffffffaa';pctx.setLineDash([6,6]);pctx.beginPath();pctx.moveTo(x0,0);pctx.lineTo(x0,Hh);pctx.stroke();pctx.setLineDash([])}
  pctx.fillStyle=COLS[s];pctx.font='900 13px ui-rounded,system-ui,sans-serif';pctx.textAlign='left';pctx.fillText(NAMES[s],x0+7,18);
  if(S.lock&&S.bx){
   pctx.strokeStyle=COLS[s];pctx.strokeRect(S.bx[0]*sc,S.bx[1]*sc,(S.bx[2]-S.bx[0])*sc,(S.bx[3]-S.bx[1])*sc);
   if(S.landmarks&&S.landmarks.length===21){
    const edges=[[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],
     [5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],
     [13,17],[17,18],[18,19],[19,20],[0,17]];
    pctx.lineWidth=1.7;pctx.globalAlpha=.92;
    for(const edge of edges){const a=S.landmarks[edge[0]],b=S.landmarks[edge[1]];
     pctx.beginPath();pctx.moveTo(a.x*sc,a.y*sc);pctx.lineTo(b.x*sc,b.y*sc);pctx.strokeStyle=COLS[s];pctx.stroke()}
    pctx.globalAlpha=1;
    for(let j=0;j<S.landmarks.length;j++){const q=S.landmarks[j];pctx.beginPath();pctx.arc(q.x*sc,q.y*sc,j===8?2.8:1.7,0,Math.PI*2);pctx.fillStyle=j===8?'#fff':COLS[s];pctx.fill()}
   }
   if(S.pt){pctx.beginPath();pctx.arc(S.pt.x*sc,S.pt.y*sc,6,0,7);pctx.fillStyle='#fff';pctx.fill();pctx.strokeStyle=COLS[s];pctx.lineWidth=2;pctx.stroke()}
   pctx.fillStyle='#fff';pctx.font='800 10px ui-rounded,system-ui,sans-serif';pctx.textAlign='left';
   pctx.fillText((AI.ready?S.gestureName+' · ':'')+Math.round(S.quality*100)+'%',x0+7,Hh-7);
  }else{pctx.fillStyle='#fffc';pctx.font='800 12px ui-rounded,system-ui,sans-serif';pctx.textAlign='center';pctx.fillText(AI.loading?'loading AI…':'👋 wave to join',x0+sw/2,Hh/2)}}
 if(frameN%8===0){
  if(AI.ready){const parts=[];for(let s=0;s<n;s++){const S=H.S[s];parts.push(NAMES[s]+(S.lock?(S.lost>3?' · reacquiring':' · '+S.gestureName+' '+Math.round(S.quality*100)+'%'):' · waiting'))}
   status.textContent='AI '+AI.delegate+' · '+AI.inferenceMs.toFixed(0)+'ms · '+AI.fps.toFixed(0)+'fps  |  '+parts.join('   ');
  }else if(bgReady){const t=[];for(let s=0;s<n;s++)t.push(NAMES[s]+(H.S[s].lock?(H.S[s].lost>5?' · reacquiring':' · tracking'):' · wave to join'));status.textContent=t.join('   ')}
 }}
/* ---------- public API ---------- */
H.init=function(o){H.cfg=o||{};H.max=clamp(o.max||1,1,4);loadCfg();H.n=clamp(H.n,1,H.max);if(!panel)build();else{}
 computeXs();};
H.button=function(cls,label){if(!panel)return null;return mkBtn(cls,label)};
H.has=k=>H.on&&k<H.n&&H.S[k].lock&&H.S[k].vis;
H.pos=k=>({x:H.S[k].sx,y:H.S[k].sy});
H.open=openPanel;H.stop=stop;H.recalibrate=recalibrate;H.isCalibrated=()=>bgReady;
// Diagnostics intentionally expose summaries only; pixel frames stay local.
H.diagnostics=()=>H._d||{engine:AI.engine,modelVersion:AI.modelVersion,delegate:AI.delegate,
 aiReady:AI.ready,aiLoading:AI.loading,aiError:AI.error,
 calibrated:bgReady,calibrationFrames:bgFrames,inferenceMs:+AI.inferenceMs.toFixed(1),fps:+AI.fps.toFixed(1),tracks:[]};
H.engineInfo=()=>({engine:AI.engine,modelVersion:AI.modelVersion,delegate:AI.delegate,
 aiReady:AI.ready,aiLoading:AI.loading,error:AI.error,inferenceMs:+AI.inferenceMs.toFixed(1),fps:+AI.fps.toFixed(1)});
H.resetTracking=recalibrate;
})();
