document.querySelectorAll('.hints button').forEach(button=>button.onclick=()=>{
 ragQuestion.value=button.textContent
 autoExpandTextarea(ragQuestion)
 ragQuestion.focus()
})
const panel=document.getElementById('ollamaStatusCard')
document.addEventListener('pointerdown',e=>{if(!panel.contains(e.target))panel.open=false})
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&panel.open){panel.open=false;panel.firstElementChild.focus()}})
const wave=document.getElementById('wave')
wave.width=1200;wave.height=400
const ink=wave.getContext('2d')
// Render the original dotted surface at phase zero, then propagate a slow
// wave through its rows. Bucket radii to batch the canvas draws.
const toggle=document.getElementById('waveToggle')
const layers=Array.from({length:14},()=>[])
for(let j=0;j<39;j++){
 const v=j/38
 for(let i=1;i<189;i++){
  const u=i/189,a=Math.sin(Math.PI*u),alpha=a*(.4+.55*Math.cos(v*5)**2)
  layers[Math.round(alpha*13)].push([600+(u-.5)*1100,a,u*8+v*3.2,u*11-v*3])
 }
}
function paintWave(time){
 ink.clearRect(0,0,1200,400)
 const breath=Math.sin(time*1.04),speed=time*.83
 layers.forEach((points,n)=>{
  if(!n)return
  ink.fillStyle='rgba(255,255,255,'+Math.min(1,n/13*(1+.13*breath))+')'
  ink.beginPath()
  for(const [x,a,phase,fold] of points){
   const p=phase+speed
   const y=200+a*((132+14*breath)*Math.sin(p)+42*Math.cos(fold-time*.63))
   const r=1.15+.68*Math.cos(p)
   ink.moveTo(x+r,y);ink.arc(x,y,r,0,Math.PI*2)
  }
  ink.fill()
 })
}
let seconds=quiet()?0:Number(params.get('t'))||0,playing=!quiet(),shown=false,frame,previous
function tick(now){
 seconds+=Math.min(50,now-previous)/1000;previous=now
 paintWave(seconds)
 frame=requestAnimationFrame(tick)
}
function refreshWave(){
 cancelAnimationFrame(frame)
 toggle.textContent=playing?'Ⅱ  Pause motion':'▷  Play motion'
 if(!wave.isConnected){toggle.hidden=true;return}
 paintWave(seconds)
 if(shown&&playing&&!document.hidden&&!params.has('t')){
  previous=performance.now();frame=requestAnimationFrame(tick)
 }
}
toggle.onclick=()=>{playing=!playing;refreshWave()}
pref.addEventListener('change',()=>{playing=!quiet();refreshWave()})
document.addEventListener('visibilitychange',refreshWave)
new IntersectionObserver(([entry])=>{shown=entry.isIntersecting;refreshWave()}).observe(wave)
new MutationObserver(()=>{if(!wave.isConnected)refreshWave()}).observe(document.getElementById('chatHistory'),{childList:true})
refreshWave()
new ResizeObserver(resize).observe(document.getElementById('pcaWrapper'))
function route(){
 if(['#vectors','#hnsw'].includes(location.hash)){
  switchTab('visualizer')
  switchVisualMode(location.hash==='#hnsw'?'hnsw':'pca')
  const query=new URLSearchParams(location.search).get('q')
  if(query){document.getElementById('qInput').value=query;runSearch()}
 }
}
window.addEventListener('hashchange',route)
route()
