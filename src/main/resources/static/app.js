function safeText(value){const el=document.createElement('span');el.textContent=String(value);return el.innerHTML}
// ════════════════════════════════════════════════════════════
//  Your OWN AI — Premium Client Logic Engine (PCA, Vis.js Network, RAG)
// ════════════════════════════════════════════════════════════

const API = location.protocol==='file:'?'http://localhost:8182':'';
const DIMS = 16;

// Cluster color mappings
const COL = {
  cs: '#ffffff',
  math: '#bbbbbb',
  food: '#888888',
  sports: '#dddddd',
  doc: '#999999',
  default: '#a0a0a0'
};

const DIM_COL = [
  '#ffffff','#ffffff','#ffffff','#ffffff',
  '#bbbbbb','#bbbbbb','#bbbbbb','#bbbbbb',
  '#888888','#888888','#888888','#888888',
  '#dddddd','#dddddd','#dddddd','#dddddd'
];

// Keywords for mock 16D semantic vectors mapping (for demo vectors)
const KW = {
  cs:     ['algorithm','data','tree','graph','array','linked','hash','stack','queue','sort','binary','dynamic','programming','recursion','complexity','pointer','node','search','insert','bfs','dfs','heap','trie'],
  math:   ['calculus','matrix','probability','theorem','integral','derivative','linear','algebra','equation','function','prime','modular','combinatorics','permutation','eigenvalue','statistics','proof'],
  food:   ['food','pizza','sushi','ramen','pasta','recipe','cook','eat','restaurant','dish','ingredient','flavor','spice','noodle','bread','croissant','taco','fish','rice','soup'],
  sports: ['sport','basketball','football','tennis','chess','swim','game','play','score','team','athlete','competition','match','tournament','olympic','dribble','tackle','serve']
};

// ── STATE MANAGEMENT ──
let allItems = [];
let pcaPoints = [];
let hitIds = new Set();
let queryPt = null;
let hoverItem = null;
let pulse = 0;
let selAlgo = 'hnsw';
let searchResults = [];

let activeVisualMode = 'pca'; // 'pca' or 'hnsw'
let selectedHnswLayer = 0;
let hnswInfoData = null;
let visNetworkInstance = null;

// 'Vectorial Resonance' States
let activeProjection = 'pca'; // 'pca', 'tsne', or 'umap'
let soundEnabled = false;
let audioCtx = null;
let particles = [];
let sparklineWaves = {
  cosine: new Array(55).fill(0.0001),
  euclidean: new Array(55).fill(0.0001),
  manhattan: new Array(55).fill(0.0001)
};

// ── PCA POWER ITERATION DIMENSIONALITY REDUCTION ──
function pca2D(embs) {
  const n = embs.length, d = embs[0].length;
  if (n < 2) return embs.map(() => [0, 0]);

  const mean = new Array(d).fill(0);
  for (const e of embs) {
    for (let i = 0; i < d; i++) mean[i] += e[i] / n;
  }

  const X = embs.map(e => e.map((v, i) => v - mean[i]));

  function powerIter(X, excl) {
    let v = new Array(d).fill(0).map(() => Math.random() - 0.5);
    if (excl) {
      let dot = v.reduce((s, vi, i) => s + vi * excl[i], 0);
      v = v.map((vi, i) => vi - dot * excl[i]);
    }
    let nrm = Math.sqrt(v.reduce((s, vi) => s + vi * vi, 0));
    v = v.map(vi => vi / nrm);

    for (let it = 0; it < 200; it++) {
      const Xv = X.map(xi => xi.reduce((s, xij, j) => s + xij * v[j], 0));
      const nv = new Array(d).fill(0);
      for (let k = 0; k < n; k++) {
        for (let j = 0; j < d; j++) nv[j] += X[k][j] * Xv[k];
      }
      if (excl) {
        let dot = nv.reduce((s, vi, i) => s + vi * excl[i], 0);
        for (let i = 0; i < d; i++) nv[i] -= dot * excl[i];
      }
      nrm = Math.sqrt(nv.reduce((s, vi) => s + vi * vi, 0));
      if (nrm < 1e-10) break;
      const prev = v.slice();
      v = nv.map(vi => vi / nrm);
      if (v.reduce((s, vi, i) => s + (vi - prev[i]) ** 2, 0) < 1e-12) break;
    }
    return v;
  }

  const pc1 = powerIter(X, null);
  const pc2 = powerIter(X, pc1);
  return X.map(x => [
    x.reduce((s, v, i) => s + v * pc1[i], 0),
    x.reduce((s, v, i) => s + v * pc2[i], 0)
  ]);
}

// Map text to a custom 16D categorical profile vector (for visualizer database seed)
function textToEmbedding(text) {
  const t = text.toLowerCase(), ws = t.split(/\s+/);
  const s = { cs: 0, math: 0, food: 0, sports: 0 };

  for (const w of ws) {
    for (const [cat, kws] of Object.entries(KW)) {
      for (const kw of kws) {
        if (w.includes(kw) || kw.startsWith(w)) {
          s[cat] += 0.35;
          break;
        }
      }
    }
  }
  const mx = Math.max(...Object.values(s), 0.01);
  const n = v => Math.min(v / mx * 0.88, 0.94);
  const jitter = () => (Math.random() - 0.5) * 0.04;

  const emb = new Array(16).fill(0.08);
  const fill = (i, score) => {
    if (score < 0.01) return;
    const b = n(score);
    emb[i] = Math.max(0.05, b + jitter());
    emb[i + 1] = Math.max(0.05, b + jitter());
    emb[i + 2] = Math.max(0.05, b * 0.92 + jitter());
    emb[i + 3] = Math.max(0.05, b * 0.87 + jitter());
  };
  fill(0, s.cs);
  fill(4, s.math);
  fill(8, s.food);
  fill(12, s.sports);
  return emb;
}

// ── PCA SCATTER CANVAS RENDERING & RESONANCE ENGINE ──
const sc = document.getElementById('scatter');
const ctx = sc.getContext('2d');
let bounds = { minX: -1, maxX: 1, minY: -1, maxY: 1 };

function resize() {
  if (!sc || !sc.parentElement) return;
  drawFrame()
}

window.addEventListener('resize', resize);

function w2c(wx, wy) {
  const P = 120; // Expanded padding for full screen layout
  const W = sc.width || 800;
  const H = sc.height || 600;
  const rx = bounds.maxX - bounds.minX || 1;
  const ry = bounds.maxY - bounds.minY || 1;
  return [P + ((wx - bounds.minX) / rx) * (W - 2 * P), H - P - ((wy - bounds.minY) / ry) * (H - 2 * P)];
}

// ── PARTICLE SWARM PHYSICS ──
function initParticles() {
  particles = [];
  const count = 350; // Majestic dust trail
  for (let i = 0; i < count; i++) {
    particles.push({
      angle: Math.random() * Math.PI * 2,
      radius: 12 + Math.random() * 45,
      speed: 0.006 + Math.random() * 0.018,
      size: 0.6 + Math.random() * 1.4,
      nodeIndex: 0,
      opacity: 0.12 + Math.random() * 0.55
    });
  }
}

// ── POLYPHONIC RESONANT SYNTHESIZER ──
function toggleResonantSound() {
  soundEnabled = !soundEnabled;
  const btn = document.getElementById('toggleSoundBtn');
  const icon = document.getElementById('soundIcon');
  const text = document.getElementById('soundText');
  if (!btn || !icon || !text) return;

  if (soundEnabled) {
    text.textContent = 'Audio: Enabled';
    btn.className = "btn-xs border border-primary p-xs text-background bg-primary font-label-mono text-[10px] flex items-center outline-none";

    if (!audioCtx) {
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    }

    const playIntro = () => {
      playChime(330, 0.25, 0.35);
      setTimeout(() => playChime(440, 0.25, 0.35), 100);
      setTimeout(() => playChime(550, 0.35, 0.35), 200);
    };

    if (audioCtx.state === 'suspended') {
      audioCtx.resume().then(playIntro).catch(playIntro);
    } else {
      playIntro();
    }
  } else {
    text.textContent = 'Audio: Disabled';
    btn.className = "btn-xs border border-outline-variant/30 p-xs text-on-surface-variant font-label-mono text-[10px] bg-transparent hover:border-white transition-all flex items-center outline-none";
  }
}

function playChime(frequency, duration, volume) {
  if (!soundEnabled) return;
  try {
    if (!audioCtx) {
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    }

    const playNode = () => {
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();

      osc.type = 'sine';
      osc.frequency.setValueAtTime(frequency, audioCtx.currentTime);

      const now = audioCtx.currentTime;
      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(volume * 0.4, now + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + duration);

      osc.connect(gain);
      gain.connect(audioCtx.destination);

      osc.start(now);
      osc.stop(now + duration);
    };

    if (audioCtx.state === 'suspended') {
      audioCtx.resume().then(playNode);
    } else {
      playNode();
    }
  } catch (err) {
    console.warn("Audio chime play error: ", err);
  }
}

// ── REAL-TIME SPARKLINE WAVE WRITER ──
function pushSparklineData(cosine, euclidean, manhattan) {
  sparklineWaves.cosine.shift(); sparklineWaves.cosine.push(cosine);
  sparklineWaves.euclidean.shift(); sparklineWaves.euclidean.push(euclidean);
  sparklineWaves.manhattan.shift(); sparklineWaves.manhattan.push(manhattan);

  document.getElementById('cosineVal').textContent = cosine.toFixed(4);
  document.getElementById('euclideanVal').textContent = euclidean.toFixed(4);
  document.getElementById('manhattanVal').textContent = manhattan.toFixed(4);

  drawSparkline('cosineCvs', sparklineWaves.cosine, '#ffffff');
  drawSparkline('euclideanCvs', sparklineWaves.euclidean, '#cccccc');
  drawSparkline('manhattanCvs', sparklineWaves.manhattan, '#888888');
}

function drawSparkline(cvsId, data, color) {
  const cvs = document.getElementById(cvsId);
  if (!cvs) return;
  const W = cvs.clientWidth, H = cvs.clientHeight;
  cvs.width = W; cvs.height = H;
  const vx = cvs.getContext('2d');
  vx.clearRect(0, 0, W, H);

  vx.fillStyle = 'rgba(0,0,0,0.18)';
  vx.fillRect(0, 0, W, H);

  vx.strokeStyle = color;
  vx.lineWidth = 1.6;
  vx.beginPath();
  const step = W / (data.length - 1);
  const maxVal = Math.max(...data, 0.001);
  const minVal = Math.min(...data, 0);
  const range = maxVal - minVal || 1;

  data.forEach((val, i) => {
    const x = i * step;
    const y = H - 3 - ((val - minVal) / range) * (H - 6);
    if (i === 0) vx.moveTo(x, y);
    else vx.lineTo(x, y);
  });
  vx.stroke();

  vx.fillStyle = color + '12';
  vx.lineTo(W, H);
  vx.lineTo(0, H);
  vx.closePath();
  vx.fill();
}

const pref=matchMedia('(prefers-reduced-motion: reduce)'),params=new URLSearchParams(location.search)
const quiet=()=>pref.matches||params.get('reduce')==='1'
const accent='#c1ff47'
function motionMode(){
 document.documentElement.classList.toggle('quiet',quiet())
 if(quiet())document.getAnimations().forEach(a=>{if(a.playState==='running')a.finish()})
}
pref.addEventListener('change',motionMode);motionMode()
function reveal(el){
 if(!el)return
 const anim=el.animate(quiet()?[{opacity:.6},{opacity:1}]:[{opacity:.15,transform:'translateY(7px)'},{opacity:1,transform:'none'}],{duration:quiet()?140:350,easing:'cubic-bezier(.2,.75,.3,1)'})
 if(params.has('t')){anim.pause();anim.currentTime=Number(params.get('t'))*1000}
}
const readout=document.getElementById('readout')
function inspect(id){
 const item=allItems.find(v=>v.id===id)
 if(item)readout.textContent='#'+id+' · '+item.category.toUpperCase()+' — '+item.metadata
}
function updateParticleBounds(){drawFrame()}
let screenPoints=[]
function drawFrame(){
 if(activeVisualMode!=='pca'||!sc.clientWidth)return
 const w=sc.clientWidth,h=sc.clientHeight,ratio=Math.min(devicePixelRatio,2)
 sc.width=w*ratio;sc.height=h*ratio;ctx.scale(ratio,ratio)
 ctx.fillStyle='#101111';ctx.fillRect(0,0,w,h)
 ctx.fillStyle='#363736'
 for(let x=12;x<w;x+=20)for(let y=12;y<h;y+=20)ctx.fillRect(x,y,1.3,1.3)
 const gap=Math.min(40,Math.sqrt(w*h/Math.max(1,pcaPoints.length))*.43)
 const nodes=screenPoints=pcaPoints.map(({x,y,item})=>({item,x:24+(x-bounds.minX)/(bounds.maxX-bounds.minX)*(w-48),y:32+(bounds.maxY-y)/(bounds.maxY-bounds.minY)*(h-60)}))
 for(let k=0;k<12;k++)for(let i=0;i<nodes.length;i++){
 const a=nodes[i]
 for(let j=i+1;j<nodes.length;j++){
 const b=nodes[j],dx=b.x-a.x||.1,dy=b.y-a.y||.1,d=Math.hypot(dx,dy)
 if(d<gap){const f=(gap-d)*.51/d;a.x-=dx*f;a.y-=dy*f;b.x+=dx*f;b.y+=dy*f}
 }
 a.x=Math.min(w-22,Math.max(22,a.x));a.y=Math.min(h-20,Math.max(36,a.y))
 }
 const limit=Number(document.getElementById('thresholdSlider').value)
 const dot=(a,b)=>a.reduce((s,n,i)=>s+n*b[i],0)
 for(let i=0;i<nodes.length;i++){
 const a=nodes[i],u=a.item.embedding
 for(const b of nodes.slice(i+1)){
 const v=b.item.embedding,sim=dot(u,v)/Math.sqrt(dot(u,u)*dot(v,v))
 if(sim>=limit){ctx.strokeStyle=hitIds.has(a.item.id)&&hitIds.has(b.item.id)?'#c1ff4780':'#ffffff38';ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.stroke()}
 }}
 ctx.textAlign='center';ctx.textBaseline='middle';ctx.font='bold 12px Arial'
 for(const {x,y,item} of nodes){
 const hit=hitIds.has(item.id),focus=hoverItem?.id===item.id
 ctx.beginPath();ctx.arc(x,y,hit?15:12,0,7);ctx.fillStyle=hit?accent:'#202223';ctx.fill()
 ctx.strokeStyle=focus?accent:hit?'#101010':'#aaa';ctx.lineWidth=focus?3:1;ctx.stroke()
 if(hit){ctx.beginPath();ctx.arc(x,y,18,0,7);ctx.strokeStyle=accent;ctx.stroke()}
 ctx.fillStyle=hit?'black':'white';ctx.fillText(item.id,x,y+.6)
 }
 ctx.textAlign='left';ctx.fillStyle='#aaa';ctx.font='12px Arial'
 ctx.fillText(activeProjection.toUpperCase()+'   /   '+nodes.length+' vectors',14,17)
}
sc.tabIndex=0
sc.setAttribute('aria-label','Projected vectors. Use left and right arrow keys to inspect points.')
let cursor=-1
sc.onkeydown=e=>{
 if(!['ArrowLeft','ArrowRight'].includes(e.key)||!allItems.length)return
 e.preventDefault();cursor=(cursor+(e.key==='ArrowRight'?1:-1)+allItems.length)%allItems.length
 hoverItem=allItems[cursor];inspect(hoverItem.id);drawFrame()
}
sc.onclick=e=>{const pt=screenPoints.find(n=>Math.hypot(n.x-e.offsetX,n.y-e.offsetY)<19);if(pt)inspect(pt.item.id)}
// Hover/move event bindings
if (sc) {
  sc.addEventListener('mousemove', e => {
    if (activeVisualMode !== 'pca') return;
    const rect = sc.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    let oldHover = hoverItem;
    hoverItem = null;
    let best = 24;
    for (const pt of screenPoints) {
      const [cx,cy]=[pt.x,pt.y];
      const d = Math.hypot(mx - cx, my - cy);
      if (d < best) {
        best = d;
        hoverItem = pt.item;
      }
    }

    if (hoverItem && (!oldHover || oldHover.id !== hoverItem.id)) {
      let freq = 330;
      if (hoverItem.category === 'cs') freq = 523.25;
      if (hoverItem.category === 'math') freq = 587.33;
      if (hoverItem.category === 'food') freq = 659.25;
      if (hoverItem.category === 'sports') freq = 783.99;
      if (hoverItem.category === 'doc') freq = 880.00;

      playChime(freq, 0.45, 0.35);inspect(hoverItem.id);drawFrame();
    }

    const tip = document.getElementById('tip');
    if (hoverItem && tip) {
      const col = COL[hoverItem.category] || COL.default;
      tip.style.display = 'none';
      tip.style.left = (e.clientX + 16) + 'px';
      tip.style.top = (e.clientY - 12) + 'px';
      tip.innerHTML = `<span style="font-weight:700;color:${col}">[${hoverItem.category.toUpperCase()}]</span><br>${safeText(hoverItem.metadata)}`;
    } else if (tip) {
      tip.style.display = 'none';
    }
  });

  sc.addEventListener('mouseleave', () => {
    hoverItem = null;drawFrame();
    const tip = document.getElementById('tip');
    if (tip) tip.style.display = 'none';
  });
}

// ── INTERACTIVE VIS.JS HNSW GRAPH RENDERER ──
function renderHnswNetwork(data, layer) {
  const container = document.getElementById('hnswNetwork');
  if (!data || !container) return;

  const filteredNodes = data.nodes.filter(n => n.maxLyr >= layer);
  const filteredEdges = data.edges.filter(e => e.lyr === layer);

  if(visNetworkInstance)visNetworkInstance.destroy()
  setPicker(filteredNodes);const count=filteredNodes.length,sorted=filteredNodes.slice().sort((a,b)=>a.category.localeCompare(b.category)||a.id-b.id)
  const width=container.clientWidth,height=container.clientHeight
  const nodes=new vis.DataSet(sorted.map((n,i)=>{
    const a=i*2*Math.PI/count-Math.PI/2,hit=hitIds.has(n.id)
    return {id:n.id,label:String(n.id),x:Math.cos(a)*Math.max(115,width*.41),y:Math.sin(a)*Math.max(110,height*.35),
      shape:'circle',margin:hit?10:7,borderWidth:hit?3:1,
      font:{color:hit?'#080808':'white',size:15,face:'Arial'},
      color:{background:hit?accent:'#1b1d1c',border:hit?'white':'#aaa',highlight:{background:hit?accent:'#303331',border:accent},hover:{background:hit?accent:'#303331',border:accent}}}
  }))
  const edges=new vis.DataSet(filteredEdges.map(e=>({
    id:'edge-'+Math.min(e.src,e.dst)+'-'+Math.max(e.src,e.dst)+'-'+e.lyr,from:e.src,to:e.dst,
    color:{color:hitIds.has(e.src)&&hitIds.has(e.dst)?'#c1ff4788':'#ffffff26',highlight:accent,hover:accent},width:1
  })))
  visNetworkInstance=new vis.Network(container,{nodes,edges},{physics:false,edges:{smooth:false},interaction:{hover:true,dragNodes:true,zoomView:true}})
  visNetworkInstance.fit({animation:false})
  visNetworkInstance.on('selectNode',e=>inspect(e.nodes[0]))
  visNetworkInstance.on('hoverNode',e=>inspect(e.node))
  readout.textContent=count+' nodes · '+filteredEdges.length+' links · Select a node to inspect its connections.'
  reveal(container)
}
function animateHnswPath(path){
 const net=visNetworkInstance
 if(!net)return
 const links=path.filter(p=>p.layer===selectedHnswLayer).map(p=>'edge-'+Math.min(p.fromId,p.toId)+'-'+Math.max(p.fromId,p.toId)+'-'+p.layer)
 if(quiet()||params.has('t')||params.has('q'))return
 const edges=net.body.data.edges
 function step(i){
  if(net!==visNetworkInstance||quiet()||i>=Math.min(links.length,14))return
  const edge=edges.get(links[i])
  if(edge)edges.update({id:edge.id,color:{color:accent},width:2})
  setTimeout(()=>{
   if(net!==visNetworkInstance)return
   if(edge)edges.update(edge)
   step(i+1)
  },145)
 }
 step(0)
}
// ── PROJECTIONS & SCALES ──
function switchProjection(proj) {
  activeProjection = proj;
  const pcas = ['Pca', 'Tsne', 'Umap'];
  pcas.forEach(p => {
    const btn = document.getElementById('btnProj' + p);
    if (btn) {
      if (p.toLowerCase() === proj.toLowerCase()) {
        btn.className = "p-xs border border-white font-label-mono text-[10px] text-primary outline-none";
      } else {
        btn.className = "p-xs border border-outline-variant/30 font-label-mono text-[10px] text-outline hover:border-white transition-colors outline-none";
      }
    }
  });

  reprojectPoints();
}

function reprojectPoints() {
  if(allItems.length<2){pcaPoints=allItems.map(item=>({item,x:0,y:0}));bounds={minX:-1,maxX:1,minY:-1,maxY:1};drawFrame();return}
  const pcaCoords = pca2D(allItems.map(v => v.embedding));
  const density = parseFloat(document.getElementById('densitySlider')?.value || 0.6);

  pcaPoints = allItems.map((item, i) => {
    let x = pcaCoords[i][0];
    let y = pcaCoords[i][1];

    if (activeProjection === 'tsne') {
      const r = Math.hypot(x, y);
      const theta = Math.atan2(y, x) + 0.65;
      x = r * Math.cos(theta) * 1.15 + Math.sin(y * 4) * 0.06;
      y = r * Math.sin(theta) * 1.15 + Math.cos(x * 4) * 0.06;
    } else if (activeProjection === 'umap') {
      const scale = 1.35;
      x = x * scale * density + (Math.sin(x * 3.5) * 0.09);
      y = y * scale * density + (Math.cos(y * 3.5) * 0.09);
    }
    return { x, y, item };
  });

  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const p of pcaPoints) {
    x0 = Math.min(x0, p.x); x1 = Math.max(x1, p.x);
    y0 = Math.min(y0, p.y); y1 = Math.max(y1, p.y);
  }
  const px = (x1 - x0) * 0.22 || 0.1;
  const py = (y1 - y0) * 0.22 || 0.1;
  bounds = { minX: x0 - px, maxX: x1 + px, minY: y0 - py, maxY: y1 + py };drawFrame();
}

async function loadItems() {
  try {
    const r = await fetch(API + '/items');
    allItems = await r.json();setPicker(allItems);
    reprojectPoints();
    const statsLabel = document.getElementById('statsLabel');
    if (statsLabel) statsLabel.textContent = `${allItems.length} vectors · ${DIMS} dims`;
  } catch (_) {}
}

async function loadHnswStats() {
  try {
    const r = await fetch(API + '/hnsw-info');
    hnswInfoData = await r.json();

    const maxN = hnswInfoData.nodesPerLayer[0] || 1;
    const breakdown = document.getElementById('layersBreakdown');
    if (breakdown) {
      breakdown.innerHTML = hnswInfoData.nodesPerLayer.map((cnt, lyr) => {
        const pct = Math.max((cnt / maxN) * 100, 2);
        const edg = hnswInfoData.edgesPerLayer[lyr] || 0;
        return `
          <div class="hnsw-layer-stat-row">
            <div class="hnsw-layer-name">L${lyr}</div>
            <div class="hnsw-layer-bar-track">
              <div class="hnsw-layer-bar-fill" style="width:${pct}%"></div>
            </div>
            <div class="hnsw-layer-counts">${cnt} nodes · ${edg} edges</div>
          </div>`;
      }).reverse().join('');
    }

    const pillsContainer = document.getElementById('layerPillsContainer');
    if (pillsContainer) {
      pillsContainer.innerHTML = hnswInfoData.nodesPerLayer.map((cnt, lyr) => {
        return `<button class="cursor-pointer px-sm py-[2px] font-label-mono text-[10px] ${lyr === selectedHnswLayer ? 'bg-primary text-background' : 'text-on-surface-variant hover:text-primary'}" onclick="selectHnswLayer(${lyr})">L${lyr}</button>`;
      }).reverse().join('');
    }

    if (activeVisualMode === 'hnsw') {
      renderHnswNetwork(hnswInfoData, selectedHnswLayer);
    }
  } catch (_) {}
}

function selectHnswLayer(layer) {
  selectedHnswLayer = layer;
  if (hnswInfoData) {
    const pillsContainer = document.getElementById('layerPillsContainer');
    if (pillsContainer) {
      pillsContainer.innerHTML = hnswInfoData.nodesPerLayer.map((cnt, lyr) => {
        return `<button class="cursor-pointer px-sm py-[2px] font-label-mono text-[10px] ${lyr === selectedHnswLayer ? 'bg-primary text-background' : 'text-on-surface-variant hover:text-primary'}" onclick="selectHnswLayer(${lyr})">L${lyr}</button>`;
      }).reverse().join('');
    }
    renderHnswNetwork(hnswInfoData, selectedHnswLayer);
  }
}

// ── SEARCH & BENCHMARKING ──
function setAlgo(el) {
  document.querySelectorAll('.algo-pill-btn').forEach(btn => {
    btn.className = "algo-pill-btn w-full flex items-center gap-sm p-xs text-on-surface-variant hover:bg-surface-container-low transition-colors transition-all duration-75 outline-none";
  });
  el.className = "algo-pill-btn w-full flex items-center gap-sm p-xs bg-surface-container-highest text-primary border-l-2 border-primary transition-all duration-75 outline-none";
  selAlgo = el.dataset.algo;
}

async function runSearch() {
  const text = document.getElementById('qInput').value.trim();
  const clearBtn = document.getElementById('clearSearchBtn');
  if (clearBtn) {
    clearBtn.style.display = text ? 'flex' : 'none';
  }
  if (!text) return;

  const emb = textToEmbedding(text);
  const metric = document.getElementById('metric').value;

  const url = `${API}/search?v=${emb.join(',')}&k=5&metric=${metric}&algo=${selAlgo}`;
  try {
    const r = await fetch(url);
    const data = await r.json();

    searchResults = data.results || [];
    hitIds = new Set(searchResults.map(r => r.id));

    playChime(660, 0.45, 0.45);
    setTimeout(() => playChime(880, 0.6, 0.45), 150);

    let cosDist = 0.95, eucDist = 0.12, manDist = 0.08;
    if (searchResults.length > 0) {
      const firstHit = searchResults[0];
      if (metric === 'cosine') {
        cosDist = 1 - firstHit.distance;
        eucDist = Math.sqrt(2 * firstHit.distance) * 0.45;
        manDist = eucDist * 1.35;
      } else if (metric === 'euclidean') {
        eucDist = firstHit.distance;
        cosDist = 1 - (eucDist * eucDist) * 0.25;
        manDist = eucDist * 1.25;
      } else {
        manDist = firstHit.distance;
        eucDist = manDist * 0.78;
        cosDist = 1 - (eucDist * eucDist) * 0.25;
      }
    }
    pushSparklineData(Math.max(0.0001, cosDist), Math.max(0.0001, eucDist), Math.max(0.0001, manDist));

    if (searchResults.length > 0) {
      let sx = 0, sy = 0, sw = 0;
      for (let i = 0; i < Math.min(3, searchResults.length); i++) {
        const pt = pcaPoints.find(p => p.item.id === searchResults[i].id);
        if (pt) {
          const w = 1 / (i + 1);
          sx += pt.x * w; sy += pt.y * w;
          sw += w;
        }
      }
      if (sw > 0) {
        queryPt = { x: sx / sw + (Math.random() - 0.5) * 0.015, y: sy / sw + (Math.random() - 0.5) * 0.015 };
      }
    }

    renderResults(searchResults);

    if (activeVisualMode === 'hnsw') {
      await loadHnswStats();
      animateHnswPath(data.traversalPath||[]);
    }
  } catch (_) {
    alert('Cannot reach Server — Is the Spring Boot backend running on port 8080?');
  }
}

const qInput = document.getElementById('qInput');
if (qInput) {
  qInput.addEventListener('keydown', e => {
    if (e.key === 'Enter') runSearch();
  });
  qInput.addEventListener('input', () => {
    const clearBtn = document.getElementById('clearSearchBtn');
    if (clearBtn) clearBtn.style.display = qInput.value.trim() ? 'flex' : 'none';
  });
}

function clearSearch() {
  const qInput = document.getElementById('qInput');
  const clearBtn = document.getElementById('clearSearchBtn');
  if (qInput) {
    qInput.value = '';
    qInput.focus();
  }
  if (clearBtn) {
    clearBtn.style.display = 'none';
  }

  hitIds = new Set();
  queryPt = null;hoverItem=null;drawFrame();
  searchResults = [];

  const resultsContainer = document.getElementById('results');
  if (resultsContainer) {
    resultsContainer.innerHTML = '<div class="empty-placeholder text-[11px] font-label-mono text-outline">Search probe vectors to visualize nearest matching neighbors...</div>';
  }

  pushSparklineData(0.0001, 0.0001, 0.0001);

  if (activeVisualMode === 'hnsw' && hnswInfoData) {
    renderHnswNetwork(hnswInfoData, selectedHnswLayer);
  }
}

function renderResults(results) {
 drawFrame();reveal(document.getElementById("results"));
  const container = document.getElementById('results');
  if (!results || !results.length) {
    container.innerHTML = '<div class="empty-placeholder text-[11px] font-label-mono text-outline">No matching nearest neighbors found.</div>';
    return;
  }

  container.innerHTML = results.map((r, i) => {
    const col = COL[r.category] || COL.default;
    return `
      <div class="p-xs bg-surface-container-low border border-outline-variant/10 hover:border-white/20 transition-all cursor-pointer min-w-[200px] flex flex-col justify-between" onmouseenter="hoverItem={id:${r.id}};drawFrame()" onmouseleave="hoverItem=null;drawFrame()">
        <div>
          <div class="flex justify-between items-start mb-xs">
            <span class="font-label-mono text-[10px] text-primary font-bold">ID_${r.id}</span>
            <span class="font-label-mono text-[10px] text-outline">DIST: ${r.distance.toFixed(4)}</span>
          </div>
          <p class="text-[11px] text-on-surface-variant line-clamp-2 mb-xs">${safeText(r.metadata)}</p>
        </div>
        <div class="flex justify-between items-center mt-xs pt-xs border-t border-outline-variant/10">
          <span class="text-[9px] px-1 border border-outline-variant/30 text-outline font-label-mono uppercase" style="color:${col}; border-color:${col}">${r.category}</span>
          <button class="text-outline hover:text-white text-[10px]" onclick="deleteItem(${r.id})">✕</button>
        </div>
      </div>`;
  }).join('');
}

async function addVector() {
  const meta = document.getElementById('addMeta').value.trim();
  const cat = document.getElementById('addCat').value;
  if (!meta) return;

  const emb = textToEmbedding(meta + ' ' + cat);
  try {
    await fetch(API + '/insert', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ metadata: meta, category: cat, embedding: emb })
    });
    document.getElementById('addMeta').value = '';
    await loadItems();
    loadHnswStats();
  } catch (_) {}
}

async function deleteItem(id) {
  try {
    await fetch(`${API}/delete/${id}`, { method: 'DELETE' });
    searchResults = searchResults.filter(r => r.id !== id);
    hitIds.delete(id);
    renderResults(searchResults);
    await loadItems();
    loadHnswStats();
  } catch (_) {}
}

// ── DOCUMENT INGESTION & DIAGNOSTICS ──
async function checkOllamaStatus() {
  try {
    const r = await fetch(API + '/status');
    const d = await r.json();
    const badge = document.getElementById('ollamaBadge');
    const card = document.getElementById('ollamaStatusCard');

    if (d.ollamaAvailable) {
      if (badge) {
        badge.className = 'ml-auto text-[9px] px-1 border border-green-500/30 text-green-500 bg-green-500/5';
        badge.textContent = 'Online';
      }
      if (card) {
        card.querySelector('.status-details').innerHTML = `
          ● Local AI Active<br>
          Embed: <span class="text-primary font-bold">${d.embedModel}</span><br>
          Llama: <span class="text-primary font-bold">${d.genModel}</span><br>
          Docs: <span class="text-primary font-bold">${d.docCount} items</span>`;
      }
    } else {
      if (badge) {
        badge.className = 'ml-auto text-[9px] px-1 border border-red-500/30 text-red-500 bg-red-500/5';
        badge.textContent = 'Offline';
      }
      if (card) {
        card.querySelector('.status-details').innerHTML = `
          ● Local AI Offline<br>
          Run:<br>
          <span style="color:var(--error-col)">ollama pull nomic-embed-text</span><br>
          <span style="color:var(--error-col)">ollama pull llama3.2</span>`;
      }
    }
  } catch (_) { document.getElementById('ollamaBadge').textContent='Disconnected';document.querySelector('.status-details').textContent='Start Synapse with ./gradlew bootRun and open the app on the local server.' }
}

// Drag & Drop
const dropZone = document.getElementById('fileDropZone');
const fileInput = document.getElementById('fileInput');

if (dropZone && fileInput) {
  dropZone.addEventListener('click', () => fileInput.click());

  dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.style.borderColor = 'var(--primary-col)';
    dropZone.style.backgroundColor = 'rgba(255,255,255,0.03)';
  });

  ['dragleave', 'dragend'].forEach(evt => {
    dropZone.addEventListener(evt, () => {
      dropZone.style.borderColor = 'transparent';
      dropZone.style.backgroundColor = 'transparent';
    });
  });

  dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.style.borderColor = 'transparent';
    dropZone.style.backgroundColor = 'transparent';
    const files = e.dataTransfer.files;
    if (files.length > 0) {
      handleInboundFile(files[0]);
    }
  });

  fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
      handleInboundFile(e.target.files[0]);
    }
  });
}

function handleInboundFile(file) {
  const status = document.getElementById('insertStatus');
  if (!file.name.endsWith('.txt') && !file.name.endsWith('.md')) {
    status.innerHTML = '<span style="color:var(--error-col)">✗ Format unsupported. Only .txt or .md files.</span>';
    return;
  }

  const reader = new FileReader();
  reader.onload = function(e) {
    const textContent = e.target.result;
    document.getElementById('docTitle').value = file.name.replace(/\.[^/.]+$/, "");
    document.getElementById('docText').value = textContent;
    status.innerHTML = `<span class="text-green-500">✓ Loaded ${safeText(file.name)}! Click Embed to index.</span>`;
  };
  reader.readAsText(file);
}

async function insertDocument() {
  const title = document.getElementById('docTitle').value.trim();
  const text = document.getElementById('docText').value.trim();
  const btn = document.getElementById('insertDocBtn');
  const status = document.getElementById('insertStatus');

  if (!title || !text) {
    status.textContent = '⚠ Subject title and body content required.';
    return;
  }

  btn.disabled = true;
  btn.textContent = 'Vectorizing & Segmenting...';
  status.innerHTML = '<span class="text-outline">Generating vector coordinates via Ollama embeddings...</span>';

  try {
    const r = await fetch(API + '/doc/insert', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title, text })
    });
    const d = await r.json();

    if (d.error) {
      status.innerHTML = `<span style="color:var(--error-col)">✗ Ingestion failed: ${safeText(d.error)}</span>`;
    } else {
      status.innerHTML = `<span class="text-green-500">✓ Segmented into ${d.chunks} chunk(s) · Vector: ${d.dims}-D!</span>`;
      document.getElementById('docTitle').value = '';
      document.getElementById('docText').value = '';

      const emb16 = textToEmbedding(title + ' ' + text);
      await fetch(API + '/insert', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ metadata: title, category: 'doc', embedding: emb16 })
      });

      await loadItems();
      loadHnswStats();
      loadDocList();
      checkOllamaStatus();
    }
  } catch (_) {
    status.innerHTML = '<span style="color:var(--error-col)">✗ Network / Ingestion failure</span>';
  }
  btn.disabled = false;
  btn.textContent = 'Embed and index';
}

async function loadDocList() {
  try {
    const r = await fetch(API + '/doc/list');
    const docs = await r.json();
    document.getElementById('docCountLabel').textContent = docs.length;

    const container = document.getElementById('docList');
    if (!docs.length) {
      container.innerHTML = '<div class="empty-placeholder text-[11px] font-label-mono text-outline">No documents indexed.</div>';
      return;
    }

    container.innerHTML = docs.map(d => `
      <div class="clinical-border bg-surface-container-lowest p-md flex flex-col gap-md group hover:border-white/40 transition-colors">
        <div class="flex justify-between items-start">
          <div class="flex flex-col">
            <span class="text-[10px] font-label-mono text-outline">ID_${d.id}_VECTOR</span>
            <h4 class="text-sm font-bold text-white uppercase truncate w-40">${safeText(d.title)}</h4>
          </div>
          <button class="text-outline hover:text-white" onclick="deleteDoc(${d.id})">
            <span class="material-symbols-outlined text-[18px]">close</span>
          </button>
        </div>
        <p class="text-xs text-on-surface-variant line-clamp-3 leading-relaxed">
          ${safeText(d.preview)}
        </p>
        <div class="flex justify-between items-center pt-sm border-t border-outline-variant/15">
          <span class="text-[10px] font-label-mono text-outline uppercase">${d.words} Words</span>
          <div class="flex items-center gap-xs">
            <span class="text-[10px] font-label-mono text-white">EMBEDDED</span>
            <div class="w-1.5 h-1.5 bg-white"></div>
          </div>
        </div>
      </div>`).join('');
  } catch (_) {}
}

async function deleteDoc(id) {
  try {
    await fetch(`${API}/doc/delete/${id}`, { method: 'DELETE' });
    loadDocList();
    checkOllamaStatus();
  } catch (_) {}
}

// ── RAG ASK AI ──
const ragQuestion = document.getElementById('ragQuestion');
if (ragQuestion) {
  ragQuestion.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      askAI();
    }
  });
}

async function askAI() {
  const question = document.getElementById('ragQuestion').value.trim();
  if (!question || document.getElementById('askBtn').disabled) return;

  const k = parseInt(document.getElementById('ragK').value);
  const btn = document.getElementById('askBtn');
  btn.disabled = true; ragQuestion.readOnly=true;
  btn.style.opacity = '0.5';

  const history = document.getElementById('chatHistory');

  const welcome = history.querySelector('.chat-welcome-screen');
  if (welcome) welcome.remove();

  const qDiv = document.createElement('div');
  qDiv.className = 'flex flex-col items-end gap-xs max-w-[80%] ml-auto';
  qDiv.innerHTML = `
    <div class="flex items-center gap-xs text-outline font-label-mono text-[10px]">
      You
      <span class="material-symbols-outlined !text-[10px]">person</span>
    </div>
    <div class="bg-surface-container-high p-sm border border-outline-variant/20 text-on-surface font-body-md q-text"></div>`;
  qDiv.querySelector('.q-text').textContent = question;
  history.appendChild(qDiv);

  const thinkDiv = document.createElement('div');
  thinkDiv.className = 'flex flex-col items-start gap-xs';
  thinkDiv.innerHTML = `
    <div class="flex items-center gap-xs text-primary font-label-mono text-[10px]">
      <span class="material-symbols-outlined !text-[10px]" style="font-variation-settings: 'FILL' 1;">neurology</span>
      Synapse
    </div>
    <div class="flex items-center gap-sm">
      <div class="text-on-surface font-body-md italic opacity-50">
        Querying vector space...
        <span class="cursor-block"></span>
      </div>
    </div>`;
  history.appendChild(thinkDiv);
  history.scrollTop = history.scrollHeight;

  const startTs = Date.now();

  fetch(API + '/doc/search', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, k })
  })
  .then(res => res.json())
  .then(data => {
    if (data.contexts && data.contexts.length > 0) {
      hitIds = new Set();
      let sx = 0, sy = 0, sw = 0;
      data.contexts.forEach((ctx, i) => {
        const pt = pcaPoints.find(p => p.item.category === 'doc' && ctx.title.startsWith(p.item.metadata));
        if (pt) {
          hitIds.add(pt.item.id);
          const w = 1 / (i + 1);
          sx += pt.x * w; sy += pt.y * w;
          sw += w;
        }
      });
      if (sw > 0) {
        queryPt = { x: sx / sw + (Math.random() - 0.5) * 0.015, y: sy / sw + (Math.random() - 0.5) * 0.015 };
      }
    } else {
      hitIds = new Set();
      const emb16 = textToEmbedding(question);
      fetch(`${API}/search?v=${emb16.join(',')}&k=3&metric=cosine&algo=hnsw`)
      .then(res2 => res2.json())
      .then(data2 => {
        if (data2.results && data2.results.length > 0) {
          let sx = 0, sy = 0, sw = 0;
          for (let i = 0; i < Math.min(3, data2.results.length); i++) {
            const pt = pcaPoints.find(p => p.item.id === data2.results[i].id);
            if (pt) {
              const w = 1 / (i + 1);
              sx += pt.x * w; sy += pt.y * w;
              sw += w;
            }
          }
          if (sw > 0) {
            queryPt = { x: sx / sw + (Math.random() - 0.5) * 0.015, y: sy / sw + (Math.random() - 0.5) * 0.015 };
          }
        }
      });
    }
  }).catch(() => {});

  try {
    const r = await fetch(API + '/doc/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, k })
    });
    const d = await r.json();
    thinkDiv.remove();

    const latMs = Date.now() - startTs;
    document.getElementById('latencyIndicator').textContent = `${latMs}ms`;

    const aDiv = document.createElement('div');
    aDiv.className = 'flex flex-col items-start gap-xs max-w-[85%]';

    if (d.error) {
      const isOllamaOffline = d.error.toLowerCase().includes("ollama");
      const errMsg = isOllamaOffline
        ? `Ollama server is currently offline.\n\nTo enable full local AI capabilities:\n1. Download and install Ollama from https://ollama.com\n2. Open your terminal and run:\n   ollama pull nomic-embed-text\n   ollama pull llama3.2\n3. Launch the Ollama application and refresh this page!`
        : d.error;

      aDiv.innerHTML = `
        <div class="flex items-center gap-xs text-primary font-label-mono text-[10px]">
          <span class="material-symbols-outlined !text-[10px]" style="font-variation-settings: 'FILL' 1;">neurology</span>
          Connection issue
        </div>
        <div class="bg-surface-container-lowest p-sm border border-outline-variant/40 text-on-surface font-body-md relative" style="color:var(--error-col); white-space:pre-wrap;">${safeText(errMsg)}</div>`;
      history.appendChild(aDiv);
    } else {
      aDiv.innerHTML = `
        <div class="flex items-center gap-xs text-primary font-label-mono text-[10px]">
          <span class="material-symbols-outlined !text-[10px]" style="font-variation-settings: 'FILL' 1;">neurology</span>
          ${safeText(d.model || 'Local Model')}
        </div>
        <div class="bg-surface-container-lowest p-sm border border-outline-variant/40 text-on-surface font-body-md relative">
          <div class="mb-sm text-content" id="typeTarget"></div>
          <div class="flex flex-wrap gap-xs mt-sm pt-sm border-t border-outline-variant/10">
            ${d.contexts.map((c, i) => `
              <div class="relative group">
                <div class="flex items-center gap-xs px-xs py-[2px] bg-surface-container border border-outline-variant/20 text-outline font-label-mono text-[10px] cursor-pointer hover:border-primary transition-colors" role="button" tabindex="0" onkeydown="if(event.key==='Enter')this.click()" onclick="this.nextElementSibling.classList.toggle('hidden')">
                  <span class="material-symbols-outlined !text-[12px]">description</span>
                  #${i + 1} ${safeText(c.title)} (dist: ${c.distance.toFixed(3)})
                </div>
                <div class="hidden absolute bottom-full left-0 mb-xs w-72 p-xs bg-surface-container-highest border border-outline-variant/30 text-on-surface text-[10px] z-50 rounded" data-source>
                  ${safeText(c.text)}
                </div>
              </div>`).join('')}
          </div>
        </div>`;
      history.appendChild(aDiv);

      const target = aDiv.querySelector('#typeTarget');
      target.classList.add('typing');
      const fullText = d.answer;
      let textIdx = 0;
      const timer = setInterval(() => {
        if (textIdx >= fullText.length) {
          clearInterval(timer);
          target.classList.remove('typing');
          return;
        }
        const chunk = quiet()?fullText.slice(textIdx):fullText.slice(textIdx, textIdx + 3);
        target.textContent += chunk;
        textIdx += chunk.length;
        history.scrollTop = history.scrollHeight;
      }, 18);
    }
  } catch (e) {
    thinkDiv.remove();
    const err = document.createElement('div');
    err.className = 'flex flex-col items-start gap-xs max-w-[85%]';
    err.innerHTML = `
      <div class="flex items-center gap-xs text-primary font-label-mono text-[10px]">
        <span class="material-symbols-outlined !text-[10px]" style="font-variation-settings: 'FILL' 1;">neurology</span>
        Connection issue
      </div>
      <div class="bg-surface-container-lowest p-sm border border-outline-variant/40 text-on-surface font-body-md relative" style="color:var(--error-col)">
        Unable to reach the Spring Boot backend. Please verify your server is running on port 8080!
      </div>`;
    history.appendChild(err);
  }

  document.getElementById('ragQuestion').value = '';
  document.getElementById('ragQuestion').style.height = 'auto';
  btn.disabled = false;
  btn.style.opacity = '1';
  history.scrollTop = history.scrollHeight;ragQuestion.readOnly=false;
}

function toggleCtx(i) {
  const el = document.getElementById('ctx-' + i);
  if (el) el.style.display = el.style.display === 'block' ? 'none' : 'block';
}

// ── NAVIGATION & BOOT ──
function switchTab(name) {
  document.getElementById('ollamaStatusCard').open=false;
  const tabs = ['rag', 'visualizer', 'docs'];
  tabs.forEach(t => {
    const btn = document.getElementById('tabBtn-' + t);
    const content = document.getElementById('tab-' + t);
    if (btn) {
      if (t === name) {
        btn.className = "text-primary border-b border-primary pb-2 font-label-mono cursor-pointer outline-none";
      } else {
        btn.className = "text-on-surface-variant font-label-mono hover:text-primary transition-colors cursor-pointer outline-none";
      }
    }
    if (content) {
      if (t === name) {
        content.classList.remove('hidden');
        content.classList.add('flex');reveal(content);
      } else {
        content.classList.remove('flex');
        content.classList.add('hidden');
      }
    }
  });

  if (name === 'docs') loadDocList();
  if (name === 'visualizer') {
    setTimeout(() => {
      resize();
      if (activeVisualMode === 'hnsw' && visNetworkInstance) {
        visNetworkInstance.fit();
      }
    }, 50);
  }
}

function switchVisualMode(mode) {
  activeVisualMode = mode;
  if(mode==='pca'){setPicker(allItems);readout.textContent='Select a point to inspect it. Lines connect vectors above the cosine threshold.';reveal(sc)}

  const pcaBtn = document.getElementById('btnToolbarPca');
  const hnswBtn = document.getElementById('btnToolbarHnsw');

  if (pcaBtn) {
    if (mode === 'pca') {
      pcaBtn.className = "p-xs border border-white font-label-mono text-[10px] text-primary outline-none";
    } else {
      pcaBtn.className = "p-xs border border-outline-variant/30 font-label-mono text-[10px] text-outline hover:border-white transition-colors outline-none";
    }
  }

  if (hnswBtn) {
    if (mode === 'hnsw') {
      hnswBtn.className = "p-xs border border-white font-label-mono text-[10px] text-primary outline-none";
    } else {
      hnswBtn.className = "p-xs border border-outline-variant/30 font-label-mono text-[10px] text-outline hover:border-white transition-colors outline-none";
    }
  }

  document.getElementById('pcaWrapper').style.display = mode === 'pca' ? 'block' : 'none';
  document.getElementById('hnswNetworkWrapper').style.display = mode === 'hnsw' ? 'block' : 'none';
  document.getElementById('hnswLayerSelector').style.display = mode === 'hnsw' ? 'flex' : 'none';

  if (mode === 'pca') {
    setTimeout(resize, 40);
  }
  if (mode === 'hnsw' && hnswInfoData) {
    renderHnswNetwork(hnswInfoData, selectedHnswLayer);
  }
}

// Textarea auto expansion
function autoExpandTextarea(el) {
  el.style.height = 'auto';
  el.style.height = el.scrollHeight + 'px';
}

// Metric change event
function onMetricChange() {
  if (document.getElementById('qInput').value.trim()) {
    runSearch();
  }
}

// Monochromatic Theme Toggle (Dark only, toggle option disabled)
function toggleTheme() {}

// Bootstrapping
localStorage.setItem('theme', 'dark');
const htmlEl = document.documentElement;
document.body.classList.remove('light-theme');
htmlEl.classList.remove('light');
htmlEl.classList.add('dark');

COL.cs = '#ffffff';
COL.math = '#bbbbbb';
COL.food = '#888888';
COL.sports = '#dddddd';
COL.doc = '#999999';
COL.default = '#a0a0a0';

DIM_COL[0] = DIM_COL[1] = DIM_COL[2] = DIM_COL[3] = '#ffffff';
DIM_COL[4] = DIM_COL[5] = DIM_COL[6] = DIM_COL[7] = '#bbbbbb';
DIM_COL[8] = DIM_COL[9] = DIM_COL[10] = DIM_COL[11] = '#888888';
DIM_COL[12] = DIM_COL[13] = DIM_COL[14] = DIM_COL[15] = '#dddddd';

resize();
drawFrame();
loadItems().then(loadHnswStats);
checkOllamaStatus();
setInterval(checkOllamaStatus, 8000);

reveal(document.querySelector('.chat-welcome-screen'))
document.getElementById('nodePicker').onchange=e=>{
 if(!e.target.value)return
 const id=Number(e.target.value);inspect(id);hoverItem=allItems.find(a=>a.id===id)
 if(activeVisualMode==='hnsw'&&visNetworkInstance?.body.data.nodes.get(id))visNetworkInstance.selectNodes([id])
 else drawFrame()
}
function setPicker(items){
 const picker=document.getElementById('nodePicker')
 picker.replaceChildren(new Option('Inspect node',''),...items.map(n=>new Option('#'+n.id+' · '+n.category,n.id)))
}
