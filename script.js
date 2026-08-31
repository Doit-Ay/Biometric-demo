// JPEG Compression Pipeline Demo
const QMAT = [
  [16,11,10,16,24,40,51,61],[12,12,14,19,26,58,60,55],
  [14,13,16,24,40,57,69,56],[14,17,22,29,51,87,80,62],
  [18,22,37,56,68,109,103,77],[24,35,55,64,81,104,113,92],
  [49,64,78,87,103,121,120,101],[72,92,95,98,112,100,103,99]
];

const ZIGZAG = [
  [0,0],[0,1],[1,0],[2,0],[1,1],[0,2],[0,3],[1,2],
  [2,1],[3,0],[4,0],[3,1],[2,2],[1,3],[0,4],[0,5],
  [1,4],[2,3],[3,2],[4,1],[5,0],[6,0],[5,1],[4,2],
  [3,3],[2,4],[1,5],[0,6],[0,7],[1,6],[2,5],[3,4],
  [4,3],[5,2],[6,1],[7,0],[7,1],[6,2],[5,3],[4,4],
  [3,5],[2,6],[1,7],[2,7],[3,6],[4,5],[5,4],[6,3],
  [7,2],[7,3],[6,4],[5,5],[4,6],[3,7],[4,7],[5,6],
  [6,5],[7,4],[7,5],[6,6],[5,7],[6,7],[7,6],[7,7]
];

let grayData, W, H, bW, bH, blocks, dctBlocks, quantBlocks, zigzagArrs, rleArrs, huffResult;

function getScaledQMat(q) {
  let s = q < 50 ? 5000/q : 200-2*q;
  return QMAT.map(r => r.map(v => Math.max(1, Math.round((v*s+50)/100))));
}

function toGray(imgData) {
  let d = imgData.data, out = new Uint8Array(W*H);
  for (let i=0;i<W*H;i++) out[i] = Math.round(0.299*d[i*4]+0.587*d[i*4+1]+0.114*d[i*4+2]);
  return out;
}

function makeBlocks(gray) {
  bW = Math.ceil(W/8); bH = Math.ceil(H/8);
  let b = [];
  for (let by=0;by<bH;by++) for (let bx=0;bx<bW;bx++) {
    let block = [];
    for (let y=0;y<8;y++) { let row=[];
      for (let x=0;x<8;x++) { let px=bx*8+x, py=by*8+y;
        row.push(px<W&&py<H ? gray[py*W+px] : gray[Math.min(py,H-1)*W+Math.min(px,W-1)]);
      } block.push(row);
    } b.push(block);
  } return b;
}

function dct(block) {
  let F = Array.from({length:8},()=>Array(8).fill(0));
  for (let u=0;u<8;u++) for (let v=0;v<8;v++) {
    let s=0, cu=u===0?1/Math.SQRT2:1, cv=v===0?1/Math.SQRT2:1;
    for (let x=0;x<8;x++) for (let y=0;y<8;y++)
      s += (block[x][y]-128)*Math.cos((2*x+1)*u*Math.PI/16)*Math.cos((2*y+1)*v*Math.PI/16);
    F[u][v] = 0.25*cu*cv*s;
  } return F;
}

function quantize(dctB, qm) {
  return dctB.map((r,i) => r.map((v,j) => Math.round(v/qm[i][j])));
}

function zigzag(qb) { return ZIGZAG.map(([r,c])=>qb[r][c]); }

function rle(arr) {
  let out=[], zeros=0;
  for (let i=1;i<64;i++) { if(arr[i]===0){zeros++;} else {out.push([zeros,arr[i]]);zeros=0;} }
  if(zeros>0||out.length===0) out.push([0,0]); // EOB
  return [{dc:arr[0]}, ...out];
}

function huffman(allRle) {
  let freq = {};
  allRle.forEach(bl => bl.forEach((s,i) => {
    let k = i===0 ? 'DC:'+s.dc : s[0]+','+s[1];
    freq[k] = (freq[k]||0)+1;
  }));
  // Build Huffman tree
  let nodes = Object.entries(freq).map(([s,f])=>({s,f,l:null,r:null}));
  while(nodes.length>1) {
    nodes.sort((a,b)=>a.f-b.f);
    let l=nodes.shift(), r=nodes.shift();
    nodes.push({s:null,f:l.f+r.f,l,r});
  }
  let codes={}, root=nodes[0];
  function walk(n,c) { if(!n)return; if(n.s!==null){codes[n.s]=c||'0';return;} walk(n.l,c+'0');walk(n.r,c+'1'); }
  if(root) walk(root,'');
  // Encode
  let bits = '';
  allRle.forEach(bl => bl.forEach((s,i) => {
    let k = i===0 ? 'DC:'+s.dc : s[0]+','+s[1];
    bits += codes[k];
  }));
  return {codes, bits, root};
}

function huffDecode(bits, root, allRle) {
  // We just verify round-trip; return the decoded symbols
  let decoded=[], n=root, i=0;
  while(i<bits.length) {
    n = bits[i]==='0'?n.l:n.r;
    if(n.s!==null) { decoded.push(n.s); n=root; }
    i++;
  }
  return decoded;
}

function rleDecode(symbols) {
  // Parse back to blocks of 64
  let blocks=[], cur=null;
  symbols.forEach(s => {
    if(s.startsWith('DC:')) { if(cur&&cur.length<64) while(cur.length<64)cur.push(0); if(cur)blocks.push(cur); cur=[parseInt(s.slice(3))]; }
    else { let [skip,val]=s.split(',').map(Number); for(let i=0;i<skip;i++)cur.push(0); if(val===0&&skip===0){while(cur.length<64)cur.push(0);} else cur.push(val); }
  });
  if(cur){while(cur.length<64)cur.push(0);blocks.push(cur);}
  return blocks;
}

function unzigzag(arr) {
  let m=Array.from({length:8},()=>Array(8).fill(0));
  ZIGZAG.forEach(([r,c],i)=>m[r][c]=arr[i]);
  return m;
}

function invQuantize(qb, qm) { return qb.map((r,i)=>r.map((v,j)=>v*qm[i][j])); }

function idct(F) {
  let f=Array.from({length:8},()=>Array(8).fill(0));
  for(let x=0;x<8;x++) for(let y=0;y<8;y++) {
    let s=0;
    for(let u=0;u<8;u++) for(let v=0;v<8;v++) {
      let cu=u===0?1/Math.SQRT2:1, cv=v===0?1/Math.SQRT2:1;
      s+=cu*cv*F[u][v]*Math.cos((2*x+1)*u*Math.PI/16)*Math.cos((2*y+1)*v*Math.PI/16);
    }
    f[x][y]=Math.round(0.25*s+128);
    f[x][y]=Math.max(0,Math.min(255,f[x][y]));
  } return f;
}

function drawGray(canvas, data, w, h) {
  canvas.width=w; canvas.height=h;
  let ctx=canvas.getContext('2d'), img=ctx.createImageData(w,h);
  for(let i=0;i<w*h;i++){img.data[i*4]=img.data[i*4+1]=img.data[i*4+2]=data[i];img.data[i*4+3]=255;}
  ctx.putImageData(img,0,0);
}

function drawBlockGrid(canvas, gray, w, h) {
  canvas.width=w; canvas.height=h;
  let ctx=canvas.getContext('2d'), img=ctx.createImageData(w,h);
  for(let i=0;i<w*h;i++){img.data[i*4]=img.data[i*4+1]=img.data[i*4+2]=gray[i];img.data[i*4+3]=255;}
  ctx.putImageData(img,0,0);
  ctx.strokeStyle='rgba(61,90,128,0.35)'; ctx.lineWidth=1;
  for(let x=0;x<=w;x+=8){ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,h);ctx.stroke();}
  for(let y=0;y<=h;y+=8){ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(w,y);ctx.stroke();}
}

function drawDCTVis(canvas, dctBlocks, bw, bh) {
  canvas.width=bw*8;canvas.height=bh*8;
  let ctx=canvas.getContext('2d'),img=ctx.createImageData(bw*8,bh*8);
  let allVals=dctBlocks.flat(2),mx=Math.max(...allVals.map(Math.abs))||1;
  dctBlocks.forEach((bl,idx)=>{
    let bx=idx%bw, by=Math.floor(idx/bw);
    for(let r=0;r<8;r++) for(let c=0;c<8;c++){
      let v=Math.round(128+127*(bl[r][c]/mx));
      v=Math.max(0,Math.min(255,v));
      let px=(by*8+r)*bw*8+(bx*8+c);
      img.data[px*4]=img.data[px*4+1]=img.data[px*4+2]=v;img.data[px*4+3]=255;
    }
  });
  ctx.putImageData(img,0,0);
}

function matrixHTML(title, mat) {
  let h='<h4>'+title+'</h4><table>';
  mat.forEach(r=>{h+='<tr>'; r.forEach(v=>{
    let cls=v===0?'zero':(typeof v==='number'&&v!==0?'highlight':'');
    h+='<td class="'+cls+'">'+(typeof v==='number'?Math.round(v*100)/100:v)+'</td>';
  }); h+='</tr>';});
  return h+'</table>';
}

function processImage() {
  let quality = parseInt(document.getElementById('qualitySlider').value);
  let qm = getScaledQMat(quality);
  let canvas = document.createElement('canvas');
  let ctx = canvas.getContext('2d');
  let img = document.getElementById('srcImg');
  W=img.naturalWidth; H=img.naturalHeight;
  // Limit size
  if(W>256||H>256){let s=256/Math.max(W,H);W=Math.round(W*s);H=Math.round(H*s);}
  canvas.width=W;canvas.height=H;
  ctx.drawImage(img,0,0,W,H);
  let imgData=ctx.getImageData(0,0,W,H);

  // Stage 1: Original
  let co=document.getElementById('canvasOriginal');
  co.width=W;co.height=H;co.getContext('2d').drawImage(img,0,0,W,H);
  document.getElementById('infoOriginal').innerHTML=`<strong>Dimensions:</strong> ${W} × ${H} pixels<br><strong>Total pixels:</strong> ${W*H}<br><strong>Original size (uncompressed):</strong> ${W*H} bytes (grayscale) / ${W*H*3} bytes (RGB)`;

  // Stage 2: Grayscale
  grayData=toGray(imgData);
  drawGray(document.getElementById('canvasGray'),grayData,W,H);
  document.getElementById('infoGray').innerHTML=`<strong>Formula:</strong> <code>Y = 0.299R + 0.587G + 0.114B</code><br>Each pixel converted from 3-channel RGB to single luminance value. Size: <strong>${W*H} bytes</strong> (1 byte per pixel).`;

  // Stage 3: Blocks
  blocks=makeBlocks(grayData);
  drawBlockGrid(document.getElementById('canvasBlocks'),grayData,W,H);
  document.getElementById('infoBlocks').innerHTML=`Image padded (if needed) and divided into <strong>${bW} × ${bH} = ${bW*bH}</strong> blocks of 8×8 pixels.<br>Each block is processed independently through the pipeline.`;
  document.getElementById('sampleBlock').innerHTML=matrixHTML('Sample Block [0,0] — Raw Pixel Values',blocks[0]);

  // Stage 4: DCT
  dctBlocks=blocks.map(b=>dct(b));
  drawDCTVis(document.getElementById('canvasDCT'),dctBlocks,bW,bH);
  document.getElementById('infoDCT').innerHTML=`<strong>2D DCT</strong> applied to each block (shifted by −128). Top-left = DC (average), rest = AC (frequency components).<br><strong>Formula:</strong> <code>F(u,v) = ¼·C(u)·C(v)·Σ(x,y) f(x,y)·cos(…)·cos(…)</code><br>The visualization maps coefficient magnitudes to brightness.`;
  document.getElementById('sampleDCT').innerHTML=matrixHTML('DCT of Block [0,0]',dctBlocks[0]);

  // Stage 5: Quantization
  quantBlocks=dctBlocks.map(b=>quantize(b,qm));
  let qVis=quantBlocks.map(b=>b.flat());
  drawDCTVis(document.getElementById('canvasQuant'),quantBlocks,bW,bH);
  let totalCoeffs=quantBlocks.reduce((s,b)=>s+b.flat().filter(v=>v===0).length,0);
  let totalAll=quantBlocks.length*64;
  document.getElementById('infoQuant').innerHTML=`Each DCT coefficient divided by corresponding value in the <strong>quantization matrix</strong> (quality=${quality}).<br><strong>Zeros introduced:</strong> ${totalCoeffs}/${totalAll} coefficients (${(100*totalCoeffs/totalAll).toFixed(1)}%) — this is where lossy compression happens!`;
  document.getElementById('quantMatrix').innerHTML=matrixHTML('Quantization Matrix (Q='+quality+')',qm);
  document.getElementById('sampleQuant').innerHTML=matrixHTML('Quantized Block [0,0]',quantBlocks[0]);

  // Stage 6: Zigzag
  zigzagArrs=quantBlocks.map(b=>zigzag(b));
  let zzCanvas=document.getElementById('canvasZigzag');
  zzCanvas.width=240;zzCanvas.height=240;
  let zzCtx=zzCanvas.getContext('2d');
  zzCtx.fillStyle='#f0eeea';zzCtx.fillRect(0,0,240,240);
  for(let i=0;i<64;i++){
    let [r,c]=ZIGZAG[i];
    let x=c*30+15,y=r*30+15;
    zzCtx.fillStyle=i<10?'#3d5a80':i<30?'#457b5b':'#c47832';
    zzCtx.beginPath();zzCtx.arc(x,y,8,0,2*Math.PI);zzCtx.fill();
    zzCtx.fillStyle='#fff';zzCtx.font='bold 9px Inter';zzCtx.textAlign='center';zzCtx.textBaseline='middle';
    zzCtx.fillText(i,x,y);
    if(i>0){let [pr,pc]=ZIGZAG[i-1];zzCtx.strokeStyle='rgba(0,0,0,0.12)';zzCtx.lineWidth=1;
      zzCtx.beginPath();zzCtx.moveTo(pc*30+15,pr*30+15);zzCtx.lineTo(x,y);zzCtx.stroke();}
  }
  document.getElementById('infoZigzag').innerHTML=`Coefficients read in <strong>zigzag order</strong> (low→high frequency). This groups zeros together at the end of the sequence for efficient RLE.`;
  let zzHTML='<h4>Zigzag Sequence of Block [0,0]</h4><div class="sequence">';
  zigzagArrs[0].forEach(v=>{zzHTML+=`<span class="${v!==0?'nonzero':'zero-val'}">${v}</span> `;});
  document.getElementById('sampleZigzag').innerHTML=zzHTML+'</div>';

  // Stage 7: RLE
  rleArrs=zigzagArrs.map(z=>rle(z));
  let rleEx=rleArrs[0].map((s,i)=>i===0?`DC=${s.dc}`:`(${s[0]},${s[1]})`).join(', ');
  let totalRleSymbols=rleArrs.reduce((s,b)=>s+b.length,0);
  document.getElementById('infoRLE').innerHTML=`Each zigzag sequence encoded as <strong>(skip_zeros, value)</strong> pairs. A final <code>(0,0)</code> = End-Of-Block (EOB).<br><strong>Total RLE symbols across all blocks:</strong> ${totalRleSymbols} (down from ${totalAll} coefficients).`;
  document.getElementById('sampleRLE').innerHTML=`<h4>RLE of Block [0,0]</h4><div class="sequence"><span class="nonzero">${rleEx}</span></div>`;

  // Stage 8: Huffman
  huffResult=huffman(rleArrs);
  let sortedCodes=Object.entries(huffResult.codes).sort((a,b)=>a[1].length-b[1].length);
  let htHTML='<h4>Huffman Code Table (top 20 by frequency)</h4><table><tr><td><strong>Symbol</strong></td><td><strong>Code</strong></td><td><strong>Bits</strong></td></tr>';
  sortedCodes.slice(0,20).forEach(([s,c])=>{htHTML+=`<tr><td>${s}</td><td class="highlight">${c}</td><td>${c.length}</td></tr>`;});
  htHTML+='</table>';
  let origBits=totalAll*8, huffBits=huffResult.bits.length;
  document.getElementById('infoHuffman').innerHTML=`Huffman coding assigns <strong>shorter codes to frequent symbols</strong>.<br><strong>Encoded bitstream length:</strong> ${huffBits} bits (${Math.ceil(huffBits/8)} bytes)<br><strong>vs. original:</strong> ${origBits} bits — <strong>${(100*(1-huffBits/origBits)).toFixed(1)}% reduction</strong> from Huffman alone.`;
  document.getElementById('huffmanTable').innerHTML=htHTML;
  let bitsPreview=huffResult.bits.substring(0,200)+(huffResult.bits.length>200?'...':'');
  document.getElementById('sampleHuffman').innerHTML=`<h4>Encoded Bitstream (first 200 bits)</h4><div class="sequence"><span class="nonzero">${bitsPreview}</span></div>`;

  // === DECODING ===
  // Stage 9: Huffman Decode
  let decoded=huffDecode(huffResult.bits,huffResult.root,rleArrs);
  document.getElementById('infoHuffDec').innerHTML=`Bitstream traversed through Huffman tree to recover <strong>${decoded.length} symbols</strong>.<br>All symbols perfectly recovered (lossless step). Sample: <code>${decoded.slice(0,8).join(' | ')}</code>...`;

  // Stage 10: RLE Decode
  let rleDecoded=rleDecode(decoded);
  document.getElementById('infoRLEDec').innerHTML=`RLE symbols expanded back to <strong>${rleDecoded.length} blocks</strong> of 64 coefficients each.<br>Zeros reinserted based on skip counts, EOB fills remaining positions with zeros.`;
  let rleDecBlock=rleDecoded[0];
  let rleDecMat=[];for(let i=0;i<8;i++)rleDecMat.push(rleDecBlock.slice(i*8,(i+1)*8));
  document.getElementById('sampleRLEDec').innerHTML=matrixHTML('Decoded Zigzag of Block [0,0] (1D→reshaped to 8×8 for display)',rleDecMat);

  // Stage 11: Inverse Quantization
  let invQuantBlocks=rleDecoded.map(arr=>{
    let m=unzigzag(arr);
    return invQuantize(m,qm);
  });
  drawDCTVis(document.getElementById('canvasInvQuant'),invQuantBlocks,bW,bH);
  document.getElementById('infoInvQuant').innerHTML=`Quantized coefficients <strong>multiplied</strong> back by the quantization matrix.<br><code>F'(u,v) = Q(u,v) × Qmatrix(u,v)</code><br>Note: Original precision is <strong>permanently lost</strong> — this is why JPEG is lossy.`;
  document.getElementById('sampleInvQuant').innerHTML=matrixHTML('Inverse Quantized Block [0,0]',invQuantBlocks[0]);

  // Stage 12: IDCT
  let idctBlocks=invQuantBlocks.map(b=>idct(b));
  let reconGray=new Uint8Array(W*H);
  idctBlocks.forEach((bl,idx)=>{
    let bx=idx%bW,by=Math.floor(idx/bW);
    for(let r=0;r<8;r++) for(let c=0;c<8;c++){
      let px=bx*8+c,py=by*8+r;
      if(px<W&&py<H) reconGray[py*W+px]=bl[r][c];
    }
  });
  drawGray(document.getElementById('canvasIDCT'),reconGray,W,H);
  document.getElementById('infoIDCT').innerHTML=`<strong>Inverse DCT</strong> converts frequency coefficients back to pixel values (+128 shift).<br><code>f(x,y) = ¼·Σ(u,v) C(u)·C(v)·F(u,v)·cos(…)·cos(…) + 128</code><br>Values clamped to [0, 255].`;
  document.getElementById('sampleIDCT').innerHTML=matrixHTML('Reconstructed Block [0,0] — Pixel Values',idctBlocks[0]);

  // Stage 13: Comparison
  drawGray(document.getElementById('canvasCompareOrig'),grayData,W,H);
  drawGray(document.getElementById('canvasReconstructed'),reconGray,W,H);
  let mse=0;for(let i=0;i<W*H;i++)mse+=(grayData[i]-reconGray[i])**2;mse/=(W*H);
  let psnr=mse>0?(10*Math.log10(255*255/mse)):Infinity;
  document.getElementById('infoReconstructed').innerHTML=`<strong>MSE:</strong> ${mse.toFixed(2)} | <strong>PSNR:</strong> ${psnr.toFixed(2)} dB<br>Higher PSNR = better quality. Typical JPEG: 30–50 dB.`;

  // Stage 14: Stats
  let origSize=W*H; // grayscale bytes
  let compSize=Math.ceil(huffBits/8);
  let ratio=origSize/compSize;
  let savings=(1-compSize/origSize)*100;
  document.getElementById('statsGrid').innerHTML=`
    <div class="stat-card"><div class="stat-label">Original Size</div><div class="stat-value">${origSize}</div><div class="stat-unit">bytes (grayscale)</div></div>
    <div class="stat-card"><div class="stat-label">Compressed Size</div><div class="stat-value">${compSize}</div><div class="stat-unit">bytes</div></div>
    <div class="stat-card"><div class="stat-label">Compression Ratio</div><div class="stat-value">${ratio.toFixed(2)}:1</div><div class="stat-unit"></div></div>
    <div class="stat-card"><div class="stat-label">Space Savings</div><div class="stat-value">${savings.toFixed(1)}%</div><div class="stat-unit"></div></div>
    <div class="stat-card"><div class="stat-label">PSNR</div><div class="stat-value">${psnr.toFixed(1)}</div><div class="stat-unit">dB</div></div>
    <div class="stat-card"><div class="stat-label">MSE</div><div class="stat-value">${mse.toFixed(2)}</div><div class="stat-unit"></div></div>`;
  document.getElementById('infoStats').innerHTML=`
    <strong>Compression Ratio = Original Size / Compressed Size = ${origSize} / ${compSize} = ${ratio.toFixed(2)}:1</strong><br>
    <strong>Space Savings = (1 − Compressed/Original) × 100 = ${savings.toFixed(1)}%</strong><br><br>
    <strong>Breakdown:</strong><br>
    • Original uncompressed: ${origSize} bytes (${W}×${H} grayscale)<br>
    • After quantization: ${totalAll-totalCoeffs} non-zero coefficients out of ${totalAll} (${(100*(totalAll-totalCoeffs)/totalAll).toFixed(1)}% non-zero)<br>
    • After RLE: ${totalRleSymbols} symbols<br>
    • After Huffman: ${huffBits} bits = ${compSize} bytes<br>
    • Quality factor: ${quality}`;

  document.getElementById('pipelineContainer').style.display='block';
  document.getElementById('downloadAllBtn').style.display='inline-flex';
  document.getElementById('uploadSection').scrollIntoView({behavior:'smooth'});
  setTimeout(()=>document.getElementById('stage1').scrollIntoView({behavior:'smooth'}),300);
}

// === Download individual canvas as PNG ===
function downloadCanvas(canvasId, filename) {
  let c = document.getElementById(canvasId);
  if (!c) return;
  let link = document.createElement('a');
  link.download = filename;
  link.href = c.toDataURL('image/png');
  link.click();
}

// === Capture a DOM element as image and download ===
function downloadElement(elId, filename) {
  let el = document.getElementById(elId);
  if (!el) return Promise.resolve();
  return import('https://cdnjs.cloudflare.com/ajax/libs/html2canvas/1.4.1/html2canvas.esm.js')
    .catch(() => {
      // fallback: load via script tag
      return new Promise(resolve => {
        if (window.html2canvas) return resolve();
        let s = document.createElement('script');
        s.src = 'https://cdnjs.cloudflare.com/ajax/libs/html2canvas/1.4.1/html2canvas.min.js';
        s.onload = resolve;
        document.head.appendChild(s);
      });
    })
    .then(() => html2canvas(el, { backgroundColor: '#faf9f7', scale: 2 }))
    .then(canvas => {
      let link = document.createElement('a');
      link.download = filename;
      link.href = canvas.toDataURL('image/png');
      link.click();
    });
}

// === Download ALL stage images ===
async function downloadAllImages() {
  let btn = document.getElementById('downloadAllBtn');
  btn.textContent = '⏳ Downloading...';
  btn.disabled = true;

  // Load html2canvas
  if (!window.html2canvas) {
    await new Promise(resolve => {
      let s = document.createElement('script');
      s.src = 'https://cdnjs.cloudflare.com/ajax/libs/html2canvas/1.4.1/html2canvas.min.js';
      s.onload = resolve;
      document.head.appendChild(s);
    });
  }

  const delay = ms => new Promise(r => setTimeout(r, ms));

  // Helper: download a canvas element
  function dlCanvas(id, name) {
    let c = document.getElementById(id);
    if (!c) return;
    let a = document.createElement('a'); a.download = name; a.href = c.toDataURL('image/png'); a.click();
  }

  // Helper: download a DOM element as rendered image
  async function dlElement(id, name) {
    let el = document.getElementById(id);
    if (!el) return;
    let canvas = await html2canvas(el, { backgroundColor: '#faf9f7', scale: 2, useCORS: true });
    let a = document.createElement('a'); a.download = name; a.href = canvas.toDataURL('image/png'); a.click();
  }

  // Helper: download a stage-body section
  async function dlStageBody(stageId, name) {
    let stage = document.getElementById(stageId);
    if (!stage) return;
    let body = stage.querySelector('.stage-body');
    if (!body) return;
    let canvas = await html2canvas(body, { backgroundColor: '#faf9f7', scale: 2, useCORS: true });
    let a = document.createElement('a'); a.download = name; a.href = canvas.toDataURL('image/png'); a.click();
  }

  // Download each stage
  dlCanvas('canvasOriginal', '01_input_image.png'); await delay(500);
  dlCanvas('canvasGray', '02_grayscale.png'); await delay(500);
  dlCanvas('canvasBlocks', '03_blocks_grid.png'); await delay(500);
  await dlElement('sampleBlock', '03b_sample_block.png'); await delay(500);
  dlCanvas('canvasDCT', '04_dct_visualization.png'); await delay(500);
  await dlElement('sampleDCT', '04b_dct_matrix.png'); await delay(500);
  dlCanvas('canvasQuant', '05_quantized_visualization.png'); await delay(500);
  await dlElement('quantMatrix', '05b_quantization_matrix.png'); await delay(500);
  await dlElement('sampleQuant', '05c_quantized_block.png'); await delay(500);
  dlCanvas('canvasZigzag', '06_zigzag_diagram.png'); await delay(500);
  await dlElement('sampleZigzag', '06b_zigzag_sequence.png'); await delay(500);
  await dlElement('sampleRLE', '07_rle_output.png'); await delay(500);
  await dlElement('huffmanTable', '08_huffman_table.png'); await delay(500);
  await dlElement('sampleHuffman', '08b_huffman_bitstream.png'); await delay(500);
  dlCanvas('canvasInvQuant', '10_inverse_quantized.png'); await delay(500);
  await dlElement('sampleInvQuant', '10b_inv_quant_matrix.png'); await delay(500);
  dlCanvas('canvasIDCT', '11_idct_reconstructed.png'); await delay(500);
  await dlElement('sampleIDCT', '11b_idct_matrix.png'); await delay(500);
  dlCanvas('canvasCompareOrig', '12a_original_grayscale.png'); await delay(500);
  dlCanvas('canvasReconstructed', '12b_reconstructed.png'); await delay(500);
  await dlElement('statsGrid', '13_compression_stats.png'); await delay(500);

  btn.textContent = '✅ All Downloaded!';
  btn.disabled = false;
  setTimeout(() => { btn.textContent = '📥 Download All Stage Images'; }, 3000);
}

// Event listeners
document.getElementById('fileInput').addEventListener('change',function(e){
  let file=e.target.files[0]; if(!file)return;
  let reader=new FileReader();
  reader.onload=function(ev){
    let img=new Image(); img.id='srcImg';
    img.onload=function(){ document.body.appendChild(img); img.style.display='none'; processImage(); };
    img.src=ev.target.result;
  };
  reader.readAsDataURL(file);
});

document.getElementById('qualitySlider').addEventListener('input',function(){
  document.getElementById('qualityVal').textContent=this.value;
});
document.getElementById('qualitySlider').addEventListener('change',function(){
  if(document.getElementById('srcImg')) processImage();
});

let ub=document.getElementById('uploadBox');
ub.addEventListener('dragover',e=>{e.preventDefault();ub.classList.add('dragover');});
ub.addEventListener('dragleave',()=>ub.classList.remove('dragover'));
ub.addEventListener('drop',e=>{e.preventDefault();ub.classList.remove('dragover');
  if(e.dataTransfer.files.length){document.getElementById('fileInput').files=e.dataTransfer.files;document.getElementById('fileInput').dispatchEvent(new Event('change'));}
});
