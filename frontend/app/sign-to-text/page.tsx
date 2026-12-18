"use client";
import {useEffect,useRef,useState} from 'react';
import Shell from '@/components/Shell';
import {api,token,request,guestHistory} from '@/components/api';

type Result={id:string,text:string,status:string,confidence:number|null,inference_time_ms:number,accepted?:boolean}
const messages:Record<string,string>={recognized:'Recognized',unknown:'Unknown sign',insufficient_observation:'Keep both shoulders and hands visible',confirming:'Confirming sign…'}
export default function SignToText(){
 const video=useRef<HTMLVideoElement>(null),input=useRef<HTMLInputElement>(null)
 const camera=useRef<MediaStream|null>(null),socket=useRef<WebSocket|null>(null)
 const timer=useRef(0),generation=useRef(0),abort=useRef<AbortController|null>(null)
 const clearing=useRef(false),last=useRef(''),recorder=useRef<MediaRecorder|null>(null)
 const [live,setLive]=useState(false),[active,setActive]=useState(false),[busy,setBusy]=useState(false)
 const [file,setFile]=useState<File|null>(null),[url,setUrl]=useState('')
 const [output,setOutput]=useState<Result|null>(null),[words,setWords]=useState<string[]>([])
 const [error,setError]=useState(''),[note,setNote]=useState(''),[recording,setRecording]=useState(false)
 const [labels,setLabels]=useState<string[]>([])
 const text=words.map(w=>w.endsWith('?')?w:w+'.').join(' ')
 function release(){
  generation.current++;abort.current?.abort();clearInterval(timer.current)
  socket.current?.close();socket.current=null
  if(recorder.current?.state==='recording')recorder.current.stop()
  camera.current?.getTracks().forEach(track=>track.stop());camera.current=null
  if(video.current)video.current.srcObject=null
 }
 useEffect(()=>{
  request('/vocabulary').then(v=>setLabels(v.labels)).catch(()=>setError('Recognition service unavailable.'))
  const leave=()=>release()
  window.addEventListener('pagehide',leave)
  return ()=>{window.removeEventListener('pagehide',leave);release()}
 },[])
 useEffect(()=>()=>{if(url)URL.revokeObjectURL(url)},[url])
 function stop(){release();setActive(false);setBusy(false);setRecording(false);setNote('Camera stopped')}
 function clear(){
  if(!active){abort.current?.abort();generation.current++;setBusy(false)}
  if(socket.current?.readyState===1){clearing.current=true;socket.current.send('clear')}
  setOutput(null);setWords([]);setNote('');setError('');last.current=''
 }
 function select(f:File|null){setFile(f);setUrl(f?URL.createObjectURL(f):'');setOutput(null);setNote('');setError('')}
 function show(r:Result){
  setOutput(r);setNote(messages[r.status]||r.status)
  if(r.text&&r.accepted!==false&&r.text!==last.current){
   last.current=r.text;setWords(old=>[...old,r.text]);guestHistory(r.id,r.text)
  }
 }
 async function upload(){
  if(!file||busy)return
  if(file.size>104857600){setError('Choose a file up to 100 MiB.');return}
  const id=++generation.current;abort.current=new AbortController()
  setBusy(true);setOutput(null);setError('');setNote('Processing video…')
  try{
   const r=await request('/translations/sign-to-text',{method:'POST',body:file,signal:abort.current.signal,headers:{'Content-Type':file.type||'application/octet-stream'}})
   if(id===generation.current)show(r)
  }catch(e){if(id===generation.current){setNote('');setError(e instanceof Error?e.message:'Upload failed')}}
  finally{if(id===generation.current)setBusy(false)}
 }
 async function start(){
  const id=++generation.current
  setError('');setNote('Requesting camera access…');setActive(true);clearing.current=false;setOutput(null)
  try{
   const stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:'user',width:{ideal:1280}},audio:false})
   if(id!==generation.current){stream.getTracks().forEach(t=>t.stop());return}
   camera.current=stream
   stream.getVideoTracks()[0].onended=()=>{if(id===generation.current){stop();setError('Camera disconnected.')}}
   const v=video.current!;v.srcObject=stream;await v.play()
   if(id!==generation.current)return
   const ws=new WebSocket(api.replace(/^http/, 'ws')+'/ws/sign-recognition');socket.current=ws
   const c=document.createElement('canvas');c.width=480;c.height=Math.min(1280,Math.round(480*v.videoHeight/v.videoWidth))
   const ctx=c.getContext('2d')!
   let credit=0,encoding=false
   ws.onopen=()=>ws.send(JSON.stringify({type:'start',token:token()}))
   ws.onmessage=e=>{
    if(id!==generation.current)return
    const r=JSON.parse(e.data)
    if(r.type==='ready'||r.type==='cleared'){clearing.current=false;credit=24;setNote('Sign once, then pause.');return}
    if(!clearing.current){credit=5;show(r)}
   }
   ws.onclose=()=>{if(id===generation.current){stop();setError('Recognition connection closed. Restart the camera or sign in again.')}}
   timer.current=window.setInterval(()=>{
    if(clearing.current||credit<1||ws.readyState!==1||v.readyState<2||encoding)return
    encoding=true;ctx.drawImage(v,0,0,c.width,c.height)
    c.toBlob(blob=>{encoding=false;if(blob&&!clearing.current&&id===generation.current&&ws.readyState===1){credit--;ws.send(blob)}},'image/jpeg',.85)
   },105)
  }catch{if(id===generation.current){stop();setError('Camera unavailable. Check browser permissions and device access.')}}
 }
 function capture(){
  if(recording){recorder.current?.stop();return}
  if(!camera.current||typeof MediaRecorder==='undefined'){setError('Recording is unavailable in this browser.');return}
  const id=generation.current,rec=new MediaRecorder(camera.current),chunks:Blob[]=[]
  recorder.current=rec;rec.ondataavailable=e=>chunks.push(e.data)
  rec.onstop=()=>{if(id!==generation.current)return;stop();setLive(false);select(new File(chunks,'capture.webm',{type:rec.mimeType.split(';')[0]}))}
  rec.start();setRecording(true);setTimeout(()=>{if(rec.state==='recording')rec.stop()},15000)
 }
 const score=output?.confidence==null?null:output.confidence*100
 return <Shell title="Sign to Text"><div className="page">
 <div className="eyebrow">Recognition</div><h1 className="page-title">Sign to Text / Speech</h1>
 <p className="page-subtitle">Use one complete Indian Sign Language sign at a time. Keep your hands and shoulders in view.</p>
 <div style={{display:'flex',gap:10,marginTop:20}}>{[false,true].map(mode=><button key={String(mode)} className={'btn '+(mode===live?'btn-primary':'btn-secondary')} aria-pressed={mode===live} onClick={()=>{if(mode!==live){stop();setLive(mode);setOutput(null);setNote('');setError('')}}}>{mode?'Live camera':'Recorded video'}</button>)}</div>
 <div className="grid grid-2" style={{marginTop:22}}><div style={{minWidth:0}}>
 <div className="camera-box" style={{paddingBottom:76}}>
 {live?<video ref={video} autoPlay muted playsInline style={{width:'100%',maxHeight:370,display:active?'block':'none'}}/>:url?<video key={url} src={url} playsInline controls style={{width:'100%',maxHeight:370}} onError={()=>setNote('Browser preview unavailable. You can still try recognition.')}/>:null}
 {(live?!active:!url)&&<div className="camera-placeholder"><div className="camera-symbol">◉</div><strong>{live?'Camera preview':'Recorded video preview'}</strong><p>{live?'Camera is off':'Select a short video up to 100 MiB'}</p></div>}
 <div className="camera-controls">{live?<><button className="btn btn-primary" onClick={active?stop:start}>{active?'Stop Camera':'Start Camera'}</button>{active&&<button className="btn btn-secondary" onClick={capture}>{recording?'Finish clip':'Record clip'}</button>}</>:<>
 <input hidden ref={input} type="file" accept="video/*,.mov,.mkv" onChange={e=>select(e.target.files?.[0]||null)}/>
 <button className="btn btn-secondary" disabled={busy} onClick={()=>input.current?.click()}>Choose video</button>
 <button className="btn btn-primary" disabled={!file||busy} onClick={upload}>{busy?'Processing…':'Recognize'}</button></>}</div></div>
 {file&&!live&&<p className="muted" style={{overflowWrap:'anywhere'}}>{file.name} {file.name==='capture.webm'&&<a download={file.name} href={url}>Download recording</a>}</p>}
 {error&&<p role="alert" style={{color:'#b42318'}}>{error}</p>}
 </div><div className="card result-panel" aria-live="polite">
 <span className="status"><span className="dot"/>{note||'Ready'}</span>
 <div className="muted" style={{marginTop:26}}>Recognized sign</div>
 <div className="result-word">{output?.text||'—'}</div>
 <div className="muted" data-testid="confidence">{score===null?'Confidence unavailable':score.toFixed(1)+'% confidence'}{output&&' · '+Math.round(output.inference_time_ms)+' ms'}</div>
 <div className="confidence"><div style={{width:(score||0)+'%'}}/></div>
 <strong>Text history</strong><p data-testid="history" style={{lineHeight:1.6,overflowWrap:'anywhere'}}>{text||'—'}</p>
 <div style={{display:'flex',gap:10,flexWrap:'wrap'}}>
 <button className="btn btn-primary" disabled={!text} onClick={async()=>{try{await navigator.clipboard.writeText(text);setNote('Copied')}catch{setError('Select the text to copy it manually.')}}}>Copy text</button>
 <button className="btn btn-secondary" onClick={clear}>Clear text</button>
 <button className="btn btn-secondary" disabled={!text} onClick={()=>{const utterance=new SpeechSynthesisUtterance(text);utterance.rate=Number(JSON.parse(localStorage.getItem('signbridge-settings')||'{}').speechSpeed||1);speechSynthesis.speak(utterance)}}>Replay speech</button></div>
 <details style={{marginTop:25}}><summary>{labels.length} supported signs</summary><p style={{lineHeight:1.7}}>{labels.join(' · ')}</p></details>
 <p className="muted" style={{fontSize:12,marginTop:20}}>Hi and Hello share one sign. Unknown gestures can be misclassified. Camera footage stays in memory unless you download a clip.</p>
 </div></div></div></Shell>
}
