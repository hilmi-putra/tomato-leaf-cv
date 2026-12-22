'use client'

import {useEffect, useRef, useState} from 'react'
import {Art} from './art'

const tabs = ['Overview','Single image','Batch analysis','Experiments']
const descriptions = [
  '',
  'Check one leaf and see which areas influenced the prediction with a Grad-CAM heatmap.',
  'Compare predictions for up to 20 leaf photos and download the results as a CSV file.'
]
const percent = n => (n*100).toFixed(1)+'%'
const label = key => key.split('___').pop().replaceAll('_',' ')

function download(rows) {
  const data = [['File','Prediction','Confidence','Margin','Status','Notes'], ...rows.map(r=>{
    if(r.error) return [r.name,'','','','Error',r.error]
    const [key,value] = Object.entries(r.scores)[0]
    return [r.name,label(key),value,r.margin,r.uncertain?'Uncertain':'OK',r.notes.join(' ')]
  })]
  const csv = data.map(row=>row.map(cell=>{
    const value = String(cell).replaceAll('"','""')
    return '"' + (/^\s*[=+@-]/.test(value)?"'":"") + value + '"'
  }).join(',')).join('\r\n')
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob([csv],{type:'text/csv'}))
  a.download = 'leafcheck.csv'
  a.click()
  setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}

function Result({row}) {
  if(row.error) return <article>{row.name} — {row.error}</article>
  const scores = Object.entries(row.scores)
  const q = row.quality
  return <article className="result">
    <div><small>{row.name}</small>
      <h2>{label(scores[0][0])} · {percent(scores[0][1])}</h2>
      {row.uncertain && <strong>Uncertain prediction. Please verify manually.</strong>}
      {row.notes.map(note=><p key={note}>{note}</p>)}
      <p>{q.width} × {q.height} px · Sharpness {q.blur_score.toFixed(1)} · Green {percent(q.green_ratio)} · Top two gap {percent(row.margin)}</p>
      <details><summary>All predictions</summary>{scores.map(([key,n])=>
        <p key={key}>{label(key)} · {percent(n)}</p>)}</details>
    </div>
    {row.overlay && <figure><img alt="Grad-CAM heatmap" src={'data:image/jpeg;base64,'+row.overlay}/><figcaption>Warmer colors indicate greater influence on the prediction.</figcaption></figure>}
  </article>
}

function Preview({file}) {
  const [src,setSrc] = useState(null)
  useEffect(()=>{
    const url = URL.createObjectURL(file)
    setSrc(url)
    return ()=>URL.revokeObjectURL(url)
  },[file])
  return src && <img className="preview" src={src} alt={file.name}/>
}

const modelNames = {
  effnetb0_exp1: 'EfficientNet-B0 ? Baseline',
  effnetb0_tuned: 'EfficientNet-B0 ? Tuned',
  resnet50_exp1: 'ResNet-50 ? Baseline',
}

function ModelPicker({models, onChange}) {
  return <label className="model-picker">
    Model
    <span className="model-control">
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <path d="m12 3 10 5-10 5L2 8zM2 12l10 5 10-5M2 16l10 5 10-5"/>
      </svg>
      <select name="model" onChange={onChange}>
        {models.map(model => <option key={model} value={model}>
          {modelNames[model] ?? model}
        </option>)}
      </select>
      <svg viewBox="0 0 24 24" aria-hidden="true"><path d="m6 9 6 6 6-6"/></svg>
    </span>
  </label>
}

function Upload({models,batch}) {
  const [files,setFiles] = useState([])
  const [busy,setBusy] = useState(false)
  const [error,setError] = useState('')
  const [rows,setRows] = useState([])
  async function analyze(event) {
    event.preventDefault()
    const form = new FormData(event.currentTarget)
    setBusy(true)
    setRows([])
    setError('')
    try {
      const response = await fetch('/api/analyze',{method:'POST',body:form})
      const data = await response.json()
      if(!response.ok) setError(data.error)
      else setRows(data.map((row,i)=>({...row,name:files[i].name})))
    } catch {setError('Could not reach the analysis service. Please try again.')}
    finally {setBusy(false)}
  }
  return <section>
    <h2>{batch?'Batch analysis':'Single image'}</h2>
    <p>{descriptions[batch?2:1]}</p>
    {!models.length && <aside>Model unavailable. Add a trained best_model.pt under outputs/ and refresh this page.</aside>}
    <form onSubmit={analyze}>
      <fieldset disabled={busy}>
        {!!models.length && <ModelPicker models={models} onChange={()=>{setRows([]); setError('')}}/>}
        <label className="drop">
          <input name="images" type="file" required multiple={batch} accept=".jpg,.jpeg,.png,.webp,.bmp" onChange={e=>{
            setFiles(Array.from(e.target.files));setRows([]);setError('')
          }}/>
          {files.length === 1 && <Preview file={files[0]}/>}
          <b>{files.length?files.map(f=>f.name).join(', '):'Drop '+(batch?'images':'an image')+' here or browse'}</b>
          <small>JPEG, PNG, WebP or BMP · 64 px minimum per side · 30 MB total</small>
        </label>
        <button className="pill" disabled={!models.length||!files.length}>{busy?'Analyzing…':'Analyze '+(batch?'images':'image')+' ↗'}</button>
      </fieldset>
    </form>
    <div aria-live="polite">{error && <aside>{error}</aside>}
    {!!rows.length && <><h2>Results</h2><button className="pill" onClick={()=>download(rows)}>Download CSV ↓</button></>}
    {rows.map((row,i)=><Result key={i} row={row}/>)}</div>
  </section>
}

export default function Dashboard({models,runs}) {
  const [tab,setTab] = useState(0)
  const guide = useRef(null)
  return <main>
    <header><button className="logo" onClick={()=>setTab(0)}><img src="/icon.svg" alt="" width="24" height="24"/> leafcheck</button>
      <button onClick={()=>guide.current.showModal()}>Photo guide</button>
      <button className="pill" onClick={()=>setTab(1)}>Analyze ↗</button></header>
    <div className="hero">
      <Art kind={0}/>
      <h1>Tomato leaves<br/><span>Disease detection</span></h1>
      <p>Upload a tomato leaf photo to check for signs of disease and see how the model reached its prediction.</p>
    </div>
    <nav>{tabs.map((t,i)=><button key={t} aria-current={tab===i?'page':undefined} onClick={()=>setTab(i)}>{t}</button>)}</nav>
    {tab===0 ? <div className="cards">{[1,2].map(i=>
      <button className="card" key={i} onClick={()=>setTab(i)}>
        <div className="art"><Art kind={i}/><span>{i===1?'Grad-CAM':'CSV export'}</span><span>{i===1?'1 photo':'Up to 20 photos'}</span></div>
        <div className="copy"><h2>{tabs[i]} <span>↗</span></h2><p>{descriptions[i]}</p></div>
      </button>)}</div> : tab===3 ? <section><h2>Experiments</h2>
        {!runs.length && <p>No evaluation results yet. Run the test evaluation to generate metrics.json under outputs/.</p>}
        {runs.map(r=><article key={r.name}><small>{r.name}</small><h2>{r.model_name}</h2>
          <p>Accuracy {percent(r.accuracy)} · Macro F1 {percent(r.macro_f1)} · {r.num_test_samples} test images</p>
          {r.csv && <a href={`/api/report?type=csv&run=${encodeURIComponent(r.name)}`}>Download test predictions</a>}
          {r.matrix && <details><summary>Confusion matrix</summary><img alt="Confusion matrix" src={`/api/report?run=${encodeURIComponent(r.name)}`}/></details>}
        </article>)}
      </section> : <Upload key={tab} models={models} batch={tab===2}/>}
    <dialog ref={guide}><h2>Photo guide</h2><p>Use one tomato leaf per photo. Place it on a plain background in even daylight.</p>
      <p>Include the whole leaf, keep the camera steady and check that spots and veins are in focus.</p>
      <p>This model was trained for tomato leaves. Unrelated photos may still produce confident predictions.</p>
      <button className="pill" onClick={()=>guide.current.close()}>Got it</button></dialog>
  </main>
}
