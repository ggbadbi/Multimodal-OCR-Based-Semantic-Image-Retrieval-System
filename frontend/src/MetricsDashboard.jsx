/**
 * MetricsDashboard.jsx — MOSIS Accuracy & Performance Metrics
 * Place in: frontend/src/MetricsDashboard.jsx
 * Import in App.jsx and add a "📊 Metrics" button to show/hide it.
 */
import { useState, useEffect, useCallback } from "react";

const API = "http://localhost:5000";
const T = {
  bg:"#090c10",bg2:"#0d1117",bg3:"#131920",card:"#111720",
  border:"#1c2330",accent:"#3b82f6",green:"#22c55e",amber:"#f59e0b",
  red:"#ef4444",purple:"#a855f7",teal:"#14b8a6",text:"#dde4f0",
  sub:"#8895a7",muted:"#404d5e",mono:"'Space Mono',monospace",sans:"'Syne',sans-serif",
};
const CLASSES = ["single_word","short_phrase","paragraph","prescription","mixed"];
const LABELS  = {single_word:"Single Word",short_phrase:"Short Phrase",paragraph:"Paragraph",prescription:"Prescription",mixed:"Math/Mixed"};
const COLORS  = {single_word:T.accent,short_phrase:T.amber,paragraph:T.teal,prescription:T.purple,mixed:"#f97316"};
const ICONS   = {single_word:"🔤",short_phrase:"💬",paragraph:"📄",prescription:"💊",mixed:"📐"};

const Gauge = ({value,label,color,size=120})=>{
  const r=46,circ=2*Math.PI*r,dash=(value/100)*circ;
  return(
    <div style={{display:"flex",flexDirection:"column",alignItems:"center",gap:4}}>
      <svg width={size} height={size} viewBox="0 0 100 100">
        <circle cx="50" cy="50" r={r} fill="none" stroke={T.border} strokeWidth="8"/>
        <circle cx="50" cy="50" r={r} fill="none" stroke={color} strokeWidth="8"
                strokeDasharray={`${dash} ${circ}`} strokeDashoffset={circ/4}
                strokeLinecap="round" style={{transition:"stroke-dasharray 0.8s ease"}}/>
        <text x="50" y="46" textAnchor="middle" fontSize="20" fontWeight="800" fill={color} fontFamily={T.sans}>{value}%</text>
        <text x="50" y="62" textAnchor="middle" fontSize="9" fill={T.sub} fontFamily={T.mono}>{label}</text>
      </svg>
    </div>
  );
};

const ConfusionMatrix = ({cm})=>{
  const maxVal=Math.max(1,...CLASSES.flatMap(a=>CLASSES.map(p=>cm?.[a]?.[p]||0)));
  return(
    <div style={{overflowX:"auto"}}>
      <div style={{fontSize:9,fontFamily:T.mono,color:T.muted,marginBottom:8,textAlign:"center"}}>
        Rows = Actual · Columns = Predicted
      </div>
      <table style={{borderCollapse:"collapse",margin:"0 auto"}}>
        <thead>
          <tr>
            <th style={{width:80,fontSize:9,fontFamily:T.mono,color:T.muted,textAlign:"right",paddingRight:6,fontWeight:400}}>actual↓ pred→</th>
            {CLASSES.map(p=>(
              <th key={p} style={{width:54,fontSize:9,fontFamily:T.mono,color:COLORS[p],textAlign:"center",padding:"0 2px 6px",fontWeight:700}}>
                {ICONS[p]}<br/>{LABELS[p].split(" ")[0]}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {CLASSES.map(actual=>(
            <tr key={actual}>
              <td style={{fontSize:9,fontFamily:T.mono,color:COLORS[actual],textAlign:"right",paddingRight:6,fontWeight:700,paddingBottom:2}}>
                {ICONS[actual]} {LABELS[actual].split(" ")[0]}
              </td>
              {CLASSES.map(pred=>{
                const val=cm?.[actual]?.[pred]||0;
                const heat=val/maxVal;
                const isDiag=actual===pred;
                const bg=isDiag?`rgba(34,197,94,${0.1+heat*0.6})`:val>0?`rgba(239,68,68,${0.08+heat*0.5})`:T.bg3;
                const col=isDiag?T.green:val>0?T.red:T.muted;
                return(
                  <td key={pred} style={{width:54,height:54,textAlign:"center",background:bg,
                    border:`1px solid ${T.border}`,fontSize:val>99?10:14,fontWeight:700,
                    fontFamily:T.mono,color:val===0?T.muted:col,borderRadius:3,transition:"background 0.3s"}}>
                    {val||"·"}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
};

const MetricBar=({label,value,color})=>(
  <div style={{marginBottom:6}}>
    <div style={{display:"flex",justifyContent:"space-between",marginBottom:3}}>
      <span style={{fontSize:10,fontFamily:T.mono,color:T.sub}}>{label}</span>
      <span style={{fontSize:10,fontFamily:T.mono,color,fontWeight:700}}>{value}%</span>
    </div>
    <div style={{height:5,background:T.border,borderRadius:3,overflow:"hidden"}}>
      <div style={{height:"100%",borderRadius:3,background:color,width:`${Math.min(value,100)}%`,transition:"width 0.6s ease"}}/>
    </div>
  </div>
);

const LogForm=({onLogged})=>{
  const[predicted,setPredicted]=useState("paragraph");
  const[actual,setActual]=useState("paragraph");
  const[note,setNote]=useState("");
  const[loading,setLoading]=useState(false);
  const submit=async()=>{
    setLoading(true);
    try{
      await fetch(`${API}/api/metrics`,{method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({predicted,actual,correct:predicted===actual,note,timestamp:new Date().toISOString()})});
      onLogged();setNote("");
    }finally{setLoading(false);}
  };
  const Sel=({val,onChange})=>(
    <select value={val} onChange={e=>onChange(e.target.value)} style={{background:T.bg3,border:`1px solid ${T.border}`,color:T.text,fontFamily:T.mono,fontSize:11,borderRadius:5,padding:"5px 8px",cursor:"pointer",flex:1}}>
      {CLASSES.map(c=><option key={c} value={c}>{ICONS[c]} {LABELS[c]}</option>)}
    </select>
  );
  return(
    <div style={{background:T.card,border:`1px solid ${T.border}`,borderRadius:10,padding:16}}>
      <div style={{fontSize:11,fontFamily:T.sans,fontWeight:700,color:T.text,marginBottom:12}}>📝 Log a Prediction</div>
      <div style={{display:"flex",gap:8,marginBottom:10,flexWrap:"wrap"}}>
        <div style={{flex:1,minWidth:150}}>
          <div style={{fontSize:9,fontFamily:T.mono,color:T.muted,marginBottom:4}}>PREDICTED (system output)</div>
          <Sel val={predicted} onChange={setPredicted}/>
        </div>
        <div style={{flex:1,minWidth:150}}>
          <div style={{fontSize:9,fontFamily:T.mono,color:T.muted,marginBottom:4}}>ACTUAL (ground truth)</div>
          <Sel val={actual} onChange={setActual}/>
        </div>
      </div>
      <input value={note} onChange={e=>setNote(e.target.value)} placeholder="Optional note (e.g. blurry image, brand name missed)"
             style={{width:"100%",background:T.bg3,border:`1px solid ${T.border}`,color:T.text,fontFamily:T.mono,fontSize:11,borderRadius:5,padding:"6px 10px",marginBottom:10,outline:"none"}}/>
      <div style={{display:"flex",alignItems:"center",gap:10}}>
        <button onClick={submit} disabled={loading} style={{
          background:predicted===actual?"linear-gradient(135deg,#16a34a,#15803d)":"linear-gradient(135deg,#dc2626,#b91c1c)",
          color:"#fff",border:"none",borderRadius:6,padding:"7px 18px",fontFamily:T.sans,fontSize:12,fontWeight:700,cursor:loading?"not-allowed":"pointer"}}>
          {loading?"Logging...":predicted===actual?"✓ Log Correct":"✗ Log Error"}
        </button>
        <span style={{fontSize:10,fontFamily:T.mono,color:predicted===actual?T.green:T.red}}>
          {predicted===actual?"Correct prediction":"Misclassification"}
        </span>
      </div>
    </div>
  );
};

const HistoryTable=({entries})=>{
  if(!entries?.length)return(
    <div style={{textAlign:"center",color:T.muted,fontFamily:T.mono,fontSize:12,padding:28}}>
      No predictions logged yet. Use the Log tab to start tracking accuracy.
    </div>
  );
  return(
    <div style={{overflowX:"auto"}}>
      <table style={{width:"100%",borderCollapse:"collapse",fontSize:11,fontFamily:T.mono}}>
        <thead>
          <tr>{["#","Predicted","Actual","Result","Note","Time"].map(h=>(
            <th key={h} style={{padding:"7px 12px",textAlign:"left",color:T.muted,fontWeight:700,fontSize:9,textTransform:"uppercase",letterSpacing:0.5,borderBottom:`1px solid ${T.border}`}}>{h}</th>
          ))}</tr>
        </thead>
        <tbody>
          {[...entries].reverse().slice(0,50).map((e,i)=>(
            <tr key={i} style={{borderBottom:`1px solid ${T.border}`}}>
              <td style={{padding:"6px 12px",color:T.muted}}>{entries.length-i}</td>
              <td style={{padding:"6px 12px",color:COLORS[e.predicted]||T.text}}>{ICONS[e.predicted]} {LABELS[e.predicted]||e.predicted}</td>
              <td style={{padding:"6px 12px",color:COLORS[e.actual]||T.text}}>{ICONS[e.actual]} {LABELS[e.actual]||e.actual}</td>
              <td style={{padding:"6px 12px"}}>
                <span style={{background:e.correct?"rgba(34,197,94,0.12)":"rgba(239,68,68,0.12)",color:e.correct?T.green:T.red,borderRadius:4,padding:"2px 7px",fontSize:9,fontWeight:700}}>
                  {e.correct?"✓ Correct":"✗ Error"}
                </span>
              </td>
              <td style={{padding:"6px 12px",color:T.sub,maxWidth:180,overflow:"hidden",textOverflow:"ellipsis",whiteSpace:"nowrap"}}>{e.note||"—"}</td>
              <td style={{padding:"6px 12px",color:T.muted,whiteSpace:"nowrap"}}>{e.timestamp?new Date(e.timestamp).toLocaleTimeString():"—"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
};

export default function MetricsDashboard({onClose}){
  const[data,setData]=useState(null);
  const[loading,setLoading]=useState(true);
  const[tab,setTab]=useState("overview");

  const load=useCallback(async()=>{
    setLoading(true);
    try{const r=await fetch(`${API}/api/metrics`);setData(await r.json());}
    catch{setData(null);}
    finally{setLoading(false);}
  },[]);
  useEffect(()=>{load();},[load]);

  const s=data?.summary||{};
  const cm=s.confusion_matrix||{};
  const pc=s.per_class||{};
  const entries=data?.entries||[];

  const avgMetric=key=>s.total?Math.round(CLASSES.reduce((a,c)=>a+(pc[c]?.[key]||0),0)/CLASSES.length):0;

  const TABS=[{id:"overview",l:"📊 Overview"},{id:"matrix",l:"🔲 Confusion"},{id:"classes",l:"📈 Per-Class"},{id:"log",l:"📝 Log"},{id:"history",l:"🕐 History"}];

  return(
    <div style={{position:"fixed",inset:0,background:"rgba(0,0,0,0.88)",zIndex:1000,display:"flex",alignItems:"flex-start",justifyContent:"center",paddingTop:32,paddingBottom:20,overflowY:"auto"}}>
      <div style={{width:"100%",maxWidth:880,background:T.bg2,border:`1px solid ${T.border}`,borderRadius:14,overflow:"hidden",margin:"0 16px"}}>

        {/* Header */}
        <div style={{background:T.bg,borderBottom:`1px solid ${T.border}`,padding:"14px 20px",display:"flex",alignItems:"center",justifyContent:"space-between"}}>
          <div>
            <div style={{fontSize:16,fontWeight:800,fontFamily:T.sans,color:T.text}}>📊 MOSIS — Metrics Dashboard</div>
            <div style={{fontSize:10,fontFamily:T.mono,color:T.muted,marginTop:2}}>Accuracy · Confusion Matrix · Precision · Recall · F1 Score</div>
          </div>
          <div style={{display:"flex",gap:8}}>
            <button onClick={load} style={{background:T.bg3,border:`1px solid ${T.border}`,color:T.sub,fontFamily:T.mono,fontSize:10,cursor:"pointer",borderRadius:5,padding:"5px 10px"}}>⟳ Refresh</button>
            {onClose&&<button onClick={onClose} style={{background:"rgba(239,68,68,0.12)",border:`1px solid rgba(239,68,68,0.25)`,color:T.red,fontFamily:T.mono,fontSize:10,cursor:"pointer",borderRadius:5,padding:"5px 10px"}}>✕ Close</button>}
          </div>
        </div>

        {/* Tabs */}
        <div style={{display:"flex",borderBottom:`1px solid ${T.border}`,background:T.bg,overflowX:"auto"}}>
          {TABS.map(t=>(
            <button key={t.id} onClick={()=>setTab(t.id)} style={{padding:"10px 16px",fontFamily:T.mono,fontSize:10,fontWeight:700,background:"none",border:"none",cursor:"pointer",whiteSpace:"nowrap",borderBottom:`2px solid ${tab===t.id?T.accent:"transparent"}`,color:tab===t.id?T.accent:T.muted,transition:"all 0.15s"}}>{t.l}</button>
          ))}
        </div>

        <div style={{padding:20}}>
          {loading&&<div style={{textAlign:"center",color:T.muted,fontFamily:T.mono,fontSize:12,padding:40}}>Loading metrics...</div>}

          {/* OVERVIEW */}
          {!loading&&tab==="overview"&&(
            <div>
              <div style={{display:"flex",gap:14,marginBottom:20,flexWrap:"wrap",justifyContent:"center"}}>
                <Gauge value={s.accuracy||0}    label="Accuracy"    color={T.green}  size={125}/>
                <Gauge value={avgMetric("precision")} label="Avg Precision" color={T.accent} size={125}/>
                <Gauge value={avgMetric("recall")}    label="Avg Recall"    color={T.amber}  size={125}/>
                <Gauge value={avgMetric("f1")}         label="Macro F1"     color={T.purple} size={125}/>
              </div>
              <div style={{display:"flex",gap:10,marginBottom:18,flexWrap:"wrap"}}>
                {[["Total Images",s.total||0,T.text],["Correct",s.correct||0,T.green],["Errors",(s.total||0)-(s.correct||0),T.red],["Classes",CLASSES.length,T.accent]].map(([l,v,c])=>(
                  <div key={l} style={{flex:1,minWidth:110,background:T.card,border:`1px solid ${T.border}`,borderRadius:9,padding:"14px 16px",textAlign:"center"}}>
                    <div style={{fontSize:28,fontWeight:900,fontFamily:T.sans,color:c}}>{v}</div>
                    <div style={{fontSize:9,fontFamily:T.mono,color:T.muted,marginTop:4}}>{l}</div>
                  </div>
                ))}
              </div>
              <div style={{background:T.card,border:`1px solid ${T.border}`,borderRadius:9,padding:16}}>
                <div style={{fontSize:11,fontFamily:T.sans,fontWeight:700,color:T.sub,marginBottom:12}}>Confusion Matrix Preview</div>
                <ConfusionMatrix cm={cm}/>
              </div>
            </div>
          )}

          {/* MATRIX */}
          {!loading&&tab==="matrix"&&(
            <div style={{background:T.card,border:`1px solid ${T.border}`,borderRadius:9,padding:20}}>
              <div style={{fontSize:12,fontFamily:T.sans,fontWeight:700,color:T.text,marginBottom:6}}>5×5 Confusion Matrix</div>
              <div style={{fontSize:10,fontFamily:T.mono,color:T.muted,marginBottom:16}}>Green diagonal = correct · Red = misclassified · Numbers = count</div>
              <ConfusionMatrix cm={cm}/>
              <div style={{marginTop:14,display:"flex",gap:16,flexWrap:"wrap",justifyContent:"center"}}>
                <span style={{fontSize:10,fontFamily:T.mono,color:T.green}}>■ Correct (TP)</span>
                <span style={{fontSize:10,fontFamily:T.mono,color:T.red}}>■ Misclassified</span>
                <span style={{fontSize:10,fontFamily:T.mono,color:T.muted}}>· Zero</span>
              </div>
            </div>
          )}

          {/* PER-CLASS */}
          {!loading&&tab==="classes"&&(
            <div style={{display:"flex",flexDirection:"column",gap:10}}>
              {CLASSES.map(c=>{
                const m=pc[c]||{precision:0,recall:0,f1:0,tp:0,fp:0,fn:0};
                const color=COLORS[c];
                return(
                  <div key={c} style={{background:T.card,border:`1px solid ${T.border}`,borderRadius:9,padding:16,borderLeft:`3px solid ${color}`}}>
                    <div style={{display:"flex",alignItems:"center",justifyContent:"space-between",marginBottom:12,flexWrap:"wrap",gap:8}}>
                      <div style={{display:"flex",alignItems:"center",gap:8}}>
                        <span style={{fontSize:18}}>{ICONS[c]}</span>
                        <span style={{fontSize:14,fontWeight:800,fontFamily:T.sans,color}}>{LABELS[c]}</span>
                      </div>
                      <div style={{display:"flex",gap:6}}>
                        {[["TP",m.tp,T.green],["FP",m.fp,T.red],["FN",m.fn,T.amber]].map(([l,v,col])=>(
                          <span key={l} style={{fontFamily:T.mono,fontSize:10,color:col,background:`${col}12`,border:`1px solid ${col}25`,borderRadius:4,padding:"2px 7px"}}>{l}: {v}</span>
                        ))}
                      </div>
                    </div>
                    <MetricBar label="Precision" value={m.precision} color={T.accent}/>
                    <MetricBar label="Recall"    value={m.recall}    color={T.amber}/>
                    <MetricBar label="F1 Score"  value={m.f1}        color={color}/>
                  </div>
                );
              })}
            </div>
          )}

          {/* LOG */}
          {!loading&&tab==="log"&&(
            <div>
              <div style={{fontSize:11,fontFamily:T.mono,color:T.muted,marginBottom:14,background:"rgba(59,130,246,0.07)",border:`1px solid rgba(59,130,246,0.2)`,borderRadius:7,padding:"10px 14px"}}>
                ℹ️ After running the pipeline, log the result here. "Predicted" = system output. "Actual" = correct label. This builds the confusion matrix over time.
              </div>
              <LogForm onLogged={load}/>
            </div>
          )}

          {/* HISTORY */}
          {!loading&&tab==="history"&&(
            <div style={{background:T.card,border:`1px solid ${T.border}`,borderRadius:9,overflow:"hidden"}}>
              <div style={{padding:"12px 16px",borderBottom:`1px solid ${T.border}`,display:"flex",justifyContent:"space-between",alignItems:"center"}}>
                <span style={{fontSize:11,fontFamily:T.sans,fontWeight:700,color:T.text}}>Prediction History ({entries.length} entries)</span>
                {entries.length>0&&<span style={{fontSize:10,fontFamily:T.mono,color:T.muted}}>Showing last 50</span>}
              </div>
              <HistoryTable entries={entries}/>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}