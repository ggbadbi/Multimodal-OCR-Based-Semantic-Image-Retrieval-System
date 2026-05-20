import { useState, useRef, useCallback } from "react";
import MetricsDashboard from "./MetricsDashboard";

const API = "http://localhost:5000";

const GLOBAL_CSS = `
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;700;800&display=swap');
  @keyframes spin { to { transform: rotate(360deg); } }
  @keyframes slideUp { from{opacity:0;transform:translateY(12px)} to{opacity:1;transform:translateY(0)} }
  @keyframes shimmer { 0%{background-position:-200% 0} 100%{background-position:200% 0} }
  @keyframes fadeIn { from{opacity:0} to{opacity:1} }
  @keyframes envelopeOpen {
    0%   { transform: scaleY(0); opacity:0; transform-origin: top center; }
    60%  { transform: scaleY(1.04); opacity:1; }
    100% { transform: scaleY(1); opacity:1; }
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  ::-webkit-scrollbar { width: 4px; }
  ::-webkit-scrollbar-track { background: #090c10; }
  ::-webkit-scrollbar-thumb { background: #1e2530; border-radius: 4px; }
  a { color: inherit; text-decoration: none; }
`;

const T = {
  bg:     "#090c10",
  bg2:    "#0d1117",
  bg3:    "#131920",
  card:   "#111720",
  border: "#1c2330",
  accent: "#3b82f6",
  green:  "#22c55e",
  amber:  "#f59e0b",
  red:    "#ef4444",
  purple: "#a855f7",
  teal:   "#14b8a6",
  cyan:   "#06b6d4",
  text:   "#dde4f0",
  sub:    "#8895a7",
  muted:  "#404d5e",
  mono:   "'Space Mono', monospace",
  sans:   "'Syne', sans-serif",
};

// ── Helpers ───────────────────────────────────────────────────────────────────
const pill = (label, ok, extra) => (
  <span key={label} style={{
    fontSize:10, fontWeight:700, fontFamily:T.mono,
    background: ok ? "rgba(34,197,94,0.1)" : "rgba(64,77,94,0.15)",
    color: ok ? T.green : T.muted,
    border:`1px solid ${ok?"rgba(34,197,94,0.25)":T.border}`,
    borderRadius:4, padding:"3px 8px", letterSpacing:0.4,
    display:"inline-flex", alignItems:"center", gap:4,
  }}>
    {label} {ok?"✓":"○"}{extra&&<span style={{color:"#6ee7b7",marginLeft:3}}>{extra}</span>}
  </span>
);

// ── Stage indicator ───────────────────────────────────────────────────────────
const Stage = ({ icon, label, msg, done, active }) => (
  <div style={{
    display:"flex", alignItems:"flex-start", gap:10,
    padding:"8px 14px", borderRadius:6, marginBottom:2,
    background: active ? "rgba(59,130,246,0.07)" : "transparent",
    borderLeft:`2px solid ${active?T.accent:done?T.green:T.border}`,
  }}>
    <span style={{fontSize:14,marginTop:1,opacity:done?0.6:1}}>{icon}</span>
    <div style={{flex:1,minWidth:0}}>
      <div style={{fontSize:11,fontWeight:700,fontFamily:T.sans,letterSpacing:0.3,
                   color:active?T.accent:done?T.green:T.muted}}>{label}</div>
      {msg&&<div style={{fontSize:10,fontFamily:T.mono,color:active?"#5d8fc4":"#2d3a48",
                         marginTop:2,wordBreak:"break-word"}}>{msg}</div>}
    </div>
    {done&&<span style={{color:T.green,fontSize:13}}>✓</span>}
    {active&&!done&&<span style={{display:"inline-block",animation:"spin 1s linear infinite",
                                  fontSize:13,color:T.accent}}>⟳</span>}
  </div>
);

// ── Medicine search links ─────────────────────────────────────────────────────
const MedLinks = ({ name }) => {
  const q = encodeURIComponent(name);
  const links = [
    { label:"1mg",       url:`https://www.1mg.com/search/all?name=${q}`,                    color:"#e53e3e" },
    { label:"Netmeds",   url:`https://www.netmeds.com/catalogsearch/result?q=${q}`,         color:"#00b5ad" },
    { label:"PharmEasy", url:`https://pharmeasy.in/search/all?name=${q}`,                   color:"#6366f1" },
    { label:"Apollo",    url:`https://www.apollopharmacy.in/search-medicines/${q}`,          color:"#f59e0b" },
  ];
  return (
    <div style={{display:"flex",gap:5,marginTop:8,flexWrap:"wrap"}}>
      {links.map(l=>(
        <a key={l.label} href={l.url} target="_blank" rel="noreferrer" style={{
          fontSize:9, fontWeight:700, fontFamily:T.mono,
          background:`${l.color}18`, color:l.color,
          border:`1px solid ${l.color}35`,
          borderRadius:4, padding:"3px 8px",
          display:"inline-flex", alignItems:"center", gap:4,
          transition:"all 0.15s", cursor:"pointer",
        }}
        onMouseEnter={e=>e.currentTarget.style.background=`${l.color}30`}
        onMouseLeave={e=>e.currentTarget.style.background=`${l.color}18`}>
          🛒 {l.label}
        </a>
      ))}
    </div>
  );
};

// ── Prescription display ──────────────────────────────────────────────────────
const PrescriptionDisplay = ({ result }) => {
  const [copied, setCopied] = useState(false);
  const [showRaw, setShowRaw] = useState(false);
  const meds = result.medicines || [];
  const conf = result.confidence || 0;
  const src  = result._source || "";

  const FREQ = {
    "od":"Once daily","bd":"Twice daily","tds":"3× daily","qds":"4× daily",
    "sos":"As needed","prn":"As needed","1-0-1":"Morning + Night",
    "1-1-1":"3× daily","1-0-0":"Morning only","0-0-1":"Night only",
    "0-1-0":"Afternoon only","1-1-0":"Morning + Afternoon",
  };
  const friendlyFreq = f => {
    if (!f) return null;
    const lo = f.toLowerCase().trim();
    for (const [k,v] of Object.entries(FREQ)) if (lo===k||lo.includes(k)) return v;
    return f;
  };

  const copy = () => {
    navigator.clipboard.writeText(result.formatted_text || result.raw_ocr || "");
    setCopied(true); setTimeout(()=>setCopied(false), 2000);
  };

  return (
    <div style={{marginTop:22,animation:"slideUp 0.35s ease"}}>
      <div style={{
        display:"flex", alignItems:"center", justifyContent:"space-between",
        marginBottom:14, flexWrap:"wrap", gap:8,
      }}>
        <div style={{display:"flex",alignItems:"center",gap:7,flexWrap:"wrap"}}>
          <span style={{
            background:"rgba(59,130,246,0.12)", color:T.accent,
            fontSize:10, fontWeight:700, fontFamily:T.mono,
            padding:"3px 10px", borderRadius:4,
            textTransform:"uppercase", letterSpacing:1,
            border:`1px solid rgba(59,130,246,0.28)`,
          }}>💊 Prescription</span>
          <span style={{fontFamily:T.mono,fontSize:10,color:T.sub,
                         background:T.bg3,borderRadius:4,padding:"2px 8px",
                         border:`1px solid ${T.border}`}}>
            {meds.length} medicine{meds.length!==1?"s":""}
          </span>
          <span style={{fontFamily:T.mono,fontSize:10,
                         color:conf>=75?T.green:conf>=50?T.amber:T.red,
                         background:T.bg3,borderRadius:4,padding:"2px 8px",
                         border:`1px solid ${T.border}`}}>
            {conf}% confidence
          </span>
          <span style={{fontFamily:T.mono,fontSize:10,color:T.muted,
                         background:T.bg3,borderRadius:4,padding:"2px 8px"}}>
            {src==="llm"?"🤖 AI parsed":"📏 Rule-based"}
          </span>
        </div>
        <div style={{display:"flex",gap:6}}>
          <button onClick={()=>setShowRaw(s=>!s)} style={{
            background:"none",border:`1px solid ${T.border}`,color:T.muted,
            fontFamily:T.mono,fontSize:10,cursor:"pointer",borderRadius:5,padding:"4px 10px",
          }}>{showRaw?"Hide Raw":"Raw OCR"}</button>
          <button onClick={copy} style={{
            background:copied?"rgba(34,197,94,0.12)":T.bg3,
            border:`1px solid ${copied?T.green:T.border}`,
            color:copied?T.green:T.text,fontSize:10,fontFamily:T.mono,
            cursor:"pointer",borderRadius:5,padding:"4px 12px",fontWeight:700,
          }}>{copied?"✓ Copied":"Copy"}</button>
        </div>
      </div>

      {(result.patient||result.doctor||result.date||result.diagnosis)&&(
        <div style={{
          background:T.card, border:`1px solid ${T.border}`,
          borderRadius:10, padding:"12px 16px", marginBottom:12,
          display:"flex", flexWrap:"wrap", gap:"6px 20px",
        }}>
          {result.patient   && <RxInfo l="Patient"   v={result.patient}/>}
          {result.doctor    && <RxInfo l="Doctor"    v={result.doctor}/>}
          {result.date      && <RxInfo l="Date"      v={result.date}/>}
          {result.diagnosis && <RxInfo l="Diagnosis" v={result.diagnosis} c={T.amber}/>}
        </div>
      )}

      {meds.length > 0 ? (
        <div style={{display:"flex",flexDirection:"column",gap:10}}>
          {meds.map((med, i) => (
            <div key={i} style={{
              background:T.card, border:`1px solid ${T.border}`,
              borderRadius:10, padding:"14px 16px",
              borderLeft:`3px solid ${T.accent}`,
              animation:`slideUp 0.3s ease ${i*0.07}s both`,
            }}>
              <div style={{display:"flex",alignItems:"flex-start",
                            justifyContent:"space-between",flexWrap:"wrap",gap:8}}>
                <div>
                  <span style={{fontFamily:T.mono,fontSize:11,color:T.muted,marginRight:6}}>#{i+1}</span>
                  <span style={{fontSize:16,fontWeight:800,fontFamily:T.sans,color:T.text}}>{med.name||"Unknown"}</span>
                  {med.form && (
                    <span style={{marginLeft:7,fontSize:9,fontFamily:T.mono,color:T.teal,
                      background:"rgba(20,184,166,0.1)",border:`1px solid rgba(20,184,166,0.22)`,
                      borderRadius:3,padding:"1px 6px"}}>{med.form}</span>
                  )}
                </div>
                {med.dosage && (
                  <span style={{fontFamily:T.mono,fontSize:12,fontWeight:700,color:T.amber,
                    background:"rgba(245,158,11,0.1)",border:`1px solid rgba(245,158,11,0.22)`,
                    borderRadius:5,padding:"3px 10px"}}>{med.dosage}</span>
                )}
              </div>
              <div style={{marginTop:9,display:"flex",flexWrap:"wrap",gap:6}}>
                {med.frequency && <MedTag icon="⏱" label={friendlyFreq(med.frequency)||med.frequency} color={T.purple}/>}
                {med.duration  && <MedTag icon="📅" label={med.duration} color={T.cyan}/>}
                {med.instructions && <MedTag icon="📋" label={med.instructions} color={T.sub}/>}
              </div>
              <MedLinks name={med.name||"medicine"} />
            </div>
          ))}
        </div>
      ) : (
        <div style={{background:T.card,border:`1px solid ${T.border}`,
          borderRadius:10,padding:"28px",textAlign:"center",color:T.muted,fontFamily:T.mono,fontSize:12}}>
          ⚠️ No medicines detected — try a clearer image.
        </div>
      )}

      {result.general_instructions && (
        <div style={{marginTop:12,background:"rgba(245,158,11,0.06)",
          border:`1px solid rgba(245,158,11,0.18)`,borderRadius:8,padding:"11px 15px",
          fontFamily:T.mono,fontSize:12,color:T.amber}}>📋 {result.general_instructions}</div>
      )}
      {showRaw && result.raw_ocr && (
        <div style={{marginTop:10,background:T.bg2,border:`1px solid ${T.border}`,
          borderRadius:8,padding:"12px 14px",fontFamily:T.mono,fontSize:11,color:T.muted,
          whiteSpace:"pre-wrap",maxHeight:220,overflowY:"auto"}}>{result.raw_ocr}</div>
      )}
    </div>
  );
};

const RxInfo = ({l,v,c}) => (
  <div>
    <span style={{fontFamily:T.mono,fontSize:9,color:T.muted,textTransform:"uppercase",letterSpacing:0.5}}>{l}: </span>
    <span style={{fontFamily:T.sans,fontSize:12,fontWeight:600,color:c||T.text}}>{v}</span>
  </div>
);
const MedTag = ({icon,label,color}) => (
  <span style={{fontFamily:T.mono,fontSize:10,color,background:`${color}12`,
    border:`1px solid ${color}28`,borderRadius:5,padding:"3px 9px",
    display:"inline-flex",alignItems:"center",gap:4}}>{icon} {label}</span>
);

// ── Envelope-style Paragraph display ─────────────────────────────────────────
const ParagraphDisplay = ({text, rawOcr, paraImage, imageSource}) => {
  const [showRaw, setShowRaw] = useState(false);
  const [copied, setCopied]   = useState(false);
  const displayText = (text&&text.trim().length>5) ? text : rawOcr;
  const copy = () => {
    navigator.clipboard.writeText(displayText);
    setCopied(true); setTimeout(()=>setCopied(false),2000);
  };

  return (
    <div style={{marginTop:22, animation:"slideUp 0.35s ease"}}>
      {/* Header row */}
      <div style={{display:"flex",alignItems:"center",justifyContent:"space-between",
                   marginBottom:14,flexWrap:"wrap",gap:8}}>
        <div style={{display:"flex",alignItems:"center",gap:7}}>
          <span style={{background:"rgba(20,184,166,0.12)",color:T.teal,fontSize:10,
                         fontWeight:700,fontFamily:T.mono,padding:"3px 10px",
                         borderRadius:4,textTransform:"uppercase",letterSpacing:1,
                         border:`1px solid rgba(20,184,166,0.25)`}}>✉️ Paragraph</span>
          {imageSource&&imageSource!=="none"&&(
            <span style={{background:"rgba(168,85,247,0.1)",color:T.purple,fontSize:9,
                           fontWeight:700,fontFamily:T.mono,padding:"2px 8px",
                           borderRadius:4,border:`1px solid rgba(168,85,247,0.22)`}}>
              🖼 {imageSource}
            </span>
          )}
        </div>
        <div style={{display:"flex",gap:6}}>
          {rawOcr&&rawOcr!==displayText&&(
            <button onClick={()=>setShowRaw(s=>!s)} style={{
              background:"none",border:`1px solid ${T.border}`,color:T.muted,
              fontSize:10,fontFamily:T.mono,cursor:"pointer",borderRadius:5,padding:"4px 10px",
            }}>{showRaw?"Hide Raw":"Raw OCR"}</button>
          )}
          <button onClick={copy} style={{
            background:copied?"rgba(34,197,94,0.12)":T.bg3,
            border:`1px solid ${copied?T.green:T.border}`,
            color:copied?T.green:T.text,fontSize:10,fontFamily:T.mono,
            cursor:"pointer",borderRadius:5,padding:"4px 11px",fontWeight:700,
          }}>{copied?"✓ Copied":"Copy"}</button>
        </div>
      </div>

      {/* ── ENVELOPE CARD ─────────────────────────────────── */}
      <div style={{
        position:"relative",
        background:"#f5f0e8",
        borderRadius:4,
        border:"1px solid #c8b89a",
        boxShadow:"0 4px 24px rgba(0,0,0,0.45), 0 1px 4px rgba(0,0,0,0.3)",
        overflow:"hidden",
        animation:"envelopeOpen 0.5s cubic-bezier(0.23,1,0.32,1) both",
        marginBottom:14,
      }}>
        {/* Envelope V-flap decoration (top triangle) */}
        <div style={{
          position:"absolute", top:0, left:0, right:0, height:0,
          borderLeft:"420px solid transparent",
          borderRight:"420px solid transparent",
          borderTop:"70px solid #d4c4a8",
          zIndex:2, pointerEvents:"none",
        }}/>
        {/* Diagonal crease lines */}
        <div style={{
          position:"absolute", top:0, left:0, width:"50%", height:"70px",
          background:"linear-gradient(to bottom-right, #c8b48a 0%, transparent 100%)",
          opacity:0.35, zIndex:1, pointerEvents:"none",
        }}/>
        <div style={{
          position:"absolute", top:0, right:0, width:"50%", height:"70px",
          background:"linear-gradient(to bottom-left, #c8b48a 0%, transparent 100%)",
          opacity:0.35, zIndex:1, pointerEvents:"none",
        }}/>
        {/* Bottom left / right corner lines */}
        <div style={{
          position:"absolute", bottom:0, left:0, right:0, height:0,
          borderLeft:"420px solid #ece4d0",
          borderRight:"420px solid #e8dfd0",
          borderBottom:"60px solid transparent",
          zIndex:1, pointerEvents:"none",
        }}/>

        {/* Stamp area (top-right) */}
        <div style={{
          position:"absolute", top:16, right:18, zIndex:3,
          width:52, height:62,
          border:"2px solid #a09070",
          background:"#fff8ee",
          boxShadow:"inset 0 0 6px rgba(0,0,0,0.08), 0 1px 3px rgba(0,0,0,0.2)",
          display:"flex", flexDirection:"column",
          alignItems:"center", justifyContent:"center",
          borderRadius:2,
          backgroundImage:"repeating-linear-gradient(0deg,transparent,transparent 6px,rgba(160,144,112,0.12) 6px,rgba(160,144,112,0.12) 7px)",
        }}>
          <span style={{fontSize:22,lineHeight:1}}>📝</span>
          <span style={{fontSize:6,fontFamily:T.mono,color:"#a09070",marginTop:2,letterSpacing:0.5,textTransform:"uppercase"}}>OCR</span>
        </div>

        {/* Return address line */}
        <div style={{
          position:"absolute", top:14, left:18, zIndex:3,
          fontFamily:"'Georgia',Georgia,serif", fontSize:9,
          color:"#8a7660", lineHeight:1.6,
        }}>
          <div style={{fontWeight:700,fontSize:10,color:"#5a4a38"}}>MOSIS</div>
          <div>Multimodal OCR System</div>
          <div>AI · Semantic Retrieval</div>
        </div>

        {/* Main content area: image on left, letter text on right */}
        <div style={{
          display:"flex", gap:0,
          paddingTop:80, // clear the flap
          paddingBottom:20,
          position:"relative", zIndex:4,
        }}>
          {/* Thematic image panel — envelope window */}
          {paraImage ? (
            <div style={{
              flex:"0 0 200px", minWidth:160,
              borderRight:"1px solid #c8b89a",
              display:"flex", flexDirection:"column",
            }}>
              {/* Window label */}
              <div style={{
                padding:"6px 12px",
                borderBottom:"1px solid #c8b89a",
                fontFamily:"'Georgia',serif",
                fontSize:9, color:"#8a7660",
                letterSpacing:0.5, textTransform:"uppercase",
                background:"#ede6d8",
              }}>Scene</div>
              {/* Image with vintage overlay */}
              <div style={{position:"relative",overflow:"hidden",flex:1}}>
                <img
                  src={`data:image/png;base64,${paraImage}`}
                  alt="scene"
                  style={{
                    width:"100%", display:"block",
                    objectFit:"cover", maxHeight:280,
                    filter:"sepia(20%) contrast(95%)",
                  }}
                />
                {/* Subtle vignette */}
                <div style={{
                  position:"absolute", inset:0,
                  background:"radial-gradient(ellipse at center, transparent 60%, rgba(0,0,0,0.25) 100%)",
                  pointerEvents:"none",
                }}/>
                {/* Source badge */}
                {imageSource&&imageSource!=="none"&&(
                  <div style={{
                    position:"absolute", bottom:6, left:6,
                    fontFamily:T.mono, fontSize:8, color:"#fff",
                    background:"rgba(0,0,0,0.55)", borderRadius:3,
                    padding:"2px 6px", letterSpacing:0.4,
                  }}>🖼 {imageSource}</div>
                )}
              </div>
            </div>
          ) : (
            /* Placeholder window */
            <div style={{
              flex:"0 0 180px",
              borderRight:"1px solid #c8b89a",
              display:"flex", flexDirection:"column",
              alignItems:"center", justifyContent:"center",
              minHeight:180, background:"#ede6d8",
              color:"#b0a090", fontFamily:"'Georgia',serif", fontSize:11,
              gap:6,
            }}>
              <span style={{fontSize:32}}>🖼</span>
              <span style={{fontSize:10,opacity:0.7}}>No scene image</span>
            </div>
          )}

          {/* Letter body — the paragraph text */}
          <div style={{
            flex:1, minWidth:0,
            padding:"16px 22px 16px 18px",
            background:"transparent",
          }}>
            {/* Ruled lines background */}
            <div style={{
              position:"relative",
              backgroundImage:"repeating-linear-gradient(to bottom, transparent, transparent 27px, #c8b89a55 28px)",
              minHeight:120,
            }}>
              <div style={{
                fontFamily:"'Georgia',Georgia,serif",
                fontSize:14,
                lineHeight:"28px",
                color:"#2c1f0e",
                whiteSpace:"pre-wrap",
                wordBreak:"break-word",
              }}>
                {displayText || <span style={{color:"#b0a090",fontStyle:"italic"}}>No text extracted.</span>}
              </div>
            </div>

            {/* Raw OCR toggle */}
            {showRaw && rawOcr && (
              <div style={{
                marginTop:12, padding:"10px 12px",
                background:"rgba(0,0,0,0.06)",
                borderRadius:4, border:"1px solid #c8b89a",
                fontFamily:T.mono, fontSize:11, color:"#5a4a38",
                whiteSpace:"pre-wrap", maxHeight:160, overflowY:"auto",
              }}>{rawOcr}</div>
            )}
          </div>
        </div>

        {/* Bottom postmark stripe */}
        <div style={{
          borderTop:"1px dashed #c8b89a",
          background:"#ede6d8",
          padding:"6px 18px",
          display:"flex", alignItems:"center", justifyContent:"space-between",
          position:"relative", zIndex:4,
        }}>
          <span style={{fontFamily:T.mono,fontSize:9,color:"#8a7660",letterSpacing:0.5}}>
            MOSIS · MULTIMODAL OCR · SEMANTIC IMAGE RETRIEVAL
          </span>
          <span style={{
            fontFamily:T.mono, fontSize:9, color:"#a09070",
            border:"1px solid #c8b89a", borderRadius:2,
            padding:"1px 7px", letterSpacing:1, textTransform:"uppercase",
          }}>AI PROCESSED</span>
        </div>
      </div>
      {/* END ENVELOPE */}
    </div>
  );
};

// ── Word result ───────────────────────────────────────────────────────────────
const WordResult = ({result}) => (
  <div style={{marginTop:22,animation:"slideUp 0.35s ease"}}>
    <div style={{display:"flex",alignItems:"center",gap:10,marginBottom:14,flexWrap:"wrap"}}>
      <div style={{fontSize:32,fontWeight:900,fontFamily:T.sans,color:T.text,letterSpacing:-1}}>
        {result.word}
      </div>
      <div style={{display:"flex",gap:6,flexWrap:"wrap"}}>
        <span style={{fontFamily:T.mono,fontSize:10,color:T.green,background:"rgba(34,197,94,0.1)",
          border:`1px solid rgba(34,197,94,0.25)`,borderRadius:4,padding:"2px 8px"}}>
          {result.confidence}% conf
        </span>
        <span style={{fontFamily:T.mono,fontSize:10,color:T.muted,background:T.bg3,
          border:`1px solid ${T.border}`,borderRadius:4,padding:"2px 8px"}}>{result.type}</span>
        {result.sd_used&&<span style={{fontFamily:T.mono,fontSize:10,color:T.purple,
          background:"rgba(168,85,247,0.1)",border:`1px solid rgba(168,85,247,0.22)`,
          borderRadius:4,padding:"2px 8px"}}>SD ✓</span>}
      </div>
    </div>
    <div style={{display:"flex",gap:12,flexWrap:"wrap"}}>
      {[
        {title:"Object Image",badge:result.image_source,b64:result.object_image,
         color:result.image_source==="stable_diffusion"?T.purple:result.image_source==="unsplash"?T.accent:T.muted},
        {title:"Typography",badge:"PIL",b64:result.text_image,color:T.muted},
      ].map(({title,badge,b64,color})=>(
        <div key={title} style={{flex:1,minWidth:200,background:T.card,
                                  border:`1px solid ${T.border}`,borderRadius:9,overflow:"hidden"}}>
          <div style={{padding:"7px 12px",borderBottom:`1px solid ${T.border}`,
                        display:"flex",alignItems:"center",gap:7}}>
            <span style={{fontSize:10,fontFamily:T.sans,color:T.muted,
                           textTransform:"uppercase",letterSpacing:1}}>{title}</span>
            {badge&&<span style={{fontSize:8,fontWeight:700,fontFamily:T.mono,color:"#fff",
                                  background:color,borderRadius:3,padding:"1px 5px",
                                  textTransform:"uppercase"}}>{badge}</span>}
          </div>
          {b64?<img src={`data:image/png;base64,${b64}`} alt={title}
                     style={{width:"100%",display:"block",objectFit:"cover",maxHeight:320}}/>
              :<div style={{height:160,display:"flex",alignItems:"center",justifyContent:"center",
                             color:T.border,fontFamily:T.mono,fontSize:11}}>no image</div>}
        </div>
      ))}
    </div>
    {result.raw_ocr&&result.raw_ocr!==result.word&&(
      <div style={{marginTop:9,fontFamily:T.mono,fontSize:10,color:T.muted,
                    padding:"5px 11px",background:T.bg2,borderRadius:5,
                    border:`1px solid ${T.border}`}}>
        Raw OCR: {result.raw_ocr}
      </div>
    )}
  </div>
);

// ── Mixed display ─────────────────────────────────────────────────────────────
const MixedDisplay = ({content, rawOcr}) => (
  <div style={{marginTop:22}}>
    <div style={{background:T.card,border:`1px solid ${T.border}`,borderRadius:9,padding:"18px 22px"}}>
      <div style={{fontSize:10,fontFamily:T.mono,color:T.muted,textTransform:"uppercase",
                    letterSpacing:1,marginBottom:14}}>📐 Mixed Content (Text + Math)</div>
      {(content||[]).map((block,i)=>block.type==="math"?(
        <div key={i} style={{background:T.bg3,border:`1px solid ${T.border}`,
                              borderRadius:5,padding:"9px 13px",margin:"7px 0",
                              fontFamily:T.mono,fontSize:13,color:"#93c5fd"}}>
          <span style={{color:T.muted,fontSize:9,marginRight:7}}>LaTeX:</span>{block.value}
        </div>
      ):(
        <div key={i} style={{fontFamily:"'Georgia',serif",fontSize:15,
                              lineHeight:1.9,color:T.text,whiteSpace:"pre-wrap",
                              marginBottom:10}}>{block.value}</div>
      ))}
    </div>
  </div>
);

// ── Info tooltip box ──────────────────────────────────────────────────────────
const InfoBox = ({show}) => show ? (
  <div style={{
    position:"fixed", bottom:20, right:20, zIndex:999,
    background:T.card, border:`1px solid ${T.border}`,
    borderRadius:12, padding:"16px 18px", maxWidth:320,
    boxShadow:"0 8px 32px rgba(0,0,0,0.5)", animation:"fadeIn 0.2s ease",
  }}>
    <div style={{fontSize:12,fontWeight:700,fontFamily:T.sans,color:T.text,marginBottom:10}}>ℹ️ Image Generation Limits</div>
    <div style={{fontSize:11,fontFamily:T.mono,color:T.sub,lineHeight:1.8}}>
      <div>📝 <b style={{color:T.accent}}>1 word</b> → Object + Typography images</div>
      <div>📝 <b style={{color:T.amber}}>2–4 words</b> → Object + Typography images</div>
      <div>✉️ <b style={{color:T.teal}}>5+ words</b> → Envelope letter + Scene image</div>
      <div>💊 <b style={{color:T.purple}}>Prescription</b> → Structured medicine cards</div>
      <div style={{marginTop:8,paddingTop:8,borderTop:`1px solid ${T.border}`,color:T.muted,fontSize:10}}>
        Paragraph images are generated using Stable Diffusion (if available) or Unsplash based on the text theme/mood. The image is displayed as a "window" in an envelope letter layout.
      </div>
    </div>
  </div>
) : null;

// ═════════════════════════════════════════════════════════════════════════════
// MAIN APP
// ═════════════════════════════════════════════════════════════════════════════
export default function App() {
  const [file,          setFile]          = useState(null);
  const [preview,       setPreview]       = useState(null);
  const [stages,        setStages]        = useState([]);
  const [progress,      setProgress]      = useState(0);
  const [running,       setRunning]       = useState(false);
  const [result,        setResult]        = useState(null);
  const [error,         setError]         = useState(null);
  const [activeStage,   setActiveStage]   = useState(null);
  const [health,        setHealth]        = useState(null);
  const [showInfo,      setShowInfo]      = useState(false);
  const [showMetrics,   setShowMetrics]   = useState(false);  // ← NEW
  const fileRef   = useRef(null);
  const cameraRef = useRef(null);

  const checkHealth = useCallback(async () => {
    try { const r = await fetch(`${API}/api/health`); setHealth(await r.json()); }
    catch { setHealth(null); }
  }, []);
  useState(() => { checkHealth(); }, []);

  const handleFile = f => {
    if (!f) return;
    setFile(f); setResult(null); setError(null); setStages([]); setProgress(0);
    const reader = new FileReader();
    reader.onload = e => setPreview(e.target.result);
    reader.readAsDataURL(f);
  };

  const onDrop = useCallback(e => {
    e.preventDefault();
    const f = e.dataTransfer.files[0];
    if (f && f.type.startsWith("image/")) handleFile(f);
  }, []);

  const run = async () => {
    if (!file || running) return;
    setRunning(true); setResult(null); setError(null); setStages([]); setProgress(0);
    const fd = new FormData(); fd.append("image", file);
    try {
      const resp = await fetch(`${API}/api/process`, {method:"POST",body:fd});
      const reader = resp.body.getReader(); const dec = new TextDecoder(); let buf = "";
      while (true) {
        const {done, value} = await reader.read(); if (done) break;
        buf += dec.decode(value, {stream:true});
        const parts = buf.split("\n\n"); buf = parts.pop();
        for (const part of parts) {
          const line = part.trim(); if (!line.startsWith("data:")) continue;
          try {
            const msg = JSON.parse(line.slice(5).trim());
            setProgress(msg.progress || 0); setActiveStage(msg.stage);
            if (msg.stage !== "complete" && msg.stage !== "error") {
              setStages(prev => {
                const idx = prev.findIndex(s => s.stage === msg.stage);
                const entry = {stage:msg.stage, msg:msg.msg, done:false};
                if (idx >= 0) { const n=[...prev]; n[idx]=entry; return n; }
                return [...prev.map((s,i)=>i===prev.length-1?{...s,done:true}:s), entry];
              });
            }
            if (msg.stage==="complete") {
              setResult(msg.result);
              setStages(prev=>prev.map(s=>({...s,done:true})));
              setActiveStage(null);
            }
            if (msg.stage==="error") { setError(msg.msg); setActiveStage(null); }
          } catch {}
        }
      }
    } catch(e) { setError(`Connection error: ${e.message}`); }
    finally { setRunning(false); }
  };

  const ICONS  = {preprocess:"🔧",preprocess_done:"🔧",ocr:"👁",ocr_done:"👁",
                   classify:"🧠",word_clean:"✏️",word_clean_done:"✏️",
                   clean:"✏️",clean_done:"✏️",generate:"🎨",generate_done:"🎨",
                   math:"📐",error:"❌"};
  const LABELS = {preprocess:"Image Preprocessing",preprocess_done:"Image Preprocessing",
                   ocr:"OCR (Ollama Vision)",ocr_done:"OCR (Ollama Vision)",
                   classify:"Content Classification",
                   word_clean:"Word/Phrase Correction",word_clean_done:"Word/Phrase Correction",
                   clean:"Text Correction",clean_done:"Text Correction",
                   generate:"Image Generation",generate_done:"Image Generation",
                   math:"Math (Pix2Tex)",error:"Error"};

  return (
    <div style={{minHeight:"100vh",background:T.bg,color:T.text,fontFamily:T.sans}}>
      <style>{GLOBAL_CSS}</style>
      <InfoBox show={showInfo}/>

      {/* ── Metrics Dashboard overlay ── */}
      {showMetrics && <MetricsDashboard onClose={()=>setShowMetrics(false)}/>}

      {/* Header */}
      <div style={{borderBottom:`1px solid ${T.border}`,padding:"12px 24px",
                    display:"flex",alignItems:"center",justifyContent:"space-between",
                    background:T.bg2,position:"sticky",top:0,zIndex:50}}>
        <div>
          <div style={{fontSize:19,fontWeight:800,letterSpacing:0.5}}>
            MOSIS<span style={{color:T.accent,fontWeight:400,fontSize:10,marginLeft:6,fontFamily:T.mono,letterSpacing:0.5,verticalAlign:"middle"}}>Multimodal OCR · Semantic Image Retrieval</span>
          </div>
          <div style={{fontSize:9,fontFamily:T.mono,color:T.muted,marginTop:1,letterSpacing:0.5}}>
            TrOCR · LLaMA3-Vision · Stable Diffusion · RX Reader
          </div>
        </div>
        <div style={{display:"flex",gap:5,flexWrap:"wrap",alignItems:"center"}}>
          {pill("Ollama", health?.ollama)}
          {pill("TrOCR",  health?.trocr_loaded)}
          {pill("SD",     health?.sd_ready)}
          {pill("GPU",    health?.gpu,
            health?.gpu&&health?.gpu_name
              ? `${health.gpu_name.replace("NVIDIA GeForce ","").replace("NVIDIA ","")} ${health?.gpu_total_gb||""}GB`
              : null)}

          {/* ── 📊 Metrics button ── */}
          <button onClick={()=>setShowMetrics(s=>!s)} style={{
            background:showMetrics?"rgba(59,130,246,0.15)":T.bg3,
            border:`1px solid ${showMetrics?T.accent:T.border}`,
            color:showMetrics?T.accent:T.sub,
            fontFamily:T.mono,fontSize:10,cursor:"pointer",
            borderRadius:5,padding:"3px 9px",fontWeight:700,
          }}>📊 Metrics</button>

          <button onClick={()=>setShowInfo(s=>!s)} style={{
            background:showInfo?"rgba(59,130,246,0.12)":T.bg3,
            border:`1px solid ${showInfo?T.accent:T.border}`,
            color:showInfo?T.accent:T.sub,
            fontFamily:T.mono,fontSize:10,cursor:"pointer",
            borderRadius:5,padding:"3px 9px",
          }}>ℹ️ limits</button>
        </div>
      </div>
      {showMetrics && <MetricsDashboard onClose={() => setShowMetrics(false)} />}
      <div style={{maxWidth:820,margin:"0 auto",padding:"24px 18px"}}>

        {/* Upload zone */}
        <div
          onDrop={onDrop} onDragOver={e=>e.preventDefault()}
          onClick={()=>!preview&&fileRef.current?.click()}
          style={{
            border:`1px dashed ${preview?T.border:"#2d3a4a"}`,
            borderRadius:10,padding:preview?0:"38px 20px",
            textAlign:"center",cursor:preview?"default":"pointer",
            background:preview?"transparent":T.bg2,
            transition:"all 0.25s",overflow:"hidden",marginBottom:16,
          }}>
          {preview ? (
            <div style={{position:"relative"}}>
              <img src={preview} alt="Preview"
                   style={{maxHeight:280,maxWidth:"100%",display:"block",margin:"0 auto"}}/>
              <div style={{
                position:"absolute",bottom:0,left:0,right:0,
                background:"linear-gradient(transparent,rgba(9,12,16,0.95))",
                padding:"12px 16px",display:"flex",justifyContent:"space-between",alignItems:"flex-end",
              }}>
                <span style={{fontSize:10,fontFamily:T.mono,color:T.muted}}>{file?.name}</span>
                <button onClick={e=>{e.stopPropagation();setFile(null);setPreview(null);setResult(null);}}
                        style={{background:"rgba(239,68,68,0.12)",border:`1px solid rgba(239,68,68,0.28)`,
                                 color:T.red,borderRadius:5,padding:"3px 9px",
                                 cursor:"pointer",fontSize:10,fontFamily:T.mono}}>✕ Remove</button>
              </div>
            </div>
          ) : (
            <div>
              <div style={{fontSize:36,marginBottom:9}}>📷</div>
              <div style={{fontSize:14,fontWeight:600,color:T.sub,marginBottom:8}}>
                Drop image here or click to browse
              </div>
              <div style={{display:"flex",gap:5,justifyContent:"center",flexWrap:"wrap"}}>
                {[
                  ["words / phrases","#3b82f6"],
                  ["handwriting","#a855f7"],
                  ["prescriptions 💊","#22c55e"],
                  ["paragraphs ✉️","#14b8a6"],
                  ["math","#f59e0b"],
                ].map(([t,c])=>(
                  <span key={t} style={{fontFamily:T.mono,fontSize:9,
                                         background:`${c}10`,color:c,
                                         border:`1px solid ${c}22`,
                                         borderRadius:4,padding:"2px 8px"}}>{t}</span>
                ))}
              </div>
            </div>
          )}
        </div>

        <input ref={fileRef} type="file" accept="image/*" style={{display:"none"}}
               onChange={e=>handleFile(e.target.files[0])}/>
        <input ref={cameraRef} type="file" accept="image/*" capture="environment"
               style={{display:"none"}} onChange={e=>handleFile(e.target.files[0])}/>

        {/* Action buttons */}
        <div style={{display:"flex",gap:8,marginBottom:18}}>
          <button onClick={run} disabled={!file||running} style={{
            flex:1, padding:"12px 18px", fontSize:13, fontWeight:700, fontFamily:T.sans,
            background:!file||running?T.bg3:"linear-gradient(135deg,#2563eb,#7c3aed)",
            color:!file||running?T.muted:"#fff",
            border:`1px solid ${!file||running?T.border:"transparent"}`,
            borderRadius:7, cursor:!file||running?"not-allowed":"pointer",
            transition:"all 0.2s", letterSpacing:0.3,
          }}>
            {running?"⟳  Processing...":"▶  Run Pipeline"}
          </button>
          <button onClick={()=>cameraRef.current?.click()} title="Camera" style={{
            padding:"12px 14px",fontSize:15,background:T.bg2,color:T.sub,
            border:`1px solid ${T.border}`,borderRadius:7,cursor:"pointer"}}>📸</button>
          <button onClick={()=>fileRef.current?.click()} title="Browse" style={{
            padding:"12px 14px",fontSize:15,background:T.bg2,color:T.sub,
            border:`1px solid ${T.border}`,borderRadius:7,cursor:"pointer"}}>📁</button>
        </div>

        {/* Progress bar */}
        {running && (
          <div style={{marginBottom:16}}>
            <div style={{height:3,background:T.border,borderRadius:2,overflow:"hidden"}}>
              <div style={{
                height:"100%",borderRadius:2,
                background:"linear-gradient(90deg,#2563eb,#7c3aed,#2563eb)",
                backgroundSize:"200% 100%",animation:"shimmer 1.5s infinite",
                width:`${progress}%`,transition:"width 0.4s",
              }}/>
            </div>
            <div style={{fontSize:9,fontFamily:T.mono,color:T.muted,marginTop:4,textAlign:"right"}}>{progress}%</div>
          </div>
        )}

        {/* Pipeline stages */}
        {stages.length > 0 && (
          <div style={{background:T.bg2,border:`1px solid ${T.border}`,
                        borderRadius:9,padding:"8px 4px",marginBottom:18}}>
            <div style={{fontSize:9,fontFamily:T.mono,color:T.muted,fontWeight:700,
                          textTransform:"uppercase",letterSpacing:1,
                          padding:"0 14px",marginBottom:5}}>Pipeline</div>
            {stages.map((s,i)=>(
              <Stage key={i} icon={ICONS[s.stage]||"●"} label={LABELS[s.stage]||s.stage}
                     msg={s.msg} done={s.done} active={!s.done&&activeStage===s.stage}/>
            ))}
          </div>
        )}

        {/* Error */}
        {error && (
          <div style={{background:"rgba(239,68,68,0.07)",border:`1px solid rgba(239,68,68,0.25)`,
                        borderRadius:9,padding:"13px 16px",marginBottom:18,
                        color:"#fca5a5",fontFamily:T.mono,fontSize:12}}>❌ {error}</div>
        )}

        {/* Result */}
        {result && !error && (() => {
          const t = result.type;
          if (t==="single_word"||t==="short_phrase") return <WordResult result={result}/>;
          if (t==="paragraph") return (
            <ParagraphDisplay text={result.text} rawOcr={result.raw_ocr}
                              paraImage={result.object_image} imageSource={result.image_source}/>
          );
          if (t==="prescription") return <PrescriptionDisplay result={result}/>;
          if (t==="mixed") return <MixedDisplay content={result.content} rawOcr={result.raw_ocr}/>;
          return null;
        })()}

        {/* Footer */}
        <div style={{marginTop:40,paddingTop:16,borderTop:`1px solid ${T.border}`,
                      textAlign:"center",fontFamily:T.mono,fontSize:9,color:T.muted}}>
          BTech AI &amp; DS —{" "}
          <span style={{color:T.accent,fontWeight:700}}>Gaurav</span>
          {" "}· Kshitij · Ansh · Ayush · Mrunali
        </div>
      </div>
    </div>
  );
}