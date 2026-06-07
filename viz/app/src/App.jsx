import React, { useEffect, useRef, useState } from "react";
import Scene3D from "./Scene3D.jsx";

const hue = (id) => (id * 47) % 360;
const color = (id) => `hsl(${hue(id)},62%,55%)`;

function useElementSize(ref, dep) {
  const [size, setSize] = useState([0, 0]);
  useEffect(() => {
    if (!ref.current) return;
    const el = ref.current;
    const ro = new ResizeObserver(() => setSize([el.clientWidth, el.clientHeight]));
    ro.observe(el);
    setSize([el.clientWidth, el.clientHeight]);
    return () => ro.disconnect();
  }, [dep]);
  return size;
}

// ---------- 2D top-down rendering of all bays ----------
function draw2D(canvas, data, time) {
  if (!canvas) return;
  const dpr = window.devicePixelRatio || 1;
  const cw = canvas.clientWidth, ch = canvas.clientHeight;
  if (!cw || !ch) return;
  canvas.width = cw * dpr; canvas.height = ch * dpr;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cw, ch);
  if (!data) return;

  const pad = 16, gap = 22, labelH = 18;
  const maxW = Math.max(...data.bays.map((b) => b.width));
  const totalH = data.bays.reduce((a, b) => a + b.height, 0);
  const nb = data.bays.length;
  const availW = cw - pad * 2;
  const availH = ch - pad * 2 - (gap + labelH) * nb;
  const scale = Math.max(2, Math.min(availW / maxW, availH / Math.max(1, totalH)));

  const present = data.placements.filter((p) => p.entry <= time && time < p.exit);
  const byBay = data.bays.map(() => []);
  present.forEach((p) => byBay[p.bay].push(p));

  let yCursor = pad;
  data.bays.forEach((bay, bi) => {
    const bw = bay.width * scale, bh = bay.height * scale;
    const x0 = pad, y0 = yCursor + labelH;

    ctx.fillStyle = "#8b97a7";
    ctx.font = "12px -apple-system,Segoe UI,sans-serif";
    ctx.fillText(`Bay ${bi}  (${bay.width}×${bay.height})   ${byBay[bi].length} present`, x0, yCursor + 13);

    ctx.fillStyle = "#11161f";
    ctx.fillRect(x0, y0, bw, bh);
    ctx.strokeStyle = "#2a3140";
    ctx.lineWidth = 1;
    ctx.strokeRect(x0, y0, bw, bh);

    for (const p of byBay[bi]) {
      const tardy = p.exit > p.due;
      ctx.beginPath();
      const L0 = p.layers[0] || [];
      L0.forEach((v, k) => {
        const X = x0 + (p.x + v[0]) * scale;
        const Y = y0 + (bay.height - (p.y + v[1])) * scale; // flip y so up = up
        k === 0 ? ctx.moveTo(X, Y) : ctx.lineTo(X, Y);
      });
      ctx.closePath();
      ctx.fillStyle = color(p.block_id);
      ctx.globalAlpha = 0.85;
      ctx.fill();
      ctx.globalAlpha = 1;
      ctx.lineWidth = tardy ? 2 : 1;
      ctx.strokeStyle = tardy ? "#f85149" : "rgba(0,0,0,0.5)";
      ctx.stroke();
    }
    yCursor = y0 + bh + gap;
  });
}

// ---------- Gantt: one row per block, bars over time ----------
function drawGantt(canvas, data, time) {
  if (!canvas) return;
  const dpr = window.devicePixelRatio || 1;
  const cw = canvas.clientWidth, ch = canvas.clientHeight;
  if (!cw || !ch) return;
  canvas.width = cw * dpr; canvas.height = ch * dpr;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cw, ch);
  if (!data) return;

  const padL = 8, padR = 12, padT = 18, padB = 6;
  const H = Math.max(1, data.horizon);
  const sx = (t) => padL + (t / H) * (cw - padL - padR);
  const rows = [...data.placements].sort((a, b) => a.bay - b.bay || a.entry - b.entry);
  const rowH = Math.max(2, Math.min(7, (ch - padT - padB) / Math.max(1, rows.length)));

  ctx.fillStyle = "#8b97a7";
  ctx.font = "10px -apple-system,Segoe UI,sans-serif";
  const step = Math.max(1, Math.round(H / 10));
  for (let t = 0; t <= H; t += step) {
    const X = sx(t);
    ctx.fillRect(X, padT - 4, 1, 3);
    ctx.fillText(String(t), X + 2, padT - 6);
  }

  rows.forEach((p, i) => {
    const y = padT + i * rowH;
    const x1 = sx(p.entry), x2 = sx(p.exit);
    ctx.fillStyle = color(p.block_id);
    ctx.fillRect(x1, y, Math.max(1, x2 - x1), Math.max(1, rowH - 1));
    if (p.exit > p.due) {
      const xd = sx(p.due);
      ctx.fillStyle = "#f85149";
      ctx.fillRect(xd, y, Math.max(1, x2 - xd), Math.max(1, rowH - 1));
    }
  });

  const X = sx(time);
  ctx.strokeStyle = "#4cc2ff";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(X, padT - 6);
  ctx.lineTo(X, ch - padB);
  ctx.stroke();
}

export default function App() {
  const [manifest, setManifest] = useState([]);
  const [name, setName] = useState(null);
  const [data, setData] = useState(null);
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(4);
  const [view, setView] = useState("2d");
  const [baselineData, setBaselineData] = useState(null);

  const stageRef = useRef(null);    // sizing container for 2D
  const bayCanvas = useRef(null);   // 2D canvas
  const ganttBox = useRef(null);    // sizing container for gantt
  const ganttCanvas = useRef(null); // gantt canvas
  const cmpBox = useRef(null);      // sizing container for compare
  const baseCanvas = useRef(null);  // compare: baseline canvas
  const oursCanvas = useRef(null);  // compare: ours canvas

  const [bw, bh] = useElementSize(stageRef, view);
  const [gw, gh] = useElementSize(ganttBox, name);
  const [cmw, cmh] = useElementSize(cmpBox, view);

  useEffect(() => {
    fetch("/data/manifest.json")
      .then((r) => r.json())
      .then((mft) => { setManifest(mft); if (mft.length) setName(mft[0]); })
      .catch(() => setManifest([]));
  }, []);

  useEffect(() => {
    if (!name) return;
    setData(null);
    fetch(`/data/${name}.json`)
      .then((r) => r.json())
      .then((d) => { setData(d); setTime(0); setPlaying(false); });
  }, [name]);

  useEffect(() => {
    if (!name) { setBaselineData(null); return; }
    setBaselineData(null);
    fetch(`/data/${name}.baseline.json`)
      .then((r) => (r.ok ? r.json() : null))
      .then(setBaselineData)
      .catch(() => setBaselineData(null));
  }, [name]);

  useEffect(() => {
    if (!playing || !data) return;
    const hz = Math.max(data.horizon, view === "compare" && baselineData ? baselineData.horizon : 0);
    const id = setInterval(() => {
      setTime((t) => (t >= hz ? (setPlaying(false), hz) : t + 1));
    }, 1000 / speed);
    return () => clearInterval(id);
  }, [playing, speed, data, baselineData, view]);

  useEffect(() => {
    if (view === "2d") draw2D(bayCanvas.current, data, time);
  }, [data, time, view, bw, bh]);

  useEffect(() => {
    if (view !== "compare") return;
    draw2D(baseCanvas.current, baselineData, time);
    draw2D(oursCanvas.current, data, time);
  }, [view, data, baselineData, time, cmw, cmh]);

  useEffect(() => {
    drawGantt(ganttCanvas.current, data, time);
  }, [data, time, gw, gh]);

  const m = data?.metrics;
  const hzMax = view === "compare"
    ? Math.max(data?.horizon || 0, baselineData?.horizon || 0)
    : (data?.horizon || 0);
  const wparts = m ? [m.w_obj1, m.w_obj2, m.w_obj3] : [0, 0, 0];
  const wtot = wparts.reduce((a, b) => a + b, 0) || 1;
  const tardyCount = data ? data.placements.filter((p) => p.exit > p.due).length : 0;

  return (
    <div className="app">
      <header>
        <div className="brand">
          <img src="/logo.png" className="brand-logo" alt="Keeltide" />
          <div className="brand-text">
            <div className="brand-name">Keeltide</div>
            <div className="brand-tag">Pack the block. Beat the clock.</div>
          </div>
        </div>
        <select value={name || ""} onChange={(e) => setName(e.target.value)}>
          {manifest.map((n) => <option key={n} value={n}>{n}</option>)}
        </select>
        <div className="toggle">
          <button className={view === "2d" ? "on" : ""} onClick={() => setView("2d")}>2D top-view</button>
          <button className={view === "3d" ? "on" : ""} onClick={() => setView("3d")}>3D</button>
          <button className={view === "compare" ? "on" : ""} onClick={() => setView("compare")}>Compare</button>
        </div>
        <div className="spacer" />
        {m && (
          <div className="hint">
            objective <b style={{ color: "#e6edf3" }}>{Math.round(m.objective).toLocaleString()}</b>
            {"  ·  "}{data.n_blocks} blocks · {data.bays.length} bays · feasible {String(m.feasible)}
          </div>
        )}
      </header>

      <div className="main">
        {view === "compare" ? (
          <div className="stage cmp" ref={cmpBox}>
            <div className="cmp-pane" style={{ borderRight: "1px solid var(--border)" }}>
              <div className="cmp-label">
                Baseline (provided){" "}
                {baselineData
                  ? (baselineData.metrics.feasible
                      ? <span className="good">· obj {Math.round(baselineData.metrics.objective).toLocaleString()}</span>
                      : <span className="bad">· ✗ INFEASIBLE (stage {baselineData.metrics.stage})</span>)
                  : "· loading…"}
              </div>
              <canvas ref={baseCanvas} />
            </div>
            <div className="cmp-pane">
              <div className="cmp-label">
                Ours · v3 {m ? <span className="good">· obj {Math.round(m.objective).toLocaleString()}</span> : ""}
              </div>
              <canvas ref={oursCanvas} />
            </div>
          </div>
        ) : (
          <div className="stage" ref={stageRef}>
            {view === "2d"
              ? <canvas style={{ position: "absolute", inset: 0, width: "100%", height: "100%" }} ref={bayCanvas} />
              : <Scene3D data={data} time={time} />}
          </div>
        )}

        <div className="side">
          <div className="card">
            <h3>Objective breakdown</h3>
            {m ? (
              <>
                <div className="objbar">
                  <div className="seg-tard" style={{ width: `${(wparts[0] / wtot) * 100}%` }} />
                  <div className="seg-imb" style={{ width: `${(wparts[1] / wtot) * 100}%` }} />
                  <div className="seg-pref" style={{ width: `${(wparts[2] / wtot) * 100}%` }} />
                </div>
                <div className="legend">
                  <span><i style={{ background: "#f85149" }} />tardiness</span>
                  <span><i style={{ background: "#d29922" }} />imbalance</span>
                  <span><i style={{ background: "#4cc2ff" }} />preference</span>
                </div>
                <div style={{ marginTop: 10 }}>
                  <div className="kv"><span>w₁·Z₁ (tardiness)</span><span className="v">{Math.round(m.w_obj1).toLocaleString()}</span></div>
                  <div className="kv"><span>w₂·Z₂ (imbalance)</span><span className="v">{Math.round(m.w_obj2).toLocaleString()}</span></div>
                  <div className="kv"><span>w₃·Z₃ (preference)</span><span className="v">{Math.round(m.w_obj3).toLocaleString()}</span></div>
                  <div className="kv" style={{ borderTop: "1px solid #2a3140", marginTop: 6, paddingTop: 6 }}>
                    <span>Total</span><span className="v">{Math.round(m.objective).toLocaleString()}</span>
                  </div>
                </div>
              </>
            ) : <div className="hint">loading…</div>}
          </div>

          <div className="card">
            <h3>Raw components</h3>
            {m && (
              <>
                <div className="kv"><span>Z₁ total tardiness</span><span className="v">{m.obj1}</span></div>
                <div className="kv"><span>Z₂ imbalance</span><span className="v">{m.obj2}</span></div>
                <div className="kv"><span>Z₃ preference pen.</span><span className="v">{m.obj3}</span></div>
                <div className="kv"><span>tardy blocks</span><span className={"v " + (tardyCount ? "bad" : "good")}>{tardyCount}</span></div>
                <div className="kv"><span>horizon (days)</span><span className="v">{data.horizon}</span></div>
              </>
            )}
          </div>

          <div className="card">
            <h3>How to read</h3>
            <div className="hint">
              Scrub time to watch blocks enter/leave each bay. Co-present blocks never share a footprint —
              that's what guarantees crane &amp; collision feasibility. A red outline (2D / 3D) or red Gantt
              segment marks a block held past its due date (tardiness).
            </div>
          </div>
        </div>
      </div>

      <div className="controls">
        <button className="primary" onClick={() => setPlaying((p) => !p)}>{playing ? "❚❚ Pause" : "▶ Play"}</button>
        <button onClick={() => { setTime(0); setPlaying(false); }}>⟲ Reset</button>
        <input type="range" min={0} max={hzMax} value={time}
               onChange={(e) => { setPlaying(false); setTime(Number(e.target.value)); }} />
        <div className="time">day <b>{time}</b> / {hzMax}</div>
        <label className="hint">speed
          <input type="range" min={1} max={20} value={speed} style={{ width: 80, marginLeft: 6 }}
                 onChange={(e) => setSpeed(Number(e.target.value))} />
        </label>
      </div>

      <div className="gantt" ref={ganttBox}>
        <canvas style={{ width: "100%", height: "100%" }} ref={ganttCanvas} />
      </div>
    </div>
  );
}
