import streamlit as st
import pandas as pd
from sklearn.linear_model import LogisticRegression
import time


# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Student Predictor",
    page_icon="🚀",
    layout="centered"
)

# ---------------- ADVANCED CSS + ANIMATIONS ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Rajdhani:wght@300;400;600&display=swap');

/* ---- Full page background ---- */
html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
    background: linear-gradient(135deg, #0a0a1a 0%, #0d1b2a 40%, #0a1628 70%, #060d1a 100%) !important;
    min-height: 100vh;
}

[data-testid="stHeader"] {
    background: transparent !important;
}

[data-testid="stMain"] {
    background: transparent !important;
}

/* ---- Particle canvas ---- */
#particles-canvas {
    position: fixed;
    top: 0; left: 0;
    width: 100%; height: 100%;
    pointer-events: none;
    z-index: 0;
}

/* ---- Glow rings ---- */
.glow-ring {
    position: fixed;
    border-radius: 50%;
    border: 1px solid rgba(0,200,255,0.05);
    top: 50%; left: 50%;
    transform: translate(-50%, -50%);
    pointer-events: none;
    animation: pulseRing 4s ease-in-out infinite;
    z-index: 0;
}
@keyframes pulseRing {
    0%,100% { transform: translate(-50%,-50%) scale(1); opacity: 0.5; }
    50%      { transform: translate(-50%,-50%) scale(1.05); opacity: 1; }
}

/* ---- Hero title ---- */
.hero-title {
    font-family: 'Orbitron', monospace;
    font-size: clamp(24px, 5vw, 38px);
    font-weight: 900;
    color: #fff;
    text-align: center;
    letter-spacing: 2px;
    text-shadow: 0 0 30px rgba(0,200,255,0.7), 0 0 60px rgba(0,200,255,0.3);
    margin-bottom: 6px;
    animation: titleGlow 3s ease-in-out infinite;
}
@keyframes titleGlow {
    0%,100% { text-shadow: 0 0 30px rgba(0,200,255,0.7), 0 0 60px rgba(0,200,255,0.3); }
    50%      { text-shadow: 0 0 50px rgba(0,200,255,1),   0 0 90px rgba(120,80,255,0.5); }
}

.hero-sub {
    font-family: 'Rajdhani', sans-serif;
    font-size: 12px;
    text-align: center;
    color: rgba(0,200,255,0.6);
    letter-spacing: 6px;
    text-transform: uppercase;
    margin-bottom: 2rem;
}

/* ---- Glass card ---- */
.glass-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 20px;
    padding: 2rem 2rem 1.5rem;
    backdrop-filter: blur(20px);
    position: relative;
    overflow: hidden;
    margin-bottom: 1.5rem;
    animation: cardFadeIn 0.8s ease forwards;
}
.glass-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(0,200,255,0.5), transparent);
}
@keyframes cardFadeIn {
    from { opacity: 0; transform: translateY(20px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* ---- Slider labels ---- */
.slider-label {
    font-family: 'Rajdhani', sans-serif;
    font-size: 13px;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: rgba(255,255,255,0.6);
    margin-bottom: 4px;
}

/* ---- Streamlit slider overrides ---- */
[data-testid="stSlider"] > div > div > div > div {
    background: linear-gradient(90deg, #7850ff, #00c8ff) !important;
}
[data-testid="stSlider"] [role="slider"] {
    background: radial-gradient(circle, #00c8ff, #7850ff) !important;
    border: 2px solid rgba(255,255,255,0.3) !important;
    box-shadow: 0 0 12px rgba(0,200,255,0.8) !important;
    width: 22px !important;
    height: 22px !important;
}

/* ---- Predict button ---- */
[data-testid="stButton"] > button {
    font-family: 'Orbitron', monospace !important;
    font-size: 15px !important;
    font-weight: 700 !important;
    letter-spacing: 3px !important;
    text-transform: uppercase !important;
    color: #fff !important;
    background: linear-gradient(135deg, #7850ff, #00c8ff) !important;
    border: none !important;
    border-radius: 14px !important;
    height: 54px !important;
    width: 100% !important;
    box-shadow: 0 4px 20px rgba(120,80,255,0.5) !important;
    transition: all 0.3s !important;
    position: relative;
    overflow: hidden;
}
[data-testid="stButton"] > button:hover {
    transform: translateY(-3px) !important;
    box-shadow: 0 8px 30px rgba(120,80,255,0.7) !important;
}
[data-testid="stButton"] > button:active {
    transform: scale(0.97) !important;
}

/* ---- Pass result ---- */
.result-pass {
    background: rgba(0,255,120,0.06);
    border: 1px solid rgba(0,255,120,0.3);
    border-radius: 16px;
    padding: 1.5rem;
    text-align: center;
    animation: fadeSlide 0.6s ease forwards;
}
.result-pass .r-icon  { font-size: 52px; display:block; margin-bottom:10px; }
.result-pass .r-title {
    font-family: 'Orbitron', monospace;
    font-size: 22px; font-weight: 900;
    color: #00ff78;
    text-shadow: 0 0 20px rgba(0,255,120,0.6);
    margin-bottom: 6px;
}
.result-pass .r-msg { font-family:'Rajdhani',sans-serif; font-size:15px; color:rgba(255,255,255,0.6); letter-spacing:1px; }

/* ---- Fail result ---- */
.result-fail {
    background: rgba(255,60,60,0.06);
    border: 1px solid rgba(255,60,60,0.25);
    border-radius: 16px;
    padding: 1.5rem;
    text-align: center;
    animation: fadeSlide 0.6s ease forwards;
}
.result-fail .r-icon  { font-size: 52px; display:block; margin-bottom:10px; }
.result-fail .r-title {
    font-family: 'Orbitron', monospace;
    font-size: 22px; font-weight: 900;
    color: #ff4444;
    text-shadow: 0 0 20px rgba(255,60,60,0.6);
    margin-bottom: 6px;
}
.result-fail .r-msg { font-family:'Rajdhani',sans-serif; font-size:15px; color:rgba(255,255,255,0.6); letter-spacing:1px; }

@keyframes fadeSlide {
    from { opacity:0; transform:translateY(20px); }
    to   { opacity:1; transform:translateY(0); }
}

/* ---- Probability bar ---- */
.prob-wrap { margin-top: 1rem; }
.prob-header {
    display: flex; justify-content: space-between;
    font-family: 'Rajdhani',sans-serif; font-size:12px;
    color: rgba(255,255,255,0.5); margin-bottom:6px; letter-spacing:1px;
}
.prob-track {
    height: 8px; background: rgba(255,255,255,0.08);
    border-radius: 4px; overflow: hidden;
}
.prob-fill-pass {
    height: 100%; border-radius: 4px;
    background: linear-gradient(90deg, #00b050, #00ff78);
    box-shadow: 0 0 8px rgba(0,255,120,0.5);
    transition: width 1.2s cubic-bezier(0.4,0,0.2,1);
}
.prob-fill-fail {
    height: 100%; border-radius: 4px;
    background: linear-gradient(90deg, #cc0000, #ff4444);
    box-shadow: 0 0 8px rgba(255,60,60,0.4);
    transition: width 1.2s cubic-bezier(0.4,0,0.2,1);
}

/* ---- Chart section ---- */
.chart-wrap {
    background: rgba(0,0,0,0.3);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 16px;
    padding: 1.5rem;
    position: relative;
    margin-bottom: 1.5rem;
}
.chart-wrap::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; height: 1px;
    background: linear-gradient(90deg, transparent, rgba(120,80,255,0.5), transparent);
}
.chart-section-title {
    font-family: 'Rajdhani', sans-serif;
    font-size: 11px; letter-spacing: 4px;
    text-transform: uppercase;
    color: rgba(255,255,255,0.35);
    margin-bottom: 1rem;
}

/* ---- Plotly chart theme ---- */
[data-testid="stPlotlyChart"] {
    background: transparent !important;
}
.js-plotly-plot .plotly { background: transparent !important; }

/* ---- Footer ---- */
.footer-text {
    font-family: 'Rajdhani', sans-serif;
    font-size: 11px; letter-spacing: 3px;
    text-transform: uppercase;
    color: rgba(255,255,255,0.2);
    text-align: center; margin-top: 1rem;
}

/* ---- Hide streamlit branding ---- */
#MainMenu, footer, header { visibility: hidden; }

/* ---- Spinner override ---- */
[data-testid="stSpinner"] p {
    font-family: 'Orbitron', monospace !important;
    font-size: 12px !important;
    color: rgba(0,200,255,0.7) !important;
    letter-spacing: 2px !important;
}
</style>

<!-- Particle canvas -->
<canvas id="particles-canvas"></canvas>

<!-- Glow rings -->
<div class="glow-ring" style="width:500px;height:500px;animation-delay:0s;"></div>
<div class="glow-ring" style="width:700px;height:700px;animation-delay:1.3s;border-color:rgba(120,80,255,0.04);"></div>
<div class="glow-ring" style="width:300px;height:300px;animation-delay:2.6s;border-color:rgba(0,255,160,0.04);"></div>

<!-- Particle JS -->
<script>
(function(){
    const c = document.getElementById('particles-canvas');
    const ctx = c.getContext('2d');
    let W, H, pts = [];
    function resize(){
        W = c.width  = window.innerWidth;
        H = c.height = window.innerHeight;
    }
    resize();
    window.addEventListener('resize', resize);
    for(let i=0;i<70;i++){
        pts.push({
            x:Math.random()*1600, y:Math.random()*900,
            vx:(Math.random()-0.5)*0.35, vy:(Math.random()-0.5)*0.35,
            r:Math.random()*1.5+0.5,
            c:Math.random()>0.5?'rgba(0,200,255,':'rgba(120,80,255,'
        });
    }
    function draw(){
        ctx.clearRect(0,0,W,H);
        pts.forEach(p=>{
            p.x+=p.vx; p.y+=p.vy;
            if(p.x<0||p.x>W) p.vx*=-1;
            if(p.y<0||p.y>H) p.vy*=-1;
            ctx.beginPath();
            ctx.arc(p.x,p.y,p.r,0,Math.PI*2);
            ctx.fillStyle=p.c+'0.7)';
            ctx.fill();
        });
        for(let i=0;i<pts.length;i++){
            for(let j=i+1;j<pts.length;j++){
                const d=Math.hypot(pts[i].x-pts[j].x,pts[i].y-pts[j].y);
                if(d<130){
                    ctx.beginPath();
                    ctx.moveTo(pts[i].x,pts[i].y);
                    ctx.lineTo(pts[j].x,pts[j].y);
                    ctx.strokeStyle='rgba(0,200,255,'+(0.12*(1-d/130))+')';
                    ctx.lineWidth=0.5;
                    ctx.stroke();
                }
            }
        }
        requestAnimationFrame(draw);
    }
    draw();
})();
</script>
""", unsafe_allow_html=True)

# ---------------- DATASET ----------------
data = pd.DataFrame({
    "StudyHours":      [2,3,4,5,6,7,8,9,1,2,3,6,7,8,5],
    "Attendance":      [50,55,60,65,70,75,80,85,40,45,50,72,78,82,68],
    "AssignmentScore": [40,45,50,55,60,65,70,75,30,35,40,62,66,72,58],
    "Result":          [0,0,0,0,1,1,1,1,0,0,0,1,1,1,0]
})

# ---------------- TRAIN MODEL ----------------
X = data[["StudyHours","Attendance","AssignmentScore"]]
y = data["Result"]
model = LogisticRegression(max_iter=1000)
model.fit(X, y)

# ---------------- HERO ----------------
st.markdown('<div class="hero-title">🚀 AI STUDENT PREDICTOR</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Neural Outcome Engine v2.0</div>', unsafe_allow_html=True)

# ---------------- INPUT CARD ----------------
st.markdown('<div class="glass-card">', unsafe_allow_html=True)

st.markdown('<div class="slider-label">📘 STUDY HOURS</div>', unsafe_allow_html=True)
study = st.slider("", 0, 12, 5, key="study", label_visibility="collapsed")

st.markdown('<div class="slider-label">📊 ATTENDANCE (%)</div>', unsafe_allow_html=True)
attendance = st.slider("", 0, 100, 60, key="attend", label_visibility="collapsed")

st.markdown('<div class="slider-label">📝 ASSIGNMENT SCORE</div>', unsafe_allow_html=True)
assignment = st.slider("", 0, 100, 50, key="assign", label_visibility="collapsed")

st.markdown("</div>", unsafe_allow_html=True)

# ---------------- PREDICT ----------------
if st.button("⚡ PREDICT NOW"):
    with st.spinner("🔍 Analyzing neural patterns..."):
        time.sleep(1.2)

    input_df = pd.DataFrame(
        [[study, attendance, assignment]],
        columns=["StudyHours","Attendance","AssignmentScore"]
    )
    result = model.predict(input_df)[0]
    prob   = model.predict_proba(input_df)[0][1]
    pct    = int(round(prob * 100))

    if result == 1:
        st.markdown(f"""
        <div class="result-pass">
            <span class="r-icon">🎉</span>
            <div class="r-title">PASS — Outstanding!</div>
            <div class="r-msg">Your dedication is paying off. Keep it up!</div>
            <div class="prob-wrap">
                <div class="prob-header"><span>Pass Probability</span><span>{pct}%</span></div>
                <div class="prob-track"><div class="prob-fill-pass" style="width:{pct}%"></div></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.balloons()
    else:
        st.markdown(f"""
        <div class="result-fail">
            <span class="r-icon">📚</span>
            <div class="r-title">FAIL — Keep Pushing!</div>
            <div class="r-msg">Review your study habits. You can do better!</div>
            <div class="prob-wrap">
                <div class="prob-header"><span>Pass Probability</span><span>{pct}%</span></div>
                <div class="prob-track"><div class="prob-fill-fail" style="width:{pct}%"></div></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ---------------- CHART ----------------
st.markdown('<div class="chart-wrap">', unsafe_allow_html=True)
st.markdown('<div class="chart-section-title">📊 Dataset Insights</div>', unsafe_allow_html=True)

import plotly.graph_objects as go

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=list(range(1, len(data)+1)), y=data["StudyHours"],
    name="Study Hours", mode="lines+markers",
    line=dict(color="#00c8ff", width=2),
    marker=dict(size=7, color="#00c8ff", line=dict(color="#fff", width=1))
))
fig.add_trace(go.Scatter(
    x=list(range(1, len(data)+1)), y=data["Attendance"],
    name="Attendance", mode="lines+markers",
    line=dict(color="#7850ff", width=2),
    marker=dict(size=7, color="#7850ff", line=dict(color="#fff", width=1))
))
fig.add_trace(go.Scatter(
    x=list(range(1, len(data)+1)), y=data["AssignmentScore"],
    name="Assignment Score", mode="lines+markers",
    line=dict(color="#00ff78", width=2),
    marker=dict(size=7, color="#00ff78", line=dict(color="#fff", width=1))
))
fig.update_layout(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Rajdhani, sans-serif", color="rgba(255,255,255,0.6)", size=12),
    legend=dict(
        bgcolor="rgba(0,0,0,0.3)",
        bordercolor="rgba(255,255,255,0.1)",
        borderwidth=1,
        font=dict(size=11)
    ),
    xaxis=dict(
        gridcolor="rgba(255,255,255,0.05)",
        showline=False, zeroline=False,
        tickfont=dict(color="rgba(255,255,255,0.4)")
    ),
    yaxis=dict(
        gridcolor="rgba(255,255,255,0.05)",
        showline=False, zeroline=False,
        tickfont=dict(color="rgba(255,255,255,0.4)")
    ),
    margin=dict(l=10, r=10, t=10, b=10),
    height=260,
    hovermode="x unified"
)

st.plotly_chart(fig, use_container_width=True)
st.markdown("</div>", unsafe_allow_html=True)

# ---------------- FOOTER ----------------
st.markdown('<div class="footer-text">🔥 Advanced ML App · Built with Neural Intelligence</div>', unsafe_allow_html=True)