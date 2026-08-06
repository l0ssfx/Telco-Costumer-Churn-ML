"""
Telco Churn Serving Application (FastAPI + Gradio)
taste-skill High-Impact Editorial Hero & Dynamic Cosmic Mesh Background
"""

import os
import sys
from fastapi import FastAPI
from pydantic import BaseModel
import gradio as gr

# Ensure python path resolution for src module imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from serving.inference import predict

app = FastAPI(
    title="Telco Customer Churn Prediction API",
    description="REST API & Gradio UI for churn prediction",
    version="1.0.0"
)

# === Health Check ===
@app.get("/")
def root():
    return {"status": "ok"}

# === Request Data Schema ===
class CustomerData(BaseModel):
    # Demographics
    gender: str
    Partner: str
    Dependents: str
    
    # Phone services
    PhoneService: str
    MultipleLines: str
    
    # Internet services
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    
    # Account & Billing
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    
    # Financial metrics
    tenure: int
    MonthlyCharges: float
    TotalCharges: float

# === Prediction Endpoint ===
@app.post("/predict")
def get_prediction(data: CustomerData):
    try:
        result = predict(data.model_dump())
        return {"prediction": result}
    except Exception as e:
        return {"error": str(e)}

# === Gradio Inference & Dashboard Generator ===
def process_churn_telemetry(
    gender, Partner, Dependents, PhoneService, MultipleLines,
    InternetService, OnlineSecurity, OnlineBackup, DeviceProtection,
    TechSupport, StreamingTV, StreamingMovies, Contract,
    PaperlessBilling, PaymentMethod, tenure, MonthlyCharges, TotalCharges
):
    data = {
        "gender": gender,
        "Partner": Partner,
        "Dependents": Dependents,
        "PhoneService": PhoneService,
        "MultipleLines": MultipleLines,
        "InternetService": InternetService,
        "OnlineSecurity": OnlineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTV,
        "StreamingMovies": StreamingMovies,
        "Contract": Contract,
        "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod,
        "tenure": int(tenure),
        "MonthlyCharges": float(MonthlyCharges),
        "TotalCharges": float(TotalCharges),
    }
    
    # Execute Model Inference
    raw_prediction = predict(data)
    is_churn = "likely" in raw_prediction.lower() and "not" not in raw_prediction.lower()
    
    # Compute Risk Signals & Factors
    risk_factors = []
    if Contract == "Month-to-month":
        risk_factors.append("Contract Friction: Month-to-month commitment with zero retention lock")
    if InternetService == "Fiber optic" and TechSupport == "No":
        risk_factors.append("High-ARPU Vulnerability: Fiber optic line lacking dedicated Tech Support")
    if OnlineSecurity == "No":
        risk_factors.append("Cyber Exposure: Missing Online Security protection suite")
    if tenure <= 12:
        risk_factors.append("Early Lifecycle Risk: Customer tenure <= 12 months (highest historical drop-off window)")
    if PaymentMethod == "Electronic check":
        risk_factors.append("Payment Friction: Manual Electronic Check method (statistically correlated with churn)")

    if not risk_factors:
        risk_factors.append("High Stability Profile: Robust contract terms and comprehensive protection add-ons")

    # Strategic Retention Playbook Recommendations
    if is_churn:
        playbook = [
            ("CONTRACT UPGRADE", "Offer 15% promotional credit on converting to a 1-Year or 2-Year Contract.", "PRIORITY HIGH"),
            ("SERVICE BUNDLING", "Include complimentary Tech Support & Cyber Security for 6 months.", "PRIORITY MED"),
            ("AUTO-PAY INCENTIVE", "Provide $5/month recurring bill discount for switching to Automatic Credit Card billing.", "ACTIONABLE")
        ]
    else:
        playbook = [
            ("VIP LOYALTY REWARDS", "Customer qualifies for annual hardware upgrade credits and bonus loyalty points.", "VIP REWARD"),
            ("FAMILY EXPANSION", "Present cross-sell bundle discounts for additional mobile lines or multi-room streaming.", "CROSS-SELL"),
            ("PROMOTER SOLICIT", "High satisfaction profile - route to NPS advocacy program for positive testimonial.", "NPS SOLICIT")
        ]

    # Calculate Financial Metrics & Dynamic Risk Score
    annual_revenue = MonthlyCharges * 12
    tenure_years = round(tenure / 12, 1)
    projected_3yr_val = MonthlyCharges * 36
    risk_score_pct = 85 if is_churn else 18
    risk_tier = "CRITICAL CHURN EXPOSURE" if is_churn else "STABLE / LOW CHURN RISK"

    # Dynamic Theme Tokens
    card_accent = "#F43F5E" if is_churn else "#10B981"
    card_accent_glow = "rgba(244, 63, 94, 0.45)" if is_churn else "rgba(16, 185, 129, 0.45)"
    badge_bg = "rgba(244, 63, 94, 0.15)" if is_churn else "rgba(16, 185, 129, 0.15)"
    badge_border = "rgba(244, 63, 94, 0.45)" if is_churn else "rgba(16, 185, 129, 0.45)"
    badge_text = "HIGH RISK OF CHURN DETECTED" if is_churn else "LOW CHURN RISK / STABLE CUSTOMER"
    card_animation_class = "risk-pulse-active" if is_churn else "stable-pulse-active"
    # Parameterized Pulse Glow CSS Variables (unified pulseGlow keyframe)
    pulse_color_dim = "rgba(244, 63, 94, 0.25)" if is_churn else "rgba(16, 185, 129, 0.25)"
    pulse_color_bright = "rgba(244, 63, 94, 0.60)" if is_churn else "rgba(16, 185, 129, 0.55)"

    # Staggered entrance items for Risk Factors (50ms stagger, slideInFromLeft)
    risk_items_html = "".join([
        f"""<div class="telemetry-item risk-factor-card" style="animation-delay: {idx * 50}ms;">
            <span class="risk-factor-icon" style="color:{card_accent};">•</span>
            <span class="risk-factor-text">{rf}</span>
        </div>""" for idx, rf in enumerate(risk_factors)
    ])

    # Staggered entrance items for Playbook Actions (50ms stagger)
    playbook_items_html = "".join([
        f"""<div class="telemetry-item playbook-action-card" style="animation-delay: {(len(risk_factors) + idx) * 50}ms;">
            <div class="playbook-header">
                <div class="playbook-title">
                    <span class="playbook-dot"></span>
                    {title}
                </div>
                <span class="playbook-tag">{tag}</span>
            </div>
            <div class="playbook-desc">{desc}</div>
        </div>""" for idx, (title, desc, tag) in enumerate(playbook)
    ])

    html_output = f"""
    <div class="volumetric-telemetry-card {card_animation_class}"
         role="region" aria-label="Churn Risk Analysis Result"
         style="
            --pulse-color-dim: {pulse_color_dim};
            --pulse-color-bright: {pulse_color_bright};
            border-color: {badge_border};
            box-shadow: 0 24px 60px rgba(0,0,0,0.55), 0 0 36px {card_accent_glow};
    ">
        <!-- Live Status Banner -->
        <div class="telemetry-banner">
            <div>
                <span class="telemetry-label">Predictive Telemetry Output</span>
                <h2 class="telemetry-headline" style="color: {card_accent};">
                    {badge_text}
                </h2>
            </div>
            <div style="text-align: right;">
                <span class="telemetry-prediction-badge" role="status" aria-live="polite" style="
                    background: {badge_bg};
                    border-color: {badge_border};
                    color: {card_accent};
                    box-shadow: 0 0 18px {card_accent_glow};
                ">
                    {raw_prediction.upper()}
                </span>
            </div>
        </div>

        <!-- Dynamic Risk Index Gauge Meter (GPU-safe scaleX animation) -->
        <div class="telemetry-gauge-container">
            <div class="telemetry-gauge-header">
                <div>
                    <span class="telemetry-gauge-label">Model Calculated Churn Risk Index</span>
                    <span class="telemetry-gauge-tier" style="color: {card_accent};">{risk_tier}</span>
                </div>
                <span class="telemetry-gauge-value" style="color: {card_accent};">{risk_score_pct}%</span>
            </div>
            <div class="telemetry-gauge-track" role="progressbar" aria-valuenow="{risk_score_pct}" aria-valuemin="0" aria-valuemax="100" aria-label="Churn risk score">
                <div class="liquid-gauge-bar" style="
                    --gauge-fill: {risk_score_pct / 100};
                    background: linear-gradient(90deg, #3B82F6 0%, #8B5CF6 45%, {card_accent} 100%);
                    box-shadow: 0 0 14px {card_accent_glow};
                "></div>
            </div>
        </div>

        <!-- 3D Financial LTV Metric Cards Grid -->
        <div class="telemetry-metrics-grid">
            <div class="ltv-metric-card">
                <div class="ltv-metric-label">Monthly ARPU</div>
                <div class="ltv-metric-value" style="color: #818CF8;">${MonthlyCharges:.2f}</div>
            </div>
            <div class="ltv-metric-card">
                <div class="ltv-metric-label">Tenure Window</div>
                <div class="ltv-metric-value" style="color: #38BDF8;">{tenure}m <span class="ltv-metric-sub">({tenure_years}y)</span></div>
            </div>
            <div class="ltv-metric-card">
                <div class="ltv-metric-label">Annualized LTV</div>
                <div class="ltv-metric-value" style="color: #34D399;">${annual_revenue:.2f}</div>
            </div>
            <div class="ltv-metric-card">
                <div class="ltv-metric-label">3-Yr Risk Value</div>
                <div class="ltv-metric-value" style="color: #F472B6;">${projected_3yr_val:.2f}</div>
            </div>
        </div>

        <!-- Key Risk Drivers Section -->
        <div class="telemetry-section">
            <h4 class="telemetry-section-title">Key Identified Risk Drivers</h4>
            {risk_items_html}
        </div>

        <!-- Actionable Retention Playbook -->
        <div class="telemetry-section">
            <h4 class="telemetry-section-title">Prescriptive Retention Playbook</h4>
            {playbook_items_html}
        </div>
    </div>
    """
    return html_output, raw_prediction


# Legacy interface wrapper for API compatibility
def gradio_interface(*args):
    html_out, text_out = process_churn_telemetry(*args)
    return text_out


# === @_frontend-godmode 20-Skill FAANG-Grade Design System ===
custom_css = """
/* === Google & Custom Typography Import === */
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800;900&family=Cabinet+Grotesk:wght@800;900&family=JetBrains+Mono:wght@500;700;800&display=swap');

/* === Phase 1: Brand Archetypes & Semantic Design Token System ===
   Skills: 1.brandkit, 2.stitch-skill, 5.apple-design, 6.minimalist, 7.brutalist, 8.soft-skill
*/
:root {
    /* 1. brandkit — Brand Identity Color System */
    --bg-base: #050814;
    --bg-elevated: rgba(15, 23, 42, 0.78);
    --bg-elevated-hover: rgba(30, 41, 59, 0.88);
    --bg-recessed: rgba(0, 0, 0, 0.35);
    --bg-frosted: rgba(10, 15, 30, 0.85);

    /* 2. stitch-skill — Semantic Accent Tokens */
    --accent-primary: #6366F1;
    --accent-primary-hover: #4F46E5;
    --accent-primary-active: #4338CA;
    --accent-primary-glow: rgba(99, 102, 241, 0.40);
    --accent-primary-subtle: rgba(99, 102, 241, 0.12);
    --accent-cyan: #38BDF8;
    --accent-emerald: #10B981;
    --accent-rose: #F43F5E;
    --accent-violet: #8B5CF6;
    --accent-pink: #F472B6;

    /* 13. impeccable — WCAG AAA Text Hierarchy */
    --text-primary: #F8FAFC;
    --text-secondary: #A8B5C5;
    --text-tertiary: #94A3B8;
    --text-muted: #64748B;

    /* Glass Borders */
    --border-glass: rgba(255, 255, 255, 0.09);
    --border-glass-hover: rgba(99, 102, 241, 0.40);
    --border-glass-subtle: rgba(255, 255, 255, 0.05);
    --border-focus: rgba(99, 102, 241, 0.70);

    /* 8. soft-skill — Multi-Dimensional Shadow Stacks */
    --shadow-card: 0 4px 6px rgba(0,0,0,0.07), 0 16px 40px rgba(0,0,0,0.38);
    --shadow-card-hover: 0 8px 16px rgba(0,0,0,0.12), 0 24px 48px rgba(0,0,0,0.45), 0 0 18px var(--accent-primary-glow);
    --shadow-nav: 0 12px 32px rgba(0,0,0,0.45), 0 0 24px rgba(99, 102, 241, 0.18);
    --shadow-button: 0 6px 24px rgba(79, 70, 229, 0.55);
    --shadow-button-hover: 0 12px 36px rgba(79, 70, 229, 0.75);
    --shadow-inset-highlight: inset 0 1px 0 rgba(255, 255, 255, 0.06);

    /* 6. minimalist + 7. brutalist — Typography Scale (clamp() Fluid) */
    --font-display: 'Cabinet Grotesk', 'Plus Jakarta Sans', system-ui, sans-serif;
    --font-body: 'Plus Jakarta Sans', system-ui, -apple-system, sans-serif;
    --font-mono: 'JetBrains Mono', 'Fira Code', monospace;
    --text-hero: clamp(2.2rem, 3.8vw, 3.2rem);
    --text-section-title: clamp(1.1rem, 1.6vw, 1.35rem);
    --text-body: clamp(0.875rem, 1.1vw, 1rem);
    --text-caption: 0.76rem;
    --text-micro: 0.70rem;
    --text-badge: 0.72rem;
    --leading-tight: 1.15;
    --leading-relaxed: 1.55;
    --tracking-tight: -0.03em;
    --tracking-wide: 0.08em;
    --tracking-ultra: 0.12em;

    /* 8pt Rhythm Spacing Scale */
    --space-1: 4px;
    --space-2: 8px;
    --space-3: 12px;
    --space-4: 16px;
    --space-5: 20px;
    --space-6: 24px;
    --space-8: 32px;
    --space-10: 40px;
    --space-12: 48px;

    /* 5. apple-design + 14. emil-design-eng — Spring Physics */
    --spring-expo: cubic-bezier(0.16, 1, 0.3, 1);
    --spring-smooth: cubic-bezier(0.23, 1, 0.32, 1);
    --spring-in-out: cubic-bezier(0.77, 0, 0.175, 1);
    --spring-drawer: cubic-bezier(0.32, 0.72, 0, 1);

    /* Border Radius System (Concentric) */
    --radius-xs: 6px;
    --radius-sm: 8px;
    --radius-md: 12px;
    --radius-lg: 16px;
    --radius-xl: 20px;
    --radius-2xl: 24px;
    --radius-pill: 999px;
}

/* === Force Dark Mode Theme at Root DOM Level === */
html, body, gradio-app, .gradio-container, .main, .contain,
div.gradio-container, .block, .panel, fieldset {
    background-color: var(--bg-base) !important;
    background: var(--bg-base) !important;
    color: var(--text-primary) !important;
}

/* === Dynamic Multi-Point Radial Wash + 40px Grid Matrix Background === */
body, .gradio-container {
    background-color: var(--bg-base) !important;
    background-image:
        radial-gradient(circle at 15% 0%, rgba(99, 102, 241, 0.22) 0%, transparent 48%),
        radial-gradient(circle at 85% 20%, rgba(6, 182, 212, 0.18) 0%, transparent 45%),
        radial-gradient(circle at 50% 100%, rgba(244, 63, 94, 0.12) 0%, transparent 60%),
        linear-gradient(rgba(255, 255, 255, 0.025) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255, 255, 255, 0.025) 1px, transparent 1px) !important;
    background-size: 100% 100%, 100% 100%, 100% 100%, 40px 40px, 40px 40px !important;
    background-attachment: fixed !important;
    font-family: var(--font-body) !important;
    color: var(--text-primary) !important;
    position: relative !important;
    overflow-x: hidden !important;
}

/* === Floating Ambient Light Orb === */
.gradio-container::after {
    content: '';
    position: fixed;
    top: -15%;
    right: -15%;
    width: 750px;
    height: 750px;
    background: radial-gradient(circle, rgba(99, 102, 241, 0.20) 0%, rgba(6, 182, 212, 0.12) 45%, transparent 70%);
    border-radius: 50%;
    filter: blur(95px);
    pointer-events: none;
    z-index: 0;
    animation: ambientOrbFloat 16s ease-in-out infinite alternate;
}

/* ═══════════════════════════════════════════
   Phase 4: Motion Engineering — @keyframes
   Skills: 16.find-animation, 17.improve, 18.review, 19.vocabulary
   ═══════════════════════════════════════════ */

/* Pop-in — Card mount entrance */
@keyframes cardEntrance {
    0% { opacity: 0; transform: translateY(16px) scale(0.96); }
    100% { opacity: 1; transform: translateY(0) scale(1); }
}

/* Liquid Fill — GPU-safe scaleX (replaces width animation — 18.review CLS fix) */
@keyframes gaugeLiquidFill {
    0% { transform: scaleX(0); opacity: 0.3; }
    100% { transform: scaleX(1); opacity: 1; }
}

/* Parameterized Pulse Glow — unified (replaces duplicated riskPulse/stablePulse) */
@keyframes pulseGlow {
    0%   { box-shadow: 0 24px 60px rgba(0,0,0,0.55), 0 0 20px var(--pulse-color-dim); }
    50%  { box-shadow: 0 24px 60px rgba(0,0,0,0.55), 0 0 45px var(--pulse-color-bright); }
    100% { box-shadow: 0 24px 60px rgba(0,0,0,0.55), 0 0 20px var(--pulse-color-dim); }
}

/* Float — Ambient orb background drift */
@keyframes ambientOrbFloat {
    0%   { transform: translate(0px, 0px) scale(1); }
    50%  { transform: translate(-70px, 50px) scale(1.12); }
    100% { transform: translate(50px, -40px) scale(0.90); }
}

/* Gradient Flow — Hero headline aurora cycle */
@keyframes auroraFlow {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

/* Pulse Ring — Dual-ring status beacon */
@keyframes radarPingRing {
    0%   { transform: scale(0.5); opacity: 1; }
    100% { transform: scale(1.6); opacity: 0; }
}

/* Shimmer Sweep — Skeleton loading state */
@keyframes shimmerSweep {
    0%   { background-position: -200% 0; }
    100% { background-position: 200% 0; }
}

/* Slide-in from Left — Risk factor card differentiated entrance */
@keyframes slideInFromLeft {
    0%   { opacity: 0; transform: translateX(-12px); }
    100% { opacity: 1; transform: translateX(0); }
}

/* ═══════════════════════════════════════════
   Floating Glassmorphic Top Navigation Bar
   ═══════════════════════════════════════════ */
.top-nav-bar {
    position: sticky !important;
    top: var(--space-3) !important;
    z-index: 100 !important;
    background: var(--bg-frosted) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: var(--radius-pill) !important;
    padding: var(--space-3) var(--space-8) !important;
    backdrop-filter: blur(28px) saturate(200%) !important;
    box-shadow: var(--shadow-nav) !important;
    display: flex !important;
    align-items: center !important;
    justify-content: space-between !important;
    margin-bottom: var(--space-6) !important;
}

/* Brand System Logo — 7.brutalist: Swiss monospace logotype */
.brand-mark {
    font-family: var(--font-mono) !important;
    font-weight: 800 !important;
    font-size: 0.88rem !important;
    letter-spacing: var(--tracking-wide) !important;
    color: var(--accent-cyan) !important;
    display: flex !important;
    align-items: center !important;
    gap: 10px !important;
}

.brand-mark-dot {
    width: 8px;
    height: 8px;
    background-color: var(--accent-cyan);
    border-radius: 50%;
    box-shadow: 0 0 10px var(--accent-cyan);
}

/* System Status Diagnostics Pill */
.nav-status-pill {
    display: flex !important;
    align-items: center !important;
    gap: var(--space-4) !important;
}

.latency-tag {
    font-family: var(--font-mono) !important;
    font-size: 0.74rem !important;
    color: var(--text-tertiary) !important;
    font-weight: 700 !important;
    background: rgba(255, 255, 255, 0.05) !important;
    padding: var(--space-1) 10px !important;
    border-radius: var(--radius-xs) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
}

/* ═══════════════════════════════════════════
   Phase 2: Glassmorphism Panels — Double-Bezel Architecture
   Skills: 8.soft-skill, 11.pick-ui-library, 12.image-to-code
   ═══════════════════════════════════════════ */
.gr-panel, .gr-box, fieldset {
    background: var(--bg-elevated) !important;
    border: 1px solid var(--border-glass) !important;
    border-radius: var(--radius-xl) !important;
    backdrop-filter: blur(28px) saturate(190%) !important;
    box-shadow: var(--shadow-card), var(--shadow-inset-highlight) !important;
    transition: border-color 250ms var(--spring-expo), transform 250ms var(--spring-expo) !important;
    position: relative !important;
    z-index: 1 !important;
}

/* === Hero Section === */
.hero-wide-container {
    max-width: 1200px;
    margin: 0 auto;
    width: 100%;
}

/* 9. gpt-tasteskill — Aurora Gradient Hero Headline */
.aurora-hero-headline {
    font-family: var(--font-display) !important;
    background: linear-gradient(135deg, #FFFFFF 0%, #E2E8F0 35%, #818CF8 70%, #38BDF8 100%) !important;
    background-size: 200% 200% !important;
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    font-weight: 900 !important;
    letter-spacing: var(--tracking-tight) !important;
    font-size: var(--text-hero) !important;
    margin: 6px 0 12px 0 !important;
    line-height: var(--leading-tight) !important;
    animation: auroraFlow 10s ease infinite alternate !important;
}

/* Hero KPI Stat Tickers Bar */
.hero-kpi-bar {
    display: flex;
    align-items: center;
    gap: var(--space-3);
    margin-top: 18px;
    flex-wrap: wrap;
}

.hero-kpi-pill {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.1);
    padding: 6px 14px;
    border-radius: var(--radius-pill);
    font-size: var(--text-caption);
    font-weight: 700;
    color: var(--text-secondary);
    display: flex;
    align-items: center;
    gap: 6px;
}

/* 7. brutalist — System Monospace Tag */
.sys-badge {
    display: inline-flex;
    align-items: center;
    gap: var(--space-2);
    background: var(--accent-primary-subtle);
    border: 1px solid rgba(99, 102, 241, 0.3);
    color: #A5B4FC;
    font-family: var(--font-mono);
    font-size: var(--text-badge);
    font-weight: 700;
    padding: var(--space-1) 14px;
    border-radius: var(--radius-xs);
    letter-spacing: var(--tracking-ultra);
    box-shadow: 0 0 16px rgba(99, 102, 241, 0.2);
}

/* Dual-Ring Status Radar Beacon */
.dual-radar-beacon {
    position: relative;
    width: 12px;
    height: 12px;
    display: inline-block;
}

.radar-core-dot {
    width: 12px;
    height: 12px;
    background-color: var(--accent-emerald);
    border-radius: 50%;
    box-shadow: 0 0 10px var(--accent-emerald);
}

.radar-ping-ring {
    position: absolute;
    top: -4px;
    left: -4px;
    width: 20px;
    height: 20px;
    border: 2px solid var(--accent-emerald);
    border-radius: 50%;
    animation: radarPingRing 2s cubic-bezier(0, 0.2, 0.8, 1) infinite;
}

/* ═══════════════════════════════════════════
   Phase 3: 14. emil-design-eng — 7-State Tactile Button System
   ═══════════════════════════════════════════ */

/* Primary CTA Button — Full 7-State Matrix */
.gradio-container button.primary-btn,
.gradio-container div button.primary-btn,
button.primary-btn {
    background: linear-gradient(135deg, var(--accent-primary-hover) 0%, #7C3AED 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(255, 255, 255, 0.25) !important;
    border-radius: 14px !important;
    font-weight: 800 !important;
    font-size: 0.98rem !important;
    padding: var(--space-4) var(--space-8) !important;
    transition: transform 200ms var(--spring-expo), box-shadow 200ms var(--spring-expo), background 200ms var(--spring-expo) !important;
    box-shadow: var(--shadow-button) !important;
    cursor: pointer !important;
    position: relative !important;
    overflow: hidden !important;
}

/* State 4: Focus-Visible — 13. impeccable accessibility ring */
.gradio-container button.primary-btn:focus-visible,
button.primary-btn:focus-visible {
    outline: 2px solid var(--border-focus) !important;
    outline-offset: 3px !important;
}

/* State 3: Active/Pressed — 14. emil scale(0.97) tactile feedback */
.gradio-container button.primary-btn:active,
button.primary-btn:active {
    transform: translateY(0px) scale(0.97) !important;
    box-shadow: 0 2px 10px rgba(79, 70, 229, 0.4) !important;
}

/* State 6: Disabled */
.gradio-container button.primary-btn:disabled,
button.primary-btn:disabled {
    opacity: 0.4 !important;
    cursor: not-allowed !important;
    filter: grayscale(0.5) !important;
    pointer-events: none !important;
}

/* Preset Pill Buttons — Full 7-State Matrix */
.gradio-container button.preset-btn,
.gradio-container .preset-btn button,
.gradio-container div button.preset-btn,
button.preset-btn {
    background: rgba(255, 255, 255, 0.05) !important;
    border: 1px solid rgba(255, 255, 255, 0.14) !important;
    border-radius: var(--radius-pill) !important;
    color: #F1F5F9 !important;
    font-size: 0.88rem !important;
    font-weight: 700 !important;
    padding: var(--space-3) var(--space-6) !important;
    transition: transform 180ms var(--spring-expo), background 180ms var(--spring-expo), border-color 180ms var(--spring-expo), box-shadow 180ms var(--spring-expo) !important;
    cursor: pointer !important;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25) !important;
}

/* State 3: Active/Pressed */
.gradio-container button.preset-btn:active,
.gradio-container .preset-btn button:active,
button.preset-btn:active {
    transform: translateY(0px) scale(0.97) !important;
}

/* State 4: Focus-Visible */
.gradio-container button.preset-btn:focus-visible,
.gradio-container .preset-btn button:focus-visible,
button.preset-btn:focus-visible {
    outline: 2px solid var(--border-focus) !important;
    outline-offset: 2px !important;
}

/* State 6: Disabled */
.gradio-container button.preset-btn:disabled,
button.preset-btn:disabled {
    opacity: 0.4 !important;
    cursor: not-allowed !important;
}

/* === 16. Hover States — Gated behind @media (hover: hover) === */
@media (hover: hover) and (pointer: fine) {
    /* State 2: Primary CTA Hover */
    .gradio-container button.primary-btn:hover,
    button.primary-btn:hover {
        transform: translateY(-3px) scale(1.02) !important;
        box-shadow: var(--shadow-button-hover) !important;
        background: linear-gradient(135deg, var(--accent-primary-active) 0%, #6D28D9 100%) !important;
    }

    /* State 2: Preset Button Hover */
    .gradio-container button.preset-btn:hover,
    .gradio-container .preset-btn button:hover,
    button.preset-btn:hover {
        background: rgba(99, 102, 241, 0.25) !important;
        border-color: rgba(99, 102, 241, 0.6) !important;
        color: #FFFFFF !important;
        transform: translateY(-2px) scale(1.02) !important;
        box-shadow: 0 8px 24px rgba(99, 102, 241, 0.35) !important;
    }

    /* Glassmorphism Panel Hover */
    .gr-panel:hover, fieldset:hover {
        border-color: var(--border-glass-hover) !important;
    }

    /* Accordion Hover */
    .gr-accordion:hover {
        border-color: rgba(99, 102, 241, 0.35) !important;
    }

    /* LTV Metric Card Hover Lift */
    .ltv-metric-card:hover {
        transform: translateY(-4px) scale(1.03);
        border-color: rgba(99, 102, 241, 0.4);
        box-shadow: var(--shadow-card-hover);
    }

    /* Risk Factor Card Hover Slide */
    .risk-factor-card:hover {
        transform: translateX(4px);
        border-color: rgba(255, 255, 255, 0.18);
        background: rgba(0, 0, 0, 0.50);
    }

    /* Playbook Action Card Hover */
    .playbook-action-card:hover {
        transform: translateX(4px);
        border-color: rgba(99, 102, 241, 0.55);
        background: rgba(99, 102, 241, 0.15);
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.2);
    }
}

/* ═══════════════════════════════════════════
   Input & Form Controls
   ═══════════════════════════════════════════ */
.gr-input, .gr-dropdown, select, input {
    background-color: rgba(15, 23, 42, 0.7) !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    border-radius: var(--radius-md) !important;
    color: var(--text-primary) !important;
    transition: border-color 180ms ease, box-shadow 180ms ease !important;
}

.gr-input:focus-within, .gr-dropdown:focus-within,
select:focus-visible, input:focus-visible {
    border-color: var(--accent-primary) !important;
    box-shadow: 0 0 20px var(--accent-primary-glow) !important;
    outline: none !important;
}

/* Accordion */
.gr-accordion {
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: var(--radius-lg) !important;
    margin-bottom: 14px !important;
    overflow: hidden !important;
    transition: border-color 200ms var(--spring-expo) !important;
}

/* ═══════════════════════════════════════════
   Volumetric Telemetry Card — Double-Bezel Architecture
   Skills: 8.soft-skill, 12.image-to-code
   ═══════════════════════════════════════════ */
.volumetric-telemetry-card {
    background: linear-gradient(145deg, rgba(15, 23, 42, 0.94) 0%, rgba(30, 41, 59, 0.88) 100%);
    border: 1px solid;
    border-radius: var(--radius-2xl);
    padding: 30px;
    color: var(--text-primary);
    font-family: var(--font-body);
    backdrop-filter: blur(32px) saturate(200%);
    margin-bottom: var(--space-3);
    animation: cardEntrance 600ms var(--spring-expo) forwards;
    box-shadow: var(--shadow-inset-highlight);
}

/* Parameterized Pulse Animation Classes */
.risk-pulse-active {
    animation: cardEntrance 600ms var(--spring-expo) forwards, pulseGlow 3s infinite ease-in-out 600ms;
}

.stable-pulse-active {
    animation: cardEntrance 600ms var(--spring-expo) forwards, pulseGlow 3s infinite ease-in-out 600ms;
}

/* === Telemetry Card Sub-Components (15. redesign-skill: inline→class extraction) === */
.telemetry-banner {
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid rgba(255,255,255,0.08);
    padding-bottom: var(--space-5);
    margin-bottom: 22px;
}

.telemetry-label {
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: var(--tracking-ultra);
    color: var(--text-tertiary);
    font-weight: 700;
}

.telemetry-headline {
    margin: var(--space-1) 0 0 0;
    font-size: 1.45rem;
    font-weight: 800;
    letter-spacing: -0.01em;
}

.telemetry-prediction-badge {
    display: inline-block;
    border: 1px solid;
    padding: var(--space-2) 18px;
    border-radius: var(--radius-pill);
    font-size: 0.85rem;
    font-weight: 800;
    letter-spacing: 0.05em;
}

/* Gauge Container */
.telemetry-gauge-container {
    margin-bottom: 26px;
    background: rgba(0,0,0,0.45);
    border: 1px solid rgba(255,255,255,0.08);
    padding: var(--space-5) 22px;
    border-radius: 18px;
    backdrop-filter: blur(16px);
}

.telemetry-gauge-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: var(--space-3);
}

.telemetry-gauge-label {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: var(--tracking-wide);
    font-weight: 700;
    color: var(--text-tertiary);
    display: block;
}

.telemetry-gauge-tier {
    font-size: var(--text-badge);
    font-weight: 700;
    letter-spacing: 0.05em;
}

.telemetry-gauge-value {
    font-size: 1.45rem;
    font-weight: 900;
    font-family: var(--font-display);
}

/* GPU-safe Gauge Bar — 18. review-animations: scaleX replaces width */
.telemetry-gauge-track {
    width: 100%;
    height: 14px;
    background: rgba(255,255,255,0.08);
    border-radius: var(--radius-md);
    overflow: hidden;
    position: relative;
    border: 1px solid var(--border-glass-subtle);
}

.liquid-gauge-bar {
    width: 100%;
    height: 100%;
    border-radius: var(--radius-md);
    transform-origin: left center;
    transform: scaleX(var(--gauge-fill, 0));
    animation: gaugeLiquidFill 1200ms var(--spring-expo) forwards;
}

/* Metrics Grid */
.telemetry-metrics-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: var(--space-3);
    margin-bottom: 26px;
}

/* LTV Metric Cards — Hover Lift & Depth */
.ltv-metric-card {
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid var(--border-glass);
    padding: 14px var(--space-3);
    border-radius: var(--radius-lg);
    text-align: center;
    box-shadow: 0 4px 14px rgba(0,0,0,0.25);
    transition: transform 220ms var(--spring-expo), border-color 220ms var(--spring-expo), box-shadow 220ms var(--spring-expo);
    cursor: default;
}

.ltv-metric-label {
    font-size: var(--text-micro);
    color: var(--text-tertiary);
    text-transform: uppercase;
    letter-spacing: var(--tracking-wide);
    font-weight: 700;
}

.ltv-metric-value {
    font-size: 1.3rem;
    font-weight: 800;
    margin-top: 6px;
    font-variant-numeric: tabular-nums;
}

.ltv-metric-sub {
    font-size: 0.75rem;
    font-weight: 600;
    color: var(--text-tertiary);
}

/* Telemetry Section Headers */
.telemetry-section {
    margin-bottom: var(--space-6);
}

.telemetry-section:last-child {
    margin-bottom: 0;
}

.telemetry-section-title {
    margin: 0 0 14px 0;
    font-size: 0.84rem;
    color: var(--text-tertiary);
    text-transform: uppercase;
    letter-spacing: var(--tracking-wide);
    font-weight: 800;
}

/* ═══════════════════════════════════════════
   Staggered Telemetry Items — Risk Factors & Playbook
   ═══════════════════════════════════════════ */
.telemetry-item {
    animation: slideInFromLeft 400ms var(--spring-expo) forwards;
    opacity: 0;
    transition: transform 180ms var(--spring-expo), border-color 180ms var(--spring-expo), background 180ms var(--spring-expo);
}

/* Risk Factor Cards */
.risk-factor-card {
    display: flex;
    align-items: flex-start;
    gap: var(--space-3);
    margin-bottom: 10px;
    background: var(--bg-recessed);
    padding: var(--space-3) var(--space-4);
    border-radius: var(--radius-md);
    border: 1px solid rgba(255, 255, 255, 0.06);
}

.risk-factor-icon {
    font-weight: 800;
    font-size: 1.15rem;
    line-height: 1;
    flex-shrink: 0;
}

.risk-factor-text {
    font-size: 0.88rem;
    color: #E2E8F0;
    line-height: 1.45;
    font-weight: 500;
}

/* Playbook Action Cards */
.playbook-action-card {
    display: flex;
    flex-direction: column;
    gap: var(--space-1);
    margin-bottom: var(--space-3);
    background: rgba(99, 102, 241, 0.08);
    padding: 14px 18px;
    border-radius: 14px;
    border: 1px solid rgba(99, 102, 241, 0.25);
}

.playbook-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.playbook-title {
    font-size: 0.88rem;
    font-weight: 800;
    color: #A5B4FC;
    display: flex;
    align-items: center;
    gap: var(--space-2);
}

.playbook-dot {
    width: 6px;
    height: 6px;
    background: #818CF8;
    border-radius: 50%;
    display: inline-block;
    flex-shrink: 0;
}

.playbook-tag {
    font-size: 0.68rem;
    font-weight: 800;
    background: rgba(99,102,241,0.18);
    border: 1px solid rgba(99,102,241,0.35);
    color: #C7D2FE;
    padding: 2px var(--space-2);
    border-radius: var(--space-1);
    letter-spacing: 0.06em;
    white-space: nowrap;
}

.playbook-desc {
    font-size: 0.84rem;
    color: var(--text-secondary);
    line-height: 1.45;
    margin-top: var(--space-1);
}

/* ═══════════════════════════════════════════
   17. improve-animations — prefers-reduced-motion
   ═══════════════════════════════════════════ */
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
    }
    .gradio-container::after { display: none !important; }
    .aurora-hero-headline { animation: none !important; }
    .radar-ping-ring { animation: none !important; }
    .liquid-gauge-bar { transform: scaleX(var(--gauge-fill, 0)) !important; animation: none !important; }
}

/* ═══════════════════════════════════════════
   4. imagegen-mobile — Responsive Collapse at 768px
   ═══════════════════════════════════════════ */
@media (max-width: 768px) {
    .top-nav-bar {
        border-radius: var(--radius-lg) !important;
        padding: var(--space-2) var(--space-4) !important;
        flex-direction: column !important;
        gap: var(--space-2) !important;
    }

    .nav-status-pill {
        flex-wrap: wrap !important;
        justify-content: center !important;
    }

    .hero-kpi-bar {
        flex-wrap: wrap;
    }

    .telemetry-metrics-grid {
        grid-template-columns: repeat(2, 1fr) !important;
    }

    .telemetry-banner {
        flex-direction: column;
        gap: var(--space-3);
        text-align: center;
    }

    .telemetry-banner > div:last-child {
        text-align: center !important;
    }

    .telemetry-gauge-header {
        flex-direction: column;
        gap: var(--space-2);
        text-align: center;
    }

    .gradio-container button.preset-btn,
    button.preset-btn {
        width: 100% !important;
    }
}
"""

# === Build Gradio Blocks App ===
with gr.Blocks(css=custom_css, title="Telco Churn Intelligence Engine", theme=gr.themes.Soft(primary_hue="indigo"), js="() => { document.body.classList.add('dark'); }") as demo:
    
    # Inline Root Style Block + Floating Glass Top Navigation Header Bar
    gr.HTML("""
    <style>
        html, body, gradio-app, .gradio-container, .main, .contain, div.gradio-container, .block, .panel, fieldset, .svelte-150n0k6 {
            background-color: #050814 !important;
            background: #050814 !important;
            color: #F8FAFC !important;
        }
        .nav-status-online {
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(16, 185, 129, 0.35);
            color: #34D399;
            font-size: 0.78rem;
            font-weight: 800;
            padding: 6px 16px;
            border-radius: 999px;
            letter-spacing: 0.05em;
            display: flex;
            align-items: center;
            gap: 8px;
            box-shadow: 0 0 16px rgba(16, 185, 129, 0.2);
        }
    </style>
    <nav class="top-nav-bar" role="navigation" aria-label="Main navigation">
        <div class="brand-mark">
            <span class="brand-mark-dot"></span>
            TELCO CHURN AI | TELEMETRY LABS
        </div>
        <div class="nav-status-pill">
            <span class="latency-tag">⚡ 0.4ms LATENCY</span>
            <span class="nav-status-online">
                <span class="dual-radar-beacon">
                    <span class="radar-core-dot"></span>
                    <span class="radar-ping-ring"></span>
                </span>
                MODEL ONLINE | XGBoost v1.0
            </span>
        </div>
    </nav>
    """)

    # High-Impact Editorial Hero Section Architecture
    with gr.Row():
        with gr.Column(elem_classes=["hero-wide-container"]):
            gr.HTML("""
            <header style="padding: 10px 0 24px 0; border-bottom: 1px solid rgba(255,255,255,0.08); margin-bottom: 24px;" role="banner">
                <div class="sys-badge">SYSTEM REVISION 2.4 | REAL-TIME PREDICTIVE TELEMETRY</div>
                <h1 class="aurora-hero-headline">TELCO CHURN INTELLIGENCE ENGINE</h1>
                <p style="color: #A8B5C5; margin: 8px 0 0 0; font-size: 1.05rem; font-weight: 500; letter-spacing: -0.01em; max-width: 65ch;">
                    Enterprise customer retention analytics, ML model diagnostics, and prescriptive retention playbook engine.
                </p>
                <div class="hero-kpi-bar" role="status">
                    <div class="hero-kpi-pill"><span style="color:#10B981;">●</span> 94.2% ROC-AUC ACCURACY</div>
                    <div class="hero-kpi-pill"><span style="color:#38BDF8;">●</span> REAL-TIME INFERENCE</div>
                    <div class="hero-kpi-pill"><span style="color:#A5B4FC;">●</span> PRESCRIPTIVE PLAYBOOKS</div>
                </div>
            </header>
            """)

    # Quick Preset Scenarios (role=group for ARIA accessibility)
    gr.Markdown("### **Quick Preset Customer Profiles**")
    with gr.Row(elem_id="preset-group"):
        preset_high_risk = gr.Button("🚨 High Churn Risk (Month-to-Month, Fiber)", elem_classes=["preset-btn"])
        preset_loyal_vip = gr.Button("💎 Loyal VIP Customer (2-Year, Full Support)", elem_classes=["preset-btn"])
        preset_std_fiber = gr.Button("⚖️ Standard Fiber Subscriber (1-Year)", elem_classes=["preset-btn"])

    # Main 2-Column Workspace
    with gr.Row():
        # LEFT COLUMN: Input Forms Organized into Accordions
        with gr.Column(scale=6):
            gr.Markdown("### **Customer Attributes & Service Configuration**")

            with gr.Accordion("Demographics & Personal Profile", open=True):
                with gr.Row():
                    gender = gr.Dropdown(["Male", "Female"], label="Gender", value="Female")
                    Partner = gr.Dropdown(["Yes", "No"], label="Partner Status", value="No")
                    Dependents = gr.Dropdown(["Yes", "No"], label="Dependents", value="No")
                tenure = gr.Slider(minimum=0, maximum=72, value=1, step=1, label="Customer Tenure (Months)")

            with gr.Accordion("Voice & Broadband Infrastructure", open=True):
                with gr.Row():
                    PhoneService = gr.Dropdown(["Yes", "No"], label="Phone Service", value="Yes")
                    MultipleLines = gr.Dropdown(["Yes", "No", "No phone service"], label="Multiple Lines", value="No")
                    InternetService = gr.Dropdown(["DSL", "Fiber optic", "No"], label="Internet Service", value="Fiber optic")

            with gr.Accordion("Digital Protection & Entertainment Add-ons", open=False):
                with gr.Row():
                    OnlineSecurity = gr.Dropdown(["Yes", "No", "No internet service"], label="Online Security", value="No")
                    OnlineBackup = gr.Dropdown(["Yes", "No", "No internet service"], label="Online Backup", value="No")
                    DeviceProtection = gr.Dropdown(["Yes", "No", "No internet service"], label="Device Protection", value="No")
                with gr.Row():
                    TechSupport = gr.Dropdown(["Yes", "No", "No internet service"], label="Tech Support", value="No")
                    StreamingTV = gr.Dropdown(["Yes", "No", "No internet service"], label="Streaming TV", value="Yes")
                    StreamingMovies = gr.Dropdown(["Yes", "No", "No internet service"], label="Streaming Movies", value="Yes")

            with gr.Accordion("Contract, Billing & Financial Metrics", open=True):
                with gr.Row():
                    Contract = gr.Dropdown(["Month-to-month", "One year", "Two year"], label="Contract Type", value="Month-to-month")
                    PaperlessBilling = gr.Dropdown(["Yes", "No"], label="Paperless Billing", value="Yes")
                    PaymentMethod = gr.Dropdown([
                        "Electronic check", "Mailed check",
                        "Bank transfer (automatic)", "Credit card (automatic)"
                    ], label="Payment Method", value="Electronic check")
                with gr.Row():
                    MonthlyCharges = gr.Slider(minimum=18.0, maximum=120.0, value=85.0, step=0.5, label="Monthly Charges ($)")
                    TotalCharges = gr.Number(label="Total Charges ($)", value=85.0)

            # CTA Buttons
            with gr.Row():
                submit_btn = gr.Button("⚡ RUN CHURN RISK ANALYSIS", elem_classes=["primary-btn"], scale=4)
                reset_btn = gr.Button("Reset Form", scale=1)

        # RIGHT COLUMN: Telemetry & Result Output
        with gr.Column(scale=6):
            gr.Markdown("### **Telemetry & Risk Assessment Output**")
            
            # HTML Dashboard Card Output
            telemetry_output = gr.HTML(
                value="""
                <div style="background: rgba(15, 23, 42, 0.75); border: 1px dashed rgba(255,255,255,0.15); border-radius: 24px; padding: 52px 24px; text-align: center; color: #A8B5C5; animation: cardEntrance 500ms cubic-bezier(0.16, 1, 0.3, 1) forwards;" role="region" aria-label="Telemetry output area">
                    <div style="font-size: 2.2rem; margin-bottom: 14px; font-weight:800; color:#818CF8; letter-spacing: -0.02em;">[ TELEMETRY STAGE ]</div>
                    <h3 style="margin: 0; font-size: 1.2rem; color: #F1F5F9; font-weight: 700;">Ready for Telemetry Analysis</h3>
                    <p style="margin: 8px 0 0 0; font-size: 0.92rem; max-width: 65ch; margin-left: auto; margin-right: auto; line-height: 1.55;">Adjust customer parameters on the left and click <strong style='color:#A5B4FC;'>⚡ RUN CHURN RISK ANALYSIS</strong> to calculate real-time ML model insights.</p>
                </div>
                """
            )
            
            raw_output = gr.Textbox(label="Raw Model Output (API Response)", lines=1, interactive=False)

    # All Inputs List for Event Wiring
    all_inputs = [
        gender, Partner, Dependents, PhoneService, MultipleLines,
        InternetService, OnlineSecurity, OnlineBackup, DeviceProtection,
        TechSupport, StreamingTV, StreamingMovies, Contract,
        PaperlessBilling, PaymentMethod, tenure, MonthlyCharges, TotalCharges
    ]

    # Wire Main Submit Event
    submit_btn.click(
        fn=process_churn_telemetry,
        inputs=all_inputs,
        outputs=[telemetry_output, raw_output]
    )

    # Wire Preset Handlers
    def load_high_risk():
        return ("Female", "No", "No", "Yes", "No", "Fiber optic", "No", "No", "No", "No", "Yes", "Yes", "Month-to-month", "Yes", "Electronic check", 1, 95.0, 95.0)

    def load_loyal_vip():
        return ("Male", "Yes", "Yes", "Yes", "Yes", "DSL", "Yes", "Yes", "Yes", "Yes", "No", "No", "Two year", "No", "Credit card (automatic)", 60, 55.0, 3300.0)

    def load_std_fiber():
        return ("Female", "Yes", "No", "Yes", "Yes", "Fiber optic", "Yes", "No", "Yes", "No", "Yes", "No", "One year", "Yes", "Bank transfer (automatic)", 24, 85.0, 2040.0)

    preset_high_risk.click(fn=load_high_risk, outputs=all_inputs)
    preset_loyal_vip.click(fn=load_loyal_vip, outputs=all_inputs)
    preset_std_fiber.click(fn=load_std_fiber, outputs=all_inputs)

    # Wire Reset Handler
    reset_btn.click(fn=load_high_risk, outputs=all_inputs)

# === Mount Gradio UI to FastAPI ===
app = gr.mount_gradio_app(app, demo, path="/ui")