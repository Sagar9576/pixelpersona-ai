"""Custom studio CSS theme for PixelPersona AI."""

STUDIO_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1240px;
    }
    .pp-hero {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 55%, #0f172a 100%);
        border: 1px solid rgba(129, 140, 248, 0.3);
        border-radius: 16px;
        padding: 1.4rem 1.7rem;
        margin-bottom: 1.2rem;
        color: #f8fafc;
    }
    .pp-hero h1 {
        margin: 0 0 0.35rem 0;
        font-size: 1.95rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #f8fafc;
    }
    .pp-hero p {
        margin: 0;
        color: #cbd5e1;
        font-size: 0.96rem;
    }
    .pp-badge {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        margin-right: 0.45rem;
        margin-bottom: 0.45rem;
        background: rgba(99, 102, 241, 0.24);
        border: 1px solid rgba(129, 140, 248, 0.5);
        color: #e0e7ff;
    }
    .pp-badge-green {
        background: rgba(16, 185, 129, 0.2);
        border: 1px solid rgba(52, 211, 153, 0.5);
        color: #a7f3d0;
    }
    .pp-eq-symbol {
        font-size: 2rem;
        font-weight: 700;
        text-align: center;
        padding-top: 3.2rem;
        color: #818cf8;
    }
    div[data-testid="stMetric"] {
        background: rgba(99, 102, 241, 0.08);
        border: 1px solid rgba(129, 140, 248, 0.24);
        border-radius: 10px;
        padding: 0.55rem 0.75rem;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.35rem;
    }
</style>
"""
