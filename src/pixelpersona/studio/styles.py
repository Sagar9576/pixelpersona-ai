"""Luxury dark glassmorphic studio CSS for PixelPersona AI."""

STUDIO_CSS = """
<style>
    /* Clean full-bleed dark studio backdrop */
    .stApp {
        background:
            radial-gradient(900px 420px at 12% -5%, rgba(99, 102, 241, 0.18), transparent 60%),
            radial-gradient(800px 380px at 88% -8%, rgba(56, 189, 248, 0.14), transparent 60%),
            #060913;
        color: #f1f5f9;
    }

    /* Hide distracting default Streamlit chrome */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    [data-testid="stDecoration"] { display: none; }
    [data-testid="stHeader"] {
        background: rgba(6, 9, 19, 0.45);
        backdrop-filter: blur(10px);
    }

    .block-container {
        padding-top: 2.2rem;
        padding-bottom: 3rem;
        max-width: 1220px;
    }

    /* Compact glassmorphic hero header */
    .pp-hero {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.88) 0%, rgba(30, 27, 75, 0.72) 55%, rgba(15, 23, 42, 0.9) 100%);
        border: 1px solid rgba(129, 140, 248, 0.28);
        box-shadow: 0 20px 50px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.06);
        border-radius: 20px;
        padding: 1.35rem 1.8rem;
        margin-bottom: 1.25rem;
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
    }
    .pp-hero-title {
        margin: 0;
        font-size: 1.95rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        background: linear-gradient(95deg, #ffffff 0%, #c7d2fe 55%, #67e8f9 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1.15;
    }
    .pp-hero-sub {
        margin: 0.35rem 0 0 0;
        color: #94a3b8;
        font-size: 0.95rem;
        max-width: 680px;
    }
    .pp-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        align-items: center;
    }
    .pp-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        background: rgba(99, 102, 241, 0.18);
        border: 1px solid rgba(129, 140, 248, 0.4);
        color: #e0e7ff;
    }
    .pp-badge-live {
        background: rgba(16, 185, 129, 0.16);
        border: 1px solid rgba(52, 211, 153, 0.45);
        color: #a7f3d0;
    }
    .pp-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #34d399;
        box-shadow: 0 0 8px #34d399;
        display: inline-block;
    }

    /* Modern segmented pill navigation tabs */
    div[data-testid="stTabs"] [role="tablist"] {
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        padding: 5px;
        gap: 6px;
        margin-bottom: 1.1rem;
    }
    div[data-testid="stTabs"] button[role="tab"] {
        border-radius: 10px !important;
        padding: 0.55rem 1.05rem !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        color: #94a3b8 !important;
        border: none !important;
        transition: all 0.18s ease !important;
    }
    div[data-testid="stTabs"] button[role="tab"]:hover {
        color: #f8fafc !important;
        background: rgba(148, 163, 184, 0.1) !important;
    }
    div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%) !important;
        color: #ffffff !important;
        box-shadow: 0 4px 16px rgba(99, 102, 241, 0.38) !important;
    }
    div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
        display: none !important;
    }
    div[data-testid="stTabs"] [data-baseweb="tab-border"] {
        display: none !important;
    }

    /* Rounded shadowed portrait images with gentle hover lift */
    div[data-testid="stImage"] img {
        border-radius: 14px;
        border: 1px solid rgba(148, 163, 184, 0.2);
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.42);
        transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
    }
    div[data-testid="stImage"] img:hover {
        transform: translateY(-3px);
        border-color: rgba(129, 140, 248, 0.55);
        box-shadow: 0 16px 36px rgba(79, 70, 229, 0.28);
    }

    /* Glass border containers for studio cards */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(15, 23, 42, 0.52);
        border: 1px solid rgba(148, 163, 184, 0.16) !important;
        border-radius: 16px !important;
        padding: 0.35rem !important;
    }

    /* Sleek gradient upload dropzone */
    section[data-testid="stFileUploaderDropzone"] {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.55), rgba(30, 27, 75, 0.38)) !important;
        border: 1.5px dashed rgba(129, 140, 248, 0.5) !important;
        border-radius: 16px !important;
        padding: 0.9rem 1.2rem !important;
        transition: border-color 0.2s ease, background 0.2s ease;
    }
    section[data-testid="stFileUploaderDropzone"]:hover {
        border-color: #818cf8 !important;
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.72), rgba(49, 46, 129, 0.48)) !important;
    }

    /* Crisp primary & secondary buttons */
    button[kind="primary"] {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%) !important;
        border: 1px solid rgba(165, 180, 252, 0.35) !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        box-shadow: 0 6px 20px rgba(79, 70, 229, 0.35) !important;
        transition: transform 0.15s ease, box-shadow 0.15s ease !important;
    }
    button[kind="primary"]:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 10px 24px rgba(99, 102, 241, 0.5) !important;
    }
    button[kind="secondary"] {
        background: rgba(30, 41, 59, 0.65) !important;
        border: 1px solid rgba(148, 163, 184, 0.24) !important;
        border-radius: 11px !important;
        font-weight: 500 !important;
        color: #e2e8f0 !important;
    }
    button[kind="secondary"]:hover {
        border-color: rgba(129, 140, 248, 0.55) !important;
        background: rgba(51, 65, 85, 0.75) !important;
    }

    /* Style card headers */
    .pp-style-title {
        font-size: 0.96rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0.1rem 0 0.1rem 0;
        letter-spacing: -0.01em;
    }
    .pp-style-desc {
        font-size: 0.78rem;
        color: #94a3b8;
        margin: 0 0 0.55rem 0;
    }
    .pp-section-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0.25rem 0 0.15rem 0;
        letter-spacing: -0.015em;
    }
    .pp-section-sub {
        font-size: 0.88rem;
        color: #94a3b8;
        margin: 0 0 0.85rem 0;
    }

    /* Compact telemetry metric cards */
    div[data-testid="stMetric"] {
        background: rgba(15, 23, 42, 0.65);
        border: 1px solid rgba(129, 140, 248, 0.24);
        border-radius: 12px;
        padding: 0.65rem 0.85rem;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.35rem;
        font-weight: 700;
    }

    .pp-eq-symbol {
        font-size: 2rem;
        font-weight: 700;
        text-align: center;
        padding-top: 3.1rem;
        color: #818cf8;
    }
</style>
"""
