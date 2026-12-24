"""Stage 9: Obsidian-Violet Glassmorphism Dashboard — Clara: Clear reasons before you click."""

from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pennylane as qml
import streamlit as st

import db
from bank_filter import filter_and_preprocess
from email_connector import (
    DEFAULT_SCAN_FOLDERS,
    IMAP_PROVIDERS,
    IMAPConnectionError,
    ReadOnlyIMAPConnector,
    build_imap_config,
    normalize_folder_label,
    parse_eml_bytes,
    parse_raw_text,
    validate_imap_inputs,
)
from notifier import record_and_notify
from xai_engine import get_xai_engine

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLES_DIR = PROJECT_ROOT / "samples"

VIEW_OVERVIEW = "Overview"
VIEW_ALERTS = "Alerts"
VIEW_ANALYZER = "Analyzer"
VIEW_QUANTUM = "Quantum Lab"
NAV_VIEWS = [VIEW_OVERVIEW, VIEW_ALERTS, VIEW_ANALYZER, VIEW_QUANTUM]

# Dark chart palette
PLOT_BG = "#0D0D1A"
PLOT_SURFACE = "#111124"
PLOT_GRID = "#232342"
PLOT_TEXT = "#E2E8F0"
PLOT_MUTED = "#CBD5E1"
PLOT_VIOLET = "#8B5CF6"
PLOT_VIOLET_SOFT = "#C4B5FD"
PLOT_ROSE = "#F43F5E"
PLOT_TEAL = "#2DD4BF"

st.set_page_config(
    page_title="Clara Shield — Explainable Fake Bank Email Defense",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Obsidian + Electric-Violet Glassmorphism Theme
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');

      :root {
        --bg-obsidian: #07070E;
        --glass-dark: rgba(15, 15, 29, 0.72);
        --glass-card: rgba(17, 17, 32, 0.68);
        --glass-border: rgba(167, 139, 250, 0.25);
        --glass-border-soft: rgba(148, 163, 184, 0.14);
        --text-white: #FFFFFF;
        --text-body: #F1F5F9;
        --text-muted: #CBD5E1;
        --text-slate: #94A3B8;
        --violet-deep: #2E1065;
        --violet-mid: #6D28D9;
        --violet-bright: #8B5CF6;
        --violet-glow: #A78BFA;
        --violet-soft: #C4B5FD;
      }

      /* Hide default Streamlit chrome */
      #MainMenu,
      header[data-testid="stHeader"],
      footer,
      [data-testid="stToolbar"],
      [data-testid="stDecoration"],
      [data-testid="stStatusWidget"] {
        display: none !important;
        visibility: hidden !important;
        height: 0 !important;
      }

      html, body, .stApp, [data-testid="stAppViewContainer"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        background-color: var(--bg-obsidian) !important;
        color: #F1F5F9 !important;
      }

      /* Ensure markdown prose, labels, and captions are always bright and crisp */
      [data-testid="stMarkdownContainer"],
      [data-testid="stMarkdownContainer"] p,
      [data-testid="stMarkdownContainer"] li,
      [data-testid="stMarkdownContainer"] strong,
      [data-testid="stMarkdownContainer"] b,
      [data-testid="stMarkdownContainer"] em {
        color: #F1F5F9 !important;
      }
      [data-testid="stMarkdownContainer"] a {
        color: #C4B5FD !important;
      }

      /* Pure obsidian canvas + soft electric-violet ambient radial halos */
      .stApp {
        background-image:
          radial-gradient(62% 38% at 50% -4%, rgba(124, 58, 237, 0.34) 0%, rgba(76, 29, 149, 0.14) 44%, rgba(7, 7, 14, 0) 78%),
          radial-gradient(50% 34% at 50% 42%, rgba(139, 92, 246, 0.24) 0%, rgba(109, 40, 217, 0.08) 46%, rgba(7, 7, 14, 0) 76%),
          radial-gradient(36% 28% at 14% 26%, rgba(91, 33, 182, 0.18) 0%, rgba(7, 7, 14, 0) 75%),
          radial-gradient(36% 28% at 88% 28%, rgba(124, 58, 237, 0.16) 0%, rgba(7, 7, 14, 0) 75%) !important;
        background-attachment: fixed !important;
      }

      .block-container {
        padding-top: 1.15rem !important;
        padding-bottom: 3rem !important;
        max-width: 1260px !important;
      }

      h1, h2, h3, h4, h5 {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        color: #FFFFFF !important;
        letter-spacing: -0.025em;
      }

      /* -------- Floating Top Pill Navbar -------- */
      .clara-wordmark {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.65rem;
        font-weight: 800;
        color: #FFFFFF;
        letter-spacing: -0.03em;
        line-height: 1;
        padding-top: 0.42rem;
        white-space: nowrap;
      }
      .clara-wordmark .clara-cursor {
        color: #A78BFA;
        text-shadow: 0 0 18px rgba(167, 139, 250, 0.9);
      }

      /* Style st.segmented_control as centered translucent glass pill navbar */
      div[data-testid="stSegmentedControl"] {
        display: flex !important;
        justify-content: center !important;
      }
      div[data-testid="stSegmentedControl"] > div {
        background: rgba(18, 18, 34, 0.72) !important;
        backdrop-filter: blur(18px) !important;
        -webkit-backdrop-filter: blur(18px) !important;
        border: 1px solid rgba(167, 139, 250, 0.24) !important;
        border-radius: 999px !important;
        padding: 4px 5px !important;
        gap: 4px !important;
        box-shadow: 0 8px 30px rgba(7, 7, 14, 0.55), inset 0 1px 0 rgba(255, 255, 255, 0.06) !important;
      }
      div[data-testid="stSegmentedControl"] button {
        border-radius: 999px !important;
        border: none !important;
        background: transparent !important;
        color: #CBD5E1 !important;
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-size: 0.85rem !important;
        font-weight: 600 !important;
        padding: 0.42rem 1.05rem !important;
        min-height: 36px !important;
        transition: all 0.18s ease !important;
        white-space: nowrap !important;
      }
      div[data-testid="stSegmentedControl"] button:hover {
        color: #FFFFFF !important;
        background: rgba(139, 92, 246, 0.16) !important;
      }
      div[data-testid="stSegmentedControl"] button[aria-pressed="true"],
      div[data-testid="stSegmentedControl"] button[data-baseweb="button"][aria-checked="true"] {
        background: linear-gradient(135deg, rgba(109, 40, 217, 0.92), rgba(139, 92, 246, 0.92)) !important;
        color: #FFFFFF !important;
        box-shadow: 0 0 18px rgba(139, 92, 246, 0.55) !important;
      }

      /* -------- Oversized Two-Tone Hero Heading -------- */
      .clara-hero-wrap {
        display: flex;
        flex-wrap: wrap;
        align-items: flex-end;
        justify-content: space-between;
        gap: 1.25rem;
        margin: 1.55rem 0 1.45rem 0;
        padding: 0 0.15rem;
      }
      .clara-hero-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: clamp(2.85rem, 6.2vw, 5.2rem);
        font-weight: 800;
        line-height: 0.96;
        letter-spacing: -0.045em;
        margin: 0;
      }
      .hero-white { color: #FFFFFF; }
      .hero-slate { color: #A5B4FC; }
      .hero-dot {
        color: #C4B5FD;
        text-shadow: 0 0 28px rgba(139, 92, 246, 0.95), 0 0 10px rgba(196, 181, 253, 0.8);
      }
      .clara-hero-tagline {
        max-width: 360px;
        font-size: 0.98rem;
        line-height: 1.55;
        color: #E2E8F0;
        margin: 0 0 0.45rem 0;
        border-left: 2px solid rgba(167, 139, 250, 0.65);
        padding-left: 0.95rem;
      }

      /* -------- Signature 3-Card Hero Row -------- */
      .clara-hero-halo {
        position: relative;
        height: 0;
        pointer-events: none;
      }
      .clara-hero-halo::after {
        content: "";
        position: absolute;
        left: 50%;
        top: -30px;
        transform: translateX(-50%);
        width: 82%;
        height: 160px;
        background: radial-gradient(50% 50% at 50% 50%, rgba(124, 58, 237, 0.42) 0%, rgba(109, 40, 217, 0.14) 48%, rgba(7, 7, 14, 0) 78%);
        filter: blur(28px);
        z-index: 0;
      }

      .clara-glass-card {
        background: linear-gradient(160deg, rgba(20, 20, 38, 0.78) 0%, rgba(10, 10, 22, 0.86) 100%);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
        border: 1px solid rgba(167, 139, 250, 0.25);
        border-radius: 18px;
        padding: 1.25rem 1.35rem;
        box-shadow: 0 18px 46px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.06);
        color: #E2E8F0;
      }
      .clara-hero-side {
        min-height: 222px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
      }
      .clara-eyebrow {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.11em;
        color: #A78BFA;
        margin-bottom: 0.45rem;
      }
      .clara-side-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.22rem;
        font-weight: 700;
        color: #FFFFFF;
        line-height: 1.28;
        margin-bottom: 0.4rem;
      }
      .clara-side-desc {
        font-size: 0.88rem;
        color: #CBD5E1;
        line-height: 1.52;
      }

      /* Center luminous violet mesh-gradient card */
      .clara-mesh-card {
        position: relative;
        overflow: hidden;
        min-height: 268px;
        border-radius: 22px;
        padding: 1.45rem 1.55rem;
        background:
          radial-gradient(58% 58% at 96% 4%, rgba(233, 213, 255, 0.58) 0%, rgba(167, 139, 250, 0.36) 30%, rgba(109, 40, 217, 0.0) 68%),
          radial-gradient(72% 72% at 22% 18%, rgba(139, 92, 246, 0.52) 0%, rgba(109, 40, 217, 0.22) 54%, rgba(46, 16, 101, 0.0) 82%),
          linear-gradient(142deg, #1E0B4B 0%, #4C1D95 45%, #6D28D9 78%, #8B5CF6 100%);
        border: 1px solid rgba(221, 214, 254, 0.52);
        box-shadow:
          0 24px 68px rgba(109, 40, 217, 0.48),
          0 0 90px rgba(139, 92, 246, 0.24),
          inset 0 1px 0 rgba(255, 255, 255, 0.35);
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        color: #FFFFFF;
      }
      .clara-mesh-label {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: #FFFFFF;
        text-shadow: 0 1px 6px rgba(15, 7, 40, 0.65);
      }
      .clara-mesh-score-row {
        display: flex;
        align-items: baseline;
        gap: 0.45rem;
        margin: 0.45rem 0 0.2rem 0;
      }
      .clara-mesh-score {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: clamp(3.3rem, 5vw, 4.4rem);
        font-weight: 800;
        line-height: 0.95;
        letter-spacing: -0.05em;
        color: #FFFFFF;
        text-shadow: 0 4px 24px rgba(15, 7, 40, 0.45);
      }
      .clara-mesh-denom {
        font-size: 1.25rem;
        font-weight: 600;
        color: rgba(255, 255, 255, 0.75);
      }
      .clara-mesh-meta {
        display: flex;
        flex-wrap: wrap;
        gap: 0.65rem;
        margin-top: 0.55rem;
        font-size: 0.83rem;
        color: rgba(255, 255, 255, 0.92);
        font-weight: 500;
      }
      .clara-mesh-stat {
        background: rgba(15, 7, 40, 0.36);
        backdrop-filter: blur(8px);
        border: 1px solid rgba(255, 255, 255, 0.22);
        border-radius: 999px;
        padding: 0.22rem 0.7rem;
      }

      /* -------- Pills & Badges -------- */
      .clara-pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.42rem;
        margin: 0.32rem 0 0.55rem 0;
        align-items: center;
      }
      .clara-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.28rem;
        padding: 0.22rem 0.68rem;
        border-radius: 999px;
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.02em;
        border: 1px solid transparent;
        white-space: nowrap;
      }
      .pill-safe { background: rgba(16, 185, 129, 0.16); color: #6EE7B7; border-color: rgba(52, 211, 153, 0.38); }
      .pill-suspicious { background: rgba(245, 158, 11, 0.16); color: #FCD34D; border-color: rgba(251, 191, 36, 0.40); }
      .pill-fake { background: rgba(244, 63, 94, 0.18); color: #FDA4AF; border-color: rgba(251, 113, 133, 0.45); }
      .pill-neutral { background: rgba(148, 163, 184, 0.12); color: #CBD5E1; border-color: rgba(148, 163, 184, 0.24); }
      .pill-violet { background: rgba(139, 92, 246, 0.18); color: #DDD6FE; border-color: rgba(167, 139, 250, 0.42); }
      .pill-inbox { background: rgba(45, 212, 191, 0.14); color: #5EEAD4; border-color: rgba(45, 212, 191, 0.36); }
      .pill-spam { background: rgba(244, 63, 94, 0.20); color: #FDA4AF; border-color: rgba(251, 113, 133, 0.48); }
      .pill-agree { background: rgba(139, 92, 246, 0.22); color: #EDE9FE; border-color: rgba(196, 181, 253, 0.45); }
      .pill-disagree { background: rgba(249, 115, 22, 0.18); color: #FDBA74; border-color: rgba(251, 146, 60, 0.42); }

      /* -------- Threat Cards & KPI Chips -------- */
      .clara-card {
        background: rgba(15, 15, 29, 0.72);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(167, 139, 250, 0.20);
        border-radius: 16px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.65rem;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.32);
      }
      .clara-card-fake { border-left: 4px solid #F43F5E; }
      .clara-card-suspicious { border-left: 4px solid #F59E0B; }
      .clara-card-safe { border-left: 4px solid #10B981; }

      .clara-kpi {
        background: rgba(15, 15, 29, 0.72);
        backdrop-filter: blur(14px);
        border: 1px solid rgba(167, 139, 250, 0.22);
        border-radius: 16px;
        padding: 0.8rem 1rem;
        height: 100%;
      }
      .clara-kpi-label {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 0.72rem;
        font-weight: 700;
        color: #CBD5E1;
        text-transform: uppercase;
        letter-spacing: 0.08em;
      }
      .clara-kpi-val {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.65rem;
        font-weight: 800;
        color: #FFFFFF;
        margin-top: 0.2rem;
        line-height: 1.1;
      }

      .clara-score-track {
        width: 100%;
        height: 10px;
        background: rgba(255, 255, 255, 0.09);
        border-radius: 999px;
        overflow: hidden;
        margin: 0.45rem 0 0.65rem 0;
      }
      .clara-score-fill {
        height: 100%;
        border-radius: 999px;
      }

      .clara-email-box {
        background: rgba(9, 9, 19, 0.86);
        border: 1px solid rgba(167, 139, 250, 0.22);
        border-radius: 14px;
        padding: 0.95rem 1.05rem;
        font-family: 'Inter', sans-serif;
        font-size: 0.9rem;
        line-height: 1.65;
        color: #E2E8F0;
        white-space: pre-wrap;
        word-break: break-word;
        max-height: 410px;
        overflow-y: auto;
      }
      mark.cue-urgency { background: rgba(245, 158, 11, 0.28); color: #FDE68A; padding: 0 4px; border-radius: 4px; font-weight: 600; }
      mark.cue-otp_credential { background: rgba(244, 63, 94, 0.34); color: #FECDD3; padding: 0 4px; border-radius: 4px; font-weight: 600; }
      mark.cue-kyc_threat { background: rgba(249, 115, 22, 0.30); color: #FED7AA; padding: 0 4px; border-radius: 4px; font-weight: 600; }
      mark.cue-generic_greeting { background: rgba(148, 163, 184, 0.26); color: #E2E8F0; padding: 0 4px; border-radius: 4px; }

      .clara-action-box {
        border-radius: 14px;
        padding: 0.9rem 1.05rem;
        font-weight: 600;
        font-size: 0.92rem;
        line-height: 1.5;
        margin-top: 0.65rem;
      }
      .action-fake { background: rgba(244, 63, 94, 0.14); border: 1px solid rgba(251, 113, 133, 0.38); border-left: 4px solid #F43F5E; color: #FECDD3; }
      .action-suspicious { background: rgba(245, 158, 11, 0.14); border: 1px solid rgba(251, 191, 36, 0.38); border-left: 4px solid #F59E0B; color: #FDE68A; }
      .action-safe { background: rgba(16, 185, 129, 0.14); border: 1px solid rgba(52, 211, 153, 0.35); border-left: 4px solid #10B981; color: #A7F3D0; }

      .clara-url-code {
        display: inline-block;
        background: rgba(15, 15, 29, 0.95);
        border: 1px solid rgba(167, 139, 250, 0.28);
        border-radius: 7px;
        padding: 0.18rem 0.5rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.78rem;
        word-break: break-all;
        color: #C4B5FD;
      }

      .clara-helper {
        font-size: 0.8rem;
        color: #CBD5E1;
        margin-top: -0.35rem;
        margin-bottom: 0.55rem;
      }
      .clara-reason-line {
        font-size: 0.88rem;
        color: #E2E8F0;
        margin-top: 0.35rem;
        line-height: 1.48;
      }
      .clara-section-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.15rem;
        font-weight: 700;
        color: #FFFFFF;
        margin: 1.25rem 0 0.55rem 0;
        display: flex;
        align-items: center;
        gap: 0.5rem;
      }
      .clara-section-dot {
        width: 8px;
        height: 8px;
        border-radius: 999px;
        background: #A78BFA;
        box-shadow: 0 0 12px rgba(167, 139, 250, 0.9);
        display: inline-block;
      }

      /* -------- Native Streamlit Controls Styled for Obsidian-Violet Glass -------- */
      div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(14, 14, 28, 0.72) !important;
        backdrop-filter: blur(18px) !important;
        -webkit-backdrop-filter: blur(18px) !important;
        border: 1px solid rgba(167, 139, 250, 0.25) !important;
        border-radius: 18px !important;
        padding: 1.05rem 1.2rem !important;
        box-shadow: 0 14px 38px rgba(0, 0, 0, 0.38) !important;
      }

      /* Buttons */
      .stButton > button {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        border-radius: 999px !important;
        min-height: 40px !important;
        font-weight: 600 !important;
        font-size: 0.86rem !important;
        border: 1px solid rgba(167, 139, 250, 0.30) !important;
        background: rgba(24, 24, 46, 0.78) !important;
        color: #E2E8F0 !important;
        transition: all 0.18s ease !important;
      }
      .stButton > button:hover {
        border-color: rgba(196, 181, 253, 0.70) !important;
        background: rgba(109, 40, 217, 0.35) !important;
        color: #FFFFFF !important;
        box-shadow: 0 0 20px rgba(139, 92, 246, 0.35) !important;
      }
      .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #6D28D9 0%, #8B5CF6 100%) !important;
        border: 1px solid rgba(196, 181, 253, 0.55) !important;
        color: #FFFFFF !important;
        box-shadow: 0 6px 24px rgba(124, 58, 237, 0.48) !important;
      }
      .stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #7C3AED 0%, #A78BFA 100%) !important;
        box-shadow: 0 8px 30px rgba(139, 92, 246, 0.72) !important;
      }

      /* Inputs / Selectboxes / Textareas / Popovers / Disabled fields */
      div[data-testid="stTextInput"] label,
      div[data-testid="stTextInput"] label *,
      div[data-testid="stNumberInput"] label,
      div[data-testid="stNumberInput"] label *,
      div[data-testid="stSelectbox"] label,
      div[data-testid="stSelectbox"] label *,
      div[data-testid="stSlider"] label,
      div[data-testid="stSlider"] label *,
      div[data-testid="stTextArea"] label,
      div[data-testid="stTextArea"] label *,
      div[data-testid="stFileUploader"] label,
      div[data-testid="stFileUploader"] label *,
      div[data-testid="stCheckbox"] label,
      div[data-testid="stCheckbox"] label *,
      div[data-testid="stToggle"] label,
      div[data-testid="stToggle"] label * {
        color: #F1F5F9 !important;
        font-size: 0.84rem !important;
        font-weight: 600 !important;
      }

      /* Slider tick / min / max / current value text */
      div[data-testid="stSlider"] [data-testid="stTickBarMin"],
      div[data-testid="stSlider"] [data-testid="stTickBarMax"],
      div[data-testid="stSlider"] [data-testid="stThumbValue"],
      div[data-testid="stSlider"] div {
        color: #E2E8F0 !important;
      }

      div[data-baseweb="input"] > div,
      div[data-baseweb="select"] > div,
      div[data-baseweb="textarea"] > div,
      div[data-baseweb="base-input"],
      textarea {
        background: #0B0B18 !important;
        border: 1px solid rgba(167, 139, 250, 0.36) !important;
        border-radius: 12px !important;
        color: #FFFFFF !important;
      }
      input, textarea {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        caret-color: #C4B5FD !important;
        background: transparent !important;
      }
      /* Keep disabled IMAP Host / Port clearly readable instead of faded invisible text */
      input:disabled, textarea:disabled {
        color: #CBD5E1 !important;
        -webkit-text-fill-color: #CBD5E1 !important;
        opacity: 1 !important;
      }
      input::placeholder, textarea::placeholder {
        color: #94A3B8 !important;
        -webkit-text-fill-color: #94A3B8 !important;
        opacity: 1 !important;
      }
      div[data-baseweb="select"] span,
      div[data-baseweb="select"] div,
      div[data-baseweb="select"] svg {
        color: #FFFFFF !important;
        fill: #C4B5FD !important;
      }

      /* Number input +/- buttons */
      div[data-testid="stNumberInput"] button {
        background: #1A1A36 !important;
        color: #FFFFFF !important;
        border-color: rgba(167, 139, 250, 0.32) !important;
      }
      div[data-testid="stNumberInput"] button svg {
        fill: #FFFFFF !important;
        color: #FFFFFF !important;
      }

      /* Dropdown popover menu (prevents white-on-white invisible options!) */
      div[data-baseweb="popover"],
      div[data-baseweb="popover"] > div,
      ul[role="listbox"],
      div[data-baseweb="menu"] {
        background: #111126 !important;
        border: 1px solid rgba(167, 139, 250, 0.36) !important;
        color: #F8FAFC !important;
      }
      li[role="option"],
      div[role="option"] {
        background: #111126 !important;
        color: #F8FAFC !important;
      }
      li[role="option"]:hover,
      div[role="option"]:hover,
      li[role="option"][aria-selected="true"],
      div[role="option"][aria-selected="true"] {
        background: #4C1D95 !important;
        color: #FFFFFF !important;
      }
      li[role="option"] *,
      div[role="option"] * {
        color: #FFFFFF !important;
      }

      /* File uploader */
      [data-testid="stFileUploaderDropzone"] {
        background: rgba(11, 11, 24, 0.90) !important;
        border: 1px dashed rgba(167, 139, 250, 0.55) !important;
        border-radius: 14px !important;
        color: #F1F5F9 !important;
      }
      [data-testid="stFileUploaderDropzone"] *,
      [data-testid="stFileUploaderDropzone"] small,
      [data-testid="stFileUploaderDropzone"] span {
        color: #E2E8F0 !important;
      }
      [data-testid="stFileUploaderDropzone"] button {
        background: #4C1D95 !important;
        color: #FFFFFF !important;
        border: 1px solid rgba(196, 181, 253, 0.55) !important;
      }

      /* Expanders */
      div[data-testid="stExpander"] {
        background: rgba(14, 14, 28, 0.80) !important;
        border: 1px solid rgba(167, 139, 250, 0.28) !important;
        border-radius: 14px !important;
        color: #F1F5F9 !important;
      }
      div[data-testid="stExpander"] summary,
      div[data-testid="stExpander"] summary * {
        color: #FFFFFF !important;
        font-weight: 600 !important;
      }

      /* Alerts & Info boxes */
      div[data-testid="stAlert"],
      div[data-testid="stAlert"] * {
        color: #F8FAFC !important;
      }
      div[data-testid="stAlert"] {
        background: rgba(17, 17, 36, 0.90) !important;
        border: 1px solid rgba(167, 139, 250, 0.35) !important;
        border-radius: 14px !important;
      }

      /* Progress bar text */
      [data-testid="stProgress"] p,
      [data-testid="stProgress"] span {
        color: #F8FAFC !important;
      }

      /* Divider */
      hr {
        border-color: rgba(167, 139, 250, 0.22) !important;
      }

      /* Captions & markdown subtle text */
      .stCaption,
      [data-testid="stCaptionContainer"],
      [data-testid="stCaptionContainer"] * {
        color: #CBD5E1 !important;
      }
      code {
        background: rgba(139, 92, 246, 0.22) !important;
        color: #EDE9FE !important;
        border-radius: 5px !important;
        padding: 0.1rem 0.38rem !important;
      }

      /* Responsive mobile adjustments (390px) */
      @media (max-width: 768px) {
        .block-container {
          padding-left: 0.65rem !important;
          padding-right: 0.65rem !important;
          padding-top: 0.7rem !important;
        }
        .clara-wordmark {
          font-size: 1.4rem;
          text-align: center;
          padding-bottom: 0.35rem;
        }
        div[data-testid="stSegmentedControl"] button {
          padding: 0.38rem 0.65rem !important;
          font-size: 0.76rem !important;
        }
        .clara-hero-wrap {
          margin: 1rem 0 1rem 0;
          gap: 0.65rem;
        }
        .clara-hero-title {
          font-size: 2.5rem;
        }
        .clara-hero-tagline {
          font-size: 0.86rem;
        }
        .clara-hero-side, .clara-mesh-card {
          min-height: auto;
        }
        .clara-mesh-score {
          font-size: 2.9rem;
        }
        .clara-kpi-val {
          font-size: 1.3rem;
        }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading Clara hybrid classical–quantum models...")
def load_engine():
    return get_xai_engine()


def _init_session_state() -> None:
    st.session_state.setdefault("clara_imap_session", None)  # In-memory credentials ONLY
    st.session_state.setdefault("imap_provider", "Gmail")
    st.session_state.setdefault("imap_host", IMAP_PROVIDERS["Gmail"]["host"])
    st.session_state.setdefault("imap_port", 993)
    st.session_state.setdefault("imap_email", "")
    st.session_state.setdefault("imap_password", "")
    st.session_state.setdefault("imap_scan_limit", 20)
    st.session_state.setdefault("include_spam_folder", True)
    st.session_state.setdefault("only_bank_emails", True)
    st.session_state.setdefault("active_view", VIEW_OVERVIEW)
    st.session_state.setdefault("nav_control", VIEW_OVERVIEW)
    st.session_state.setdefault("pending_view", None)
    st.session_state.setdefault("selected_scan_id", None)
    st.session_state.setdefault("last_inbox_scan_ids", [])
    st.session_state.setdefault("last_inbox_scan_meta", None)
    st.session_state.setdefault("last_manual_outcome", None)
    st.session_state.setdefault("connect_error", "")
    st.session_state.setdefault("connect_notice", "")


def _navigate_to(view: str) -> None:
    st.session_state["pending_view"] = view
    st.session_state["active_view"] = view


def _on_provider_change() -> None:
    prov = st.session_state.get("imap_provider", "Gmail")
    preset = IMAP_PROVIDERS.get(prov, IMAP_PROVIDERS["Custom IMAP"])
    st.session_state["imap_host"] = preset["host"]
    st.session_state["imap_port"] = int(preset["port"])
    st.session_state["connect_error"] = ""


def _disconnect_email() -> None:
    """Erase in-memory IMAP credentials and reset connected inbox view state."""
    if isinstance(st.session_state.get("clara_imap_session"), dict):
        st.session_state["clara_imap_session"]["password"] = ""
    st.session_state["clara_imap_session"] = None
    st.session_state["imap_password"] = ""
    st.session_state["last_inbox_scan_ids"] = []
    st.session_state["last_inbox_scan_meta"] = None
    st.session_state["connect_error"] = ""
    st.session_state["connect_notice"] = "Disconnected. Your credentials have been cleared from memory."


def verdict_pill_class(verdict: str) -> str:
    v = (verdict or "").upper()
    if v == "FAKE":
        return "pill-fake"
    if v == "SUSPICIOUS":
        return "pill-suspicious"
    return "pill-safe"


def card_accent_class(verdict: str) -> str:
    v = (verdict or "").upper()
    if v == "FAKE":
        return "clara-card-fake"
    if v == "SUSPICIOUS":
        return "clara-card-suspicious"
    return "clara-card-safe"


def auth_pill_class(status: str) -> str:
    s = (status or "unknown").lower()
    if s == "pass":
        return "pill-safe"
    if s in ("fail", "hardfail", "permerror", "softfail"):
        return "pill-fake"
    if s in ("none", "neutral", "present_unverified"):
        return "pill-suspicious"
    return "pill-neutral"


def score_bar_color(score: int) -> str:
    if score >= 65:
        return "linear-gradient(90deg, #F43F5E, #FB7185)"
    if score >= 35:
        return "linear-gradient(90deg, #D97706, #FBBF24)"
    return "linear-gradient(90deg, #059669, #34D399)"


def score_text_color(score: int) -> str:
    if score >= 65:
        return "#FDA4AF"
    if score >= 35:
        return "#FCD34D"
    return "#6EE7B7"


def top_one_line_reason(report: dict[str, Any]) -> str:
    reasons = report.get("plain_english_reasons") or []
    if not reasons:
        return "No notable risk signals found."
    text = str(reasons[0]).strip()
    return text if len(text) <= 135 else text[:132].rstrip() + "..."


def render_highlighted_text(masked_text: str, spans: list[dict[str, Any]]) -> str:
    """Safely escape untrusted email text before injecting <mark> cue spans (XSS-safe)."""
    if not masked_text:
        return "<em>(Empty email body)</em>"
    ordered = sorted(spans, key=lambda s: (s.get("start", 0), s.get("end", 0)))
    parts: list[str] = []
    cursor = 0
    for sp in ordered:
        start = int(sp.get("start", 0))
        end = int(sp.get("end", 0))
        if start < cursor or start < 0 or end > len(masked_text) or end <= start:
            continue
        parts.append(html.escape(masked_text[cursor:start]))
        cat = str(sp.get("category", "generic_greeting"))
        label = html.escape(str(sp.get("label", cat)))
        parts.append(f'<mark class="cue-{html.escape(cat)}" title="{label}">{html.escape(masked_text[start:end])}</mark>')
        cursor = end
    parts.append(html.escape(masked_text[cursor:]))
    return "".join(parts)


def _style_dark_axes(fig: plt.Figure, ax: plt.Axes) -> None:
    fig.patch.set_facecolor(PLOT_BG)
    ax.set_facecolor(PLOT_SURFACE)
    ax.tick_params(axis="both", labelsize=8.4, colors=PLOT_TEXT)
    ax.xaxis.label.set_color(PLOT_MUTED)
    ax.yaxis.label.set_color(PLOT_MUTED)
    ax.title.set_color("#FFFFFF")
    ax.grid(axis="x", color=PLOT_GRID, linestyle="--", linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#312E81")


def plot_shap_bar(shap_features: list[dict[str, Any]], title: str = "Top Classical TreeSHAP Risk Drivers") -> plt.Figure:
    top = sorted(shap_features, key=lambda d: abs(d["shap_value"]), reverse=True)[:10]
    top = list(reversed(top))
    labels = [d["label"] for d in top]
    values = [d["shap_value"] for d in top]
    colors = [PLOT_ROSE if v > 0 else PLOT_TEAL for v in values]

    fig, ax = plt.subplots(figsize=(6.8, 3.85))
    ax.barh(labels, values, color=colors, height=0.62, edgecolor="none")
    ax.axvline(0, color="#64748B", linewidth=1.0)
    ax.set_xlabel("SHAP contribution (→ raises risk | ← lowers risk)", fontsize=8.8)
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
    _style_dark_axes(fig, ax)
    plt.tight_layout()
    return fig


def plot_quantum_shap_bar(qubit_attrs: list[dict[str, Any]]) -> plt.Figure:
    attrs = list(reversed(qubit_attrs))
    labels = [a["qubit"] for a in attrs]
    vals = [a["shap_value"] for a in attrs]
    colors = [PLOT_VIOLET if v >= 0 else PLOT_TEAL for v in vals]

    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    ax.barh(labels, vals, color=colors, height=0.55, edgecolor="none")
    ax.axvline(0, color="#64748B", linewidth=1.0)
    ax.set_xlabel("Exact Shapley impact on VQC phishing probability", fontsize=8.6)
    ax.set_title("4-Qubit Quantum Attribution", fontsize=10.2, fontweight="bold", pad=9)
    _style_dark_axes(fig, ax)
    plt.tight_layout()
    return fig


def plot_quantum_circuit(engine) -> plt.Figure | None:
    try:
        sample_x = np.zeros(engine.n_qubits)
        with plt.rc_context(
            {
                "figure.facecolor": PLOT_BG,
                "axes.facecolor": PLOT_BG,
                "text.color": "#EDE9FE",
                "axes.labelcolor": "#EDE9FE",
                "xtick.color": "#CBD5E1",
                "ytick.color": "#CBD5E1",
                "lines.color": "#A78BFA",
                "patch.edgecolor": "#C4B5FD",
            }
        ):
            fig, _ = qml.draw_mpl(
                engine.q_circuit,
                wire_color="#8B5CF6",
                style="pennylane_sketch",
            )(sample_x, engine.q_weights)
            fig.set_size_inches(8.0, 3.1)
            fig.patch.set_facecolor(PLOT_BG)
            for ax in fig.axes:
                ax.set_facecolor(PLOT_BG)
            fig.subplots_adjust(left=0.06, right=0.98, top=0.94, bottom=0.06)
        return fig
    except Exception:
        return None


def plot_model_metrics_chart(c_metrics: dict[str, Any], q_metrics: dict[str, Any]) -> plt.Figure:
    labels = ["Accuracy", "F1-score", "ROC-AUC"]
    c_vals = [
        float(c_metrics.get("accuracy", 0.0)),
        float(c_metrics.get("f1_score", 0.0)),
        float(c_metrics.get("roc_auc", 0.0)),
    ]
    q_vals = [
        float(q_metrics.get("accuracy", 0.0)),
        float(q_metrics.get("f1_score", 0.0)),
        float(q_metrics.get("roc_auc", 0.0)),
    ]
    x = np.arange(len(labels))
    w = 0.34
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    ax.bar(x - w / 2, c_vals, w, label="Classical Hybrid", color=PLOT_TEAL)
    ax.bar(x + w / 2, q_vals, w, label="Quantum VQC (4-Qubit)", color=PLOT_VIOLET)
    ax.set_ylim(0, 1.15)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Score", fontsize=9)
    ax.set_title("Holdout Benchmark Comparison", fontsize=10.2, fontweight="bold", pad=9)
    _style_dark_axes(fig, ax)
    ax.grid(axis="y", color=PLOT_GRID, linestyle="--", linewidth=0.6, alpha=0.7)
    ax.grid(axis="x", visible=False)
    leg = ax.legend(fontsize=8.2, frameon=False, loc="lower right")
    for text in leg.get_texts():
        text.set_color(PLOT_TEXT)
    for i, v in enumerate(c_vals):
        ax.text(i - w / 2, v + 0.025, f"{v:.2f}", ha="center", fontsize=8.0, color="#FFFFFF", fontweight="bold")
    for i, v in enumerate(q_vals):
        ax.text(i + w / 2, v + 0.025, f"{v:.2f}", ha="center", fontsize=8.0, color="#DDD6FE", fontweight="bold")
    plt.tight_layout()
    return fig


def _folder_pill_html(row: dict[str, Any]) -> str:
    rep = row.get("report") or {}
    meta_folder = str((rep.get("email_meta") or {}).get("folder") or "").strip().upper()
    mbox = str(row.get("mailbox") or "")
    source = str(row.get("source") or "manual").lower()

    if source == "imap":
        label = meta_folder if meta_folder in ("INBOX", "SPAM") else normalize_folder_label(mbox)
        if label == "SPAM":
            return '<span class="clara-pill pill-spam">SPAM</span>'
        return '<span class="clara-pill pill-inbox">INBOX</span>'
    return f'<span class="clara-pill pill-neutral">{html.escape(source.upper())}</span>'


def _existing_imap_scans_map(account: str, mailbox: str) -> dict[str, dict[str, Any]]:
    rows = db.get_scan_results(limit=500, source="imap")
    mapping: dict[str, dict[str, Any]] = {}
    acct_l = account.strip().lower()
    mbox_l = mailbox.strip().lower()
    for r in rows:
        if r.get("account", "").strip().lower() == acct_l and r.get("mailbox", "").strip().lower() == mbox_l:
            uid = str(r.get("uid", ""))
            if uid and uid not in mapping:
                mapping[uid] = r
    return mapping


def scan_live_inbox(cfg: dict[str, Any], engine) -> tuple[bool, str]:
    """Connect read-only via BODY.PEEK[], scan INBOX (+ optional Spam/Junk), deduplicated by Message-ID."""
    include_spam = bool(cfg.get("include_spam", True))
    requested_folders = list(cfg.get("folders") or (DEFAULT_SCAN_FOLDERS if include_spam else ["INBOX"]))
    scanned_ids: list[int] = []
    seen_message_ids: set[str] = set()
    newly_analyzed = 0
    reused_cached = 0
    spam_found = 0
    folders_scanned: list[str] = []

    progress_bar = st.progress(0.0, text=f"Connecting securely to {cfg['host']} (read-only SSL/TLS)...")
    status_line = st.empty()

    try:
        with ReadOnlyIMAPConnector(cfg, timeout=20) as conn:
            resolved_folders = conn.resolve_scan_folders(requested_folders)
            folder_queues: list[tuple[str, str, list[str]]] = []
            total_items = 0
            for server_folder, folder_label in resolved_folders:
                if not conn.select_folder(server_folder):
                    continue
                uids = conn.list_recent_uids(limit=cfg["fetch_limit"], newest_first=True)
                folder_queues.append((server_folder, folder_label, uids))
                folders_scanned.append(folder_label)
                total_items += len(uids)

            if total_items == 0:
                progress_bar.progress(1.0, text="Connected — no emails found in selected folders.")
                st.session_state["last_inbox_scan_ids"] = []
                st.session_state["last_inbox_scan_meta"] = {
                    "account": cfg["user"],
                    "provider": cfg.get("provider", "IMAP"),
                    "host": cfg["host"],
                    "folders_scanned": folders_scanned,
                    "fetched": 0,
                    "spam_count": 0,
                    "newly_analyzed": 0,
                    "reused_cached": 0,
                    "scanned_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                }
                return True, ""

            done = 0
            for server_folder, folder_label, uids in folder_queues:
                if not conn.select_folder(server_folder):
                    done += len(uids)
                    continue
                existing_map = _existing_imap_scans_map(cfg["user"], server_folder)
                for uid in uids:
                    done += 1
                    frac = min(1.0, done / total_items)
                    if uid in existing_map:
                        cached = existing_map[uid]
                        cached_rep = cached.get("report") or {}
                        msg_id_key = str((cached_rep.get("email_meta") or {}).get("message_id") or "").strip().lower()
                        if msg_id_key and msg_id_key in seen_message_ids:
                            continue
                        if msg_id_key:
                            seen_message_ids.add(msg_id_key)
                        scanned_ids.append(int(cached["id"]))
                        reused_cached += 1
                        if folder_label == "SPAM":
                            spam_found += 1
                        status_line.caption(
                            f"({done}/{total_items}) [{folder_label}] Cached: {(cached.get('subject') or '(No subject)')[:50]}"
                        )
                        progress_bar.progress(frac, text=f"Checking {folder_label} ({done}/{total_items})...")
                        continue

                    progress_bar.progress(
                        max(0.03, (done - 0.5) / total_items),
                        text=f"Fetching from {folder_label} ({done}/{total_items}) via BODY.PEEK[]...",
                    )
                    msg = conn.fetch_message_peek(uid, mailbox=server_folder, folder_label=folder_label)
                    if msg is None:
                        continue

                    msg_id_key = (msg.message_id or "").strip().lower()
                    if msg_id_key:
                        if msg_id_key in seen_message_ids:
                            continue
                        seen_message_ids.add(msg_id_key)

                    subj_short = (msg.subject or "(No subject)")[:50]
                    status_line.caption(f"({done}/{total_items}) [{folder_label}] Analyzing: {subj_short}")
                    filtered = filter_and_preprocess(msg.subject, msg.body_text, msg.body_html)
                    db.mark_uid_processed(
                        cfg["user"],
                        server_folder,
                        uid,
                        message_id=msg.message_id,
                        is_bank_email=filtered.is_bank_email,
                    )

                    report = engine.analyze_message(msg)
                    outcome = record_and_notify(
                        report,
                        account=cfg["user"],
                        mailbox=server_folder,
                        uid=uid,
                        source="imap",
                        send_external=True,
                    )
                    scanned_ids.append(int(outcome["scan_id"]))
                    newly_analyzed += 1
                    if folder_label == "SPAM":
                        spam_found += 1
                    progress_bar.progress(frac, text=f"Scanned {done} of {total_items} email(s)...")

        progress_bar.progress(
            1.0,
            text=f"Done! Scanned {len(scanned_ids)} unique email(s) across {', '.join(folders_scanned) or 'INBOX'} ({newly_analyzed} new, {reused_cached} cached).",
        )
        status_line.empty()

        st.session_state["last_inbox_scan_ids"] = scanned_ids
        st.session_state["last_inbox_scan_meta"] = {
            "account": cfg["user"],
            "provider": cfg.get("provider", "IMAP"),
            "host": cfg["host"],
            "folders_scanned": folders_scanned,
            "fetched": len(scanned_ids),
            "spam_count": spam_found,
            "newly_analyzed": newly_analyzed,
            "reused_cached": reused_cached,
            "scanned_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        return True, ""
    except IMAPConnectionError as exc:
        progress_bar.empty()
        status_line.empty()
        return False, str(exc)
    except Exception as exc:
        progress_bar.empty()
        status_line.empty()
        return False, f"Inbox scan failed ({type(exc).__name__}): {exc}"


def run_manual_analysis(email_msg, *, source: str, engine) -> dict[str, Any]:
    report = engine.analyze_message(email_msg)
    outcome = record_and_notify(
        report,
        account=email_msg.account or source,
        mailbox=email_msg.mailbox or source,
        uid=email_msg.uid or "",
        source=source,
        send_external=False,
    )
    st.session_state["selected_scan_id"] = outcome["scan_id"]
    st.session_state["last_manual_outcome"] = {
        **outcome,
        "subject": email_msg.subject or "(No subject)",
        "sender": email_msg.sender_email or email_msg.sender_raw or "Unknown sender",
        "models_agree": report.get("models_agree", True),
        "classical_prob": report["classical"]["probability"],
        "quantum_prob": report["quantum"]["probability"],
    }
    return outcome


def _load_dashboard_rows() -> tuple[list[dict[str, Any]], bool]:
    imap_session = st.session_state.get("clara_imap_session")
    scan_ids = st.session_state.get("last_inbox_scan_ids") or []
    if imap_session and imap_session.get("connected"):
        rows: list[dict[str, Any]] = []
        for sid in scan_ids:
            row = db.get_scan_by_id(int(sid))
            if row is not None:
                rows.append(row)
        return rows, True
    return db.get_scan_results(limit=100), False


def _pick_featured_row(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not rows:
        return None
    sel_id = st.session_state.get("selected_scan_id")
    if sel_id is not None:
        for r in rows:
            if int(r["id"]) == int(sel_id):
                return r
    return max(rows, key=lambda r: (int(r.get("risk_score", 0)), int(r.get("id", 0))))


# ===========================================================================
# 1. Floating Top Pill Navbar + Hero Heading + 3-Card Hero Row
# ===========================================================================
def _render_top_navbar() -> str:
    pending_view = st.session_state.get("pending_view")
    if pending_view in NAV_VIEWS:
        st.session_state["nav_control"] = pending_view
        st.session_state["active_view"] = pending_view
        st.session_state["pending_view"] = None

    nav_l, nav_c, nav_r = st.columns([1.05, 2.55, 1.4], vertical_alignment="center")
    with nav_l:
        st.markdown('<div class="clara-wordmark">Clara<span class="clara-cursor">_</span></div>', unsafe_allow_html=True)
    with nav_c:
        selected_nav = st.segmented_control(
            "Navigation",
            options=NAV_VIEWS,
            label_visibility="collapsed",
            key="nav_control",
        )
        if selected_nav is None:
            selected_nav = st.session_state["active_view"]
        else:
            st.session_state["active_view"] = selected_nav
    with nav_r:
        b1, b2 = st.columns(2, gap="small")
        with b1:
            if st.button("Scan Inbox", type="primary", width="stretch", key="nav_scan_inbox"):
                _navigate_to(VIEW_OVERVIEW)
                st.rerun()
        with b2:
            if st.button("Test Email", width="stretch", key="nav_test_email"):
                _navigate_to(VIEW_ANALYZER)
                st.rerun()

    return st.session_state["active_view"]


def _render_hero_section(rows: list[dict[str, Any]], is_live_inbox: bool, engine) -> None:
    featured = _pick_featured_row(rows)
    imap_session = st.session_state.get("clara_imap_session")
    is_connected = bool(imap_session and imap_session.get("connected"))
    total_scanned = len(rows)
    blocked_count = sum(1 for r in rows if r.get("verdict") == "FAKE")

    # Oversized Two-Tone Hero Heading
    st.markdown(
        """
        <div class="clara-hero-wrap">
          <h1 class="clara-hero-title">
            <span class="hero-white">Clara</span> <span class="hero-slate">Shield</span><span class="hero-dot">.</span>
          </h1>
          <p class="clara-hero-tagline">
            Real-time AI &amp; quantum analysis explaining every suspicious bank email.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="clara-hero-halo"></div>', unsafe_allow_html=True)

    # Signature 3-Card Hero Row
    c_left, c_center, c_right = st.columns([1, 1.15, 1], gap="medium", vertical_alignment="center")

    with c_left:
        conn_pill = (
            '<span class="clara-pill pill-safe">● Live Inbox Connected</span>'
            if is_connected
            else '<span class="clara-pill pill-violet">● Read-Only Shield Ready</span>'
        )
        scope_line = (
            f"Monitoring <b>{html.escape(str(imap_session.get('user', '')))}</b> via SSL/TLS BODY.PEEK[]."
            if is_connected
            else "Connect Gmail, Outlook, or Yahoo in memory — or test suspicious <code>.eml</code> files right away."
        )
        st.markdown(
            f"""
            <div class="clara-glass-card clara-hero-side">
              <div>
                <div class="clara-eyebrow">Live Defense Status</div>
                <div class="clara-pill-row">{conn_pill}</div>
                <div class="clara-side-desc">{scope_line}</div>
              </div>
              <div style="font-size:0.79rem;color:#CBD5E1;margin-top:0.85rem;">
                Zero credential persistence · Static URL checks only
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        hb1, hb2 = st.columns(2, gap="small")
        with hb1:
            if st.button("Upload .eml", width="stretch", key="hero_upload_eml"):
                _navigate_to(VIEW_ANALYZER)
                st.rerun()
        with hb2:
            if st.button("Demo Mode", width="stretch", key="hero_demo_mode"):
                sample_path = SAMPLES_DIR / "fake_debit_alert.eml"
                if sample_path.exists():
                    msg = parse_eml_bytes(
                        sample_path.read_bytes(),
                        uid="fake_debit_alert.eml",
                        mailbox="samples",
                        account="demo",
                        source="demo",
                    )
                    with st.spinner("Running Clara demo analysis..."):
                        run_manual_analysis(msg, source="demo", engine=engine)
                    _navigate_to(VIEW_ANALYZER)
                    st.rerun()

    with c_center:
        if featured:
            f_score = int(featured.get("risk_score", 0))
            f_verdict = str(featured.get("verdict", "SAFE")).upper()
            f_subj = str(featured.get("subject") or "(No subject)")
            if len(f_subj) > 54:
                f_subj = f_subj[:51].rstrip() + "..."
            v_bg = (
                "rgba(244,63,94,0.28)" if f_verdict == "FAKE"
                else ("rgba(245,158,11,0.28)" if f_verdict == "SUSPICIOUS" else "rgba(16,185,129,0.28)")
            )
            v_border = (
                "rgba(253,164,175,0.65)" if f_verdict == "FAKE"
                else ("rgba(253,224,71,0.65)" if f_verdict == "SUSPICIOUS" else "rgba(110,231,183,0.65)")
            )
        else:
            f_score = 0
            f_verdict = "READY"
            f_subj = "Connect inbox or run Demo Mode to scan."
            v_bg = "rgba(15,7,40,0.38)"
            v_border = "rgba(255,255,255,0.35)"

        st.markdown(
            f"""
            <div class="clara-mesh-card">
              <div style="display:flex;align-items:center;justify-content:space-between;gap:0.5rem;">
                <span class="clara-mesh-label">Live Risk Score</span>
                <span class="clara-pill" style="background:{v_bg};border-color:{v_border};color:#FFFFFF;">
                  {html.escape(f_verdict)}
                </span>
              </div>
              <div>
                <div class="clara-mesh-score-row">
                  <span class="clara-mesh-score">{f_score}</span>
                  <span class="clara-mesh-denom">/ 100</span>
                </div>
                <div style="font-size:0.86rem;color:rgba(255,255,255,0.88);line-height:1.35;">
                  {html.escape(f_subj)}
                </div>
              </div>
              <div class="clara-mesh-meta">
                <span class="clara-mesh-stat">{total_scanned} Scanned</span>
                <span class="clara-mesh-stat">{blocked_count} Blocked</span>
                <span class="clara-mesh-stat">{'INBOX' if is_live_inbox else 'DEMO + DB'}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c_right:
        c_metrics = engine.classical_bundle.get("metrics", {})
        q_metrics = engine.quantum_bundle.get("metrics", {})
        c_lat = float(c_metrics.get("avg_inference_ms", 0.0))
        q_lat = float(q_metrics.get("avg_inference_ms", 0.0))
        if featured:
            agree = bool(featured.get("models_agree", True))
            agree_pill = (
                '<span class="clara-pill pill-agree">✓ Models Agree</span>'
                if agree
                else '<span class="clara-pill pill-disagree">! Models Disagree</span>'
            )
            c_prob = float(featured.get("classical_prob", 0.0))
            q_prob = float(featured.get("quantum_prob", 0.0))
            prob_pills = (
                f'<span class="clara-pill pill-inbox">XGB+TF: {c_prob:.0%}</span>'
                f'<span class="clara-pill pill-violet">4Q VQC: {q_prob:.0%}</span>'
            )
        else:
            agree_pill = '<span class="clara-pill pill-agree">Dual Engine Active</span>'
            prob_pills = (
                f'<span class="clara-pill pill-inbox">F1: {float(c_metrics.get("f1_score", 0)):.2f}</span>'
                f'<span class="clara-pill pill-violet">4 Qubits</span>'
            )
        st.markdown(
            f"""
            <div class="clara-glass-card clara-hero-side">
              <div>
                <div class="clara-eyebrow">Hybrid Intelligence</div>
                <div class="clara-side-title">Perfected by AI + Quantum</div>
                <div class="clara-pill-row">
                  {agree_pill}
                  {prob_pills}
                </div>
              </div>
              <div style="display:flex;flex-wrap:wrap;gap:0.4rem;margin-top:0.65rem;">
                <span class="clara-pill pill-neutral">Classical: {c_lat:.2f} ms</span>
                <span class="clara-pill pill-neutral">Quantum: {q_lat:.2f} ms</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ===========================================================================
# Connect & Scan Panel
# ===========================================================================
def _render_connect_panel(engine) -> None:
    imap_session = st.session_state.get("clara_imap_session")
    is_connected = bool(imap_session and imap_session.get("connected"))

    st.markdown(
        '<div class="clara-section-title"><span class="clara-section-dot"></span>Connect &amp; Scan Email</div>',
        unsafe_allow_html=True,
    )

    if not is_connected:
        with st.container(border=True):
            c1, c2, c3 = st.columns([1.15, 1.35, 0.55])
            with c1:
                provider = st.selectbox(
                    "Email Provider",
                    options=list(IMAP_PROVIDERS.keys()),
                    key="imap_provider",
                    on_change=_on_provider_change,
                )
            with c2:
                is_custom = provider == "Custom IMAP"
                host = st.text_input(
                    "IMAP Host",
                    key="imap_host",
                    placeholder="imap.example.com",
                    disabled=not is_custom,
                )
            with c3:
                port = st.number_input(
                    "Port",
                    min_value=1,
                    max_value=65535,
                    key="imap_port",
                    step=1,
                    disabled=not is_custom,
                )

            e1, e2 = st.columns(2)
            with e1:
                email_addr = st.text_input(
                    "Email Address",
                    key="imap_email",
                    placeholder="you@gmail.com",
                    autocomplete="email",
                )
            with e2:
                app_pw = st.text_input(
                    "App Password",
                    type="password",
                    key="imap_password",
                    placeholder="xxxx xxxx xxxx xxxx",
                )
                st.markdown(
                    '<div class="clara-helper">For Gmail, turn on 2-Step Verification and generate a 16-character App Password (never use your main password).</div>',
                    unsafe_allow_html=True,
                )

            o1, o2, o3 = st.columns([1.25, 0.9, 1.0])
            with o1:
                scan_limit = st.slider(
                    "How many latest emails to scan (per folder)",
                    min_value=5,
                    max_value=50,
                    step=5,
                    key="imap_scan_limit",
                )
            with o2:
                st.write("")
                include_spam = st.checkbox(
                    "Include Spam / Junk folder",
                    key="include_spam_folder",
                    help="Also checks [Gmail]/Spam (or Spam / Junk for non-Gmail IMAP) in read-only mode.",
                )
            with o3:
                st.write("")
                st.toggle(
                    "Only show bank/transaction emails",
                    key="only_bank_emails",
                    help="Turn OFF to inspect every scanned email, including non-bank messages.",
                )

            connect_clicked = st.button(
                "🔐 Connect & Scan My Inbox",
                type="primary",
                width="stretch",
                key="btn_connect_scan",
            )

            if st.session_state.get("connect_error"):
                st.error(st.session_state["connect_error"])
            if st.session_state.get("connect_notice"):
                st.info(st.session_state["connect_notice"])

            if connect_clicked:
                st.session_state["connect_error"] = ""
                st.session_state["connect_notice"] = ""
                ok, err_msg = validate_imap_inputs(email_addr, app_pw, host, int(port))
                if not ok:
                    st.session_state["connect_error"] = err_msg
                    st.rerun()

                cfg = build_imap_config(
                    email_addr,
                    app_pw,
                    host=host,
                    port=int(port),
                    folder="INBOX",
                    folders=list(DEFAULT_SCAN_FOLDERS) if include_spam else ["INBOX"],
                    fetch_limit=int(scan_limit),
                    provider=provider,
                )
                cfg["include_spam"] = bool(include_spam)
                success, scan_err = scan_live_inbox(cfg, engine)
                if success:
                    st.session_state["clara_imap_session"] = {
                        **cfg,
                        "connected": True,
                    }
                    _navigate_to(VIEW_OVERVIEW)
                    st.session_state["connect_error"] = ""
                    st.session_state["connect_notice"] = ""
                    st.rerun()
                else:
                    st.session_state["connect_error"] = scan_err
                    st.rerun()
    else:
        meta = st.session_state.get("last_inbox_scan_meta") or {}
        acct_disp = html.escape(str(imap_session.get("user", "")))
        prov_disp = html.escape(str(imap_session.get("provider", "IMAP")))
        host_disp = html.escape(str(imap_session.get("host", "")))
        scanned_at = html.escape(str(meta.get("scanned_at", "")))
        reused = int(meta.get("reused_cached", 0))
        new_n = int(meta.get("newly_analyzed", 0))
        folders_disp = ", ".join(meta.get("folders_scanned") or ["INBOX"])

        with st.container(border=True):
            st.markdown(
                f"""
                <div class="clara-pill-row" style="margin:0 0 0.65rem 0;">
                  <span class="clara-pill pill-safe">● Connected (Read-Only)</span>
                  <span style="font-weight:700;color:#FFFFFF;">{acct_disp}</span>
                  <span class="clara-pill pill-neutral">{prov_disp} · {host_disp}</span>
                  <span class="clara-pill pill-violet">Folders: {html.escape(folders_disp)}</span>
                  <span class="clara-pill pill-neutral">BODY.PEEK[]</span>
                  <span style="font-size:0.79rem;color:#CBD5E1;margin-left:auto;">
                    Last scan: {scanned_at} ({new_n} new, {reused} cached)
                  </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            rc1, rc2, rc3, rc4, rc5 = st.columns([1.15, 0.9, 1.0, 0.9, 0.6])
            with rc1:
                new_limit = st.slider(
                    "Latest emails per folder",
                    min_value=5,
                    max_value=50,
                    step=5,
                    key="imap_scan_limit",
                )
            with rc2:
                st.write("")
                rescan_spam = st.checkbox(
                    "Include Spam / Junk folder",
                    key="include_spam_folder",
                    help="Also checks [Gmail]/Spam (or Spam / Junk for non-Gmail IMAP).",
                )
            with rc3:
                st.write("")
                st.toggle(
                    "Only show bank/transaction emails",
                    key="only_bank_emails",
                    help="Turn OFF to inspect all fetched emails.",
                )
            with rc4:
                st.write("")
                rescan_clicked = st.button(
                    "🔄 Refresh / Rescan Inbox",
                    type="primary",
                    width="stretch",
                    key="btn_rescan_inbox",
                )
            with rc5:
                st.write("")
                if st.button("Disconnect", width="stretch", key="btn_disconnect"):
                    _disconnect_email()
                    st.rerun()

            if st.session_state.get("connect_error"):
                st.error(st.session_state["connect_error"])

            if rescan_clicked:
                st.session_state["connect_error"] = ""
                cfg = {
                    **imap_session,
                    "fetch_limit": int(new_limit),
                    "include_spam": bool(rescan_spam),
                    "folders": list(DEFAULT_SCAN_FOLDERS) if rescan_spam else ["INBOX"],
                }
                st.session_state["clara_imap_session"] = cfg
                success, scan_err = scan_live_inbox(cfg, engine)
                if success:
                    _navigate_to(VIEW_OVERVIEW)
                    st.rerun()
                else:
                    st.session_state["connect_error"] = scan_err
                    st.rerun()


# ===========================================================================
# View 1: Overview (Connect + KPI Summary + Sorted Threat Queue)
# ===========================================================================
def _render_overview(rows: list[dict[str, Any]], is_live_inbox: bool, engine) -> None:
    _render_connect_panel(engine)

    only_bank = bool(st.session_state.get("only_bank_emails", True))
    total_fetched = len(rows)
    bank_count = sum(1 for r in rows if r.get("is_bank_email"))
    fake_count = sum(1 for r in rows if r.get("verdict") == "FAKE")
    suspicious_count = sum(1 for r in rows if r.get("verdict") == "SUSPICIOUS")
    safe_count = sum(1 for r in rows if r.get("verdict") == "SAFE")

    displayed = [r for r in rows if r.get("is_bank_email")] if only_bank else list(rows)
    displayed.sort(key=lambda r: (int(r.get("risk_score", 0)), int(r.get("id", 0))), reverse=True)

    st.markdown(
        '<div class="clara-section-title"><span class="clara-section-dot"></span>Threat Queue &amp; Scan Summary</div>',
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.markdown(f'<div class="clara-kpi"><div class="clara-kpi-label">Total Fetched</div><div class="clara-kpi-val">{total_fetched}</div></div>', unsafe_allow_html=True)
    with k2:
        st.markdown(f'<div class="clara-kpi"><div class="clara-kpi-label">Bank Emails Found</div><div class="clara-kpi-val" style="color:#C4B5FD;">{bank_count}</div></div>', unsafe_allow_html=True)
    with k3:
        st.markdown(f'<div class="clara-kpi"><div class="clara-kpi-label">Fake Alerts</div><div class="clara-kpi-val" style="color:#FDA4AF;">{fake_count}</div></div>', unsafe_allow_html=True)
    with k4:
        st.markdown(f'<div class="clara-kpi"><div class="clara-kpi-label">Suspicious</div><div class="clara-kpi-val" style="color:#FCD34D;">{suspicious_count}</div></div>', unsafe_allow_html=True)
    with k5:
        st.markdown(f'<div class="clara-kpi"><div class="clara-kpi-label">Safe</div><div class="clara-kpi-val" style="color:#6EE7B7;">{safe_count}</div></div>', unsafe_allow_html=True)

    st.write("")
    scope_label = "live connected inbox" if is_live_inbox else "saved demo & manual scans"
    filter_note = "bank/transaction emails only" if only_bank else "all emails"
    st.caption(f"Showing {len(displayed)} email(s) from {scope_label} ({filter_note}) — sorted by highest Risk Score first.")

    if not displayed:
        if total_fetched > 0 and only_bank:
            st.info("No bank/transaction emails matched the filter. Toggle **Only show bank/transaction emails** OFF above to view all fetched emails.")
        else:
            st.info("No scanned emails yet. Connect your inbox above or click **Demo Mode** / **Test Email**.")
        return

    for row in displayed:
        rep = row.get("report") or {}
        verdict = str(row.get("verdict", "SAFE")).upper()
        score = int(row.get("risk_score", 0))
        subj = str(row.get("subject") or "(No subject)")
        sender = str(row.get("sender") or "Unknown sender")
        date_str = str(row.get("date_header") or row.get("created_at") or "")
        reason = top_one_line_reason(rep)
        agree = bool(row.get("models_agree", True))
        folder_pill = _folder_pill_html(row)
        bank_tag = "" if row.get("is_bank_email") else '<span class="clara-pill pill-neutral">Non-bank</span>'

        st.markdown(
            f"""
            <div class="clara-card {card_accent_class(verdict)}">
              <div class="clara-pill-row" style="margin-top:0;">
                <span class="clara-pill {verdict_pill_class(verdict)}">{html.escape(verdict)}</span>
                <span style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.05rem;font-weight:800;color:{score_text_color(score)};">{score}/100</span>
                {folder_pill}
                {bank_tag}
                <span class="clara-pill {'pill-agree' if agree else 'pill-disagree'}">
                  {'Models Agree' if agree else 'Models Disagree'}
                </span>
                <span style="font-size:0.79rem;color:#CBD5E1;margin-left:auto;">{html.escape(date_str[:32])}</span>
              </div>
              <div style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:700;font-size:1.02rem;color:#FFFFFF;line-height:1.3;">{html.escape(subj)}</div>
              <div style="font-size:0.85rem;color:#CBD5E1;margin-top:0.2rem;"><b style="color:#FFFFFF;">From:</b> {html.escape(sender)}</div>
              <div class="clara-reason-line"><b>Top reason:</b> {html.escape(reason)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        b_col, _ = st.columns([1.65, 4.35])
        with b_col:
            if st.button("Open Full Report →", key=f"inspect_card_{row['id']}", width="stretch"):
                st.session_state["selected_scan_id"] = int(row["id"])
                _navigate_to(VIEW_ANALYZER)
                st.rerun()


# ===========================================================================
# View 2: Alerts Feed
# ===========================================================================
def _render_alerts() -> None:
    st.markdown(
        '<div class="clara-section-title"><span class="clara-section-dot"></span>Active Threat Alerts</div>',
        unsafe_allow_html=True,
    )
    f1, f2 = st.columns([1.2, 1])
    with f1:
        sev_filter = st.selectbox("Severity filter", options=["ALL", "CRITICAL", "HIGH", "MEDIUM", "LOW"], index=0)
    with f2:
        st.write("")
        only_open = st.checkbox("Only unacknowledged alerts", value=False)

    alerts = db.get_alerts(limit=100, severity=sev_filter, only_unacknowledged=only_open)
    if not alerts:
        st.info("No alerts match this filter yet. Connect your inbox or run **Demo Mode** to test Clara.")
        return

    for alert in alerts:
        sev = alert["severity"]
        sev_cls = "pill-fake" if sev in ("CRITICAL", "HIGH") else ("pill-suspicious" if sev == "MEDIUM" else "pill-safe")
        scan_row = db.get_scan_by_id(int(alert["scan_id"]))
        folder_pill = _folder_pill_html(scan_row) if scan_row else ""
        ack_tag = " · Acknowledged" if alert["acknowledged"] else ""
        st.markdown(
            f"""
            <div class="clara-card {card_accent_class(alert['verdict'])}">
              <div class="clara-pill-row" style="margin-top:0;">
                <span class="clara-pill {sev_cls}">{html.escape(sev)}</span>
                <span class="clara-pill {verdict_pill_class(alert['verdict'])}">{html.escape(alert['verdict'])} · {int(alert['risk_score'])}/100</span>
                {folder_pill}
                <span class="clara-pill pill-neutral">via {html.escape(alert.get('channels_sent', 'in_app'))}</span>
                <span style="font-size:0.79rem;color:#CBD5E1;margin-left:auto;">{html.escape(alert['created_at'])}{ack_tag}</span>
              </div>
              <div style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:700;font-size:1rem;color:#FFFFFF;">{html.escape(alert['subject'] or '(No subject)')}</div>
              <div style="font-size:0.85rem;color:#CBD5E1;margin-top:0.2rem;">From: <code>{html.escape(alert['sender'])}</code></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        a1, a2, _ = st.columns([1.3, 1.3, 3.8])
        with a1:
            if st.button("Inspect in Analyzer →", key=f"alert_open_{alert['id']}", width="stretch"):
                st.session_state["selected_scan_id"] = int(alert["scan_id"])
                _navigate_to(VIEW_ANALYZER)
                st.rerun()
        with a2:
            if not alert["acknowledged"] and st.button("Acknowledge", key=f"alert_ack_{alert['id']}", width="stretch"):
                db.acknowledge_alert(int(alert["id"]))
                st.rerun()


# ===========================================================================
# View 3: Analyzer (Split-Pane Email Detail + Backup Manual Test / .eml / Demo)
# ===========================================================================
def _render_analyzer(rows: list[dict[str, Any]], engine) -> None:
    st.markdown(
        '<div class="clara-section-title"><span class="clara-section-dot"></span>Split-Pane Email Analyzer</div>',
        unsafe_allow_html=True,
    )

    pool = rows if rows else db.get_scan_results(limit=100)
    if pool:
        pool_sorted = sorted(pool, key=lambda r: (int(r.get("risk_score", 0)), int(r.get("id", 0))), reverse=True)
        scan_options = {
            int(r["id"]): f"[{r['verdict']} {r['risk_score']}/100] {(r['subject'] or '(No subject)')[:54]}"
            for r in pool_sorted
        }
        selected_id = st.session_state.get("selected_scan_id")
        if selected_id not in scan_options:
            selected_id = next(iter(scan_options.keys()))

        sel_c, back_c = st.columns([3.8, 1.2], vertical_alignment="bottom")
        with sel_c:
            chosen_id = st.selectbox(
                "Select scanned email",
                options=list(scan_options.keys()),
                index=list(scan_options.keys()).index(selected_id),
                format_func=lambda i: scan_options[i],
            )
        with back_c:
            if st.button("← Back to Overview", width="stretch", key="btn_back_overview"):
                _navigate_to(VIEW_OVERVIEW)
                st.rerun()

        st.session_state["selected_scan_id"] = chosen_id
        selected_row = db.get_scan_by_id(int(chosen_id))
        report = selected_row["report"] if selected_row else {}

        if report:
            verdict = str(report.get("verdict", "SAFE")).upper()
            score = int(report.get("risk_score", 0))
            auth = report.get("auth_status", {})
            sender_checks = report.get("sender_checks", {})
            meta = report.get("email_meta", {})
            folder_pill = _folder_pill_html(selected_row)

            # Split-Pane Detail View
            pane_l, pane_r = st.columns([1.05, 1], gap="medium")

            with pane_l:
                st.markdown(
                    f"""
                    <div class="clara-card {card_accent_class(verdict)}">
                      <div class="clara-pill-row" style="margin-top:0;">
                        <span class="clara-pill {verdict_pill_class(verdict)}" style="font-size:0.86rem;padding:0.3rem 0.85rem;">{html.escape(verdict)}</span>
                        <span style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.35rem;font-weight:800;color:{score_text_color(score)};">{score}/100</span>
                        {folder_pill}
                        <span class="clara-pill {'pill-agree' if report.get('models_agree') else 'pill-disagree'}" style="margin-left:auto;">
                          {'Models Agree' if report.get('models_agree') else 'Models Disagree'}
                        </span>
                      </div>
                      <div class="clara-score-track">
                        <div class="clara-score-fill" style="width:{score}%;background:{score_bar_color(score)};"></div>
                      </div>
                      <div style="font-size:0.88rem;color:#CBD5E1;line-height:1.55;">
                        <b style="color:#FFFFFF;">Subject:</b> {html.escape(meta.get('subject') or '(No subject)')}<br/>
                        <b style="color:#FFFFFF;">From:</b> {html.escape(meta.get('sender_raw') or '(Missing)')}<br/>
                        <b style="color:#FFFFFF;">Reply-To:</b> {html.escape(meta.get('reply_to_raw') or 'N/A')} &nbsp;·&nbsp;
                        <b style="color:#FFFFFF;">Date:</b> {html.escape(meta.get('date_header') or 'N/A')}
                      </div>
                      <div class="clara-pill-row" style="margin-top:0.55rem;">
                        <span class="clara-pill {auth_pill_class(auth.get('spf', 'unknown'))}">SPF: {html.escape(str(auth.get('spf', 'unknown')).upper())}</span>
                        <span class="clara-pill {auth_pill_class(auth.get('dkim', 'unknown'))}">DKIM: {html.escape(str(auth.get('dkim', 'unknown')).upper())}</span>
                        <span class="clara-pill {auth_pill_class(auth.get('dmarc', 'unknown'))}">DMARC: {html.escape(str(auth.get('dmarc', 'unknown')).upper())}</span>
                        <span class="clara-pill {'pill-fake' if sender_checks.get('reply_to_mismatch') else 'pill-neutral'}">
                          Reply-To: {'MISMATCH' if sender_checks.get('reply_to_mismatch') else 'OK'}
                        </span>
                        <span class="clara-pill {'pill-fake' if sender_checks.get('display_name_spoofing') else 'pill-neutral'}">
                          Display Name: {'SPOOFED' if sender_checks.get('display_name_spoofing') else 'OK'}
                        </span>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown("#### Highlighted Suspicious Words")
                st.caption("Red = OTP/credential · Orange = KYC/freeze · Amber = urgency · Slate = generic greeting (accounts masked)")
                hl_html = render_highlighted_text(
                    report.get("masked_body", ""),
                    report.get("highlighted_spans", []),
                )
                st.markdown(f'<div class="clara-email-box">{hl_html}</div>', unsafe_allow_html=True)

                urls = report.get("urls", [])
                st.markdown("#### Static URL Inspection (never fetched)")
                if not urls:
                    st.success("No URLs detected in this email.")
                else:
                    for u in urls:
                        rp = "pill-fake" if u["risk"] == "HIGH" else ("pill-suspicious" if u["risk"] == "MEDIUM" else "pill-safe")
                        flags_str = ", ".join(u["flags"]) if u["flags"] else "No red flags"
                        anchor_line = f"<br/><b style='color:#FFFFFF;'>Anchor text:</b> {html.escape(u['anchor_text'])}" if u.get("anchor_text") else ""
                        look_line = f"<br/><b style='color:#FFFFFF;'>Lookalike:</b> {html.escape(u['lookalike_reason'])}" if u.get("lookalike_reason") else ""
                        st.markdown(
                            f"""
                            <div class="clara-card" style="padding:0.7rem 0.9rem;">
                              <span class="clara-pill {rp}">{html.escape(u['risk'])}</span>
                              <span class="clara-url-code">{html.escape(u['url'])}</span>
                              <div style="font-size:0.81rem;color:#CBD5E1;margin-top:0.35rem;">
                                <b style="color:#E2E8F0;">Flags:</b> {html.escape(flags_str)}{anchor_line}{look_line}
                              </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

            with pane_r:
                act_cls = "action-fake" if verdict == "FAKE" else ("action-suspicious" if verdict == "SUSPICIOUS" else "action-safe")
                st.markdown(
                    f'<div class="clara-action-box {act_cls}">Recommended Action: {html.escape(report.get("recommended_action", ""))}</div>',
                    unsafe_allow_html=True,
                )

                st.write("")
                st.markdown("#### Plain-English SHAP Reasons")
                reasons_html = "".join(
                    f'<li style="margin-bottom:0.38rem;color:#CBD5E1;font-size:0.88rem;line-height:1.48;">{html.escape(r)}</li>'
                    for r in report.get("plain_english_reasons", [])
                )
                st.markdown(
                    f'<div class="clara-card"><ul style="margin:0;padding-left:1.15rem;">{reasons_html}</ul></div>',
                    unsafe_allow_html=True,
                )

                st.markdown("#### Horizontal SHAP Feature Chart")
                shap_feats = report.get("classical", {}).get("shap_features", [])
                if shap_feats:
                    fig_shap = plot_shap_bar(shap_feats)
                    st.pyplot(fig_shap, width="stretch")
                    plt.close(fig_shap)

                bd = report.get("score_breakdown", {})
                with st.expander("Deterministic Score Breakdown (0–100)"):
                    st.markdown(
                        f"- Classical ML component: **+{bd.get('ml_classical_pts', 0):.1f}** pts (max 35)\n"
                        f"- Quantum VQC component: **+{bd.get('ml_quantum_pts', 0):.1f}** pts (max 10)\n"
                        f"- Security rules (capped): **{bd.get('rule_capped_pts', 0):+.1f}** pts (raw: {bd.get('rule_raw_pts', 0):+.1f})\n"
                        f"- **Final Risk Score: {bd.get('final_score', 0)} / 100**"
                    )
                    if bd.get("rules"):
                        st.dataframe(
                            pd.DataFrame(bd["rules"])[["rule", "severity", "points", "detail"]],
                            width="stretch",
                            hide_index=True,
                        )

                tfidf_items = report.get("classical", {}).get("tfidf_contributions", [])
                if tfidf_items:
                    with st.expander("Top TF-IDF Text Token Signals"):
                        t_df = pd.DataFrame(tfidf_items)
                        t_df.columns = ["Token / N-gram", "LR Contribution"]
                        st.dataframe(t_df, width="stretch", hide_index=True)

                atts = report.get("attachments", [])
                if atts or report.get("hidden_html_flags") or report.get("zero_width_count", 0) > 0:
                    with st.expander("Attachment & Hidden HTML Signals", expanded=True):
                        if atts:
                            st.dataframe(
                                pd.DataFrame(
                                    [
                                        {
                                            "Filename": a["filename"],
                                            "Type": a["content_type"],
                                            "Bytes": a["size"],
                                            "Risk": a["risk"],
                                            "Flags": ", ".join(a["flags"]) or "None",
                                        }
                                        for a in atts
                                    ]
                                ),
                                width="stretch",
                                hide_index=True,
                            )
                        if report.get("hidden_html_flags"):
                            st.warning(f"Hidden/active HTML: {', '.join(report['hidden_html_flags'])}")
                        if report.get("zero_width_count", 0) > 0:
                            st.warning(f"Stripped {report['zero_width_count']} invisible zero-width character(s).")
    else:
        st.info("No scanned emails yet — test one below using Demo Mode, `.eml` upload, or raw paste.")

    # Backup Manual Test (.eml / Paste / Demo)
    st.divider()
    st.markdown(
        '<div class="clara-section-title"><span class="clara-section-dot"></span>Manual Test (.eml / Paste / Demo)</div>',
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        d1, d2, d3 = st.columns(3)
        for col, label, filename in [
            (d1, "🚨 Fake Debit Alert", "fake_debit_alert.eml"),
            (d2, "⛔ Fake KYC Freeze", "fake_kyc_freeze.eml"),
            (d3, "✅ Legit Bank Alert", "legit_bank_alert.eml"),
        ]:
            with col:
                if st.button(label, width="stretch", key=f"demo_{filename}"):
                    sample_path = SAMPLES_DIR / filename
                    if sample_path.exists():
                        msg = parse_eml_bytes(
                            sample_path.read_bytes(),
                            uid=filename,
                            mailbox="samples",
                            account="demo",
                            source="demo",
                        )
                        with st.spinner(f"Analyzing {filename}..."):
                            run_manual_analysis(msg, source="demo", engine=engine)
                        st.rerun()

        last_out = st.session_state.get("last_manual_outcome")
        if last_out:
            v = last_out["verdict"]
            st.markdown(
                f"""
                <div class="clara-card {card_accent_class(v)}" style="margin-top:0.75rem;">
                  <div class="clara-pill-row" style="margin-top:0;">
                    <span class="clara-pill {verdict_pill_class(v)}">{html.escape(v)} · {last_out['risk_score']}/100</span>
                    <span class="clara-pill pill-inbox">Classical: {last_out['classical_prob']:.1%}</span>
                    <span class="clara-pill pill-violet">Quantum: {last_out['quantum_prob']:.1%}</span>
                    <span class="clara-pill {'pill-agree' if last_out['models_agree'] else 'pill-disagree'}">
                      {'Models Agree' if last_out['models_agree'] else 'Models Disagree'}
                    </span>
                  </div>
                  <div style="font-size:0.88rem;color:#FFFFFF;">
                    <b>{html.escape(last_out['subject'])}</b>
                    <span style="color:#CBD5E1;"> &nbsp;·&nbsp; From {html.escape(last_out['sender'])}</span>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.write("")
        up_col, paste_col = st.columns(2, gap="medium")
        with up_col:
            st.markdown("#### Upload `.eml` File")
            uploaded = st.file_uploader("Choose a raw email (.eml) file", type=["eml"])
            if uploaded is not None and st.button("Analyze Uploaded `.eml`", type="primary", width="stretch"):
                msg = parse_eml_bytes(
                    uploaded.getvalue(),
                    uid=uploaded.name,
                    mailbox="upload",
                    account="manual",
                    source="manual",
                )
                with st.spinner("Running Clara 9-stage analysis..."):
                    run_manual_analysis(msg, source="manual", engine=engine)
                st.rerun()

        with paste_col:
            st.markdown("#### Paste Raw Email Text")
            p_subject = st.text_input("Optional Subject", placeholder="e.g., Urgent KYC Update Required")
            p_sender = st.text_input("Optional From / Sender", placeholder="e.g., HDFC Bank <alerts@hdfc-verify.xyz>")
            p_body = st.text_area(
                "Email body (or full raw RFC-822 text with headers)",
                height=140,
                placeholder="Paste suspicious bank email text here. Missing SMTP headers are handled gracefully.",
            )
            if st.button("Analyze Pasted Text", type="primary", width="stretch"):
                if not p_body.strip():
                    st.warning("Please paste some email text first.")
                else:
                    msg = parse_raw_text(p_body, subject=p_subject, sender=p_sender, source="manual")
                    with st.spinner("Running Clara 9-stage analysis..."):
                        run_manual_analysis(msg, source="manual", engine=engine)
                    st.rerun()


# ===========================================================================
# View 4: Quantum Lab (Classical vs. 4-Qubit PennyLane VQC)
# ===========================================================================
def _render_quantum_lab(rows: list[dict[str, Any]], engine) -> None:
    st.markdown(
        '<div class="clara-section-title"><span class="clara-section-dot"></span>Quantum Lab — Classical vs. 4-Qubit PennyLane VQC</div>',
        unsafe_allow_html=True,
    )

    c_metrics = engine.classical_bundle.get("metrics", {})
    q_metrics = engine.quantum_bundle.get("metrics", {})
    featured = _pick_featured_row(rows)

    if featured and featured.get("report"):
        rep = featured["report"]
        cl = rep.get("classical", {})
        qu = rep.get("quantum", {})
        agree = bool(rep.get("models_agree", True))

        st.markdown(
            f"""
            <div class="clara-card">
              <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:0.5rem;">
                <div>
                  <div class="clara-eyebrow" style="margin-bottom:0.2rem;">Active Scan #{featured['id']}</div>
                  <div style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:700;font-size:1.05rem;color:#FFFFFF;">
                    {html.escape(featured['subject'] or '(No subject)')}
                  </div>
                </div>
                <span class="clara-pill {'pill-agree' if agree else 'pill-disagree'}" style="font-size:0.86rem;padding:0.32rem 0.85rem;">
                  {'✓ Models Agree' if agree else '! Models Disagree'}
                </span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2 = st.columns(2, gap="medium")
        with m1:
            st.markdown(
                f"""
                <div class="clara-glass-card">
                  <div class="clara-eyebrow">Classical Hybrid (XGBoost + TF-IDF LR)</div>
                  <div class="clara-pill-row">
                    <span class="clara-pill {verdict_pill_class(cl.get('verdict', 'SAFE'))}">{html.escape(cl.get('verdict', 'SAFE'))}</span>
                    <span style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.6rem;font-weight:800;color:#FFFFFF;">{float(cl.get('probability', 0)):.1%}</span>
                  </div>
                  <div style="font-size:0.86rem;color:#CBD5E1;">
                    XGBoost numeric prob: <b style="color:#FFFFFF;">{float(cl.get('xgb_probability', 0)):.1%}</b> &nbsp;·&nbsp;
                    TF-IDF LR prob: <b style="color:#FFFFFF;">{float(cl.get('tfidf_probability', 0)):.1%}</b>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                f"""
                <div class="clara-glass-card">
                  <div class="clara-eyebrow">Quantum VQC (4-Qubit PennyLane)</div>
                  <div class="clara-pill-row">
                    <span class="clara-pill {verdict_pill_class(qu.get('verdict', 'SAFE'))}">{html.escape(qu.get('verdict', 'SAFE'))}</span>
                    <span style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.6rem;font-weight:800;color:#C4B5FD;">{float(qu.get('probability', 0)):.1%}</span>
                  </div>
                  <div style="font-size:0.86rem;color:#CBD5E1;">
                    Base expectation: <b style="color:#FFFFFF;">{float(qu.get('base_probability', 0.5)):.1%}</b> &nbsp;·&nbsp;
                    Angles (rad): <code>{qu.get('qubit_angles_rad', [])}</code>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.write("")
        qa1, qa2 = st.columns(2, gap="medium")
        with qa1:
            fig_qa = plot_quantum_shap_bar(qu.get("qubit_attributions", []))
            st.pyplot(fig_qa, width="stretch")
            plt.close(fig_qa)
        with qa2:
            st.markdown("#### Quantum Input Perturbation Impact")
            q_pert = qu.get("feature_perturbations", [])
            if q_pert:
                st.dataframe(
                    pd.DataFrame(q_pert).rename(columns={"label": "Feature", "impact": "Prob Delta"}),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.caption("Feature values are close to the training baseline for this email.")

    st.markdown(
        '<div class="clara-section-title"><span class="clara-section-dot"></span>CEAS_08 Holdout Benchmarks &amp; Circuit</div>',
        unsafe_allow_html=True,
    )

    bench_df = pd.DataFrame(
        [
            {
                "Model": "Classical Hybrid (XGBoost + TF-IDF LR)",
                "Balanced Rows": c_metrics.get("sample_size", 20000),
                "Accuracy": f"{c_metrics.get('accuracy', 0):.4f}",
                "F1-score": f"{c_metrics.get('f1_score', 0):.4f}",
                "ROC-AUC": f"{c_metrics.get('roc_auc', 0):.4f}",
                "Train Time (s)": c_metrics.get("train_time_sec", 0),
                "Avg Latency (ms)": c_metrics.get("avg_inference_ms", 0),
            },
            {
                "Model": "Quantum VQC (4-Qubit default.qubit)",
                "Balanced Rows": q_metrics.get("sample_size", 250),
                "Accuracy": f"{q_metrics.get('accuracy', 0):.4f}",
                "F1-score": f"{q_metrics.get('f1_score', 0):.4f}",
                "ROC-AUC": f"{q_metrics.get('roc_auc', 0):.4f}",
                "Train Time (s)": q_metrics.get("train_time_sec", 0),
                "Avg Latency (ms)": q_metrics.get("avg_inference_ms", 0),
            },
        ]
    )
    st.dataframe(bench_df, width="stretch", hide_index=True)

    bc1, bc2 = st.columns([1, 1.25], gap="medium")
    with bc1:
        fig_m = plot_model_metrics_chart(c_metrics, q_metrics)
        st.pyplot(fig_m, width="stretch")
        plt.close(fig_m)
    with bc2:
        st.markdown("#### 4-Qubit PennyLane Circuit Architecture")
        fig_circ = plot_quantum_circuit(engine)
        if fig_circ is not None:
            st.pyplot(fig_circ, width="stretch")
            plt.close(fig_circ)
        ascii_circ = engine.quantum_bundle.get("circuit_ascii", "")
        if ascii_circ:
            with st.expander("View ASCII circuit text"):
                st.code(ascii_circ, language="text")


# ===========================================================================
# Main App Render
# ===========================================================================
db.init_db()
_init_session_state()
engine = load_engine()

active_view = _render_top_navbar()
dashboard_rows, is_live_inbox = _load_dashboard_rows()
_render_hero_section(dashboard_rows, is_live_inbox, engine)

if active_view == VIEW_OVERVIEW:
    _render_overview(dashboard_rows, is_live_inbox, engine)
elif active_view == VIEW_ALERTS:
    _render_alerts()
elif active_view == VIEW_ANALYZER:
    _render_analyzer(dashboard_rows, engine)
else:
    _render_quantum_lab(dashboard_rows, engine)
