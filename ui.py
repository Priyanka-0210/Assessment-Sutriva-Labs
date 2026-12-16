"""
Sutriva Labs — ReLoop Dispute Resolution UI (Streamlit)
======================================================
Connected directly to main.py (DisputeResolutionEngine, parsers, and guidelines).
No model weights are stored in ui.py — ui.py imports and invokes main.py directly.

Usage:
  streamlit run ui.py
  python ui.py
"""

from __future__ import annotations

import html
import os
import sys
from pathlib import Path
from typing import Dict, List

# Prevent Streamlit's file watcher from scanning transformers.models lazy submodules
os.environ.setdefault("STREAMLIT_SERVER_FILE_WATCHER_TYPE", "none")

import pandas as pd
import streamlit as st

from main import (
    ORDER_COLUMNS,
    TRACKING_COLUMNS,
    ChatMessage,
    DisputeDecision,
    DisputeResolutionEngine,
    OrderRecord,
    TrackingRecord,
    parse_chats_text,
    parse_orders_text,
    parse_tracking_text,
)

# ---------------------------------------------------------------------------
# Color Palette (aligned with reference UI: Golden Yellow + Crisp White + Charcoal)
# ---------------------------------------------------------------------------
THEME = {
    "gold": "#F7CA00",
    "gold_pop": "#FFD200",
    "white": "#FFFFFF",
    "cream": "#FAF8F2",
    "border": "#E6DFCC",
    "charcoal": "#141416",
    "charcoal_soft": "#24262B",
    "muted": "#5E626E",
    "accent_red": "#D93829",
    "accent_green": "#137333",
}

GUIDELINES_LIST = [
    ("Rule 1", "Tracking shows item was never delivered (lost, never picked up, or wrong address) → refund buyer."),
    ("Rule 2", "Seller acknowledges a listing or fulfillment error (wrong item/size/condition) → refund buyer."),
    ("Rule 3", "Delivery is confirmed (valid signature or buyer receipt message) on non-receipt claim → side with seller."),
    ("Rule 4", "Evidence genuinely conflicts or is insufficient to decide confidently → escalate for manual review."),
    ("Rule 5", "Minor issues already resolved between buyer and seller in chat don't need to be reopened."),
    ("Rule 6", "A pattern in history is a reason to look more carefully — never a reason to skip current evidence."),
]

# ---------------------------------------------------------------------------
# 3 Synthetic Test Cases (exact 3-file columns, completely separate from original data)
# ---------------------------------------------------------------------------
SYNTHETIC_TEST_CASES: Dict[str, Dict[str, object]] = {
    "Test Case 1 — TC-901 (Winter Parka | Never received)": {
        "order": OrderRecord(
            order_id="TC-901",
            buyer_handle="maya_chen",
            seller_handle="urban_outdoor",
            item="Winter Parka",
            price_usd=115.0,
            dispute_reason="Never received",
            dispute_filed_date="2025-04-02",
        ),
        "tracking": TrackingRecord(
            order_id="TC-901",
            carrier="SwiftShip",
            signature_required="No",
            signed_by="",
            delivery_status="In Transit",
            last_scan_date="2025-03-29",
            last_scan_location="Midwest Hub - 240mi from destination",
            delivered_date="",
            delivery_notes="not yet delivered - tracking stalled",
        ),
        "chats": [
            ChatMessage(date="2025-04-02", speaker="buyer", text="Where is my parcel? Tracking hasn't moved in over a week."),
            ChatMessage(date="2025-04-02", speaker="seller", text="Let me check with SwiftShip now."),
        ],
    },
    "Test Case 2 — TC-902 (Ceramic Vase | Damaged vs Seller Denial)": {
        "order": OrderRecord(
            order_id="TC-902",
            buyer_handle="dev_kapoor",
            seller_handle="craft_atelier",
            item="Ceramic Vase",
            price_usd=88.0,
            dispute_reason="Damaged on arrival",
            dispute_filed_date="2025-04-06",
        ),
        "tracking": TrackingRecord(
            order_id="TC-902",
            carrier="ParcelEx",
            signature_required="Yes",
            signed_by="D.KAPOOR",
            delivery_status="Delivered",
            last_scan_date="2025-04-05",
            last_scan_location="Front Door",
            delivered_date="2025-04-05",
            delivery_notes="signed by recipient",
        ),
        "chats": [
            ChatMessage(date="2025-04-06", speaker="buyer", text="The vase arrived with a cracked rim, attaching a photo."),
            ChatMessage(date="2025-04-06", speaker="seller", text="Well it was perfectly fine and undamaged when I packed it before shipping."),
        ],
    },
    "Test Case 3 — TC-903 (Studio Headphones | Signed Non-Receipt)": {
        "order": OrderRecord(
            order_id="TC-903",
            buyer_handle="rhea_nair",
            seller_handle="sound_vault",
            item="Studio Headphones",
            price_usd=165.0,
            dispute_reason="Never received",
            dispute_filed_date="2025-04-10",
        ),
        "tracking": TrackingRecord(
            order_id="TC-903",
            carrier="ParcelEx",
            signature_required="Yes",
            signed_by="R.NAIR",
            delivery_status="Delivered",
            last_scan_date="2025-04-08",
            last_scan_location="Recipient Address",
            delivered_date="2025-04-08",
            delivery_notes="signed by recipient",
        ),
        "chats": [
            ChatMessage(date="2025-04-10", speaker="buyer", text="I haven't received my package, please refund."),
            ChatMessage(date="2025-04-10", speaker="seller", text="The tracking shows a signature R.NAIR at your address."),
        ],
    },
}


@st.cache_resource
def get_engine() -> DisputeResolutionEngine:
    return DisputeResolutionEngine()


def inject_theme() -> None:
    st.markdown(
        f"""
        <style>
        /* Outer Golden Yellow frame around Crisp White card workspace */
        .stApp {{
            background: {THEME['gold']};
            color: {THEME['charcoal']};
        }}
        .block-container {{
            background: {THEME['white']};
            border-radius: 18px;
            padding: 1.6rem 2rem 2rem 2rem !important;
            margin-top: 1.1rem;
            margin-bottom: 1.4rem;
            max-width: 1220px !important;
            box-shadow: 0 18px 48px rgba(20, 20, 22, 0.14);
        }}

        /* Big visible Sutriva Labs header */
        .sutriva-bar {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 14px;
            padding: 14px 18px;
            background: {THEME['cream']};
            border: 1.5px solid {THEME['border']};
            border-radius: 14px;
            margin-bottom: 16px;
        }}
        .sutriva-brand {{
            display: flex;
            align-items: center;
            gap: 15px;
        }}
        .sutriva-title {{
            margin: 0;
            font-size: 32px;
            font-weight: 900;
            letter-spacing: -0.6px;
            color: {THEME['charcoal']};
            line-height: 1.05;
        }}
        .sutriva-sub {{
            margin: 3px 0 0 0;
            font-size: 13px;
            font-weight: 600;
            color: {THEME['muted']};
        }}
        .sutriva-pill {{
            background: {THEME['charcoal']};
            color: {THEME['gold_pop']};
            font-size: 12px;
            font-weight: 800;
            padding: 7px 14px;
            border-radius: 999px;
            letter-spacing: 0.3px;
        }}

        /* Squeezed clean light cards */
        .ev-card {{
            background: {THEME['cream']};
            border: 1.5px solid {THEME['border']};
            border-radius: 12px;
            padding: 12px 14px;
            margin-bottom: 11px;
        }}
        .ev-card-white {{
            background: {THEME['white']};
            border: 1.5px solid {THEME['border']};
            border-radius: 12px;
            padding: 13px 15px;
            margin-bottom: 11px;
        }}
        .ev-heading {{
            font-size: 14.5px;
            font-weight: 800;
            color: {THEME['charcoal']};
            margin: 0 0 7px 0;
            display: flex;
            align-items: center;
            justify-content: space-between;
            border-bottom: 2px solid {THEME['gold']};
            padding-bottom: 5px;
        }}
        .ev-subhead {{
            font-size: 10.5px;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.65px;
            color: {THEME['muted']};
            margin: 8px 0 3px 0;
        }}
        .kv-row {{
            display: flex;
            justify-content: space-between;
            gap: 8px;
            padding: 3.5px 0;
            border-bottom: 1px dashed #E2DBC7;
            font-size: 12.5px;
        }}
        .kv-row:last-child {{ border-bottom: none; }}
        .kv-k {{ color: {THEME['muted']}; font-weight: 600; }}
        .kv-v {{ color: {THEME['charcoal']}; font-weight: 700; text-align: right; }}

        /* Buyer right-side compact steps */
        .chat-line {{
            font-size: 12px;
            padding: 4px 8px;
            margin-bottom: 4px;
            border-radius: 6px;
            background: {THEME['white']};
            border: 1px solid {THEME['border']};
            color: {THEME['charcoal']};
        }}
        .step-box {{
            background: {THEME['white']};
            border: 1px solid {THEME['border']};
            border-left: 4px solid {THEME['gold']};
            border-radius: 8px;
            padding: 7px 10px;
            margin-bottom: 7px;
        }}
        .step-title {{
            font-size: 11px;
            font-weight: 800;
            color: {THEME['charcoal']};
            text-transform: uppercase;
            letter-spacing: 0.4px;
            margin-bottom: 2px;
        }}
        .step-body {{
            font-size: 12.5px;
            color: {THEME['charcoal_soft']};
            line-height: 1.38;
        }}
        .rule-pill {{
            padding: 4px 8px;
            border-radius: 6px;
            font-size: 11.5px;
            margin-bottom: 3px;
            border: 1px solid {THEME['border']};
            background: {THEME['cream']};
            color: {THEME['muted']};
        }}
        .rule-pill.active {{
            border-color: {THEME['charcoal']};
            background: {THEME['gold_pop']};
            color: {THEME['charcoal']};
            font-weight: 700;
        }}
        .verdict-banner {{
            border-radius: 10px;
            padding: 11px 13px;
            margin-top: 6px;
            border: 2px solid {THEME['charcoal']};
        }}
        .v-refund {{ background: {THEME['gold_pop']}; color: {THEME['charcoal']}; }}
        .v-deny {{ background: {THEME['charcoal']}; color: {THEME['white']}; }}
        .v-escalate {{ background: #FFF0EB; border-color: {THEME['accent_red']}; color: {THEME['charcoal']}; }}

        /* Popping buttons matching Golden Yellow + Charcoal contrast */
        div.stButton > button[kind="primary"] {{
            background: {THEME['gold_pop']} !important;
            color: {THEME['charcoal']} !important;
            border: 2px solid {THEME['charcoal']} !important;
            font-weight: 800 !important;
            border-radius: 999px !important;
            box-shadow: 0 3px 0 {THEME['charcoal']} !important;
            transition: transform 0.1s ease !important;
        }}
        div.stButton > button[kind="primary"]:hover {{
            background: #FFE033 !important;
            transform: translateY(-1px);
        }}
        div.stButton > button[kind="secondary"] {{
            background: {THEME['charcoal']} !important;
            color: {THEME['white']} !important;
            border: 2px solid {THEME['charcoal']} !important;
            font-weight: 700 !important;
            border-radius: 999px !important;
        }}
        div.stButton > button[kind="secondary"]:hover {{
            border-color: {THEME['gold_pop']} !important;
            color: {THEME['gold_pop']} !important;
        }}

        label, .stSelectbox label, .stFileUploader label {{
            color: {THEME['charcoal']} !important;
            font-weight: 700 !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sutriva_header(badge_text: str) -> None:
    st.markdown(
        f"""
        <div class="sutriva-bar">
          <div class="sutriva-brand">
            <p class="sutriva-title">Sutriva Labs</p>
          </div>
          <div class="sutriva-pill">{html.escape(badge_text)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _kv_html(rows: List[tuple[str, str]]) -> str:
    return "".join(
        f'<div class="kv-row"><span class="kv-k">{html.escape(k)}</span>'
        f'<span class="kv-v">{html.escape(v)}</span></div>'
        for k, v in rows
    )


def render_three_overviews(
    order: OrderRecord,
    tracking: TrackingRecord | None,
    chats: List[ChatMessage],
    decision: DisputeDecision,
) -> None:
    prob_trace = decision.signals.get("probability_trace", {})
    chat_sig = decision.signals.get("chat", {})

    # Squeezed two-side layout: Left = Seller + Carrier stacked | Right = Buyer
    col_left, col_right = st.columns([4.3, 5.7], gap="medium")

    with col_left:
        # 1) EVIDENCE SECTION (SELLER) — no "package delivery successful"
        basic_rows = [
            ("Item Delivered", order.item),
            ("Order ID", order.order_id),
            ("Buyer Handle", order.buyer_handle),
            ("Seller Handle", order.seller_handle),
            ("Price", f"${order.price_usd:.2f}"),
        ]
        problem_rows = [
            ("Dispute Reason", order.dispute_reason),
            ("Dispute Date", order.dispute_filed_date),
        ]
        st.markdown(
            f"""
            <div class="ev-card">
              <div class="ev-heading"><span>1. Evidence Section (Seller)</span><span style="font-size:11px;color:{THEME['muted']};">Order &amp; Problem</span></div>
              <div class="ev-subhead">Basic Information of the Order</div>
              {_kv_html(basic_rows)}
              <div class="ev-subhead">What is the Problem?</div>
              {_kv_html(problem_rows)}
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 2) EVIDENCE SECTION (CARRIER) — right below Seller
        if tracking is None:
            carrier_rows = [("Order ID", order.order_id), ("Status", "Missing carrier tracking record")]
        else:
            carrier_rows = [
                ("Order ID", tracking.order_id),
                ("Carrier", tracking.carrier or "—"),
                ("Signature Required", tracking.signature_required or "—"),
                ("Signed By", tracking.signed_by or "None"),
                ("Delivery Status", tracking.delivery_status or "—"),
                ("Last Scan Date", tracking.last_scan_date or "—"),
                ("Last Scan Location", tracking.last_scan_location or "—"),
                ("Delivery Date", tracking.delivered_date or "Not delivered"),
                ("Delivery Notes", tracking.delivery_notes or "—"),
            ]
        st.markdown(
            f"""
            <div class="ev-card">
              <div class="ev-heading"><span>2. Evidence Section (Carrier)</span><span style="font-size:11px;color:{THEME['muted']};">Tracking Record</span></div>
              {_kv_html(carrier_rows)}
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_right:
        # 3) EVIDENCE SECTION (BUYER)
        conv_pct = int(round(float(prob_trace.get("conversation_prob", 0.5)) * 100))
        hist_delta_pct = int(round(float(prob_trace.get("history_delta", 0.0)) * 100))
        cs_delta_pct = int(round(float(prob_trace.get("carrier_seller_delta", 0.0)) * 100))
        final_buyer_pct = int(round(float(prob_trace.get("final_buyer_prob", 0.5)) * 100))
        fault_text = str(prob_trace.get("fault_attribution", "Undetermined"))
        seller_intent = str(chat_sig.get("seller_intent", "none"))

        chat_html = "".join(
            f'<div class="chat-line"><b>[{html.escape(m.date or "—")}] {html.escape(m.speaker.capitalize())}:</b> {html.escape(m.text)}</div>'
            for m in chats
        ) or '<div class="chat-line">No conversation messages recorded.</div>'

        active_rule_num = ""
        for prefix, _ in GUIDELINES_LIST:
            if decision.rule_applied.startswith(prefix):
                active_rule_num = prefix
                break
        if not active_rule_num and "Rule 4" in decision.rule_applied:
            active_rule_num = "Rule 4"

        rules_html = "".join(
            f'<div class="rule-pill {"active" if prefix == active_rule_num else ""}">'
            f'<b>{html.escape(prefix)}:</b> {html.escape(desc)}</div>'
            for prefix, desc in GUIDELINES_LIST
        )

        v_cls = "v-refund" if decision.verdict == "refund" else "v-deny" if decision.verdict == "deny" else "v-escalate"
        verdict_display = {
            "refund": "REFUND BUYER",
            "deny": "DENY REFUND — SIDE WITH SELLER",
            "escalate": "ESCALATE FOR MANUAL REVIEW",
        }.get(decision.verdict, decision.verdict.upper())

        hist_sign = "+" if hist_delta_pct > 0 else ""
        cs_sign = "+" if cs_delta_pct > 0 else ""
        gaps_html = ""
        if decision.assumptions_and_gaps:
            gaps_items = " | ".join(html.escape(g) for g in decision.assumptions_and_gaps)
            gaps_html = f'<div style="margin-top:4px;font-size:11.5px;opacity:0.9;"><b>Evidence Gaps:</b> {gaps_items}</div>'

        st.markdown(
            f"""
            <div class="ev-card-white">
              <div class="ev-heading"><span>3. Evidence Section (Buyer)</span><span style="font-size:11px;color:{THEME['muted']};">Seller Intent: {html.escape(seller_intent)}</span></div>
              {chat_html}
              <div style="height:4px;"></div>

              <div class="step-box">
                <div class="step-title">1. Conversation Confidence (Buyer Right Probability)</div>
                <div class="step-body"><b>{conv_pct}%</b> — {html.escape(str(prob_trace.get("conversation_note", "")))}</div>
              </div>

              <div class="step-box">
                <div class="step-title">2. Buyer History Check (Rule 6)</div>
                <div class="step-body"><b>Adjustment: {hist_sign}{hist_delta_pct}%</b> — {html.escape(str(prob_trace.get("history_note", "")))}</div>
              </div>

              <div class="step-box">
                <div class="step-title">3. Carrier &amp; Seller Evidence Adjustment</div>
                <div class="step-body"><b>Adjustment: {cs_sign}{cs_delta_pct}% → Final Buyer Probability: {final_buyer_pct}%</b><br>{html.escape(str(prob_trace.get("carrier_seller_note", "")))}</div>
              </div>

              <div class="step-box">
                <div class="step-title">4. Dispute Guidelines ({html.escape(decision.rule_applied)})</div>
                <div style="margin-top:4px;">{rules_html}</div>
              </div>

              <div class="verdict-banner {v_cls}">
                <div style="font-size:10.5px;font-weight:800;text-transform:uppercase;letter-spacing:0.5px;opacity:0.85;">5. Final Decision — Who's at Fault</div>
                <div style="font-size:17px;font-weight:900;margin-top:2px;">{html.escape(verdict_display)} <span style="font-size:12px;font-weight:700;">({decision.confidence.upper()} · {decision.confidence_score:.2f})</span></div>
                <div style="font-size:13px;margin-top:3px;"><b>Who's at Fault:</b> {html.escape(fault_text)}</div>
                <div style="font-size:12px;margin-top:3px;opacity:0.92;">{html.escape(decision.reason)}</div>
                {gaps_html}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def init_state() -> None:
    defaults = {
        "view": "main",
        "source_mode": "test_cases",
        "selected_test_case": list(SYNTHETIC_TEST_CASES.keys())[0],
        "custom_orders": [],
        "custom_tracking": {},
        "custom_chats": {},
        "selected_custom_id": None,
        "analyzed": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def render_upload_view() -> None:
    render_sutriva_header("Custom Dataset Upload")
    st.markdown(
        f"""
        <div class="ev-card">
          <div class="ev-heading"><span>Upload Custom Dispute Files (Exact Column Order &amp; Chat Format)</span></div>
          <div style="font-size:13px;color:{THEME['charcoal']};line-height:1.55;">
            <b>1. Orders CSV</b> (exact column order): <code>{", ".join(ORDER_COLUMNS)}</code><br>
            <b>2. Carrier Tracking CSV</b> (exact column order): <code>{", ".join(TRACKING_COLUMNS)}</code><br>
            <b>3. Support Chat (<code>.txt</code> or <code>.csv</code>):</b> Mention <b>Order ID and Date in Row 1</b>, then conversations from <b>Row 2</b> using <code>seller:</code> and <code>buyer:</code> (separate multiple orders with a blank line):
            <pre style="background:#FFFFFF;border:1px solid {THEME['border']};border-radius:8px;padding:8px 10px;margin:6px 0 0 0;font-size:12px;">ORD-101, 2025-04-10
buyer: Where is my parcel?
seller: Checking with the carrier now.</pre>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        orders_file = st.file_uploader("1. Upload Orders CSV", type=["csv"], key="up_orders")
    with c2:
        tracking_file = st.file_uploader("2. Upload Carrier Tracking CSV", type=["csv"], key="up_tracking")
    with c3:
        chat_file = st.file_uploader("3. Upload Support Chat (.txt / .csv)", type=["txt", "csv"], key="up_chat")

    b1, b2, _ = st.columns([1.4, 1.4, 4])
    with b1:
        submit_clicked = st.button("Submit Custom Data", type="primary", use_container_width=True)
    with b2:
        cancel_clicked = st.button("Back to Test Cases", type="secondary", use_container_width=True)

    if cancel_clicked:
        st.session_state.view = "main"
        st.rerun()

    if submit_clicked:
        if not orders_file or not tracking_file or not chat_file:
            st.error("Please upload all three files before submitting.")
            return
        try:
            orders = parse_orders_text(orders_file.getvalue().decode("utf-8-sig"), strict_order=True)
            tracking = parse_tracking_text(tracking_file.getvalue().decode("utf-8-sig"), strict_order=True)
            chats = parse_chats_text(chat_file.getvalue().decode("utf-8-sig"))
            if not orders:
                st.error("Uploaded Orders CSV has 0 rows.")
                return
        except Exception as exc:
            st.error(f"File validation error: {exc}")
            return

        st.session_state.custom_orders = orders
        st.session_state.custom_tracking = tracking
        st.session_state.custom_chats = chats
        st.session_state.source_mode = "custom_csv"
        st.session_state.selected_custom_id = orders[0].order_id
        st.session_state.analyzed = False
        st.session_state.view = "main"
        st.rerun()


def render_main_view() -> None:
    is_custom = st.session_state.source_mode == "custom_csv" and bool(st.session_state.custom_orders)
    render_sutriva_header("Custom Uploaded Dataset" if is_custom else "Synthetic Test Cases")

    if not is_custom:
        col_sel, col_analyze, col_upload = st.columns([3.5, 1.1, 1.5], gap="medium")
        with col_sel:
            test_names = list(SYNTHETIC_TEST_CASES.keys())
            chosen = st.selectbox(
                "Select Test Case (3 synthetic cases outside original data)",
                test_names,
                index=test_names.index(st.session_state.selected_test_case),
            )
            if chosen != st.session_state.selected_test_case:
                st.session_state.selected_test_case = chosen
                st.session_state.analyzed = False
        with col_analyze:
            st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
            if st.button("Analyze", type="primary", use_container_width=True):
                st.session_state.analyzed = True
        with col_upload:
            st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
            if st.button("Upload Custom Data", type="secondary", use_container_width=True):
                st.session_state.view = "upload"
                st.rerun()
    else:
        custom_orders: List[OrderRecord] = st.session_state.custom_orders
        options = [f"{o.order_id} — {o.item} ({o.dispute_reason})" for o in custom_orders]
        id_map = {f"{o.order_id} — {o.item} ({o.dispute_reason})": o.order_id for o in custom_orders}
        rev_map = {v: k for k, v in id_map.items()}
        current_label = rev_map.get(st.session_state.selected_custom_id, options[0])

        col_sel, col_analyze, col_upload, col_reset = st.columns([2.8, 1.0, 1.3, 1.3], gap="medium")
        with col_sel:
            chosen_lbl = st.selectbox(
                f"Uploaded Orders ({len(custom_orders)} row(s))",
                options,
                index=options.index(current_label),
            )
            chosen_id = id_map[chosen_lbl]
            if chosen_id != st.session_state.selected_custom_id:
                st.session_state.selected_custom_id = chosen_id
                st.session_state.analyzed = False
        with col_analyze:
            st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
            if st.button("Analyze", type="primary", use_container_width=True):
                st.session_state.analyzed = True
        with col_upload:
            st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
            if st.button("Upload New CSVs", type="secondary", use_container_width=True):
                st.session_state.view = "upload"
                st.rerun()
        with col_reset:
            st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
            if st.button("Use Test Cases", type="secondary", use_container_width=True):
                st.session_state.source_mode = "test_cases"
                st.session_state.analyzed = False
                st.rerun()

    # No evidence or decision shown until user clicks Analyze
    if not st.session_state.analyzed:
        st.info("Select a test case or upload custom files, then click **Analyze** to view Seller, Carrier, and Buyer evidence.")
        return

    engine = get_engine()

    if not is_custom:
        tc = SYNTHETIC_TEST_CASES[st.session_state.selected_test_case]
        order: OrderRecord = tc["order"]  # type: ignore[assignment]
        tracking: TrackingRecord = tc["tracking"]  # type: ignore[assignment]
        chats: List[ChatMessage] = tc["chats"]  # type: ignore[assignment]
        decision = engine.evaluate_all([order], {order.order_id: tracking}, {order.order_id: chats})[0]
        render_three_overviews(order, tracking, chats, decision)
    else:
        custom_orders = st.session_state.custom_orders
        custom_tracking: Dict[str, TrackingRecord] = st.session_state.custom_tracking
        custom_chats: Dict[str, List[ChatMessage]] = st.session_state.custom_chats
        all_decisions = engine.evaluate_all(custom_orders, custom_tracking, custom_chats)
        dec_map = {d.order_id: d for d in all_decisions}
        oid = st.session_state.selected_custom_id or custom_orders[0].order_id
        order = next(o for o in custom_orders if o.order_id == oid)
        render_three_overviews(order, custom_tracking.get(oid), custom_chats.get(oid, []), dec_map[oid])

        if len(all_decisions) > 1:
            st.markdown(f"<div class='ev-subhead'>Batch Summary — All {len(all_decisions)} Uploaded Rows</div>", unsafe_allow_html=True)
            rows = [
                {
                    "Order ID": d.order_id,
                    "Item": d.item,
                    "Reason": d.dispute_reason,
                    "Verdict": d.verdict.upper(),
                    "Confidence": f"{d.confidence} ({d.confidence_score:.2f})",
                    "Rule": d.rule_applied,
                    "Who's at Fault": d.signals.get("probability_trace", {}).get("fault_attribution", ""),
                }
                for d in all_decisions
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_app() -> None:
    st.set_page_config(page_title="Sutriva Labs", layout="wide")
    init_state()
    inject_theme()
    if st.session_state.view == "upload":
        render_upload_view()
    else:
        render_main_view()


if __name__ == "__main__":
    if st.runtime.exists():
        render_app()
    else:
        from streamlit.web import cli as stcli

        sys.argv = [
            "streamlit",
            "run",
            str(Path(__file__).resolve()),
            "--server.fileWatcherType=none",
        ]
        raise SystemExit(stcli.main())
