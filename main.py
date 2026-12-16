"""
ReLoop Dispute Resolution Engine (Single-File Core + CLI)
==========================================================
Implements a cascaded NLP classification architecture paired with deterministic
guardrails and ordered policy rules from Dispute_Guidelines.md (v3.2):

  Stage 1: TF-IDF + Logistic Regression (fast lexical/n-gram classifier)
  Stage 2: Sentence Embeddings via all-MiniLM-L6-v2 (lazy-loaded ONLY on low Stage 1 confidence)
  Stage 3: UNKNOWN / OUT_OF_SCOPE gate when semantic similarity < threshold

Usage:
  python main.py
  python main.py --orders new_orders.csv --tracking new_tracking.csv --chat new_chat.txt --verbose
  python main.py --query "Where is my parcel?"
  python main.py --test
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class OrderRecord:
    order_id: str
    buyer_handle: str
    seller_handle: str
    item: str
    price_usd: float
    dispute_reason: str
    dispute_filed_date: str


@dataclass
class TrackingRecord:
    order_id: str
    carrier: str
    signature_required: str
    signed_by: str
    delivery_status: str
    last_scan_date: str
    last_scan_location: str
    delivered_date: str
    delivery_notes: str


@dataclass
class ChatMessage:
    date: str
    speaker: str  # "buyer" | "seller" | "unknown"
    text: str


@dataclass
class CascadePrediction:
    label: str
    stage_used: str  # "stage1_tfidf" | "stage2_embeddings" | "stage3_unknown"
    confidence: float
    tfidf_label: str
    tfidf_prob: float
    tfidf_margin: float
    tfidf_overlap: float
    embedding_label: Optional[str] = None
    embedding_sim: Optional[float] = None
    matched_example: Optional[str] = None
    used_embeddings: bool = False


@dataclass
class DisputeDecision:
    order_id: str
    buyer_handle: str
    seller_handle: str
    item: str
    price_usd: float
    dispute_reason: str
    dispute_filed_date: str
    verdict: str  # "refund" | "deny" | "escalate" | "unknown"
    confidence: str  # "high" | "medium" | "low"
    confidence_score: float
    rule_applied: str
    reason: str
    history_flags: List[str] = field(default_factory=list)
    assumptions_and_gaps: List[str] = field(default_factory=list)
    signals: Dict[str, object] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Curated item-agnostic prototype banks (decoupled from D1001-D1020 items)
# ---------------------------------------------------------------------------

BUYER_INTENT_PROTOTYPES: List[Tuple[str, str]] = [
    # confirm_receipt
    ("just got the item, looks great", "confirm_receipt"),
    ("received it today and tried it on", "confirm_receipt"),
    ("arrived yesterday, love it", "confirm_receipt"),
    ("found it behind my porch bench", "confirm_receipt"),
    ("never mind I found the package", "confirm_receipt"),
    ("delivered fine, works well, quick question", "confirm_receipt"),
    ("love the item, thinking about ordering another", "confirm_receipt"),
    ("opened the box today and it fits nicely", "confirm_receipt"),
    # retract_receipt
    ("actually I need to reopen this, I mixed it up with a different package", "retract_receipt"),
    ("sorry that was a mix-up, I still haven't received my package", "retract_receipt"),
    ("turns out that was a different order, I still never received this one", "retract_receipt"),
    ("need to reopen the case because the package I found was something else", "retract_receipt"),
    # non_receipt
    ("never received this order, I need a refund", "non_receipt"),
    ("never got this package, please refund", "non_receipt"),
    ("I haven't received my package", "non_receipt"),
    ("it never arrived and tracking hasn't moved", "non_receipt"),
    ("still haven't gotten the item", "non_receipt"),
    ("tracking still says label created after two weeks", "non_receipt"),
    ("someone else must have signed for it because I never got it", "non_receipt"),
    ("package did not show up at my address", "non_receipt"),
    ("my delivery has not arrived yet", "non_receipt"),
    # wrong_item
    ("this is the wrong color, I ordered black", "wrong_item"),
    ("received a different size than what I ordered", "wrong_item"),
    ("I received the wrong product", "wrong_item"),
    ("wrong item was shipped, I ordered something else", "wrong_item"),
    # damaged_or_defective
    ("arrived cracked and damaged in transit", "damaged_or_defective"),
    ("item is broken and snapped in half", "damaged_or_defective"),
    ("device does not power on or turn on at all", "damaged_or_defective"),
    ("arrived dead on arrival and faulty", "damaged_or_defective"),
    # not_as_described
    ("listing said like new but it has multiple scratches", "not_as_described"),
    ("condition is much worse than described in the listing", "not_as_described"),
    # counterfeit
    ("stitching and hardware look fake and counterfeit", "counterfeit"),
    ("I suspect this item is a replica not authentic", "counterfeit"),
    # request_address_change
    ("hey can you ship this to my PO box instead", "request_address_change"),
    ("please change delivery to my new address instead", "request_address_change"),
    ("could you update the shipping address before mailing", "request_address_change"),
    # accept_minor_resolution
    ("not a big deal, partial refund is fine thanks", "accept_minor_resolution"),
    ("partial refund is fine", "accept_minor_resolution"),
    ("no worries, partial refund works for me", "accept_minor_resolution"),
    ("exchange or partial refund is fine with me", "accept_minor_resolution"),
]

SELLER_INTENT_PROTOTYPES: List[Tuple[str, str]] = [
    # SELLER_ADMITTED_ERROR
    ("oh no I mixed up your order, so sorry", "SELLER_ADMITTED_ERROR"),
    ("I mislabeled the box, that's on me", "SELLER_ADMITTED_ERROR"),
    ("grabbed the wrong one off the shelf", "SELLER_ADMITTED_ERROR"),
    ("sorry, we sent the wrong item by mistake", "SELLER_ADMITTED_ERROR"),
    ("yeah that packaging was too thin, my fault", "SELLER_ADMITTED_ERROR"),
    ("ok that's a real fault on our end", "SELLER_ADMITTED_ERROR"),
    ("my mistake, I packed the wrong size", "SELLER_ADMITTED_ERROR"),
    # SELLER_PROMISED_REFUND
    ("our listing says DOA damage is covered, refunding now", "SELLER_PROMISED_REFUND"),
    ("looks stuck at the hub, I'll refund you", "SELLER_PROMISED_REFUND"),
    ("refunding you now for the trouble", "SELLER_PROMISED_REFUND"),
    ("I will issue a full refund right away", "SELLER_PROMISED_REFUND"),
    ("refund coming shortly", "SELLER_PROMISED_REFUND"),
    # SELLER_DENIED_DAMAGE
    ("it was fine when I checked it before shipping, not sure what happened", "SELLER_DENIED_DAMAGE"),
    ("well it was perfectly fine when I shipped it, no damage", "SELLER_DENIED_DAMAGE"),
    ("the item was completely undamaged and intact before shipping", "SELLER_DENIED_DAMAGE"),
    ("there was nothing wrong with it when I packed it", "SELLER_DENIED_DAMAGE"),
    ("it wasn't broken or scratched when sent, not my fault", "SELLER_DENIED_DAMAGE"),
    ("item matched the listing description before I shipped it", "SELLER_DENIED_DAMAGE"),
    ("I got it from a reputable wholesaler and believe it's genuine", "SELLER_DENIED_DAMAGE"),
    ("the tracking shows a signature at your address, not sure what happened", "SELLER_DENIED_DAMAGE"),
    # SELLER_NEUTRAL_RESPONSE
    ("checking with the carrier now", "SELLER_NEUTRAL_RESPONSE"),
    ("let me look into this and get back to you", "SELLER_NEUTRAL_RESPONSE"),
    ("try holding the power button for 5 sec to reset it", "SELLER_NEUTRAL_RESPONSE"),
    ("glad it arrived, no accessories included sorry about that", "SELLER_NEUTRAL_RESPONSE"),
    ("can you please share more details on what happened", "SELLER_NEUTRAL_RESPONSE"),
    # offer_partial_or_exchange
    ("no problem, want a partial refund for the mix-up or an exchange", "offer_partial_or_exchange"),
    ("I can offer a partial refund", "offer_partial_or_exchange"),
    ("would you accept a partial refund or replacement", "offer_partial_or_exchange"),
    # confirm_address_update
    ("sure thing, updated the shipping address on the order", "confirm_address_update"),
    ("sure, we updated the address", "confirm_address_update"),
    ("got it, I changed the delivery address as requested", "confirm_address_update"),
]

REASON_PROTOTYPES: List[Tuple[str, str]] = [
    ("Never received", "non_receipt"),
    ("Seller unresponsive - never shipped", "non_receipt"),
    ("Package lost in transit", "non_receipt"),
    ("Wrong item received", "wrong_item"),
    ("Wrong size shipped", "wrong_item"),
    ("Wrong color", "wrong_item"),
    ("Wrong item shipped", "wrong_item"),
    ("Damaged on arrival", "damaged_or_defective"),
    ("Arrived broken", "damaged_or_defective"),
    ("Arrived - does not power on", "damaged_or_defective"),
    ("Not as described", "not_as_described"),
    ("Suspected counterfeit", "counterfeit"),
]


# ---------------------------------------------------------------------------
# Lazy Sentence-Embedding Backend (loaded only when Stage 1 falls back)
# ---------------------------------------------------------------------------

_EMBEDDING_MODEL = None


def get_embedding_model():
    """Lazy-load SentenceTransformer('all-MiniLM-L6-v2') on first Stage 2 fallback."""
    global _EMBEDDING_MODEL
    if _EMBEDDING_MODEL is None:
        import logging
        import warnings

        logging.getLogger("transformers").setLevel(logging.ERROR)
        warnings.filterwarnings("ignore", module="transformers")

        from sentence_transformers import SentenceTransformer

        try:
            _EMBEDDING_MODEL = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
        except Exception:
            _EMBEDDING_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _EMBEDDING_MODEL


class CascadedIntentClassifier:
    """
    Cascaded NLP Intent Classifier:
      1. Stage 1: TF-IDF + LogisticRegression (accept if high prob, margin, and lexical overlap)
      2. Stage 2: Sentence Embeddings cosine similarity (only when Stage 1 confidence is low)
      3. Stage 3: UNKNOWN / OUT_OF_SCOPE if Stage 2 similarity < embedding_threshold
    """

    def __init__(
        self,
        training_pairs: List[Tuple[str, str]],
        tfidf_prob_threshold: float = 0.56,
        tfidf_margin_threshold: float = 0.24,
        tfidf_overlap_threshold: float = 0.22,
        embedding_threshold: float = 0.42,
    ) -> None:
        self.texts = [t for t, _ in training_pairs]
        self.labels = [y for _, y in training_pairs]
        self.tfidf_prob_threshold = tfidf_prob_threshold
        self.tfidf_margin_threshold = tfidf_margin_threshold
        self.tfidf_overlap_threshold = tfidf_overlap_threshold
        self.embedding_threshold = embedding_threshold

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            lowercase=True,
            sublinear_tf=True,
            stop_words="english",
            min_df=1,
        )
        self.X_train = self.vectorizer.fit_transform(self.texts)
        self.classifier = LogisticRegression(C=4.0, max_iter=1000)
        self.classifier.fit(self.X_train, self.labels)
        self.classes_ = list(self.classifier.classes_)

        # Cached lazily ONLY if Stage 2 is ever invoked
        self._prototype_embeddings: Optional[np.ndarray] = None

    def _ensure_prototype_embeddings(self) -> np.ndarray:
        if self._prototype_embeddings is None:
            model = get_embedding_model()
            self._prototype_embeddings = model.encode(
                self.texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        return self._prototype_embeddings

    def predict(self, text: str) -> CascadePrediction:
        cleaned = text.strip()
        if not cleaned:
            return CascadePrediction(
                label="UNKNOWN",
                stage_used="stage3_unknown",
                confidence=0.0,
                tfidf_label="UNKNOWN",
                tfidf_prob=0.0,
                tfidf_margin=0.0,
                tfidf_overlap=0.0,
                used_embeddings=False,
            )

        # ---- Stage 1: TF-IDF + Logistic Regression ----
        X_query = self.vectorizer.transform([cleaned])
        probs = self.classifier.predict_proba(X_query)[0]
        order = np.argsort(probs)[::-1]
        top_idx = int(order[0])
        top_prob = float(probs[top_idx])
        second_prob = float(probs[order[1]]) if len(order) > 1 else 0.0
        margin = top_prob - second_prob
        tfidf_label = str(self.classes_[top_idx])

        # Lexical overlap check prevents OOS strings with no content words from passing Stage 1
        tfidf_sims = cosine_similarity(X_query, self.X_train)[0]
        tfidf_overlap = float(np.max(tfidf_sims)) if len(tfidf_sims) else 0.0

        stage1_confident = (
            top_prob >= self.tfidf_prob_threshold
            and margin >= self.tfidf_margin_threshold
            and tfidf_overlap >= self.tfidf_overlap_threshold
        )

        if stage1_confident:
            return CascadePrediction(
                label=tfidf_label,
                stage_used="stage1_tfidf",
                confidence=top_prob,
                tfidf_label=tfidf_label,
                tfidf_prob=top_prob,
                tfidf_margin=margin,
                tfidf_overlap=tfidf_overlap,
                used_embeddings=False,
            )

        # ---- Stage 2: Sentence Embeddings fallback ----
        proto_embs = self._ensure_prototype_embeddings()
        model = get_embedding_model()
        q_emb = model.encode([cleaned], normalize_embeddings=True, show_progress_bar=False)
        emb_sims = cosine_similarity(q_emb, proto_embs)[0]
        best_idx = int(np.argmax(emb_sims))
        best_sim = float(emb_sims[best_idx])
        emb_label = self.labels[best_idx]
        matched_example = self.texts[best_idx]

        # ---- Stage 3: UNKNOWN / OUT_OF_SCOPE threshold gate ----
        if best_sim < self.embedding_threshold:
            return CascadePrediction(
                label="UNKNOWN",
                stage_used="stage3_unknown",
                confidence=best_sim,
                tfidf_label=tfidf_label,
                tfidf_prob=top_prob,
                tfidf_margin=margin,
                tfidf_overlap=tfidf_overlap,
                embedding_label=emb_label,
                embedding_sim=best_sim,
                matched_example=matched_example,
                used_embeddings=True,
            )

        return CascadePrediction(
            label=emb_label,
            stage_used="stage2_embeddings",
            confidence=best_sim,
            tfidf_label=tfidf_label,
            tfidf_prob=top_prob,
            tfidf_margin=margin,
            tfidf_overlap=tfidf_overlap,
            embedding_label=emb_label,
            embedding_sim=best_sim,
            matched_example=matched_example,
            used_embeddings=True,
        )


# ---------------------------------------------------------------------------
# Parsing & Schema Validation Helpers
# ---------------------------------------------------------------------------

ORDER_COLUMNS = [
    "order_id",
    "buyer_handle",
    "seller_handle",
    "item",
    "price_usd",
    "dispute_reason",
    "dispute_filed_date",
]

TRACKING_COLUMNS = [
    "order_id",
    "carrier",
    "signature_required",
    "signed_by",
    "delivery_status",
    "last_scan_date",
    "last_scan_location",
    "delivered_date",
    "delivery_notes",
]


def parse_orders_text(text: str, strict_order: bool = False) -> List[OrderRecord]:
    import io

    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    fieldnames = [c.strip() for c in (reader.fieldnames or [])]
    if strict_order:
        if fieldnames != ORDER_COLUMNS:
            raise ValueError(
                f"Orders CSV columns must be in exact order {ORDER_COLUMNS}, got {fieldnames}"
            )
    elif not all(col in fieldnames for col in ORDER_COLUMNS):
        raise ValueError(f"Orders CSV missing required columns: {ORDER_COLUMNS}")

    orders: List[OrderRecord] = []
    for row in reader:
        if not row.get("order_id", "").strip():
            continue
        orders.append(
            OrderRecord(
                order_id=row["order_id"].strip(),
                buyer_handle=row["buyer_handle"].strip(),
                seller_handle=row["seller_handle"].strip(),
                item=row["item"].strip(),
                price_usd=float(row["price_usd"]),
                dispute_reason=row["dispute_reason"].strip(),
                dispute_filed_date=row["dispute_filed_date"].strip(),
            )
        )
    return orders


def parse_tracking_text(text: str, strict_order: bool = False) -> Dict[str, TrackingRecord]:
    import io

    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    fieldnames = [c.strip() for c in (reader.fieldnames or [])]
    if strict_order:
        if fieldnames != TRACKING_COLUMNS:
            raise ValueError(
                f"Tracking CSV columns must be in exact order {TRACKING_COLUMNS}, got {fieldnames}"
            )
    elif "order_id" not in fieldnames or "delivery_status" not in fieldnames:
        raise ValueError(f"Tracking CSV missing required columns: {TRACKING_COLUMNS}")

    records: Dict[str, TrackingRecord] = {}
    for row in reader:
        oid = (row.get("order_id") or "").strip()
        if not oid:
            continue
        records[oid] = TrackingRecord(
            order_id=oid,
            carrier=(row.get("carrier") or "").strip(),
            signature_required=(row.get("signature_required") or "").strip(),
            signed_by=(row.get("signed_by") or "").strip(),
            delivery_status=(row.get("delivery_status") or "").strip(),
            last_scan_date=(row.get("last_scan_date") or "").strip(),
            last_scan_location=(row.get("last_scan_location") or "").strip(),
            delivered_date=(row.get("delivered_date") or "").strip(),
            delivery_notes=(row.get("delivery_notes") or "").strip(),
        )
    return records


def parse_chats_text(text: str) -> Dict[str, List[ChatMessage]]:
    """
    Parse support conversations from:
      1) Standard block format:
           === D1001 ===
           [2025-01-05] Buyer: ...
      2) Simple Row-1 header format:
           D2001, 2025-04-10   (or order_id: D2001, date: 2025-04-10)
           seller: ...
           buyer: ...
      3) CSV format:
           order_id,date,speaker,message
    """
    chats: Dict[str, List[ChatMessage]] = {}
    current_id: Optional[str] = None
    current_date: str = ""

    header_re = re.compile(r"^===\s*([A-Za-z0-9_-]+)\s*===(?:\s*\[?(\d{4}-\d{2}-\d{2})\]?)?$")
    row1_re = re.compile(
        r"^(?:order_id\s*[:=]\s*)?([A-Za-z0-9_-]+)\s*(?:[|,;\t]+|\s+)\s*(?:date\s*[:=]\s*)?(\d{4}-\d{2}-\d{2})\s*$",
        re.IGNORECASE,
    )
    row1_id_only_re = re.compile(r"^order_id\s*[:=]\s*([A-Za-z0-9_-]+)\s*$", re.IGNORECASE)
    msg_re = re.compile(r"^\[(\d{4}-\d{2}-\d{2})\]\s*(Buyer|Seller)\s*:\s*(.*)$", re.IGNORECASE)
    plain_msg_re = re.compile(r"^(Buyer|Seller)\s*:\s*(.*)$", re.IGNORECASE)

    lines = text.lstrip("\ufeff").splitlines()
    # Support structured CSV chat uploads if header starts with order_id,date,speaker
    if lines and lines[0].lower().startswith("order_id,date,"):
        import io

        for row in csv.DictReader(io.StringIO(text.lstrip("\ufeff"))):
            oid = (row.get("order_id") or "").strip()
            if not oid:
                continue
            chats.setdefault(oid, []).append(
                ChatMessage(
                    date=(row.get("date") or "").strip(),
                    speaker=(row.get("speaker") or "unknown").strip().lower(),
                    text=(row.get("message") or row.get("text") or "").strip(),
                )
            )
        return chats

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue

        header_match = header_re.match(line)
        if header_match:
            current_id = header_match.group(1).strip()
            current_date = header_match.group(2) or ""
            chats.setdefault(current_id, [])
            continue

        # Row 1: order_id, YYYY-MM-DD (skip matching if line begins with Buyer:/Seller:)
        if not plain_msg_re.match(line) and not msg_re.match(line):
            row1_match = row1_re.match(line)
            if row1_match:
                current_id = row1_match.group(1).strip()
                current_date = row1_match.group(2).strip()
                chats.setdefault(current_id, [])
                continue
            row1_id_match = row1_id_only_re.match(line)
            if row1_id_match:
                current_id = row1_id_match.group(1).strip()
                current_date = ""
                chats.setdefault(current_id, [])
                continue

        if current_id is None:
            continue

        msg_match = msg_re.match(line)
        if msg_match:
            chats[current_id].append(
                ChatMessage(
                    date=msg_match.group(1),
                    speaker=msg_match.group(2).lower(),
                    text=msg_match.group(3).strip(),
                )
            )
        else:
            plain_match = plain_msg_re.match(line)
            if plain_match:
                chats[current_id].append(
                    ChatMessage(
                        date=current_date,
                        speaker=plain_match.group(1).lower(),
                        text=plain_match.group(2).strip(),
                    )
                )
            elif chats[current_id]:
                chats[current_id][-1].text += " " + line
            else:
                chats[current_id].append(ChatMessage(date=current_date, speaker="unknown", text=line))
    return chats


def load_orders(path: Path) -> List[OrderRecord]:
    return parse_orders_text(path.read_text(encoding="utf-8-sig"))


def load_tracking(path: Path) -> Dict[str, TrackingRecord]:
    return parse_tracking_text(path.read_text(encoding="utf-8-sig"))


def load_chats(path: Path) -> Dict[str, List[ChatMessage]]:
    return parse_chats_text(path.read_text(encoding="utf-8-sig"))


# ---------------------------------------------------------------------------
# Deterministic Guardrails & Feature Extractors
# ---------------------------------------------------------------------------

def _handle_tokens(handle: str) -> List[str]:
    cleaned = re.sub(r"\d+$", "", handle.lower())
    return [p for p in re.split(r"[._-]+", cleaned) if p]


def verify_signature_match(buyer_handle: str, signed_by: str) -> str:
    """Compare buyer_handle against signed_by ('match' | 'mismatch' | 'unverified' | 'none')."""
    sig = signed_by.strip()
    if not sig:
        return "none"
    if sig.lower() in {"front desk", "door", "neighbor", "reception", "guard", "left at door"}:
        return "unverified"

    handle_parts = _handle_tokens(buyer_handle)
    sig_parts = [p for p in re.split(r"[\s._-]+", sig.lower()) if p]
    if not handle_parts or not sig_parts:
        return "unverified"

    if len(handle_parts) >= 2 and len(sig_parts) >= 2:
        h_first, h_last = handle_parts[0], handle_parts[-1]
        s_first, s_last = sig_parts[0], sig_parts[-1]
        first_ok = h_first[0] == s_first[0] and (
            len(s_first) == 1 or len(h_first) == 1 or s_first == h_first
        )
        last_ok = h_last[0] == s_last[0] and (
            len(s_last) == 1 or len(h_last) == 1 or s_last.startswith(h_last) or h_last.startswith(s_last)
        )
        return "match" if (first_ok and last_ok) else "mismatch"

    return "unverified" if handle_parts[0][0] == sig_parts[0][0] else "mismatch"


def classify_dispute_reason(reason: str, reason_model: CascadedIntentClassifier) -> str:
    r = reason.lower()
    if any(k in r for k in ["never received", "never shipped", "not received", "lost", "missing", "non-receipt"]):
        return "non_receipt"
    if any(k in r for k in ["wrong item", "wrong size", "wrong color", "wrong product"]):
        return "wrong_item"
    if any(k in r for k in ["damaged", "broken", "does not power", "doesn't power", "fault", "defective", "doa"]):
        return "damaged_or_defective"
    if any(k in r for k in ["counterfeit", "fake", "replica"]):
        return "counterfeit"
    if any(k in r for k in ["not as described", "condition", "scratches"]):
        return "not_as_described"
    pred = reason_model.predict(reason)
    return "other" if pred.label == "UNKNOWN" else pred.label


def analyze_tracking(tracking: Optional[TrackingRecord], buyer_handle: str) -> Dict[str, object]:
    if tracking is None:
        return {
            "state": "missing_tracking",
            "signature_status": "none",
            "delivered_to_wrong_address": False,
            "delivered_to_address_on_file_note": False,
        }

    status = tracking.delivery_status.lower()
    notes = tracking.delivery_notes.lower()
    combined = f"{status} {notes}".strip()

    never_delivered_markers = [
        "label created", "in transit", "never picked up", "no scans after label",
        "not yet delivered", "tracking stalled", "lost in transit", "missing in transit",
        "return to sender", "returned to sender", "undeliverable", "cannot be located",
    ]
    wrong_addr_markers = [
        "different address than", "wrong address", "incorrect address", "misdelivered", "delivered to wrong",
    ]

    delivered_to_wrong_address = any(m in combined for m in wrong_addr_markers)
    delivered_to_on_file_note = "address on file at ship time" in combined

    if any(m in combined for m in never_delivered_markers) or delivered_to_wrong_address:
        return {
            "state": "never_delivered",
            "signature_status": "none",
            "delivered_to_wrong_address": delivered_to_wrong_address,
            "delivered_to_address_on_file_note": delivered_to_on_file_note,
        }

    if "delivered" in status:
        sig_req = tracking.signature_required.lower() == "yes"
        sig_status = verify_signature_match(buyer_handle, tracking.signed_by)
        no_sig_note = "no signature" in notes or "left at door" in notes or "left at front door" in notes
        if (sig_req and sig_status in {"match", "mismatch", "unverified"}) or sig_status == "match":
            state = "delivered_signed"
        elif no_sig_note or not sig_req:
            state = "delivered_no_sig"
        else:
            state = "delivered_no_sig"
        return {
            "state": state,
            "signature_status": sig_status,
            "delivered_to_wrong_address": False,
            "delivered_to_address_on_file_note": delivered_to_on_file_note,
        }

    return {
        "state": "unknown_tracking",
        "signature_status": "none",
        "delivered_to_wrong_address": False,
        "delivered_to_address_on_file_note": delivered_to_on_file_note,
    }


def analyze_chat(
    messages: List[ChatMessage],
    buyer_model: CascadedIntentClassifier,
    seller_model: CascadedIntentClassifier,
) -> Dict[str, object]:
    buyer_confirmed_receipt = False
    buyer_confirmed_quote = ""
    buyer_retracted_confirmation = False
    buyer_retracted_quote = ""
    buyer_claimed_non_receipt = False
    buyer_requested_address_change = False
    buyer_requested_address_text = ""
    buyer_minimized_issue = False
    buyer_accepted_partial_or_exchange = False
    referenced_attachments = False

    seller_acknowledged_error = False
    seller_promised_refund = False
    seller_error_quote = ""
    seller_offered_partial_or_exchange = False
    seller_disputed_claim = False
    seller_confirmed_address_update = False
    seller_intent = "none"

    nlp_trace: List[Dict[str, object]] = []

    for msg in messages:
        low = msg.text.lower()
        if any(p in low for p in ["photo", "attaching", "attached", "receipt", "screenshot"]):
            referenced_attachments = True

        if msg.speaker == "buyer":
            pred = buyer_model.predict(msg.text)
            nlp_trace.append(
                {
                    "speaker": "buyer",
                    "date": msg.date,
                    "text": msg.text,
                    "intent": pred.label,
                    "stage": pred.stage_used,
                    "confidence": round(pred.confidence, 3),
                    "tfidf_label": pred.tfidf_label,
                    "tfidf_prob": round(pred.tfidf_prob, 3),
                    "tfidf_margin": round(pred.tfidf_margin, 3),
                    "tfidf_overlap": round(pred.tfidf_overlap, 3),
                    "used_embeddings": pred.used_embeddings,
                    "embedding_sim": round(pred.embedding_sim, 3) if pred.embedding_sim is not None else None,
                    "matched_example": pred.matched_example,
                }
            )

            retract_hit = any(
                k in low
                for k in ["reopen", "mixed this up", "mixed it up", "mix-up", "different package", "different order", "confused this with"]
            ) or (pred.label == "retract_receipt" and pred.confidence >= 0.45)

            if retract_hit and buyer_confirmed_receipt:
                buyer_retracted_confirmation = True
                buyer_retracted_quote = msg.text

            non_receipt_hit = any(
                k in low
                for k in [
                    "never received", "never got", "haven't received", "have not received",
                    "haven't gotten", "have not gotten", "didn't receive", "did not receive",
                    "never arrived", "still says label created", "hasn't moved",
                ]
            ) or (pred.label == "non_receipt" and pred.confidence >= 0.45)

            if non_receipt_hit:
                buyer_claimed_non_receipt = True

            if any(k in low for k in ["po box", "ship this to my", "shipping address", "different address", "new address", "change delivery"]) or (
                pred.label == "request_address_change" and pred.confidence >= 0.45
            ):
                buyer_requested_address_change = True
                buyer_requested_address_text = msg.text

            negated_receipt = any(
                k in low
                for k in [
                    "never got", "never received", "haven't received", "haven't gotten",
                    "didn't receive", "not received", "don't see it",
                ]
            )
            explicit_receipt_hit = any(
                k in low
                for k in [
                    "just got the", "just got it", "found it", "love the",
                    "looks great", "arrived yesterday", "received it today", "opened the box",
                ]
            ) or (pred.label == "confirm_receipt" and pred.confidence >= 0.45 and not negated_receipt)

            if explicit_receipt_hit and not retract_hit and not negated_receipt:
                buyer_confirmed_receipt = True
                buyer_confirmed_quote = msg.text

            if any(k in low for k in ["not a big deal", "no big deal", "minor", "no worries"]):
                buyer_minimized_issue = True
            if any(k in low for k in ["partial refund is fine", "partial refund works", "exchange is fine"]) or (
                pred.label == "accept_minor_resolution" and pred.confidence >= 0.45
            ):
                buyer_accepted_partial_or_exchange = True

        elif msg.speaker == "seller":
            pred = seller_model.predict(msg.text)
            nlp_trace.append(
                {
                    "speaker": "seller",
                    "date": msg.date,
                    "text": msg.text,
                    "intent": pred.label,
                    "stage": pred.stage_used,
                    "confidence": round(pred.confidence, 3),
                    "tfidf_label": pred.tfidf_label,
                    "tfidf_prob": round(pred.tfidf_prob, 3),
                    "tfidf_margin": round(pred.tfidf_margin, 3),
                    "tfidf_overlap": round(pred.tfidf_overlap, 3),
                    "used_embeddings": pred.used_embeddings,
                    "embedding_sim": round(pred.embedding_sim, 3) if pred.embedding_sim is not None else None,
                    "matched_example": pred.matched_example,
                }
            )

            if any(k in low for k in ["updated the shipping address", "updated the address", "changed the delivery address", "updated your shipping"]) or (
                pred.label == "confirm_address_update" and pred.confidence >= 0.45
            ):
                seller_confirmed_address_update = True

            if any(k in low for k in ["want a partial refund", "offer a partial refund", "partial refund for", "or an exchange", "partial refund or"]) or (
                pred.label == "offer_partial_or_exchange" and pred.confidence >= 0.45
            ):
                seller_offered_partial_or_exchange = True

            denial_phrase = any(
                k in low
                for k in [
                    "perfectly fine", "was fine", "looked fine", "undamaged", "intact",
                    "no damage", "not damaged", "wasn't damaged", "wasnt damaged",
                    "wasn't broken", "wasnt broken", "not broken", "working fine",
                    "nothing wrong", "nothing was wrong", "not my fault", "packed carefully",
                    "when i checked it before shipping", "not sure what happened",
                    "believe it's genuine", "shows a signature at your address",
                    "matched the listing", "no fault",
                ]
            )

            refund_phrase = any(
                k in low
                for k in [
                    "refunding now", "refunding you", "refund coming",
                    "i'll refund", "will refund", "issuing a refund", "full refund",
                ]
            ) and not seller_offered_partial_or_exchange

            error_phrase = any(
                k in low
                for k in [
                    "mixed up your order", "mislabeled", "grabbed the wrong", "sent the wrong",
                    "that's on me", "my mistake", "doa damage is covered", "packaging was too thin",
                    "real fault", "wrong one off the shelf",
                ]
            ) and not denial_phrase

            ml_error = (
                pred.label == "SELLER_ADMITTED_ERROR"
                and pred.confidence >= 0.60
                and not denial_phrase
                and not seller_offered_partial_or_exchange
            )
            ml_refund = (
                pred.label == "SELLER_PROMISED_REFUND"
                and pred.confidence >= 0.60
                and not denial_phrase
                and not seller_offered_partial_or_exchange
            )

            if denial_phrase or (pred.label == "SELLER_DENIED_DAMAGE" and not refund_phrase and not error_phrase):
                seller_disputed_claim = True
                seller_intent = "SELLER_DENIED_DAMAGE"
            elif refund_phrase or error_phrase or ml_error or ml_refund:
                if refund_phrase or ml_refund:
                    seller_promised_refund = True
                    seller_intent = "SELLER_PROMISED_REFUND"
                if error_phrase or ml_error:
                    seller_acknowledged_error = True
                    if not (refund_phrase or ml_refund):
                        seller_intent = "SELLER_ADMITTED_ERROR"
                if not seller_error_quote:
                    seller_error_quote = msg.text
            elif seller_offered_partial_or_exchange:
                seller_intent = "offer_partial_or_exchange"
            elif seller_confirmed_address_update:
                seller_intent = "confirm_address_update"
            elif pred.label == "SELLER_NEUTRAL_RESPONSE" or pred.label == "UNKNOWN":
                if seller_intent == "none":
                    seller_intent = "SELLER_NEUTRAL_RESPONSE"

    minor_resolved_in_chat = (
        seller_offered_partial_or_exchange
        and buyer_accepted_partial_or_exchange
        and not buyer_retracted_confirmation
    )
    address_change_agreed = buyer_requested_address_change and seller_confirmed_address_update

    return {
        "has_chat": len(messages) > 0,
        "seller_replied": any(m.speaker == "seller" for m in messages),
        "buyer_confirmed_receipt": buyer_confirmed_receipt,
        "buyer_confirmed_quote": buyer_confirmed_quote,
        "buyer_retracted_confirmation": buyer_retracted_confirmation,
        "buyer_retracted_quote": buyer_retracted_quote,
        "buyer_claimed_non_receipt": buyer_claimed_non_receipt,
        "buyer_minimized_issue": buyer_minimized_issue,
        "minor_resolved_in_chat": minor_resolved_in_chat,
        "address_change_agreed": address_change_agreed,
        "buyer_requested_address_text": buyer_requested_address_text,
        "seller_acknowledged_error": seller_acknowledged_error,
        "seller_promised_refund": seller_promised_refund,
        "seller_error_quote": seller_error_quote,
        "seller_disputed_claim": seller_disputed_claim,
        "seller_intent": seller_intent,
        "referenced_attachments": referenced_attachments,
        "nlp_trace": nlp_trace,
    }


# ---------------------------------------------------------------------------
# Policy Engine
# ---------------------------------------------------------------------------

class DisputeResolutionEngine:
    """Combines cascaded NLP classifiers, guardrails, Rule 6 history, and ordered policy rules."""

    def __init__(self) -> None:
        self.buyer_model = CascadedIntentClassifier(BUYER_INTENT_PROTOTYPES)
        self.seller_model = CascadedIntentClassifier(SELLER_INTENT_PROTOTYPES)
        self.reason_model = CascadedIntentClassifier(REASON_PROTOTYPES)

    def classify_query(self, query: str) -> Dict[str, object]:
        """Classify a standalone user query through the 3-stage cascaded NLP pipeline."""
        pred = self.buyer_model.predict(query)
        in_scope = pred.label != "UNKNOWN"
        return {
            "query": query,
            "intent": pred.label,
            "in_scope": in_scope,
            "stage_used": pred.stage_used,
            "confidence": round(pred.confidence, 3),
            "tfidf_label": pred.tfidf_label,
            "tfidf_prob": round(pred.tfidf_prob, 3),
            "tfidf_margin": round(pred.tfidf_margin, 3),
            "tfidf_overlap": round(pred.tfidf_overlap, 3),
            "used_embeddings": pred.used_embeddings,
            "embedding_label": pred.embedding_label,
            "embedding_sim": round(pred.embedding_sim, 3) if pred.embedding_sim is not None else None,
            "matched_example": pred.matched_example,
            "thresholds": {
                "tfidf_prob": self.buyer_model.tfidf_prob_threshold,
                "tfidf_margin": self.buyer_model.tfidf_margin_threshold,
                "tfidf_overlap": self.buyer_model.tfidf_overlap_threshold,
                "embedding_sim": self.buyer_model.embedding_threshold,
            },
        }

    def evaluate_all(
        self,
        orders: List[OrderRecord],
        tracking_map: Dict[str, TrackingRecord],
        chat_map: Dict[str, List[ChatMessage]],
    ) -> List[DisputeDecision]:
        indexed = list(enumerate(orders))
        chronological = sorted(indexed, key=lambda pair: (pair[1].dispute_filed_date, pair[1].order_id))

        buyer_prior_total: Dict[str, int] = {}
        buyer_prior_no_sig: Dict[str, int] = {}
        seller_prior_total: Dict[str, int] = {}
        seller_prior_errors: Dict[str, int] = {}
        decisions_by_idx: Dict[int, DisputeDecision] = {}

        for orig_idx, order in chronological:
            tracking = tracking_map.get(order.order_id)
            messages = chat_map.get(order.order_id, [])

            reason_cat = classify_dispute_reason(order.dispute_reason, self.reason_model)
            trk_sig = analyze_tracking(tracking, order.buyer_handle)
            chat_sig = analyze_chat(messages, self.buyer_model, self.seller_model)

            history_flags: List[str] = []
            b_prior = buyer_prior_total.get(order.buyer_handle, 0)
            b_prior_nosig = buyer_prior_no_sig.get(order.buyer_handle, 0)
            s_prior = seller_prior_total.get(order.seller_handle, 0)
            s_prior_err = seller_prior_errors.get(order.seller_handle, 0)

            if b_prior_nosig >= 1 and reason_cat == "non_receipt" and trk_sig["state"] == "delivered_no_sig":
                history_flags.append(
                    f"Rule 6 buyer pattern: {order.buyer_handle} has {b_prior_nosig} prior "
                    f"no-signature non-receipt dispute(s) ({b_prior + 1} total in batch) — "
                    "scrutinize carefully without overriding current evidence"
                )
            elif b_prior >= 1:
                history_flags.append(f"Rule 6 buyer note: {order.buyer_handle} has {b_prior} prior dispute(s)")

            if s_prior_err >= 1:
                history_flags.append(
                    f"Rule 6 seller pattern: {order.seller_handle} has {s_prior_err} prior "
                    f"acknowledged fulfillment/listing error(s) ({s_prior + 1} total disputes in batch)"
                )
            elif s_prior >= 2:
                history_flags.append(f"Rule 6 seller note: {order.seller_handle} has {s_prior} prior dispute(s)")

            dec = self._apply_policy(
                order=order,
                tracking=tracking,
                reason_cat=reason_cat,
                trk_sig=trk_sig,
                chat_sig=chat_sig,
                history_flags=history_flags,
            )
            dec.signals["probability_trace"] = self._compute_probability_trace(
                decision=dec,
                tracking=tracking,
                reason_cat=reason_cat,
                trk_sig=trk_sig,
                chat_sig=chat_sig,
                b_prior=b_prior,
                b_prior_nosig=b_prior_nosig,
            )
            decisions_by_idx[orig_idx] = dec

            buyer_prior_total[order.buyer_handle] = b_prior + 1
            if reason_cat == "non_receipt" and trk_sig["state"] == "delivered_no_sig":
                buyer_prior_no_sig[order.buyer_handle] = b_prior_nosig + 1
            seller_prior_total[order.seller_handle] = s_prior + 1
            if chat_sig["seller_acknowledged_error"] or chat_sig["seller_promised_refund"]:
                seller_prior_errors[order.seller_handle] = s_prior_err + 1

        return [decisions_by_idx[i] for i in range(len(orders))]

    def _compute_probability_trace(
        self,
        decision: DisputeDecision,
        tracking: Optional[TrackingRecord],
        reason_cat: str,
        trk_sig: Dict[str, object],
        chat_sig: Dict[str, object],
        b_prior: int,
        b_prior_nosig: int,
    ) -> Dict[str, object]:
        # Step 1: Conversation probability that buyer is right
        if chat_sig["seller_acknowledged_error"] or chat_sig["seller_promised_refund"]:
            conv_prob = 0.86
            conv_note = "Seller admitted error or agreed to refund in conversation."
        elif chat_sig["buyer_retracted_confirmation"]:
            conv_prob = 0.36
            conv_note = "Buyer initially confirmed finding parcel, then retracted claiming a mix-up."
        elif chat_sig["buyer_confirmed_receipt"] and reason_cat == "non_receipt":
            conv_prob = 0.14
            conv_note = "Buyer previously confirmed receiving the item in chat before claiming non-receipt."
        elif chat_sig["minor_resolved_in_chat"]:
            conv_prob = 0.55
            conv_note = "Both parties already agreed to a partial refund/exchange in chat."
        elif chat_sig["seller_disputed_claim"]:
            conv_prob = 0.48
            conv_note = "Buyer raised claim, but seller disputed it in conversation."
        elif chat_sig["has_chat"]:
            conv_prob = 0.60
            conv_note = "Buyer consistently states the issue in conversation with no contradiction."
        else:
            conv_prob = 0.50
            conv_note = "No conversation messages available to corroborate buyer claim."

        # Step 2: Buyer history check (Rule 6)
        if b_prior_nosig >= 1 and reason_cat == "non_receipt" and trk_sig["state"] == "delivered_no_sig":
            hist_delta = -0.08
            hist_note = (
                f"Buyer has {b_prior_nosig} prior no-signature non-receipt claim(s) "
                f"({b_prior} total prior) — Rule 6 scrutiny applied without skipping evidence."
            )
        elif b_prior >= 1:
            hist_delta = 0.0
            hist_note = f"Buyer has {b_prior} prior dispute(s) — noted under Rule 6 without overriding evidence."
        else:
            hist_delta = 0.0
            hist_note = "Clean buyer history (0 prior disputes)."

        # Step 3: Carrier & Seller adjustment
        trk_state = str(trk_sig["state"])
        sig_status = str(trk_sig["signature_status"])
        if decision.rule_applied.startswith("Rule 1"):
            cs_delta = 0.95 - (conv_prob + hist_delta)
            cs_note = (
                f"Carrier tracking confirms item was never delivered "
                f"({tracking.delivery_status if tracking else 'unknown'})."
            )
        elif decision.rule_applied.startswith("Rule 2"):
            cs_delta = 0.94 - (conv_prob + hist_delta)
            cs_note = "Seller acknowledgment outweighs delivery scan under Rule 2."
        elif decision.rule_applied.startswith("Rule 3"):
            target = 0.08 if sig_status == "match" and chat_sig["buyer_confirmed_receipt"] else (0.12 if chat_sig["buyer_confirmed_receipt"] else 0.24)
            cs_delta = target - (conv_prob + hist_delta)
            cs_note = "Confirmed delivery (valid signature and/or buyer receipt) contradicts non-receipt."
        elif decision.rule_applied.startswith("Rule 5"):
            cs_delta = 0.50 - (conv_prob + hist_delta)
            cs_note = "Minor issue already settled between buyer and seller in chat."
        elif trk_state == "delivered_no_sig":
            cs_delta = 0.45 - (conv_prob + hist_delta)
            cs_note = "Carrier left parcel without signature; insufficient proof for either side."
        else:
            cs_delta = 0.46 - (conv_prob + hist_delta)
            cs_note = "Carrier and seller records conflict or lack photos/receipts."

        final_buyer_prob = round(max(0.04, min(0.96, conv_prob + hist_delta + cs_delta)), 2)

        # Step 5: Fault attribution
        if decision.verdict == "refund":
            if decision.rule_applied.startswith("Rule 1"):
                fault = "Seller / Carrier (Item never delivered)"
            else:
                fault = "Seller (Fulfillment / listing / condition error acknowledged)"
        elif decision.verdict == "deny":
            if decision.rule_applied.startswith("Rule 5"):
                fault = "Minor Mutual Resolution (Verify agreed partial refund settled)"
            else:
                fault = "Buyer (Delivery confirmed — non-receipt claim contradicted)"
        else:
            fault = "Undetermined — Conflicting / Insufficient Evidence (Manual review required)"

        return {
            "conversation_prob": round(conv_prob, 2),
            "conversation_note": conv_note,
            "buyer_prior_total": b_prior,
            "buyer_prior_no_sig": b_prior_nosig,
            "history_delta": round(hist_delta, 2),
            "history_note": hist_note,
            "carrier_seller_delta": round(cs_delta, 2),
            "carrier_seller_note": cs_note,
            "final_buyer_prob": final_buyer_prob,
            "fault_attribution": fault,
        }

    def _apply_policy(
        self,
        order: OrderRecord,
        tracking: Optional[TrackingRecord],
        reason_cat: str,
        trk_sig: Dict[str, object],
        chat_sig: Dict[str, object],
        history_flags: List[str],
    ) -> DisputeDecision:
        gaps: List[str] = []
        if tracking is None:
            gaps.append("Missing carrier_tracking.csv entry for this order_id.")
        if not chat_sig["has_chat"]:
            gaps.append("No support_chat.txt messages found for this order_id.")
        if chat_sig["referenced_attachments"]:
            gaps.append("Chat references attached photo/receipt not present in text/CSV inputs.")

        trk_state = str(trk_sig["state"])
        sig_status = str(trk_sig["signature_status"])

        # Case B guard: chat agreed address update vs carrier delivered to street address on file
        address_conflict = bool(
            chat_sig["address_change_agreed"]
            and trk_state in {"delivered_no_sig", "delivered_signed"}
            and (trk_sig["delivered_to_address_on_file_note"] or trk_state == "delivered_no_sig")
        )
        if address_conflict:
            gaps.append(
                "Need shipping label destination & order address-audit log to verify whether seller updated address."
            )
            return DisputeDecision(
                order_id=order.order_id,
                buyer_handle=order.buyer_handle,
                seller_handle=order.seller_handle,
                item=order.item,
                price_usd=order.price_usd,
                dispute_reason=order.dispute_reason,
                dispute_filed_date=order.dispute_filed_date,
                verdict="escalate",
                confidence="low",
                confidence_score=0.42,
                rule_applied="Rule 4 (Cross-source address conflict vs Rule 1/2)",
                reason=(
                    "Escalate: seller agreed to update delivery address in chat, yet carrier tracking reports "
                    f"'{tracking.delivery_notes if tracking else ''}' without signature. Evidence conflicts."
                ),
                history_flags=history_flags,
                assumptions_and_gaps=gaps,
                signals={"reason_cat": reason_cat, "tracking": trk_sig, "chat": chat_sig},
            )

        # Rule 1: Tracking shows item never delivered
        if trk_state == "never_delivered":
            note = tracking.delivery_notes if tracking else ""
            status = tracking.delivery_status if tracking else ""
            return DisputeDecision(
                order_id=order.order_id,
                buyer_handle=order.buyer_handle,
                seller_handle=order.seller_handle,
                item=order.item,
                price_usd=order.price_usd,
                dispute_reason=order.dispute_reason,
                dispute_filed_date=order.dispute_filed_date,
                verdict="refund",
                confidence="high",
                confidence_score=0.95,
                rule_applied="Rule 1",
                reason=f"Refund buyer: carrier tracking shows never delivered (status='{status}', notes='{note}').",
                history_flags=history_flags,
                assumptions_and_gaps=gaps,
                signals={"reason_cat": reason_cat, "tracking": trk_sig, "chat": chat_sig},
            )

        # Rule 5: Minor issue already resolved in chat (Case C)
        if chat_sig["minor_resolved_in_chat"]:
            is_low_stakes = order.price_usd <= 50.0 or bool(chat_sig["buyer_minimized_issue"])
            gaps.append(
                "No payment-ledger confirmation that the agreed partial refund was actually processed."
            )
            return DisputeDecision(
                order_id=order.order_id,
                buyer_handle=order.buyer_handle,
                seller_handle=order.seller_handle,
                item=order.item,
                price_usd=order.price_usd,
                dispute_reason=order.dispute_reason,
                dispute_filed_date=order.dispute_filed_date,
                verdict="deny",
                confidence="medium" if is_low_stakes else "low",
                confidence_score=0.72 if is_low_stakes else 0.52,
                rule_applied="Rule 5 (Minor issue resolved in chat; policy tension w/ Rule 2)",
                reason=(
                    "Deny / close formal dispute: buyer accepted seller's partial refund/exchange offer in chat "
                    f"(${order.price_usd:.0f}, {order.dispute_reason}). Verify partial refund settlement."
                ),
                history_flags=history_flags,
                assumptions_and_gaps=gaps,
                signals={"reason_cat": reason_cat, "tracking": trk_sig, "chat": chat_sig},
            )

        # Rule 2: Seller acknowledges listing/fulfillment/defect error (Case D)
        if chat_sig["seller_acknowledged_error"] or chat_sig["seller_promised_refund"]:
            return DisputeDecision(
                order_id=order.order_id,
                buyer_handle=order.buyer_handle,
                seller_handle=order.seller_handle,
                item=order.item,
                price_usd=order.price_usd,
                dispute_reason=order.dispute_reason,
                dispute_filed_date=order.dispute_filed_date,
                verdict="refund",
                confidence="high",
                confidence_score=0.94,
                rule_applied="Rule 2",
                reason=(
                    "Refund buyer: seller acknowledged error/fault or agreed to refund in chat "
                    f"({chat_sig['seller_error_quote']!r})."
                ),
                history_flags=history_flags,
                assumptions_and_gaps=gaps,
                signals={"reason_cat": reason_cat, "tracking": trk_sig, "chat": chat_sig},
            )

        # Rule 3: Delivery confirmed + non-receipt dispute (plus Case A retraction guard)
        if reason_cat == "non_receipt":
            if chat_sig["buyer_retracted_confirmation"]:
                gaps.append("No signature or delivery photo to verify whether the found package was this item.")
                return DisputeDecision(
                    order_id=order.order_id,
                    buyer_handle=order.buyer_handle,
                    seller_handle=order.seller_handle,
                    item=order.item,
                    price_usd=order.price_usd,
                    dispute_reason=order.dispute_reason,
                    dispute_filed_date=order.dispute_filed_date,
                    verdict="escalate",
                    confidence="low",
                    confidence_score=0.38,
                    rule_applied="Rule 4 (Chronological retraction vs Rule 3)",
                    reason=(
                        "Escalate: buyer initially confirmed finding package "
                        f"({chat_sig['buyer_confirmed_quote']!r}) then retracted claiming a mix-up "
                        f"({chat_sig['buyer_retracted_quote']!r}); no signature on delivery."
                    ),
                    history_flags=history_flags,
                    assumptions_and_gaps=gaps,
                    signals={"reason_cat": reason_cat, "tracking": trk_sig, "chat": chat_sig},
                )

            has_valid_sig = trk_state == "delivered_signed" and sig_status == "match"
            has_sig_mismatch = trk_state == "delivered_signed" and sig_status == "mismatch"
            has_buyer_confirm = bool(chat_sig["buyer_confirmed_receipt"])

            if has_sig_mismatch:
                gaps.append(
                    f"Signed_by '{tracking.signed_by if tracking else ''}' mismatches buyer handle '{order.buyer_handle}'."
                )
                return DisputeDecision(
                    order_id=order.order_id,
                    buyer_handle=order.buyer_handle,
                    seller_handle=order.seller_handle,
                    item=order.item,
                    price_usd=order.price_usd,
                    dispute_reason=order.dispute_reason,
                    dispute_filed_date=order.dispute_filed_date,
                    verdict="escalate",
                    confidence="high",
                    confidence_score=0.84,
                    rule_applied="Rule 4 (Signature mismatch)",
                    reason=(
                        f"Escalate: carrier signature '{tracking.signed_by if tracking else ''}' "
                        f"does not match buyer handle '{order.buyer_handle}'."
                    ),
                    history_flags=history_flags,
                    assumptions_and_gaps=gaps,
                    signals={"reason_cat": reason_cat, "tracking": trk_sig, "chat": chat_sig},
                )

            if has_valid_sig or has_buyer_confirm:
                parts: List[str] = []
                if has_valid_sig and tracking is not None:
                    parts.append(f"signature '{tracking.signed_by}' matches '{order.buyer_handle}'")
                    gaps.append("Signature check uses handle-to-initial matching (no legal KYC name in orders.csv).")
                if has_buyer_confirm:
                    parts.append(f"buyer message confirmed receipt ({chat_sig['buyer_confirmed_quote']!r})")

                if has_buyer_confirm and has_valid_sig:
                    conf, score = "high", 0.96
                elif has_buyer_confirm:
                    conf, score = "high", 0.91
                else:
                    conf, score = "medium", 0.76

                return DisputeDecision(
                    order_id=order.order_id,
                    buyer_handle=order.buyer_handle,
                    seller_handle=order.seller_handle,
                    item=order.item,
                    price_usd=order.price_usd,
                    dispute_reason=order.dispute_reason,
                    dispute_filed_date=order.dispute_filed_date,
                    verdict="deny",
                    confidence=conf,
                    confidence_score=score,
                    rule_applied="Rule 3",
                    reason="Deny refund (side with seller): delivery confirmed via " + " and ".join(parts) + ".",
                    history_flags=history_flags,
                    assumptions_and_gaps=gaps,
                    signals={"reason_cat": reason_cat, "tracking": trk_sig, "chat": chat_sig},
                )

            gaps.append("Carrier left package without signature and no delivery photo/GPS proof is available.")
            return DisputeDecision(
                order_id=order.order_id,
                buyer_handle=order.buyer_handle,
                seller_handle=order.seller_handle,
                item=order.item,
                price_usd=order.price_usd,
                dispute_reason=order.dispute_reason,
                dispute_filed_date=order.dispute_filed_date,
                verdict="escalate",
                confidence="medium" if history_flags else "high",
                confidence_score=0.74 if history_flags else 0.85,
                rule_applied="Rule 4" + (" (+ Rule 6 flag)" if history_flags else ""),
                reason=(
                    f"Escalate: delivered without signature ('{tracking.delivery_notes if tracking else trk_state}'), "
                    "no buyer receipt confirmation or loss proof."
                ),
                history_flags=history_flags,
                assumptions_and_gaps=gaps,
                signals={"reason_cat": reason_cat, "tracking": trk_sig, "chat": chat_sig},
            )

        # Rule 4: Conflicting or missing evidence for condition/counterfeit
        if reason_cat == "counterfeit":
            gaps.append("Need buyer's comparison photos, seller receipt/provenance, and authentication.")
            reason_text = (
                "Escalate: suspected counterfeit dispute cannot be verified from text alone; "
                "seller lacks provenance receipt and photos are unavailable."
            )
        elif reason_cat == "not_as_described":
            gaps.append("Need original listing photos/text snapshot and buyer condition photos.")
            reason_text = f"Escalate: conflicting condition claims ('{order.dispute_reason}') with no photos."
        else:
            gaps.append("Insufficient corroborating evidence (photos, inspection, or seller acknowledgment).")
            reason_text = f"Escalate: '{order.dispute_reason}' lacks seller acknowledgment and conclusive proof."

        return DisputeDecision(
            order_id=order.order_id,
            buyer_handle=order.buyer_handle,
            seller_handle=order.seller_handle,
            item=order.item,
            price_usd=order.price_usd,
            dispute_reason=order.dispute_reason,
            dispute_filed_date=order.dispute_filed_date,
            verdict="escalate",
            confidence="high",
            confidence_score=0.88,
            rule_applied="Rule 4" + (" (+ Rule 6 flag)" if history_flags else ""),
            reason=reason_text,
            history_flags=history_flags,
            assumptions_and_gaps=gaps,
            signals={"reason_cat": reason_cat, "tracking": trk_sig, "chat": chat_sig},
        )


# ---------------------------------------------------------------------------
# Built-in Self-Tests (--test)
# ---------------------------------------------------------------------------

def run_self_tests() -> None:
    root = Path(__file__).parent
    orders = load_orders(root / "orders.csv")
    tracking = load_tracking(root / "carrier_tracking.csv")
    chats = load_chats(root / "support_chat.txt")

    engine = DisputeResolutionEngine()
    decisions = {d.order_id: d for d in engine.evaluate_all(orders, tracking, chats)}

    expected = {
        "D1001": "deny", "D1002": "refund", "D1003": "escalate", "D1004": "refund",
        "D1005": "refund", "D1006": "escalate", "D1007": "refund", "D1008": "escalate",
        "D1009": "escalate", "D1010": "deny", "D1011": "refund", "D1012": "refund",
        "D1013": "escalate", "D1014": "escalate", "D1015": "escalate", "D1016": "deny",
        "D1017": "escalate", "D1018": "deny", "D1019": "refund", "D1020": "refund",
    }
    assert len(decisions) == 20
    for oid, verdict in expected.items():
        assert decisions[oid].verdict == verdict, f"{oid}: expected {verdict}, got {decisions[oid].verdict}"

    # Verify Cases A, B, C, D exact confidence scores
    assert decisions["D1009"].confidence_score == 0.38, f"Case A D1009 score={decisions['D1009'].confidence_score}"
    assert decisions["D1015"].confidence_score == 0.42, f"Case B D1015 score={decisions['D1015'].confidence_score}"
    assert decisions["D1016"].confidence_score == 0.72, f"Case C D1016 score={decisions['D1016'].confidence_score}"
    assert decisions["D1002"].confidence_score == 0.94, f"Case D D1002 score={decisions['D1002'].confidence_score}"

    # Verify Cascaded NLP Architecture (Stage 1 TF-IDF -> Stage 2 MiniLM -> Stage 3 UNKNOWN)
    q1 = engine.classify_query("I haven't received my package.")
    assert q1["intent"] == "non_receipt" and q1["stage_used"] == "stage1_tfidf", f"q1={q1}"

    q2 = engine.classify_query("Where is my parcel?")
    assert q2["intent"] == "non_receipt" and q2["stage_used"] == "stage2_embeddings", f"q2={q2}"

    q3 = engine.classify_query("What is a dog?")
    assert q3["intent"] == "UNKNOWN" and q3["stage_used"] == "stage3_unknown", f"q3={q3}"

    # Verify Rule 6 never overrides Rule 1 on unseen repeat buyer
    unseen_orders = [
        OrderRecord("U001", "repeat_buyer", "s1", "Watch", 90.0, "Never received", "2025-03-01"),
        OrderRecord("U002", "repeat_buyer", "s2", "Coat", 110.0, "Never received", "2025-03-05"),
    ]
    unseen_tracking = {
        "U001": TrackingRecord("U001", "SwiftShip", "No", "", "Delivered", "2025-02-28", "depot", "2025-02-28", "left at door no signature"),
        "U002": TrackingRecord("U002", "SwiftShip", "No", "", "In Transit", "2025-03-03", "hub", "", "lost in transit"),
    }
    unseen_chats = {
        "U001": [ChatMessage("2025-03-01", "buyer", "package did not show up")],
        "U002": [ChatMessage("2025-03-05", "buyer", "Where is my parcel?")],
    }
    u_dec = {d.order_id: d for d in engine.evaluate_all(unseen_orders, unseen_tracking, unseen_chats)}
    assert u_dec["U001"].verdict == "escalate"
    assert u_dec["U002"].verdict == "refund"

    # Verify seller intent separation: SELLER_DENIED_DAMAGE & SELLER_NEUTRAL_RESPONSE must NOT trigger Rule 2 refund
    seller_cases = [
        OrderRecord("S001", "b1", "s1", "Leather Bag", 150.0, "Damaged on arrival", "2025-04-01"),
        OrderRecord("S002", "b2", "s2", "Lamp", 60.0, "Damaged on arrival", "2025-04-02"),
        OrderRecord("S003", "b3", "s3", "Watch", 90.0, "Wrong item received", "2025-04-03"),
        OrderRecord("S004", "b4", "s4", "Speaker", 80.0, "Arrived broken", "2025-04-04"),
    ]
    seller_trk = {
        oid: TrackingRecord(oid, "SwiftShip", "No", "", "Delivered", "2025-03-31", "depot", "2025-03-31", "left at door")
        for oid in ["S001", "S002", "S003", "S004"]
    }
    seller_chats = {
        "S001": [
            ChatMessage("2025-04-01", "buyer", "my parcel was damaged"),
            ChatMessage("2025-04-01", "seller", "well it was perfectly fine, no damage when I shipped it"),
        ],
        "S002": [
            ChatMessage("2025-04-02", "buyer", "lamp shade arrived cracked"),
            ChatMessage("2025-04-02", "seller", "let me look into this and check with the carrier"),
        ],
        "S003": [
            ChatMessage("2025-04-03", "buyer", "received wrong color"),
            ChatMessage("2025-04-03", "seller", "my mistake, I packed the wrong color"),
        ],
        "S004": [
            ChatMessage("2025-04-04", "buyer", "speaker won't turn on"),
            ChatMessage("2025-04-04", "seller", "I will issue a full refund right away"),
        ],
    }
    s_dec = {d.order_id: d for d in engine.evaluate_all(seller_cases, seller_trk, seller_chats)}
    assert s_dec["S001"].verdict == "escalate" and s_dec["S001"].signals["chat"]["seller_intent"] == "SELLER_DENIED_DAMAGE", s_dec["S001"]
    assert s_dec["S002"].verdict == "escalate" and s_dec["S002"].signals["chat"]["seller_intent"] == "SELLER_NEUTRAL_RESPONSE", s_dec["S002"]
    assert s_dec["S003"].verdict == "refund" and s_dec["S003"].signals["chat"]["seller_intent"] == "SELLER_ADMITTED_ERROR", s_dec["S003"]
    assert s_dec["S004"].verdict == "refund" and s_dec["S004"].signals["chat"]["seller_intent"] == "SELLER_PROMISED_REFUND", s_dec["S004"]

    # Verify simple Row-1 (order_id, date) + Row-2+ (seller:/buyer:) chat format
    simple_chat = (
        "C101, 2025-05-01\n"
        "buyer: Where is my parcel?\n"
        "seller: Checking with carrier.\n\n"
        "C102, 2025-05-02\n"
        "buyer: Item arrived cracked.\n"
        "seller: Well it was perfectly fine when shipped.\n"
    )
    parsed_simple = parse_chats_text(simple_chat)
    assert len(parsed_simple["C101"]) == 2 and parsed_simple["C101"][0].date == "2025-05-01"
    assert parsed_simple["C101"][0].speaker == "buyer" and parsed_simple["C101"][1].speaker == "seller"
    assert len(parsed_simple["C102"]) == 2 and parsed_simple["C102"][1].speaker == "seller"

    print("ALL SELF-TESTS PASSED: 20 cases + Cases A-D + Cascaded NLP (Stage 1/2/3) + Rule 6.")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def print_summary(decisions: List[DisputeDecision], verbose: bool = False) -> None:
    verdict_counts = Counter(d.verdict for d in decisions)
    conf_counts = Counter(d.confidence for d in decisions)

    print("=" * 92)
    print(f"ReLoop Dispute Resolution Summary ({len(decisions)} cases)")
    print(
        f"Verdicts   -> refund: {verdict_counts.get('refund', 0)} | "
        f"deny: {verdict_counts.get('deny', 0)} | "
        f"escalate: {verdict_counts.get('escalate', 0)}"
    )
    print(
        f"Confidence -> high: {conf_counts.get('high', 0)} | "
        f"medium: {conf_counts.get('medium', 0)} | "
        f"low: {conf_counts.get('low', 0)}"
    )
    print("=" * 92)

    for d in decisions:
        print(f"{d.order_id:<6} | {d.verdict:<8} | {d.confidence:<6} ({d.confidence_score:.2f}) | {d.rule_applied}")
        print(f"       Reason : {d.reason}")
        if d.history_flags:
            print(f"       History: {' | '.join(d.history_flags)}")
        if d.assumptions_and_gaps and (verbose or d.confidence != "high" or d.verdict == "escalate"):
            print(f"       Gaps   : {' | '.join(d.assumptions_and_gaps)}")
        if verbose:
            trace = d.signals.get("chat", {}).get("nlp_trace", [])
            if trace:
                trace_str = ", ".join(
                    f"{t['speaker']}:{t['intent']}@{t['stage']}({t['confidence']})" for t in trace
                )
                print(f"       NLP    : {trace_str}")
        print("-" * 92)


def main() -> int:
    parser = argparse.ArgumentParser(description="ReLoop Dispute Resolution Engine")
    parser.add_argument("--orders", type=Path, default=Path("orders.csv"))
    parser.add_argument("--tracking", type=Path, default=Path("carrier_tracking.csv"))
    parser.add_argument("--chat", type=Path, default=Path("support_chat.txt"))
    parser.add_argument("--out-csv", type=Path, default=None, help="Optional CSV output path")
    parser.add_argument("--query", type=str, default=None, help="Classify a single query via cascaded NLP")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--test", action="store_true", help="Run built-in verification suite")
    args = parser.parse_args()

    if args.test:
        run_self_tests()
        return 0

    engine = DisputeResolutionEngine()

    if args.query is not None:
        res = engine.classify_query(args.query)
        print(json.dumps(res, indent=2))
        return 0

    decisions = engine.evaluate_all(
        load_orders(args.orders),
        load_tracking(args.tracking),
        load_chats(args.chat),
    )
    print_summary(decisions, verbose=args.verbose)

    if args.out_csv:
        fieldnames = [
            "order_id", "buyer_handle", "seller_handle", "item", "price_usd",
            "dispute_reason", "dispute_filed_date", "verdict", "confidence",
            "confidence_score", "rule_applied", "reason", "history_flags", "assumptions_and_gaps",
        ]
        with args.out_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for d in decisions:
                writer.writerow(
                    {
                        "order_id": d.order_id,
                        "buyer_handle": d.buyer_handle,
                        "seller_handle": d.seller_handle,
                        "item": d.item,
                        "price_usd": f"{d.price_usd:.2f}",
                        "dispute_reason": d.dispute_reason,
                        "dispute_filed_date": d.dispute_filed_date,
                        "verdict": d.verdict,
                        "confidence": d.confidence,
                        "confidence_score": f"{d.confidence_score:.2f}",
                        "rule_applied": d.rule_applied,
                        "reason": d.reason,
                        "history_flags": " | ".join(d.history_flags),
                        "assumptions_and_gaps": " | ".join(d.assumptions_and_gaps),
                    }
                )
        print(f"Saved CSV decisions to: {args.out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
