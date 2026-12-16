# Approach & Main Decisions — ReLoop Dispute Resolution

## 1. How Evidence From Different Sources Is Organized and Combined

Every dispute is evaluated by joining three distinct records by `order_id` inside `main.py` (`DisputeResolutionEngine`):

1. **Order Record (`orders.csv`)** — Provides item, price, buyer/seller handles, filed date, and normalizes `dispute_reason` into `non_receipt`, `wrong_item`, `damaged_or_defective`, `not_as_described`, `counterfeit`, or `other`.
2. **Carrier Tracking (`carrier_tracking.csv`)** — Separates tracking into three distinct states rather than treating every `"Delivered"` scan as proof:
   - `never_delivered` (`Label Created` never picked up, `In Transit` stalled, lost/wrong address)
   - `delivered_signed` (checks handle-to-initial consistency via `verify_signature_match`, e.g., `sam_k` ↔ `S.KAPOOR`, `owen_d` ↔ `O.DAVIS`, `dana_m` ↔ `D.MERCADO`)
   - `delivered_no_sig` (`left at door no signature`)
3. **Support Conversation (`support_chat.txt`)** — Parsed chronologically by speaker (`Buyer` vs `Seller`) using a **3-stage cascaded traditional NLP architecture** (`CascadedIntentClassifier`) paired with deterministic guardrails:
   - **Stage 1 (Fast Path — TF-IDF + Logistic Regression)**: `TfidfVectorizer` (`ngram_range=(1, 2)`) + `LogisticRegression` trained on curated, item-agnostic prototype banks (`BUYER_INTENT_PROTOTYPES`, `SELLER_INTENT_PROTOTYPES`, `REASON_PROTOTYPES`) rather than the 20 sample orders. Accepted only when probability (`>= 0.56`), margin (`>= 0.24`), and lexical overlap (`>= 0.22`) are high.
   - **Stage 2 (Semantic Fallback — Sentence Embeddings)**: Lazy-loads `all-MiniLM-L6-v2` **only** when Stage 1 confidence is low, matching paraphrased queries (e.g., `"Where is my parcel?"` → `non_receipt`).
   - **Stage 3 (`UNKNOWN` / `OUT_OF_SCOPE` Gate)**: Queries below cosine similarity `0.42` (e.g., `"What is a dog?"`) are classified as `UNKNOWN` rather than forced into dispute outcomes.
   - **Deterministic Guardrails**: Chronological tracking catches buyer receipt confirmations followed by retractions (`D1009`), cross-source address conflicts (`D1015`), negation (`"never got"` vs `"just got"`), and separates `SELLER_DENIED_DAMAGE` / `SELLER_NEUTRAL_RESPONSE` from `SELLER_ADMITTED_ERROR` / `SELLER_PROMISED_REFUND`.

---

## 2. Translating Policy Into a Clear Decision Flow

`Dispute_Guidelines.md` (v3.2) is applied in strict priority order (`_apply_policy`), with disputes sorted chronologically by `(dispute_filed_date, order_id)` so **Rule 6** history only inspects strictly earlier cases (no future leakage):

1. **Cross-Source Conflict Check** → Escalate when chat confirms an address change while tracking says delivered to the old street address without signature (`D1015`).
2. **Rule 1 (`never_delivered`)** → **Refund** (`0.95` confidence). Applies even if a buyer has prior disputes.
3. **Rule 5 (`minor_resolved_in_chat`)** → **Deny / close formal dispute** (`0.72` for low-stakes `$20` agreed partial refund in `D1016`), flagging payment-ledger verification.
4. **Rule 2 (`SELLER_ADMITTED_ERROR` or `SELLER_PROMISED_REFUND`)** → **Refund** (`0.94`). Overrides signed delivery when the seller admits a wrong item/size or packaging/fault error.
5. **Rule 3 (`non_receipt` + confirmed delivery)** → **Deny** (`0.91–0.96` when buyer confirmed receipt in chat; `0.76` when relying on handle-to-initial signature match alone). Retracted confirmations (`D1009`) or signature mismatches drop to **Rule 4**.
6. **Rule 4 (Conflicting or insufficient evidence)** → **Escalate** for manual review (`0.38–0.88`).
7. **Rule 6 (History patterns)** → Attaches audit flags (`history_flags`) for repeat no-signature non-receipt buyers (`quick_flip99`) and repeat seller errors (`boutique_threads`, `stagegear_co`, `north_collectibles`) without overriding current evidence.

---

## 3. Main Decisions Produced on the 20 Sample Disputes

Summary: **`refund`: 8 | `deny`: 4 | `escalate`: 8** (Confidence: **`high`: 13 | `medium`: 5 | `low`: 2**).

| Order ID | Verdict | Confidence | Rule Applied | Core Evidence |
|---|---|---|---|---|
| **D1001** | `deny` | high (0.91) | Rule 3 | Buyer wrote `"just got the camera, looks great!"` before claiming non-receipt after learning no case was included. |
| **D1002** | `refund` | high (0.94) | Rule 2 | Signed (`D.MERCADO`), but seller admits mixing up black/grey jacket orders. |
| **D1003** | `escalate` | high (0.85) | Rule 4 | SwiftShip `left at door no signature`; no receipt proof or carrier loss confirmation. |
| **D1004** | `refund` | high (0.94) | Rule 2 | Cracked pedal; seller confirms DOA coverage and says `"refunding now"`. |
| **D1005** | `refund` | high (0.95) | Rule 1 | Tracking stalled `In Transit` 300mi away (`not yet delivered - tracking stalled`). |
| **D1006** | `escalate` | high (0.88) | Rule 4 | Conflicting condition claims (`tiny scuff` vs `multiple scratches`); no photos. |
| **D1007** | `refund` | high (0.94) | Rule 2 | Signed (`D.W.`), but seller admits `"I mislabeled the box"`. |
| **D1008** | `escalate` | medium (0.74) | Rule 4 (+ Rule 6 flag) | No-signature delivery + non-receipt claim; Rule 6 flags `quick_flip99` prior claim. |
| **D1009** | `escalate` | low (0.38) | Rule 4 vs Rule 3 | Buyer said `"found it!"`, then reopened next day citing a package mix-up (no signature). |
| **D1010** | `deny` | medium (0.76) | Rule 3 | Signature `S.KAPOOR` matches `sam_k`; buyer claims someone else signed. |
| **D1011** | `refund` | high (0.94) | Rule 2 | Broken vinyl; seller admits packaging was too thin and refunds. |
| **D1012** | `refund` | high (0.95) | Rule 1 | `Label Created` for 12 days (`never picked up by carrier`). |
| **D1013** | `escalate` | medium (0.74) | Rule 4 (+ Rule 6 flag) | No-signature delivery; Rule 6 flags `quick_flip99` (3rd claim). |
| **D1014** | `escalate` | high (0.88) | Rule 4 (+ Rule 6 flag) | Suspected counterfeit; comparison photos and seller wholesaler receipt missing. |
| **D1015** | `escalate` | low (0.42) | Rule 4 vs Rule 1/2 | Chat agreed to `PO Box 4471`; tracking says delivered to street address on file (no signature). |
| **D1016** | `deny` | medium (0.72) | Rule 5 | `$20` wrong color (`"not a big deal"`); buyer accepted partial refund in chat. |
| **D1017** | `escalate` | medium (0.74) | Rule 4 (+ Rule 6 flag) | No-signature delivery; Rule 6 flags `quick_flip99` (4th claim). |
| **D1018** | `deny` | high (0.96) | Rule 3 | Valid signature (`O.DAVIS` ↔ `owen_d`) AND buyer message `"love the jacket!"`. |
| **D1019** | `refund` | high (0.94) | Rule 2 | After troubleshooting fails, seller admits `"real fault"` and refunds. |
| **D1020** | `refund` | high (0.94) | Rule 2 | Seller admits `"grabbed the wrong one off the shelf - refunding you"`. |
