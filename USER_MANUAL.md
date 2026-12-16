# Sutriva Labs — ReLoop Dispute Resolution User Manual

## 1. Overview & How `main.py` and `ui.py` Connect

- **`main.py`** is the core engine. It holds the cascaded NLP intent models (Stage 1 TF-IDF + Logistic Regression → Stage 2 `all-MiniLM-L6-v2` Sentence Embeddings → Stage 3 `UNKNOWN` gate), deterministic guardrails (chronological retraction, address-change conflict, signature matching, seller denial guard), Rule 6 history tracking, and the ordered Dispute Guidelines engine.
- **`ui.py`** is the Streamlit interface. **It contains no model weights of its own.** When you select a test case or upload custom CSV/TXT files in `ui.py` and click **Analyze**, `ui.py` calls `DisputeResolutionEngine` directly from `main.py`.
- **Where model weights come from**:
  - **Stage 1 (TF-IDF + Logistic Regression)** is fit instantaneously in memory from the built-in intent prototype examples inside `main.py` (no separate weight file required).
  - **Stage 2 (`all-MiniLM-L6-v2`)** is lazy-loaded by `main.py` only when a message has low Stage 1 confidence. On first run on a new computer, `sentence-transformers` automatically downloads and caches `all-MiniLM-L6-v2` (~90 MB), then runs offline thereafter.

Keep `main.py`, `ui.py`, and `requirements.txt` together in the same folder when sharing.

---

## 2. Installation & Running the App

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Launch the Sutriva Labs UI**:
   ```bash
   python ui.py
   ```
   *(Or `streamlit run ui.py --server.fileWatcherType none`, which suppresses noisy `transformers` submodule watcher warnings.)*
3. **Run CLI / Self-Tests (optional)**:
   ```bash
   python main.py                  # Evaluate orders.csv, carrier_tracking.csv, support_chat.txt
   python main.py --test           # Run all 20 sample cases + edge-case assertions
   python main.py --query "Where is my parcel?"
   ```

Repository: `https://github.com/Priyanka-0210/Assessment-Sutriva-Labs`

---

## 3. Using the UI

### A. Synthetic Test Cases (Default Screen)
1. Pick one of the **3 synthetic test cases** (`TC-901`, `TC-902`, `TC-903`) from the dropdown.
2. No evidence or verdict is displayed until you click **Analyze**.
3. Click **Analyze** to view:
   - **Left side (top)**: **1. Evidence Section (Seller)** — Item Delivered, Order ID, Buyer/Seller Handles, Price, Dispute Reason, Dispute Date.
   - **Left side (bottom)**: **2. Evidence Section (Carrier)** — full carrier tracking record.
   - **Right side**: **3. Evidence Section (Buyer)** — Conversation confidence → Buyer history check (Rule 6) → Carrier & Seller adjustment → Dispute Guidelines applied → **Final Decision (Who's at Fault)**.

### B. Uploading Custom Data (`Upload Custom Data`)
1. Click **Upload Custom Data** (the Sutriva Labs header remains at the top).
2. Upload all **3 files** (multi-row CSVs are supported):
   - **1. Orders CSV** (exact column order):
     ```csv
     order_id,buyer_handle,seller_handle,item,price_usd,dispute_reason,dispute_filed_date
     ORD-101,alex_p,retro_shop,Vintage Watch,120,Never received,2025-04-10
     ```
   - **2. Carrier Tracking CSV** (exact column order):
     ```csv
     order_id,carrier,signature_required,signed_by,delivery_status,last_scan_date,last_scan_location,delivered_date,delivery_notes
     ORD-101,SwiftShip,No,,In Transit,2025-04-08,Regional Hub,,not yet delivered - tracking stalled
     ```
   - **3. Support Chat (`.txt` or `.csv`)**:
     Put **Order ID and Date in Row 1**, and the conversation from **Row 2** onward using `seller:` and `buyer:` (separate multiple orders with a blank line):
     ```text
     ORD-101, 2025-04-10
     buyer: Where is my parcel?
     seller: Checking with the carrier now.

     ORD-102, 2025-04-11
     buyer: Item arrived cracked.
     seller: Well it was perfectly fine when shipped.
     ```
     *(Standard `=== ORDER_ID ===` + `[YYYY-MM-DD] Buyer/Seller: ...` and 4-column `order_id,date,speaker,message` CSVs are also accepted.)*
3. Click **Submit Custom Data**. You will be redirected back to the main view.
4. Select any uploaded order from the dropdown and click **Analyze** to inspect its Seller, Carrier, and Buyer sections (plus a batch summary table if multiple rows were uploaded).
