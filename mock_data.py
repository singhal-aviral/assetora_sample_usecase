"""
Fake "source of truth" data so the demo runs fully offline.

In a real build these would be live calls:
  - ABN_REGISTRY  -> the ABR (Australian Business Register) ABN Lookup API
  - SANCTIONS     -> DFAT consolidated sanctions list / a PEP screening vendor

Here they are just small in-memory dictionaries so you can demo the whole
pipeline with only an LLM key and nothing else.
"""

# ---- Fake ABN registry (abn -> what the official register says) --------------
ABN_REGISTRY = {
    "53004085616": {
        "entity_name": "Smith Family Super Fund",
        "status": "Active",
        "entity_type": "Superannuation Fund",
        "gst_registered": True,
    },
    "51824753556": {
        "entity_name": "Acme Holdings Pty Ltd",
        "status": "Active",
        "entity_type": "Australian Private Company",
        "gst_registered": True,
    },
    "12345678901": {
        "entity_name": "Jones Family Trust",
        "status": "Cancelled",      # deliberately cancelled -> should fail KYC
        "entity_type": "Discretionary Investment Trust",
        "gst_registered": False,
    },
    "29102417030": {
        "entity_name": "The Nguyen Family Superannuation Fund",
        "status": "Active",
        "entity_type": "Superannuation Fund",
        "gst_registered": False,
    },
    "44611889203": {
        "entity_name": "Patel Investment Trust",
        "status": "Active",
        "entity_type": "Discretionary Investment Trust",
        "gst_registered": True,
    },
    "72158334921": {
        "entity_name": "Blackwood Property Unit Trust",
        "status": "Active",
        "entity_type": "Fixed Unit Trust",
        "gst_registered": True,
    },
    # Note: "The O'Connor Family Trust" deed quotes ABN 88 777 666 555, which is
    # intentionally NOT in this register -> abn_lookup returns NOT FOUND.
}

# ---- Fake sanctions / PEP watch list -----------------------------------------
SANCTIONS = [
    "ivan petrov",
    "global shell holdings",
    "viktor orlov",
]

# ---- A sample trust deed you can load with one click in the UI ---------------
SAMPLE_DEED = """DEED OF ESTABLISHMENT — SELF MANAGED SUPERANNUATION FUND

This Deed is made on 14 March 2021.

FUND NAME: The Smith Family Super Fund (ABN 53 004 085 616).

The Fund is established as a self managed superannuation fund (SMSF) under the
Superannuation Industry (Supervision) Act 1993.

TRUSTEE: Smith Super Pty Ltd (ACN 600 123 456) acts as corporate trustee.

The directors of the corporate trustee, who are also the members of the Fund, are:
  1. John Andrew Smith, born 2 June 1972, of 10 Harbour Street, Sydney NSW 2000.
  2. Mary Elizabeth Smith, born 19 November 1975, of 10 Harbour Street, Sydney NSW 2000.

Both members are signatories to the Fund and have signed this Deed on the date
above. The Fund's financial year ends 30 June.
"""

# Two uploaded "ID documents" matching the sample deed. Note the deliberate
# mismatch: the deed says "Mary Elizabeth Smith" but her ID reads "Mary E. Smyth"
# (spelling) — the agent should catch this as a soft mismatch.
SAMPLE_IDS = [
    {"doc_type": "Passport", "full_name": "John Andrew Smith", "dob": "1972-06-02"},
    {"doc_type": "Driver Licence", "full_name": "Mary E. Smyth", "dob": "1975-11-19"},
]
