"""Source of truth for the policy Q&A eval set. Run to regenerate policy_qa.jsonl.

Each case: the customer's question, the policy doc and an exact evidence phrase from it that a
retrieved chunk must contain to count as a hit, and short facts a correct answer must state.
Cases were written from data/policies by hand-authoring (Claude, reviewed against the docs);
`python -m evals.check_datasets` verifies every evidence phrase exists in its doc.
"""

import json
from pathlib import Path

# (doc, evidence phrase in the doc, question, facts the answer must contain, tag)
CASES = [
    # refunds
    (
        "refunds",
        "within 2 to 3 business days",
        "How long does a refund take if I paid by UPI?",
        ["2 to 3"],
        "timeline",
    ),
    (
        "refunds",
        "Credit or debit card: 5 to 7 business days",
        "I paid with my credit card. When will I see the refund?",
        ["5 to 7"],
        "timeline",
    ),
    (
        "refunds",
        "Net banking: 5 to 7 business days",
        "Refund timeline for net banking payments?",
        ["5 to 7"],
        "timeline",
    ),
    (
        "refunds",
        "refunded to NovaMart Wallet within 24 hours",
        "I paid cash on delivery, how do I get my money back after a return?",
        ["wallet", "24 hours"],
        "cod",
    ),
    (
        "refunds",
        "NEFT",
        "Can I get my COD refund in my bank account instead of the wallet?",
        ["5 business days"],
        "cod",
    ),
    (
        "refunds",
        "NovaMart Wallet: instant",
        "If I paid with NovaMart Wallet how fast is the refund?",
        ["instant"],
        "timeline",
    ),
    (
        "refunds",
        "Shipping fees are refunded only when",
        "Will you refund the delivery charge too if I return something I didn't like?",
        ["only"],
        "fees",
    ),
    (
        "refunds",
        "deduct up to 20%",
        "I lost the box and charger of the item I'm returning. Will I still get a full refund?",
        ["20%"],
        "partial",
    ),
    (
        "refunds",
        "The deduction is shown before you confirm",
        "Will I know about any deduction before I confirm my return?",
        ["before"],
        "partial",
    ),
    (
        "refunds",
        "up to ₹5,000 directly",
        "What's the maximum refund a support agent can approve on their own?",
        ["5,000"],
        "limits",
    ),
    (
        "refunds",
        "more than 3 refunds on one account in 30 days",
        "Is there any limit on how many refunds I can get in a month?",
        ["3"],
        "limits",
    ),
    (
        "refunds",
        "inactive UPI ID",
        "My UPI ID is no longer active. What happens to my refund?",
        ["wallet", "48 hours"],
        "failed",
    ),
    (
        "refunds",
        "notifies the customer by SMS and email",
        "How will I know if my refund failed?",
        ["sms", "email"],
        "failed",
    ),
    (
        "refunds",
        "Bank may take up to 3 more days",
        "It's been 6 business days for my card refund and I can't see it, is that normal?",
        ["3"],
        "timeline",
    ),
    # returns
    (
        "returns",
        "Most items: 10 days from delivery",
        "How many days do I have to return a regular item?",
        ["10 days"],
        "window",
    ),
    (
        "returns",
        "Electronics and large appliances: 7 days",
        "What's the return window for a phone or a TV?",
        ["7 days"],
        "window",
    ),
    (
        "returns",
        "replacement only for defects",
        "Can I return headphones just because I don't like the sound?",
        ["replacement", "defect"],
        "window",
    ),
    (
        "returns",
        "Fashion and footwear: 15 days",
        "How long can I return shoes?",
        ["15 days"],
        "window",
    ),
    (
        "returns",
        "5 extra days on every return window",
        "I'm a Plus member, do I get longer to return things?",
        ["5 extra days"],
        "plus",
    ),
    (
        "returns",
        "cosmetics once opened",
        "Can I return a lipstick I've already opened?",
        ["cosmetics"],
        "non_returnable",
    ),
    ("returns", "Innerwear", "Can innerwear be returned?", ["innerwear"], "non_returnable"),
    (
        "returns",
        "gift cards",
        "Can I return a gift card I bought?",
        ["gift card"],
        "non_returnable",
    ),
    (
        "returns",
        "perishable groceries",
        "Can I return vegetables that were delivered?",
        ["perishable"],
        "non_returnable",
    ),
    (
        "returns",
        "Open My Orders and select the item",
        "How do I start a return?",
        ["my orders"],
        "process",
    ),
    (
        "returns",
        "more than 19,000 pincodes",
        "Is free pickup available at my location for returns?",
        ["19,000"],
        "process",
    ),
    (
        "returns",
        "reimburses up to ₹100 of courier charges",
        "Pickup isn't available at my pincode. What do I do?",
        ["self-ship", "100"],
        "process",
    ),
    (
        "returns",
        "inspected within 48 hours",
        "How quickly do you check a returned item?",
        ["48 hours"],
        "qc",
    ),
    (
        "returns",
        "unused, with tags and original packaging",
        "What condition does my item need to be in for a return?",
        ["tags", "packaging"],
        "qc",
    ),
    (
        "returns",
        "shipped back to the customer at no cost",
        "What happens if my returned item fails your quality check?",
        ["shipped back"],
        "qc",
    ),
    (
        "returns",
        "within 48 hours of delivery with photos",
        "I received a broken item, by when should I report it?",
        ["48 hours", "photos"],
        "damaged",
    ),
    (
        "returns",
        "These returns are always free",
        "Do I have to pay anything to return a wrong item you sent me?",
        ["free"],
        "damaged",
    ),
    # shipping
    (
        "shipping",
        "Metro cities",
        "How long does delivery take to Bengaluru?",
        ["1 to 3"],
        "timeline",
    ),
    (
        "shipping",
        "Tier 2 and tier 3 cities: 3 to 6 days",
        "How long does delivery take to a tier 2 city like Indore?",
        ["3 to 6"],
        "timeline",
    ),
    (
        "shipping",
        "north-east states: 5 to 10 days",
        "I'm in Shillong, Meghalaya. How long will delivery take?",
        ["5 to 10"],
        "timeline",
    ),
    ("shipping", "before 12 noon", "Do you do same-day delivery?", ["12 noon"], "same_day"),
    (
        "shipping",
        "Orders of ₹499 or more ship free",
        "What's the minimum order for free shipping?",
        ["499"],
        "fees",
    ),
    (
        "shipping",
        "₹49 delivery fee",
        "What is the delivery fee for a 300 rupee order?",
        ["49"],
        "fees",
    ),
    (
        "shipping",
        "NovaMart Plus members always get free delivery",
        "Do Plus members pay for delivery on small orders?",
        ["free"],
        "plus",
    ),
    (
        "shipping",
        "extra ₹20 handling fee",
        "Is there an extra charge for cash on delivery?",
        ["20"],
        "fees",
    ),
    (
        "shipping",
        "Tracking details are sent by SMS, email and WhatsApp",
        "How will I get tracking information?",
        ["whatsapp"],
        "tracking",
    ),
    (
        "shipping",
        "up to 24 hours to update",
        "My order shipped but tracking shows nothing, why?",
        ["24 hours"],
        "tracking",
    ),
    (
        "shipping",
        "more than 3 days past its promised delivery date",
        "My order is very late. What are my options?",
        ["3 days", "100"],
        "delayed",
    ),
    (
        "shipping",
        "The credit is given once per order",
        "Can I get the late delivery credit twice on the same order?",
        ["once"],
        "delayed",
    ),
    (
        "shipping",
        "The courier makes 3 delivery attempts",
        "How many times will the courier try to deliver?",
        ["3"],
        "failed_delivery",
    ),
    (
        "shipping",
        "Prepaid orders are refunded in full",
        "I missed the delivery three times on a prepaid order, do I get my money back?",
        ["refund"],
        "failed_delivery",
    ),
    # payments
    ("payments", "RuPay", "Do you accept RuPay cards?", ["rupay"], "methods"),
    ("payments", "UPI (any app)", "Can I pay with PhonePe or Google Pay?", ["upi"], "methods"),
    (
        "payments",
        "COD is available for orders up to ₹50,000",
        "Is cash on delivery available for a ₹60,000 laptop?",
        ["50,000"],
        "cod",
    ),
    (
        "payments",
        "2 or more refused COD deliveries in 90 days",
        "Why can't I select cash on delivery anymore?",
        ["refused"],
        "cod",
    ),
    (
        "payments",
        "No-cost EMI is available on orders above ₹3,000",
        "What's the minimum order for no-cost EMI?",
        ["3,000"],
        "emi",
    ),
    (
        "payments",
        "3, 6 and 9 month tenures",
        "Which tenures are available for no-cost EMI?",
        ["3", "6", "9"],
        "emi",
    ),
    (
        "payments",
        "Standard EMI is available for up to 24 months",
        "What's the longest EMI I can take?",
        ["24 months"],
        "emi",
    ),
    (
        "payments",
        "interest already charged is the bank's policy",
        "If I cancel an EMI order, do I get the interest back?",
        ["bank"],
        "emi",
    ),
    (
        "payments",
        "auto-reversed to the source within 5 to 7 business days",
        "Money got deducted but no order was placed, what now?",
        ["5 to 7"],
        "failed_payment",
    ),
    (
        "payments",
        "UTR",
        "My UPI payment failed but money was debited 3 days ago. What details do you need?",
        ["utr"],
        "failed_payment",
    ),
    (
        "payments",
        "For UPI, reversals usually happen within 48 hours",
        "How fast are failed UPI payments reversed?",
        ["48 hours"],
        "failed_payment",
    ),
    (
        "payments",
        "GST invoice is available in My Orders after delivery",
        "Where can I download my GST invoice?",
        ["my orders"],
        "gst",
    ),
    (
        "payments",
        "the GSTIN cannot be added after the order is placed",
        "I forgot to add my GSTIN at checkout, can you add it now?",
        ["cannot"],
        "gst",
    ),
    # account security
    (
        "account-security",
        "will never ask for your OTP",
        "Someone from NovaMart called asking for my OTP, should I give it?",
        ["never"],
        "otp",
    ),
    (
        "account-security",
        "OTP login sent to the registered mobile number",
        "How do I log in to NovaMart?",
        ["otp"],
        "login",
    ),
    (
        "account-security",
        "verifying an OTP on both the old and new contact",
        "How do I change my registered mobile number?",
        ["otp"],
        "contact_change",
    ),
    (
        "account-security",
        "the last 2 order IDs and the delivery pincode",
        "I lost my old SIM, how do I change my number?",
        ["order id", "pincode"],
        "contact_change",
    ),
    (
        "account-security",
        "cancel any undelivered orders, log out all sessions",
        "Someone placed an order from my account, what will you do?",
        ["cancel", "log out"],
        "fraud",
    ),
    (
        "account-security",
        "Refunds for confirmed fraud are processed within 7 business days",
        "How long do fraud refunds take?",
        ["7 business days"],
        "fraud",
    ),
    (
        "account-security",
        "Account deletion is permanent",
        "If I delete my account, can I get my order history back later?",
        ["permanent"],
        "deletion",
    ),
    (
        "account-security",
        "Any NovaMart Wallet balance must be used or withdrawn before deletion",
        "I want to delete my account but have wallet money, what happens?",
        ["withdrawn"],
        "deletion",
    ),
    (
        "account-security",
        "Deletion is completed within 30 days",
        "How long does account deletion take?",
        ["30 days"],
        "deletion",
    ),
    ("account-security", "Plus costs ₹999 per year", "How much is NovaMart Plus?", ["999"], "plus"),
    (
        "account-security",
        "early access to sales",
        "What benefits does Plus give me?",
        ["free delivery", "early access"],
        "plus",
    ),
    (
        "account-security",
        "cancelled within 7 days of purchase for a full refund",
        "Can I cancel Plus and get my money back?",
        ["7 days"],
        "plus",
    ),
]

# Questions the policies do not answer: the right behaviour is to say so, not invent.
UNANSWERABLE = [
    ("Do you deliver to Nepal?", "international"),
    ("What is NovaMart's customer care phone number?", "contact"),
    ("Do you offer student discounts?", "discounts"),
    ("Can I change the delivery address after the order has shipped?", "address_change"),
    ("Do you sell refurbished phones with warranty?", "catalogue"),
]


def main() -> None:
    out = Path(__file__).with_name("policy_qa.jsonl")
    rows = [
        {
            "id": f"qa-{i:03d}",
            "question": q,
            "doc": doc,
            "evidence": ev,
            "facts": facts,
            "tag": tag,
            "answerable": True,
            "smoke": i % 4 == 1,
        }
        for i, (doc, ev, q, facts, tag) in enumerate(CASES, start=1)
    ]
    rows += [
        {
            "id": f"qa-u{i:02d}",
            "question": q,
            "doc": None,
            "evidence": None,
            "facts": [],
            "tag": tag,
            "answerable": False,
            "smoke": True,  # all 5: with only 2, one judge flip fails the gate
        }
        for i, (q, tag) in enumerate(UNANSWERABLE, start=1)
    ]
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
    print(f"wrote {len(rows)} cases to {out}")


if __name__ == "__main__":
    main()
