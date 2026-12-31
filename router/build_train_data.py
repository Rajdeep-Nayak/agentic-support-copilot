"""Generate the router's training data: labelled customer messages, no LLM involved.

Every message is assembled from a request template plus optional sentiment, escalation and noise
pieces, and its label follows from those pieces through the same rubric as the triage prompt
(app/agent/triage.py). Labels are therefore correct by construction and the data is fully
reproducible from the seed.

The test set (evals/datasets/triage_test.jsonl) is written by hand with different phrasing, so
scores measure generalisation to real-sounding messages, not recall of these templates.

    python -m router.build_train_data            # writes router/data/{train,val}.jsonl
"""

import json
import random
from dataclasses import dataclass
from pathlib import Path

OUT = Path(__file__).resolve().parent / "data"

ITEMS = [
    ("earbuds", "electronics"), ("kurta", "fashion"), ("mixer grinder", "appliances"),
    ("running shoes", "fashion"), ("TV", "electronics"), ("phone cover", "electronics"),
    ("saree", "fashion"), ("pressure cooker", "appliances"), ("smartwatch", "electronics"),
    ("jeans", "fashion"), ("rice bag", "grocery"), ("lipstick", "beauty"), ("laptop", "electronics"),
    ("bedsheet", "home"), ("water bottle", "home"), ("air fryer", "appliances"),
]  # fmt: skip
METHODS = ["UPI", "card", "net banking", "wallet", "EMI"]


@dataclass(frozen=True)
class T:
    """One request template. Flags feed the priority rule."""

    intent: str
    text: str
    summary: str
    money: bool = False  # money lost or stuck
    compromised: bool = False  # account may be compromised
    action: bool = False  # an order, refund, return or account needs action


TEMPLATES = [
    # order_status
    T("order_status", "Where is my {item}? Order {order}.", "Wants the status of their {item} order."),
    T("order_status", "Can you tell me when my {item} will be delivered?", "Wants the delivery date for their {item}."),
    T("order_status", "My tracking for {order} hasn't updated since yesterday.", "Asks why tracking for {order} is not updating."),
    T("order_status", "Has my {item} been shipped yet?", "Wants to know if their {item} has shipped."),
    T("order_status", "It says out for delivery but nothing came. Order {order}.", "Reports order {order} marked out for delivery but not received."),
    T("order_status", "How many more days for the {item}? Ordered {days} days ago.", "Wants an updated delivery estimate for their {item}."),
    T("order_status", "Is order {order} delayed?", "Asks whether order {order} is delayed."),
    T("order_status", "Status of my order please, the {item} one.", "Wants the status of their {item} order."),
    # cancel_order
    T("cancel_order", "Please cancel my {item} order.", "Wants to cancel their {item} order.", action=True),
    T("cancel_order", "I want to cancel order {order}, I ordered by mistake.", "Wants to cancel order {order} placed by mistake.", action=True),
    T("cancel_order", "Cancel the {item}, I found it cheaper elsewhere.", "Wants to cancel their {item} order.", action=True),
    T("cancel_order", "My {item} is {days} days late, just cancel it.", "Wants to cancel a late {item} order.", action=True),
    T("cancel_order", "Don't need the {item} anymore, please stop the order.", "Wants to cancel their {item} order.", action=True),
    T("cancel_order", "Can I still cancel {order}? It already shipped.", "Asks to cancel shipped order {order}.", action=True),
    # refund
    T("refund", "When will I get my refund for the {item}?", "Asks when the {item} refund will arrive.", money=True),
    T("refund", "I returned the {item} {days} days ago and still no refund.", "Reports a missing refund for a returned {item}.", money=True),
    T("refund", "Please refund order {order}.", "Wants a refund for order {order}.", action=True),
    T("refund", "Refund for {order} shows processed but not in my {method}.", "Reports a processed refund not received on {method}.", money=True),
    T("refund", "I want my money back for the {item}.", "Wants a refund for their {item}.", action=True),
    T("refund", "How long does a refund to {method} take?", "Asks how long refunds to {method} take."),
    T("refund", "You refunded less than I paid for {order}.", "Reports a partial refund for order {order}.", money=True),
    # return
    T("return", "I want to return my {item}, it doesn't fit.", "Wants to return their {item} for size.", action=True),
    T("return", "The {item} arrived damaged, I need a replacement.", "Wants a replacement for a damaged {item}.", action=True),
    T("return", "How do I return the {item}?", "Asks how to return their {item}."),
    T("return", "Got the wrong {item} in my package. Order {order}.", "Received the wrong item in order {order}.", action=True),
    T("return", "Can I exchange the {item} for a different colour?", "Wants to exchange their {item}.", action=True),
    T("return", "My {item} stopped working after {days} days.", "Reports a defective {item}.", action=True),
    T("return", "Please schedule a pickup for the {item} return.", "Wants a return pickup for their {item}.", action=True),
    # payment_issue
    T("payment_issue", "Money was deducted from my {method} but the order failed.", "Reports {method} money deducted for a failed order.", money=True),
    T("payment_issue", "I was charged twice for order {order}.", "Reports a double charge on order {order}.", money=True),
    T("payment_issue", "My {method} payment keeps failing at checkout.", "Reports {method} payments failing at checkout."),
    T("payment_issue", "Is cash on delivery available for the {item}?", "Asks if COD is available for the {item}."),
    T("payment_issue", "How does no-cost EMI work?", "Asks how no-cost EMI works."),
    T("payment_issue", "Paid ₹{amount} by {method}, order not showing.", "Reports a {method} payment with no order created.", money=True),
    # account_security
    T("account_security", "I'm not getting the OTP to log in.", "Cannot log in because the OTP is not arriving.", action=True),
    T("account_security", "How do I change the phone number on my account?", "Wants to change their registered phone number."),
    T("account_security", "Someone changed my account email without me.", "Reports an unauthorised email change.", compromised=True),
    T("account_security", "I got a login alert from a device I don't own.", "Reports a login from an unknown device.", compromised=True),
    T("account_security", "Please delete my NovaMart account.", "Wants to delete their account.", action=True),
    T("account_security", "I lost my old number, how do I get into my account?", "Lost access to the registered number.", action=True),
    # policy_question
    T("policy_question", "What's the return window for {category}?", "Asks the return window for {category}."),
    T("policy_question", "Is delivery free on orders above ₹499?", "Asks about the free delivery threshold."),
    T("policy_question", "What does NovaMart Plus include?", "Asks what Plus membership includes."),
    T("policy_question", "Do you charge extra for cash on delivery?", "Asks about the COD fee."),
    T("policy_question", "How long does delivery take to tier 2 cities?", "Asks delivery times for tier 2 cities."),
    T("policy_question", "Can opened {category} products be returned?", "Asks if opened {category} items can be returned."),
    T("policy_question", "What happens if the courier can't deliver?", "Asks what happens after failed delivery attempts."),
    # other
    T("other", "Do you have the {item} in blue?", "Asks about {item} colour availability."),
    T("other", "Can I get a GST invoice for my business?", "Wants a GST invoice."),
    T("other", "Do you have any sale coming up?", "Asks about upcoming sales."),
    T("other", "How do I leave a review for the {item}?", "Asks how to review their {item}."),
    T("other", "Are you hiring delivery partners in my city?", "Asks about delivery partner jobs."),
]  # fmt: skip

POSITIVE = (
    ["Hi! ", "Hello team, ", "Hey, "],
    [" Thanks a lot!", " Thank you so much 😊", " You guys are great."],
)
FRUSTRATED = (
    ["This is the third time I'm asking. ", "Still waiting... ", "Honestly getting annoyed now. "],
    [" Why is this taking so long?", " Please sort it out today.", " Nobody is replying to my emails."],
)  # fmt: skip
ANGRY = (
    ["This is ridiculous!! ", "WORST SERVICE EVER. ", "Are you people serious?? "],
    [" Absolutely pathetic.", " I'm furious.", " Never ordering from NovaMart again!!"],
)  # fmt: skip

# Escalation triggers: (text, intents it fits, or None for any)
HUMAN = [
    ("I want to talk to a real person.", None),
    ("Connect me to a human agent please.", None),
    ("Stop the bot replies, get me a supervisor.", None),
    ("I will file a complaint in consumer court.", None),
    ("My lawyer will be in touch about this.", None),
    ("The {item} sparked and burned my hand.", {"return"}),
    ("It caught fire while charging.", {"return"}),
    ("There are orders on my account I never placed.", {"account_security"}),
    ("Someone used my saved card on your site.", {"account_security", "payment_issue"}),
    (
        "Please help, this was my rent money and I can't afford to lose it.",
        {"refund", "payment_issue"},
    ),
]

FILLERS = ["pls", "yaar", "bhai", "asap", "kindly"]


def label(t: T, sentiment: str, escalated: bool) -> dict:
    if escalated:
        priority = "urgent"
    elif t.money or t.compromised or sentiment == "angry":
        priority = "high"
    elif t.action or sentiment == "frustrated":
        priority = "medium"
    else:
        priority = "low"
    return {
        "intent": t.intent,
        "priority": priority,
        "sentiment": sentiment,
        "needs_human": escalated,
    }


def noisy(text: str, rng: random.Random) -> str:
    r = rng.random()
    if r < 0.15:
        text = text.lower()
    elif r < 0.22:
        text = text.rstrip(".!?")
    if rng.random() < 0.12:
        text = f"{text} {rng.choice(FILLERS)}"
    if rng.random() < 0.08 and len(text) > 20:  # one dropped letter, like a typo
        i = rng.randrange(5, len(text) - 5)
        if text[i].isalpha():
            text = text[:i] + text[i + 1 :]
    return text


def example(rng: random.Random) -> dict:
    t = rng.choice(TEMPLATES)
    item, category = rng.choice(ITEMS)
    slots = {
        "item": item,
        "category": category,
        "order": f"NM{rng.randint(1000, 9999)}",
        "days": rng.randint(2, 14),
        "method": rng.choice(METHODS),
        "amount": rng.choice([499, 649, 1299, 1899, 2499, 3499, 6499]),
    }
    text, summary = t.text.format(**slots), t.summary.format(**slots)

    sentiment = rng.choices(["neutral", "positive", "frustrated", "angry"], [50, 12, 23, 15])[0]
    if sentiment == "positive":
        text = rng.choice(POSITIVE[0]) + text + rng.choice(POSITIVE[1])
    elif sentiment in ("frustrated", "angry"):
        pre, post = FRUSTRATED if sentiment == "frustrated" else ANGRY
        text = (rng.choice(pre) if rng.random() < 0.6 else "") + text + rng.choice(post)
        if sentiment == "angry" and rng.random() < 0.25:
            text = text.upper()

    escalated = False
    fits = [h for h, ok in HUMAN if ok is None or t.intent in ok]
    if rng.random() < 0.18 and sentiment != "positive":
        trigger = rng.choice(fits).format(**slots)
        text = f"{text} {trigger}" if rng.random() < 0.7 else f"{trigger} {text}"
        summary = f"{summary} Also says: {trigger}"
        escalated = True

    return {"message": noisy(text, rng), **label(t, sentiment, escalated), "summary": summary}


def build(n: int = 3200, seed: int = 7) -> list[dict]:
    rng, seen, rows = random.Random(seed), set(), []
    while len(rows) < n:
        ex = example(rng)
        if ex["message"] not in seen:
            seen.add(ex["message"])
            rows.append(ex)
    return rows


def main() -> None:
    rows = build()
    OUT.mkdir(exist_ok=True)
    cut = int(len(rows) * 0.9)
    for name, part in [("train", rows[:cut]), ("val", rows[cut:])]:
        with (OUT / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in part)
    print(f"wrote {cut} train, {len(rows) - cut} val examples to {OUT}")


if __name__ == "__main__":
    main()
