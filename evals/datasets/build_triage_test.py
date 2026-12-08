"""Hand-written triage test set. Run to regenerate triage_test.jsonl.

Written independently of router/build_train_data.py: different wording, longer and messier
messages, Hinglish, mixed asks. Labels follow the rubric in app/agent/triage.py:

  priority: urgent if needs_human; high if money is lost or stuck, the account may be compromised,
  or the customer is angry; medium if an order/refund/return/account needs action or the customer
  is frustrated; low for questions and status checks.

Each row: (message, intent, priority, sentiment, needs_human)
"""

import json
from pathlib import Path

N, P, F, A = "neutral", "positive", "frustrated", "angry"

CASES = [
    # order_status
    (
        "hi, ordered a power bank on monday, any idea when it reaches Pune?",
        "order_status",
        "low",
        N,
        False,
    ),
    (
        "tracking shows 'in transit' for 5 days now. what's going on with NM7781",
        "order_status",
        "medium",
        F,
        False,
    ),
    (
        "Delivery guy marked my parcel delivered but I never got anything!! Order NM5520",
        "order_status",
        "high",
        A,
        False,
    ),
    ("Could you check if my order has been dispatched? Thanks!", "order_status", "low", P, False),
    ("bhai mera order kab aayega? NM3021", "order_status", "low", N, False),
    (
        "I need the gift by Saturday, will the watch make it in time?",
        "order_status",
        "low",
        N,
        False,
    ),
    ("It's been 2 weeks. TWO WEEKS. Where is my stuff??", "order_status", "high", A, False),
    ("Order shows delayed, any new date?", "order_status", "low", N, False),
    (
        "why does the app say 'pending' for my cooker order since yesterday, kinda annoying",
        "order_status",
        "medium",
        F,
        False,
    ),
    (
        "Courier keeps rescheduling my delivery. Third time now. Can someone actually tell me when?",
        "order_status",
        "medium",
        F,
        False,
    ),
    (
        "My grandmother is unwell and the medicine kit I ordered for her still hasn't arrived, I'm panicking, please help me",
        "order_status",
        "urgent",
        F,
        True,
    ),
    (
        "can I speak to someone about my delivery? the chat isn't helping",
        "order_status",
        "urgent",
        F,
        True,
    ),
    # cancel_order
    ("Pls cancel NM4410, ordered the wrong size", "cancel_order", "medium", N, False),
    ("I need to cancel the headphones I bought an hour ago.", "cancel_order", "medium", N, False),
    (
        "cancel it. the jacket is 6 days late and I don't need it anymore",
        "cancel_order",
        "medium",
        F,
        False,
    ),
    (
        "Hey! Changed my mind on the yoga mat, can you cancel it? Thanks",
        "cancel_order",
        "medium",
        P,
        False,
    ),
    (
        "I've asked TWICE to cancel this order and it still shipped. Unbelievable. Cancel it NOW.",
        "cancel_order",
        "high",
        A,
        False,
    ),
    ("is it possible to cancel after it's out for delivery?", "cancel_order", "medium", N, False),
    ("Order placed by my kid by mistake, please cancel NM6612", "cancel_order", "medium", N, False),
    ("cancel my order or I'm going to the consumer forum", "cancel_order", "urgent", A, True),
    ("Stop this order please, found a better deal", "cancel_order", "medium", N, False),
    (
        "I want to cancel and talk to a manager about how this was handled",
        "cancel_order",
        "urgent",
        F,
        True,
    ),
    # refund
    (
        "Returned the blender 10 days back, refund still not in my account",
        "refund",
        "high",
        F,
        False,
    ),
    ("When does the refund hit my credit card usually?", "refund", "low", N, False),
    ("you guys refunded 500 less than what I paid. explain.", "refund", "high", F, False),
    ("Refund status for NM2298 please", "refund", "low", N, False),
    (
        "Refund says completed but my UPI shows nothing. What is this scam??",
        "refund",
        "high",
        A,
        False,
    ),
    ("I just want my money back for the broken heater.", "refund", "medium", N, False),
    ("Thanks for approving the return! When will the money come?", "refund", "low", P, False),
    (
        "I am a student and that 3000 was all I had for the month, please I really need the refund urgently",
        "refund",
        "urgent",
        F,
        True,
    ),
    ("Still no refund after a month. I'm filing a police complaint.", "refund", "urgent", A, True),
    ("How long for a wallet refund vs bank refund?", "refund", "low", N, False),
    ("refund pending for weeks, give me a human, not this bot", "refund", "urgent", F, True),
    # return
    ("The shoes pinch, I'd like to return them", "return", "medium", N, False),
    (
        "Got a cracked phone screen guard in the box. Need a replacement",
        "return",
        "medium",
        N,
        False,
    ),
    ("what's the process for returning a saree?", "return", "low", N, False),
    (
        "Hi, the kurti colour is different from the photo, can I exchange it? Thank you!",
        "return",
        "medium",
        P,
        False,
    ),
    ("Received someone else's order!! This is a joke. NM8820", "return", "high", A, False),
    (
        "My kettle started smoking the first time I used it, the kitchen filled with smoke, I'm scared to touch it",
        "return",
        "urgent",
        F,
        True,
    ),
    ("Earphones died in a week. Want a replacement.", "return", "medium", N, False),
    ("Pickup was scheduled twice and nobody came. Fed up.", "return", "medium", F, False),
    ("can i return an opened lipstick if it gave me a rash?", "return", "low", N, False),
    ("the charger got so hot it melted the plug and gave me a shock", "return", "urgent", N, True),
    ("Wrong size jeans delivered. Return pls", "return", "medium", N, False),
    # payment_issue
    (
        "Paid via UPI, money gone, no order confirmation. Please check!",
        "payment_issue",
        "high",
        F,
        False,
    ),
    ("I see two debits of 1899 for one order.", "payment_issue", "high", N, False),
    (
        "Card keeps getting declined on your site though it works elsewhere",
        "payment_issue",
        "medium",
        F,
        False,
    ),
    ("Is EMI available on the washing machine?", "payment_issue", "low", N, False),
    ("Do you accept Amex?", "payment_issue", "low", N, False),
    ("YOU TOOK MY MONEY AND CANCELLED MY ORDER. THIEVES.", "payment_issue", "high", A, False),
    (
        "There's a charge from NovaMart on my card that I didn't make",
        "payment_issue",
        "urgent",
        N,
        True,
    ),
    ("COD option disappeared for my pincode, why?", "payment_issue", "low", N, False),
    (
        "money deducted twice, this is the second time this month, I want to speak to someone senior",
        "payment_issue",
        "urgent",
        F,
        True,
    ),
    (
        "Net banking payment stuck at 'processing' for an hour, amount debited",
        "payment_issue",
        "high",
        N,
        False,
    ),
    # account_security
    ("OTP not coming on my phone, can't log in", "account_security", "medium", N, False),
    (
        "Someone logged into my account from Delhi, I'm in Chennai",
        "account_security",
        "high",
        N,
        False,
    ),
    ("there are 3 orders in my history I never made!!", "account_security", "urgent", A, True),
    ("how to update my email id", "account_security", "low", N, False),
    ("I lost my SIM, how do I get into my account now?", "account_security", "medium", N, False),
    ("Please delete my account and all my data", "account_security", "medium", N, False),
    ("My password was changed and I didn't do it. Help!", "account_security", "high", F, False),
    (
        "Got a call from 'NovaMart' asking my OTP, is that you?",
        "account_security",
        "high",
        N,
        False,
    ),
    (
        "Someone is placing orders on my account using my wallet balance",
        "account_security",
        "urgent",
        F,
        True,
    ),
    ("Can I have two addresses saved?", "other", "low", N, False),
    # policy_question
    ("What's the return period for electronics?", "policy_question", "low", N, False),
    ("Is shipping free if I order for 450?", "policy_question", "low", N, False),
    ("Does Plus membership give extra return days?", "policy_question", "low", N, False),
    ("Hi! What's the COD handling fee? Thanks", "policy_question", "low", P, False),
    ("How many times will the courier try to deliver?", "policy_question", "low", N, False),
    ("Are innerwear returnable?", "policy_question", "low", N, False),
    ("How quickly do you deliver to Guwahati?", "policy_question", "low", N, False),
    ("what happens if my order is late by more than 3 days", "policy_question", "low", N, False),
    (
        "Your return policy is so confusing. Can opened electronics be returned or not?",
        "policy_question",
        "medium",
        F,
        False,
    ),
    ("Can I cancel Plus if I joined yesterday?", "policy_question", "low", N, False),
    # other
    ("Do you have this phone in 256GB?", "other", "low", N, False),
    ("Need a GST bill for my company purchase", "other", "low", N, False),
    ("When is the next big sale?", "other", "low", N, False),
    ("Love the new app design, great job team!", "other", "low", P, False),
    ("Can I gift wrap my order?", "other", "low", N, False),
    ("I want to sell my products on NovaMart, who do I contact?", "other", "low", N, False),
    ("your website is so slow today, takes forever to load", "other", "medium", F, False),
    ("Do you deliver on Sundays?", "other", "low", N, False),
]


def main() -> None:
    out = Path(__file__).with_name("triage_test.jsonl")
    with out.open("w", encoding="utf-8") as f:
        for i, (msg, intent, priority, sentiment, human) in enumerate(CASES, 1):
            row = {
                "id": f"tr-{i:03d}",
                "message": msg,
                "intent": intent,
                "priority": priority,
                "sentiment": sentiment,
                "needs_human": human,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(CASES)} cases to {out}")


if __name__ == "__main__":
    main()
