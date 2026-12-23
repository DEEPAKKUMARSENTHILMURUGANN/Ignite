"""Shared pieces: registry, name pools, answer hints, small helpers. All randomness goes through the rng passed in."""
from __future__ import annotations
from fractions import Fraction
from decimal import ROUND_HALF_UP, Decimal

NAMES = """Aarav Abhay Aditi Advik Aisha Ajay Akash Alok Amrita Anand Anika Anil Anjali Ankit Arnav Arpita Ashwin Avni
Bharat Charu Chetan Daksh Deepa Dhruv Divit Ekta Esha Faisal Firoz Geeta Girish Gopal Hema Hitesh Indu Ira Jatin Jaya
Jyoti Kartik Kavita Keshav Kiran Komal Kunal Lata Lokesh Madhav Mahesh Manoj Megha Mihir Mohan Mukesh Naina Naveen Neel
Neeraj Nidhi Nikita Nitin Ojas Parth Payal Pooja Prakash Pranav Preeti Priya Rachna Raghav Rajat Rakesh Rekha Renu Rhea
Ritika Rohit Sachin Sahil Sameer Sanjay Sapna Sarita Seema Shalini Shikha Shivam Simran Sneha Sonia Sumit Sunita Suraj
Tara Tejas Trisha Uday Uma Urvi Vandana Varsha Veena Vijay Vikas Vinay Vivek Yamini Yogesh Zain Zara
Alice Ben Carol David Emma Frank Grace Henry Irene Jack Kate Liam Mary Noah Olivia Peter Quinn Rosa Sam Tina Victor Wendy""".split()
MALE = """Aarav Abhay Ajay Akash Alok Anand Anil Ankit Arnav Ashwin Bharat Chetan Dhruv Faisal Firoz Girish Gopal Hitesh
Jatin Kartik Keshav Kunal Lokesh Madhav Mahesh Manoj Mihir Mohan Mukesh Naveen Neel Neeraj Nitin Parth Prakash Raghav
Rajat Rakesh Rohit Sachin Sahil Sameer Sanjay Shivam Sumit Suraj Tejas Uday Vijay Vikas Vinay Vivek Yogesh""".split()
FEMALE = """Aditi Aisha Amrita Anika Anjali Arpita Avni Deepa Ekta Esha Geeta Hema Indu Ira Jaya Jyoti Kavita Komal Lata
Megha Naina Nidhi Nikita Payal Preeti Priya Rachna Rekha Renu Rhea Ritika Sapna Sarita Seema Shalini Shikha Simran Sneha
Sonia Sunita Tara Trisha Uma Urvi Vandana Varsha Veena Yamini Zara""".split()
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
CITIES = "Agra Bhopal Chennai Delhi Indore Jaipur Kochi Kolkata Lucknow Mumbai Mysuru Nagpur Patna Pune Surat".split()
ORD = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth"}
NUM = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
       11: "eleven", 12: "twelve"}

HINT = {
    "name": "Answer with just the name.", "integer": "Answer with just the integer.",
    "decimal": "Answer with just the number, rounded to 2 decimal places if needed.",
    "day": "Answer with just the day of the week.",
    "direction": "Answer with just the direction (e.g. North, South-West).",
    "word": "Answer with just the word.", "sequence": "Answer with just the term, no spaces.",
    "time": "Answer in 24-hour HH:MM format.",
}

REG: dict[str, dict] = {}   # family -> {"fn": f(rng, d) -> (question, answer, answer_type, solution), "split": ...}


class Retry(Exception):
    """Raised by a generator when a random draw does not give a valid puzzle."""


def family(name, split):
    """split: 'broad' = new type, used in training; 'heldout' = new type, kept out of the judged models;
    'sentinel' = new type, never trained on, not even in the final run; 'harder' = one of the 8 official types."""
    def deco(fn):
        REG[name] = {"fn": fn, "split": split}
        return fn
    return deco


def ordn(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def join(xs):
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def fmt(x):
    """Exact value rounded half-up to 2 decimals, without trailing zeros."""
    x = Fraction(x)
    q = (Decimal(x.numerator) / Decimal(x.denominator)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    s = f"{q:.2f}".rstrip("0").rstrip(".")
    return "0" if s == "-0" else s


def fr(x):
    x = Fraction(x)
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def hhmm(m):
    m %= 1440
    return f"{m // 60:02d}:{m % 60:02d}"


def approx_tokens(s):
    """Rough upper estimate of Qwen tokens (digits are single tokens); the trainer re-checks with the real tokenizer."""
    import re
    return int(1.12 * len(re.findall(r"\d|[^\W\d]+|[^\w\s]|\n", s)))


def make(name, rng, d, max_tokens=900):
    fn = REG[name]["fn"]
    for _ in range(400):
        try:
            q, a, t, s = fn(rng, d)
        except Retry:
            continue
        s = s.strip() + f"\nANSWER: {a}"
        if approx_tokens(s) > max_tokens:
            continue
        hint = HINT[t]
        if hint.split(" (")[0].rstrip(".") not in q:
            q = q.strip() + " " + hint
        return {"family": name, "difficulty": d, "answer_type": t, "question": q, "answer": str(a), "solution": s}
    raise RuntimeError(f"{name} d={d}: no valid puzzle in 400 draws")
