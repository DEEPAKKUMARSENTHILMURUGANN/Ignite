"""wrong_sum(text): the first plain calculation 'a op b (op c) = d' in a worked solution that is wrong, or None. A solution can reach the right answer with a
wrong step on the way; such solutions are not trained on. Only plain numbers are read: anything next to letters, powers, brackets, units or remainders is skipped."""
import re
from fractions import Fraction as Fr

N = r"(?<![\w.,])\d+(?:,\d{3})*(?:\.\d+)?(?![\w,]*\d|\.\d)"
CHAIN = re.compile(rf"({N}(?: ?[+\-*/] ?{N})+) ?= ?(-?{N})")


def wrong_sum(t):
    t = re.sub(r"\\times|\\cdot|×|·", "*", t); t = re.sub(r"÷|\\div", "/", t); t = re.sub(r"[−–]", "-", t).replace("$", ""); t = re.sub(r"(?<=\d) x (?=\d)", " * ", t)          # the kit writes 2 x 5
    for m in CHAIN.finditer(t):
        left, right = t[:m.start()].rstrip(" "), t[m.end():]
        if left[-1:] and left[-1:] in "+-*/^%=(){}[]\\_<>&|" or left[-1:].isdigit() or re.search(r"(?:\d|mod|XOR|AND|OR|gcd|lcm) ?$", left): continue
        if re.match(r" ?(?:[+\-*/^%(\[\\_]|r ?\d|R ?\d|rem|mod|\.\.\.|…|[a-zA-Z](?![a-zA-Z])|\.\.)", right): continue
        try: v = eval(re.sub(r"\d[\d,]*(?:\.\d+)?", lambda g: f"Fr('{g[0].replace(',', '')}')", m[1]), {"__builtins__": {}, "Fr": Fr})
        except ZeroDivisionError: return m[0]
        d = m[2].replace(",", ""); places = len(d.split(".")[1]) if "." in d else 0          # rounded or cut results are fine
        if "/" in m[1] and abs(v - Fr(d)) < Fr(1, 10 ** places): continue
        if abs(v - Fr(d)) > Fr(1, 100): return m[0]
    return None
