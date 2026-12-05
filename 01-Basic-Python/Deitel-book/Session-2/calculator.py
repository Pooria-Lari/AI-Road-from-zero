"""
Advanced calculator that never uses the arithmetic operators + - * /.

Implementation note: every arithmetic operation is built purely from Boolean
logic (AND, OR, XOR, NOT) and bit shifts.

  - Addition / subtraction : half-adder / half-subtractor loops (XOR + carry/borrow)
  - Multiplication         : shift-and-add
  - Division / modulo      : binary long division
  - Power                  : exponentiation by squaring
  - Square root            : digit-by-digit binary method
  - Decimals               : fixed-point numbers scaled by 10^6
"""

S = 1000000
DIGITS = 6


def add_mag(a, b):
    while b:
        a, b = a ^ b, (a & b) << 1
    return a


def sub_mag(a, b):
    while b:
        a, b = a ^ b, (~a & b) << 1
    return a


def inc(x):
    return add_mag(x, 1)


def dec(x):
    return sub_mag(x, 1)


def neg(x):
    if x == 0:
        return 0
    return ~dec(x) if x > 0 else add_mag(~x, 1)


def absval(x):
    return x if x >= 0 else neg(x)


def add(a, b):
    ma, mb = absval(a), absval(b)
    if (a < 0) == (b < 0):
        r = add_mag(ma, mb)
        return neg(r) if a < 0 else r
    if ma >= mb:
        r, negative = sub_mag(ma, mb), a < 0
    else:
        r, negative = sub_mag(mb, ma), b < 0
    return neg(r) if negative else r


def sub(a, b):
    return add(a, neg(b))


def mul_mag(a, b):
    r = 0
    while b:
        if b & 1:
            r = add_mag(r, a)
        a <<= 1
        b >>= 1
    return r


def divmod_mag(n, d):
    if d == 0:
        raise ZeroDivisionError("تقسیم بر صفر")
    q = r = 0
    i = n.bit_length()
    while i:
        i = dec(i)
        r = (r << 1) | ((n >> i) & 1)
        if r >= d:
            r = sub_mag(r, d)
            q |= 1 << i
    return q, r


def _signed(m, negative):
    return neg(m) if negative else m


def imul(a, b):
    return _signed(mul_mag(absval(a), absval(b)), (a < 0) ^ (b < 0))


def idiv(a, b):
    q, _ = divmod_mag(absval(a), absval(b))
    return _signed(q, (a < 0) ^ (b < 0))


def fmul(a, b):
    q, _ = divmod_mag(mul_mag(absval(a), absval(b)), S)
    return _signed(q, (a < 0) ^ (b < 0))


def fdiv(a, b):
    q, _ = divmod_mag(mul_mag(absval(a), S), absval(b))
    return _signed(q, (a < 0) ^ (b < 0))


def fmod(a, b):
    _, r = divmod_mag(absval(a), absval(b))
    return _signed(r, a < 0)


def fpow(base, exp):
    e, frac = divmod_mag(absval(exp), S)
    if frac:
        raise ValueError("توان باید عدد صحیح باشد")
    r = S
    while e:
        if e & 1:
            r = fmul(r, base)
        base = fmul(base, base)
        e >>= 1
    return fdiv(S, r) if exp < 0 else r


def fsqrt(a):
    if a < 0:
        raise ValueError("جذر عدد منفی")
    n = mul_mag(a, S)
    if n == 0:
        return 0
    res = 0
    bit = 1 << (dec(n.bit_length()) & ~1)
    while bit:
        t = add_mag(res, bit)
        if n >= t:
            n = sub_mag(n, t)
            res = add_mag(res >> 1, bit)
        else:
            res >>= 1
        bit >>= 2
    return res


def ffact(a):
    n, frac = divmod_mag(absval(a), S)
    if frac or a < 0:
        raise ValueError("فاکتوریل فقط برای عدد صحیح نامنفی")
    r, i = 1, 2
    while i <= n:
        r = mul_mag(r, i)
        i = inc(i)
    return mul_mag(r, S)


def fgcd(a, b):
    x, y = absval(a), absval(b)
    while y:
        x, y = y, divmod_mag(x, y)[1]
    return x


def digit(c):
    return sub(ord(c), 48)


def times10(x):
    return add_mag(x << 3, x << 1)


def to_fixed(text):
    ip, _, fp = text.partition(".")
    fp = fp[:DIGITS].ljust(DIGITS, "0")
    i = f = 0
    for c in ip:
        i = add_mag(times10(i), digit(c))
    for c in fp:
        f = add_mag(times10(f), digit(c))
    return add_mag(mul_mag(i, S), f)


def to_text(x):
    q, r = divmod_mag(absval(x), S)
    frac = str(r).zfill(DIGITS).rstrip("0")
    out = str(q) + ("." + frac if frac else "")
    return ("-" + out) if x < 0 else out


class Parser:
    def __init__(self, text):
        self.s = text.replace(" ", "")
        self.i = 0

    def peek(self, k=1):
        return self.s[self.i:add_mag(self.i, k)]

    def eat(self, tok):
        if self.peek(len(tok)) == tok:
            self.i = add_mag(self.i, len(tok))
            return True
        return False

    def parse(self):
        v = self.expr()
        if self.i < len(self.s):
            raise SyntaxError("کاراکتر نامعتبر: " + self.s[self.i])
        return v

    def expr(self):
        v = self.term()
        while True:
            if self.eat("+"):
                v = add(v, self.term())
            elif self.eat("-"):
                v = sub(v, self.term())
            else:
                return v

    def term(self):
        v = self.unary()
        while True:
            if self.eat("*"):
                v = fmul(v, self.unary())
            elif self.eat("/"):
                v = fdiv(v, self.unary())
            elif self.eat("%"):
                v = fmod(v, self.unary())
            else:
                return v

    def unary(self):
        if self.eat("-"):
            return neg(self.unary())
        if self.eat("+"):
            return self.unary()
        return self.power()

    def power(self):
        base = self.atom()
        if self.eat("**") or self.eat("^"):
            return fpow(base, self.unary())
        return base

    def atom(self):
        if self.eat("("):
            v = self.expr()
            if not self.eat(")"):
                raise SyntaxError("پرانتز بسته نشده")
            return v
        start = self.i
        while self.i < len(self.s) and (self.s[self.i].isdigit() or self.s[self.i] == "."):
            self.i = inc(self.i)
        if self.i > start:
            return to_fixed(self.s[start:self.i])
        while self.i < len(self.s) and self.s[self.i].isalpha():
            self.i = inc(self.i)
        name = self.s[start:self.i]
        if name == "pi":
            return 3141593
        if name == "e":
            return 2718282
        if not name or not self.eat("("):
            raise SyntaxError("عبارت نامعتبر")
        args = [self.expr()]
        while self.eat(","):
            args.append(self.expr())
        if not self.eat(")"):
            raise SyntaxError("پرانتز بسته نشده")
        if name == "sqrt":
            return fsqrt(args[0])
        if name == "fact":
            return ffact(args[0])
        if name == "abs":
            return absval(args[0])
        if name == "gcd":
            return mul_mag(fgcd(args[0], args[1]), 1)
        raise NameError("تابع ناشناخته: " + name)


def calc(text):
    return to_text(Parser(text).parse())


def main():
    print("ماشین حساب | + - * / % ^ ( ) sqrt fact gcd abs pi e | خروج: q")
    while True:
        try:
            line = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if line.lower() in ("q", "quit", "exit"):
            break
        if not line:
            continue
        try:
            print("=", calc(line))
        except Exception as ex:
            print("خطا:", ex)


if __name__ == "__main__":
    main()