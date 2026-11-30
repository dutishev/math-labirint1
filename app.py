# -*- coding: utf-8 -*-
"""
Генератор математических лабиринтов: обыкновенные и десятичные дроби, 5–8 класс.
ИИ не используется: примеры берутся из tasks_bank.py, ответы считает программа.

Запуск сайта:            python app.py              -> http://127.0.0.1:5000
Проверка банка задач:    python app.py check
Пробный PDF без сайта:   python app.py demo 5 fraction
"""
import io
import math
import os
import random
import re
import sys
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from flask import Flask, flash, redirect, render_template_string, request, send_file, url_for
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as pdf_canvas

from tasks_bank import TASK_BANK
import traceback



# ======================================================================
# НАСТРОЙКИ
# ======================================================================
GRADES = [5, 6, 7, 8]
TOPICS = {"decimal": "десятичные дроби", "fraction": "обыкновенные дроби"}

# Заголовок листа собирается автоматически: «Обыкновенные дроби. 5 класс».
# Отдельный словарь нужен потому, что capitalize() испортил бы регистр
# в словах вроде «обыкновенные» — здесь он задан явно.
TOPIC_TITLES = {
    "decimal": "Десятичные дроби",
    "fraction": "Обыкновенные дроби",
}


def default_title(grade, topic):
    """Заголовок листа по умолчанию."""
    return f"{TOPIC_TITLES.get(topic, topic)}. {grade} класс"
MAX_LABEL_LEN = 9        # максимальная длина ответа на коридоре (символов)
GAP_X = 20 * mm
GAP_Y = 12 * mm
DIAG_LABEL_W = 9.0 * mm    # длина подписи вдоль диагонали
DIAG_LABEL_H = 4.6 * mm    # высота подписи поперёк диагонали
DIAG_LABEL_T = 0.28        # где на коридоре стоит подпись (0 — верхний конец)
MAX_DENOMINATOR = 200    # слишком громоздкие дроби в коридор не пускаем
RENDER_DPI = 300         # качество формул в PDF

# Шрифт формул. "cm" — как в учебнике, "dejavusans" — крупнее и чётче при печати
matplotlib.rcParams["mathtext.fontset"] = "dejavusans"

# Шрифт с кириллицей для PDF (уже лежит внутри matplotlib, скачивать не нужно)
_FONT_DIR = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
pdfmetrics.registerFont(TTFont("DejaVu", os.path.join(_FONT_DIR, "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Bold", os.path.join(_FONT_DIR, "DejaVuSans-Bold.ttf")))


# ======================================================================
# 1. РАЗБОР ВЫРАЖЕНИЯ: "2 1/3 * (0,5 - 1/4)" -> дерево -> ответ и формула
# ======================================================================
TOKEN_RE = re.compile(r"""
    (?P<mixed>\d+[ ]\d+/\d+)      # смешанное число: 2 1/3
  | (?P<frac>\d+/\d+)             # дробь: 3/4 (без пробелов вокруг /)
  | (?P<dec>\d+,\d+)              # десятичная дробь: 1,25
  | (?P<int>\d+)                  # целое число
  | (?P<sqrt>sqrt|√)              # корень
  | (?P<op>[-+*·×:/^()−])         # знаки и скобки
  | (?P<ws>\s+)
""", re.VERBOSE)


def tokenize(s):
    pos, out = 0, []
    while pos < len(s):
        m = TOKEN_RE.match(s, pos)
        if not m:
            raise ValueError(f"непонятный символ «{s[pos]}»")
        pos = m.end()
        kind, val = m.lastgroup, m.group()
        if kind == "ws":
            continue
        if kind == "op":
            val = {"·": "*", "×": "*", "−": "-"}.get(val, val)
        out.append((kind, val))
    return out


def make_num(kind, val):
    """Узел-число: ('num', значение, формула, вид).
    Неправильные дроби разрешены: 7/4, 40/1, 6 7/4 и т.п.
    Запрещён только знаменатель 0."""
    if kind == "int":
        return ("num", Fraction(int(val)), val, kind)
    if kind == "dec":
        a, b = val.split(",")
        return ("num", Fraction(int(a + b), 10 ** len(b)), val.replace(",", "{,}"), kind)
    if kind == "frac":
        n, d = map(int, val.split("/"))
        if d == 0:
            raise ValueError(f"знаменатель равен нулю: {val}")
        return ("num", Fraction(n, d), rf"\frac{{{n}}}{{{d}}}", kind)
    # смешанное число: дробная часть может быть неправильной (6 7/4 = 7 3/4)
    w, fr = val.split(" ")
    n, d = map(int, fr.split("/"))
    if d == 0:
        raise ValueError(f"знаменатель равен нулю: {val}")
    return ("num", int(w) + Fraction(n, d), rf"{w}\frac{{{n}}}{{{d}}}", kind)


class Parser:
    """Порядок действий: скобки -> степень -> минус перед числом -> · : -> + −"""

    def __init__(self, tokens):
        self.t, self.i = tokens, 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else (None, None)

    def take(self, val=None):
        tok = self.peek()
        if tok[0] is None or (val is not None and tok[1] != val):
            raise ValueError(f"ожидалось «{val}»")
        self.i += 1
        return tok

    def parse(self):
        node = self.expr()
        if self.i != len(self.t):
            raise ValueError("лишние символы в конце")
        return node

    def expr(self):
        node = self.term()
        while self.peek()[0] == "op" and self.peek()[1] in "+-":
            op = self.take()[1]
            node = ("bin", op, node, self.term())
        return node

    def term(self):
        node = self.unary()
        while self.peek()[0] == "op" and self.peek()[1] in "*:/":
            op = self.take()[1]
            node = ("bin", op, node, self.unary())
        return node

    def unary(self):
        if self.peek() == ("op", "-"):
            self.take()
            return ("neg", self.unary())
        if self.peek() == ("op", "+"):
            self.take()
            return self.unary()
        return self.power()

    def power(self):
        base = self.atom()
        if self.peek() == ("op", "^"):
            self.take()
            return ("pow", base, self.unary())
        return base

    def atom(self):
        kind, val = self.peek()
        if kind in ("int", "dec", "frac", "mixed"):
            self.take()
            return make_num(kind, val)
        if kind == "sqrt":
            self.take(); self.take("(")
            inner = self.expr()
            self.take(")")
            return ("sqrt", inner)
        if (kind, val) == ("op", "("):
            self.take()
            inner = self.expr()
            self.take(")")
            return ("par", inner)
        raise ValueError("ожидалось число или скобка")


def evaluate(node):
    """Точное вычисление в обыкновенных дробях (без ошибок округления)."""
    t = node[0]
    if t == "num":
        return node[1]
    if t == "par":
        return evaluate(node[1])
    if t == "neg":
        return -evaluate(node[1])
    if t == "sqrt":
        v = evaluate(node[1])
        if v < 0:
            raise ValueError("корень из отрицательного числа")
        rn, rd = math.isqrt(v.numerator), math.isqrt(v.denominator)
        if rn * rn != v.numerator or rd * rd != v.denominator:
            raise ValueError("корень не извлекается нацело")
        return Fraction(rn, rd)
    if t == "pow":
        b, e = evaluate(node[1]), evaluate(node[2])
        if e.denominator != 1 or abs(e) > 20:
            raise ValueError("показатель степени должен быть небольшим целым")
        if b == 0 and e < 0:
            raise ValueError("ноль в отрицательной степени")
        return b ** int(e)
    return _apply(node[1], evaluate(node[2]), evaluate(node[3]))


def strip_par(node):
    while node[0] == "par":
        node = node[1]
    return node


def to_tex(node):
    """Формула для отрисовки: · вместо *, дробная черта, степени, √."""
    t = node[0]
    if t == "num":
        return node[2]
    if t == "par":
        return r"\left(" + to_tex(node[1]) + r"\right)"
    if t == "neg":
        return "-" + to_tex(node[1])
    if t == "sqrt":
        return r"\sqrt{" + to_tex(node[1]) + "}"
    if t == "pow":
        base = to_tex(node[1])
        if node[1][0] == "num" and node[1][3] in ("frac", "mixed"):
            base = r"\left(" + base + r"\right)"
        return base + "^{" + to_tex(strip_par(node[2])) + "}"
    op = node[1]
    if op == "/":
        return r"\frac{" + to_tex(strip_par(node[2])) + "}{" + to_tex(strip_par(node[3])) + "}"
    sym = {"+": "+", "-": "-", "*": r"\cdot", ":": ":"}[op]
    return f"{to_tex(node[2])} {sym} {to_tex(node[3])}"


def complexity(node):
    """Грубая оценка сложности: больше действий и цифр — сложнее."""
    t = node[0]
    if t == "num":
        return 1 + 0.15 * sum(ch.isdigit() for ch in node[2])
    if t == "par":
        return complexity(node[1])
    if t in ("neg", "sqrt"):
        return 0.5 + complexity(node[1])
    if t == "pow":
        return 1 + complexity(node[1]) + complexity(node[2])
    return 1.5 + complexity(node[2]) + complexity(node[3])


def parse_task(expr):
    node = Parser(tokenize(expr)).parse()
    return node, evaluate(node)


# ======================================================================
# 2. ЗАПИСЬ ОТВЕТОВ: 0,25 / 2 1/3 / -5/6
# ======================================================================
def decimal_places(v):
    """Сколько знаков после запятой; None — если дробь бесконечная."""
    d, twos, fives = v.denominator, 0, 0
    while d % 2 == 0:
        d //= 2; twos += 1
    while d % 5 == 0:
        d //= 5; fives += 1
    return max(twos, fives) if d == 1 else None


def fmt_decimal(v):
    k = decimal_places(v)
    sign = "-" if v < 0 else ""
    v = abs(v)
    s = str(v.numerator * 10 ** k // v.denominator).rjust(k + 1, "0")
    return sign + (s[:-k] + "," + s[-k:] if k else s)


def fmt_fraction(v):
    if v.denominator == 1:
        return str(v.numerator)
    sign = "-" if v < 0 else ""
    v = abs(v)
    w, r = divmod(v.numerator, v.denominator)
    return sign + (f"{w} {r}/{v.denominator}" if w else f"{r}/{v.denominator}")


def format_answer(v, topic):
    return fmt_decimal(v) if topic == "decimal" else fmt_fraction(v)


def show_value(v, topic):
    if topic == "decimal" and decimal_places(v) is not None:
        return fmt_decimal(v)
    return fmt_fraction(v)


def fmt_tex(plain):
    """'2 1/3' -> 2\\frac{1}{3},  '0,25' -> 0{,}25"""
    m = re.fullmatch(r"(-?)(?:(\d+) )?(\d+)/(\d+)", plain)
    if m:
        sign, w, n, d = m.groups()
        return f"{sign}{w or ''}\\frac{{{n}}}{{{d}}}"
    return plain.replace(",", "{,}")


def answer_ok(v, topic):
    """Подходит ли ответ для подписи коридора."""
    if topic == "decimal":
        return decimal_places(v) is not None and len(fmt_decimal(v)) <= MAX_LABEL_LEN
    return v.denominator <= MAX_DENOMINATOR and len(fmt_fraction(v)) <= MAX_LABEL_LEN


# ======================================================================
# 3. БАНК ЗАДАЧ
# ======================================================================
@dataclass
class BankTask:
    text: str
    tex: str
    value: Fraction
    answer: str
    difficulty: float
    node: tuple = None    # разобранное выражение — по нему строятся ловушки


def _split_item(item):
    if isinstance(item, (tuple, list)):
        return str(item[0]).strip(), (str(item[1]).strip() if len(item) > 1 else None)
    return str(item).strip(), None


@lru_cache(maxsize=None)
def get_pool(grade, topic):
    pool, seen = [], set()
    for item in TASK_BANK.get(f"{grade}_{topic}", []):
        expr, _ = _split_item(item)
        if expr in seen:
            continue
        seen.add(expr)
        try:
            node, val = parse_task(expr)
        except (ValueError, ZeroDivisionError):
            continue
        if not answer_ok(val, topic):
            continue
        pool.append(BankTask(expr, to_tex(node), val, format_answer(val, topic),
                             complexity(node), node))
    return tuple(pool)
        


# ======================================================================
# 4. ЛОВУШКИ — неправильные ответы, похожие на типичные ошибки учеников
# ======================================================================
#
# Случайные числа рядом с ответом видны сразу: правильный ответ оказывается
# единственным «аккуратным» числом в компании странных, и ученик начинает
# угадывать по внешнему виду. Поэтому ловушки строятся по моделям ошибок —
# так, как ошибаются на самом деле:
#
#   * запятая не там: забыл поставить, сдвинул на разряд, сбился в знаках
#     после запятой при умножении;
#   * сложение в столбик без выравнивания по запятой;
#   * пример не дорешан: потеряно последнее действие или одно слагаемое;
#   * счёт слева направо без учёта порядка действий;
#   * ошибка в знаке;
#   * дроби: числители и знаменатели сложены отдельно, общий знаменатель
#     найден, а числитель не домножен, дробь не перевёрнута при делении,
#     результат не сокращён.
#
# Ловушки детерминированы: один и тот же пример всегда даёт один и тот же
# набор типичных ошибок, поэтому лабиринт воспроизводим.


def _apply(op, a, b):
    """Одно действие. Общее для evaluate и для моделей ошибок."""
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if b == 0:
        raise ValueError("деление на ноль")
    return a / b


def _try(fn, *args):
    """Вычислить, не падая на делении на ноль и прочих запретах."""
    try:
        return fn(*args)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None


def _decimal_digits(node):
    """Сколько знаков после запятой в числах поддерева."""
    t = node[0]
    if t == "num":
        return decimal_places(node[1]) or 0
    if t in ("par", "neg"):
        return _decimal_digits(node[1])
    if t == "bin":
        return _decimal_digits(node[2]) + _decimal_digits(node[3])
    return 0


def _eval_left_to_right(node):
    """Значение примера, если считать строго слева направо."""
    if node[0] == "bin":
        return _apply(node[1], _eval_left_to_right(node[2]),
                      _eval_left_to_right(node[3]))
    return evaluate(node)


def _partial_steps(node):
    """Промежуточные результаты цепочки: 'a + b + c' -> a + b."""
    out = []
    if node[0] == "bin":
        left = node[2]
        if left[0] == "bin":
            v = _try(evaluate, left)
            if v is not None:
                out.append(v)
        out.extend(_partial_steps(left))
    return out


def _dropped_terms(node):
    """Потерянная часть примера: 'a + b * c' -> b * c."""
    out = []
    if node[0] == "bin":
        right = node[3]
        if right[0] == "bin":
            v = _try(evaluate, right)
            if v is not None:
                out.append(v)
        out.extend(_dropped_terms(right))
    return out


# ---------- модели ошибок для десятичных дробей ----------

def _comma_errors(node, value):
    """Запятая не там: забыл поставить, сдвинул на разряд, сбился в знаках."""
    out = []
    top = strip_par(node)
    if top[0] == "bin" and top[1] in "*:":
        places = _decimal_digits(top)
        if places:
            out.append(value * 10 ** places)              # запятую забыл совсем
            if places > 1:
                out.append(value * 10 ** (places - 1))    # сбился на один знак
    out.append(value * 10)                                # сдвиг на разряд
    out.append(value / 10)
    return out


def _alignment_errors(node):
    """Сложение «в столбик» без выравнивания по запятой."""
    out = []
    top = strip_par(node)
    if top[0] != "bin" or top[1] not in "+-":
        return out
    a, b = _try(evaluate, top[2]), _try(evaluate, top[3])
    if a is None or b is None:
        return out
    for left, right in ((a * 10, b), (a, b * 10)):
        v = _try(_apply, top[1], left, right)
        if v is not None:
            out.append(v)
    return out


# ---------- модели ошибок для обыкновенных дробей ----------

def _fraction_errors(node):
    """Классические промахи при действиях с дробями."""
    out = []
    top = strip_par(node)
    if top[0] != "bin":
        return out
    op = top[1]
    a, b = _try(evaluate, top[2]), _try(evaluate, top[3])
    if a is None or b is None:
        return out
    n1, d1, n2, d2 = a.numerator, a.denominator, b.numerator, b.denominator

    if op in "+-":
        sign = 1 if op == "+" else -1
        if d1 + d2:
            out.append(Fraction(n1 + sign * n2, d1 + d2))   # сложил знаменатели
        lcm = d1 * d2 // math.gcd(d1, d2)
        out.append(Fraction(n1 + sign * n2, lcm))           # забыл домножить числитель
    elif op == "*":
        if d1 + d2:
            out.append(Fraction(n1 + n2, d1 + d2))
    elif op == ":":
        out.append(a * b)                                   # не перевернул дробь
        if a != 0:
            out.append(b / a)                               # перевернул не ту
        if a * b != 0:
            out.append(1 / (a * b))                         # перевернул обе
    return out


def _unreduced_forms(value):
    """Несокращённая запись ответа: 1/2 -> 2/4, 2 1/3 -> 2 2/6."""
    if value.denominator == 1:
        return []
    out = []
    sign = "-" if value < 0 else ""
    v = abs(value)
    whole, rest = divmod(v.numerator, v.denominator)
    for m in (2, 3):
        d = v.denominator * m
        if d > MAX_DENOMINATOR * 2:
            continue
        tail = f"{rest * m}/{d}"
        s = f"{sign}{whole} {tail}" if whole else f"{sign}{tail}"
        if len(s) <= MAX_LABEL_LEN:
            out.append(s)
    return out


# ---------- общие модели ----------

def _precedence_errors(node, value):
    """Считал строго слева направо, не глядя на порядок действий."""
    v = _try(_eval_left_to_right, node)
    return [] if v is None or v == value else [v]


def _unfinished_errors(node):
    """Пример не дорешан: потеряно последнее действие или одно слагаемое."""
    return _partial_steps(node) + _dropped_terms(node)


def make_distractors(value, topic, allow_negative, k=6, node=None):
    """k правдоподобных неправильных ответов к примеру с ответом value.

    node — разобранное выражение, по нему считаются ошибки. Без него
    остаются только общие промахи: сдвиг запятой и соседний разряд.
    """
    used = {format_answer(value, topic)}
    out = []

    def add(cand):
        """Добавить ответ, заданный точным значением."""
        if cand is None or len(out) >= k or (cand < 0 and not allow_negative):
            return
        if not answer_ok(cand, topic):
            return
        s = format_answer(cand, topic)
        if s not in used:
            used.add(s)
            out.append(s)

    def add_text(s):
        """Готовый текст ответа: несокращённую дробь числом не задать."""
        if s and len(out) < k and s not in used and len(s) <= MAX_LABEL_LEN:
            used.add(s)
            out.append(s)

    # --- 1. ошибки, посчитанные по самому примеру ---
    if node:
        if topic == "decimal":
            for cand in _comma_errors(node, value) + _alignment_errors(node):
                add(cand)
        else:
            for cand in _fraction_errors(node):
                add(cand)
            for s in _unreduced_forms(value):
                add_text(s)
        for cand in _precedence_errors(node, value) + _unfinished_errors(node):
            add(cand)

    # --- 2. ошибка в знаке ---
    if allow_negative and value != 0:
        add(-value)

    # --- 3. близкие промахи, если моделей не хватило ---
    if topic == "decimal":
        step = Fraction(1, 10 ** (decimal_places(value) or 0))
        near = [value + step, value - step, value * 10, value / 10,
                value * 100, value / 100]
    else:
        d = value.denominator
        near = [value + Fraction(1, max(d, 2)), value - Fraction(1, max(d, 2)),
                Fraction(value.numerator + 1, d), Fraction(value.numerator, d + 1)]
    for cand in near:
        add(cand)
    return out


# ======================================================================
# 5. ЛАБИРИНТ
# ======================================================================
class MathMaze:
    """Сетка клеток. Все соседние клетки соединены коридорами.
    Правильный путь не касается сам себя, поэтому неправильный коридор
    всегда ведёт в тупик, а не «срезает» дорогу к финишу."""

    def __init__(self, cols, rows, topic, grade):
        self.cols, self.rows, self.topic, self.grade = cols, rows, topic, grade
        self.n = cols * rows
        self.nb = {i: [] for i in range(self.n)}      # все коридоры
        self.nb4 = {i: [] for i in range(self.n)}     # только по сторонам
        for r in range(rows):
            for c in range(cols):
                i = r * cols + c
                if c + 1 < cols:
                    self._link(i, i + 1)
                if r + 1 < rows:
                    self._link(i, i + cols)
        self.edges = self.build_edges()
        self.path, self.task, self.traps, self.label = [], {}, {}, {}

    def _link(self, a, b, diag=False):
        self.nb[a].append(b)
        self.nb[b].append(a)
        if not diag:
            self.nb4[a].append(b)
            self.nb4[b].append(a)

    def _unlink(self, a, b):
        if b in self.nb[a]:
            self.nb[a].remove(b)
        if a in self.nb[b]:
            self.nb[b].remove(a)

    def build_edges(self):
        self.edges = sorted((a, b) for a in range(self.n)
                            for b in self.nb[a] if a < b)
        return self.edges

    def is_diag(self, e):
        """Коридор идёт по диагонали, а не по стороне клетки."""
        return abs(e[0] - e[1]) not in (1, self.cols)

    def square_of(self, e):
        """Левый верхний угол квадрата 2x2, в котором лежит диагональ."""
        u, v = e
        return u if v - u == self.cols + 1 else u - 1

    def _diags_of(self, sq):
        return ((sq, sq + self.cols + 1), (sq + 1, sq + self.cols))

    @property
    def start(self):
        return self.path[0]

    @property
    def finish(self):
        return self.path[-1]

    def path_edges(self):
        """Пары соседних клеток правильного пути — это и есть верный маршрут."""
        return {tuple(sorted(e)) for e in zip(self.path, self.path[1:])}

    # ---------- правильный путь ----------
    def _random_path(self, start, goal, target, budget=25000):
        """Маршрут из start в goal длиной не меньше target.

        Клетки маршрута не касаются друг друга по сторонам, поэтому обойти
        финиш и вернуться к нему нельзя: дойдя до goal раньше срока, поиск
        откатывается и ищет другой вариант.
        """
        path, inside, steps = [start], {start}, [0]

        def can_go(nxt, tail):
            return nxt not in inside and all(x == tail or x not in inside
                                             for x in self.nb4[nxt])

        def dfs():
            steps[0] += 1
            if steps[0] > budget:
                return False
            tail = path[-1]
            if tail == goal:
                return len(path) >= target      # рано пришли — назад
            options = self.nb[tail][:]
            random.shuffle(options)
            for nxt in options:
                if can_go(nxt, tail):
                    path.append(nxt); inside.add(nxt)
                    if dfs():
                        return True
                    path.pop(); inside.discard(nxt)
            return False

        return path if dfs() else None


    def generate_path(self, tries=10):
        """Случайные старт, финиш и длина. Маршрут может идти в любую сторону,
        в том числе вверх и влево."""
        n, cells = self.n, list(range(self.n))
        fallback = None
        for _ in range(tries):
            start, goal = random.choice(cells), random.choice(cells)
            span = (abs(goal // self.cols - start // self.cols)
                    + abs(goal % self.cols - start % self.cols) + 1)
            if span < 4:
                continue                      # старт и финиш слишком близко
            lo = max(span, 5, int(n * 0.30))
            hi = max(lo, int(n * 0.72))
            target = random.randint(lo, hi)
            for _ in range(6):                # пробуем всё более короткие пути
                p = self._random_path(start, goal, target, budget=5000)
                if p:
                    self.path = p
                    return p
                target -= max(1, (target - lo) // 4)
                if target < lo:
                    break
            fallback = fallback or (start, goal)
        start, goal = fallback or (0, n - 1)
        self.path = self._elbow_path(start, goal)
        return self.path

    def _elbow_path(self, start, goal):
        """Маршрут «уголком»: сначала по строке, потом по столбцу.

        Клетки касаются друг друга только по порядку, поэтому маршрут
        годится как запасной при любых start и goal — и тоже может идти
        вверх или влево, если финиш выше или левее старта.
        """
        r0, c0 = divmod(start, self.cols)
        r1, c1 = divmod(goal, self.cols)
        path = []
        step = 1 if c1 >= c0 else -1
        for c in range(c0, c1 + step, step):
            path.append(r0 * self.cols + c)
        step = 1 if r1 >= r0 else -1
        for r in range(r0 + step, r1 + step, step):
            path.append(r * self.cols + c1)
        return path

    def _path_ok(self):
        """Путь не касается сам себя по сторонам клеток."""
        ps = set(self.path)
        for i, c in enumerate(self.path):
            for x in self.nb4[c]:
                if x in ps and abs(self.path.index(x) - i) != 1:
                    return False
        return True

    def diagonalize(self, want=2):
        """Склеивает пару шагов в один диагональный, чтобы верный ответ
        иногда стоял на диагональном коридоре."""
        for _ in range(60):
            if len(self.path) <= self.rows + 2:
                break
            if sum(1 for e in self.path_edges() if self.is_diag(e)) >= want:
                break
            i = random.randrange(len(self.path) - 2)
            u, v = self.path[i], self.path[i + 2]
            if v not in self.nb[u] or abs(u - v) not in (self.cols - 1, self.cols + 1):
                continue                        # u и v не диагональные соседи
            old = self.path
            self.path = self.path[:i + 1] + self.path[i + 2:]
            if not self._path_ok():
                self.path = old
        return self.path

    def add_diagonals(self):
        """Обе диагонали в каждом квадрате 2x2 — диагональный ход есть у каждой клетки."""
        for r in range(self.rows - 1):
            for c in range(self.cols - 1):
                a = r * self.cols + c
                self._link(a, a + self.cols + 1, diag=True)      # «\»
                self._link(a + 1, a + self.cols, diag=True)      # «/»
        return self.build_edges()   


    # ---------- задачи и подписи коридоров ----------
    def fill(self, pool):
        need = len(self.path) - 1                       # финиш без задачи
        shuffled = random.sample(pool, len(pool))
        path_tasks, answers = [], set()
        for t in shuffled:                              # на пути все ответы разные
            if t.answer not in answers:
                path_tasks.append(t)
                answers.add(t.answer)
            if len(path_tasks) == need:
                break
        if len(path_tasks) < need:
            raise ValueError("В банке слишком мало задач с разными ответами. Уменьшите размер лабиринта.")
        path_tasks.sort(key=lambda t: t.difficulty)     # от простого к сложному

        for cell, t in zip(self.path[:-1], path_tasks):
            self.task[cell] = t
        used = {t.text for t in path_tasks}
        rest = [t for t in shuffled if t.text not in used] or list(pool)
        dead = [c for c in range(self.n) if c not in self.path]
        for j, cell in enumerate(dead):
            self.task[cell] = rest[j % len(rest)]

        for cell, t in self.task.items():
            allow_neg = self.grade >= 7 or t.value < 0
            self.traps[cell] = make_distractors(t.value, self.topic, allow_neg, k=10, node=t.node)

        self._path_set = set(self.path)
        self.label = {}
        for a, b in zip(self.path, self.path[1:]):
            self.label[tuple(sorted((a, b)))] = self.task[a].answer
        others = [e for e in self.edges if e not in self.label]
        random.shuffle(others)
        others.sort(key=lambda e: -((e[0] in self._path_set) + (e[1] in self._path_set)))
        for e in others:
            self.label[e] = self._pick_trap(e)
        return self

    def _forbidden(self, cell):
        bad = {lab for e, lab in self.label.items() if cell in e}
        if cell in self.task:
            bad.add(self.task[cell].answer)
        return bad

    def _pick_trap(self, edge):
        a, b = edge
        with_task = [x for x in (a, b) if x in self.task]
        on_path = [x for x in with_task if x in self._path_set]
        off_path = [x for x in with_task if x not in self._path_set]
        random.shuffle(off_path)
        owners = on_path + off_path
        bad = self._forbidden(a) | self._forbidden(b)
        for owner in owners:
            for cand in self.traps[owner]:
                if cand not in bad:
                    return cand
        t = self.task[owners[0]]
        for cand in make_distractors(t.value, self.topic, True, k=40, node=t.node):
            if cand not in bad:
                return cand
        return "?"


def create_maze(topic, grade, cols, rows):
    pool = get_pool(grade, topic)
    if len(pool) < 8:
        raise ValueError(f"В банке «{grade}_{topic}» слишком мало подходящих задач ({len(pool)}).")
    maze = MathMaze(cols, rows, topic, grade)
    maze.add_diagonals()
    maze.generate_path()     
    maze.diagonalize()
    maze.fill(pool)
    
    for cell in range(maze.n):
        labs = [lab for e, lab in maze.label.items() if cell in e]
        if len(labs) != len(set(labs)):
            raise ValueError(f"В клетке {cell} повторяются подписи: {labs}")
        if cell in maze.task and maze.task[cell].answer in labs:
            if maze.task[cell].answer != maze.label.get(
                    tuple(sorted((cell, maze.path[maze.path.index(cell) + 1])))) \
                    if cell in maze.path[:-1] else True:
                raise ValueError(f"В клетке {cell} верный ответ стоит не на том коридоре")
    return maze


# ======================================================================
# 6. ОТРИСОВКА PDF
# ======================================================================
@lru_cache(maxsize=4096)
def render_tex(tex, fontsize):
    """Формула -> прозрачная PNG-картинка (байты)."""
    fig = Figure(figsize=(1, 1))
    FigureCanvasAgg(fig)
    fig.text(0, 0, f"${tex}$", fontsize=fontsize, color="black")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=RENDER_DPI, transparent=True,
                bbox_inches="tight", pad_inches=0.02)
    return buf.getvalue()


def draw_tex(c, tex, cx, cy, max_w, max_h, fontsize):
    """Рисует формулу по центру (cx, cy); если не влезает — уменьшает."""
    img = ImageReader(io.BytesIO(render_tex(tex, fontsize)))
    w_px, h_px = img.getSize()
    w, h = w_px * 72 / RENDER_DPI, h_px * 72 / RENDER_DPI
    s = min(1.0, max_w / w, max_h / h)
    w, h = w * s, h * s
    c.drawImage(img, cx - w / 2, cy - h / 2, w, h, mask="auto")

@lru_cache(maxsize=8192)
def tex_size(tex, fontsize):
    """Ширина и высота формулы в точках при данном кегле."""
    img = ImageReader(io.BytesIO(render_tex(tex, fontsize)))
    w_px, h_px = img.getSize()
    return w_px * 72 / RENDER_DPI, h_px * 72 / RENDER_DPI


def fit_size(tex, max_w, max_h, start=11.0, min_size=5.0, base=12.0):
    """Кегль, при котором формула влезает в рамку. mathtext масштабируется
    линейно, поэтому хватает одного замера."""
    w, h = tex_size(tex, base)
    if w <= 0 or h <= 0:
        return start
    return max(min_size, min(start, base * min(max_w / w, max_h / h)))


def draw_tex_fit(c, tex, cx, cy, max_w, max_h, start=11.0, angle=0.0):
    """Рисует формулу подобранным кеглем; angle — поворот для диагоналей."""
    size = round(fit_size(tex, max_w, max_h, start) * 2) / 2
    img = ImageReader(io.BytesIO(render_tex(tex, size)))
    w, h = tex_size(tex, size)
    s = min(1.0, max_w / w, max_h / h)
    c.saveState()
    c.translate(cx, cy)
    c.rotate(angle)
    c.drawImage(img, -w * s / 2, -h * s / 2, w * s, h * s, mask="auto")
    c.restoreState()


def draw_tex_rot(c, tex, cx, cy, max_w, max_h, fontsize, angle):
    """Как draw_tex, но с поворотом на angle градусов — для диагональных коридоров."""
    img = ImageReader(io.BytesIO(render_tex(tex, fontsize)))
    w_px, h_px = img.getSize()
    w, h = w_px * 72 / RENDER_DPI, h_px * 72 / RENDER_DPI
    s = min(1.0, max_w / w, max_h / h)
    w, h = w * s, h * s
    c.saveState()
    c.translate(cx, cy)
    c.rotate(angle)
    c.drawImage(img, -w / 2, -h / 2, w, h, mask="auto")
    c.restoreState()


def fit_font(text, font, size, max_w, min_size=8):
    while size > min_size and pdfmetrics.stringWidth(text, font, size) > max_w:
        size -= 0.5
    return size


def draw_maze_page(c, maze, title, answers=False):
    pw, ph = A4
    margin, gx, gy = 12 * mm, GAP_X, GAP_Y
    top, bottom = ph - 30 * mm, 14 * mm
    cols, rows = maze.cols, maze.rows
    cw = (pw - 2 * margin - (cols - 1) * gx) / cols
    ch = min((top - bottom - (rows - 1) * gy) / rows, cw * 0.75)
    grid_w, grid_h = cols * cw + (cols - 1) * gx, rows * ch + (rows - 1) * gy
    x0 = (pw - grid_w) / 2
    y_top = top - ((top - bottom) - grid_h) / 2

    def cell_xy(i):
        r, col = divmod(i, cols)
        return x0 + col * (cw + gx), y_top - r * (ch + gy) - ch

    # ---- шапка ----
    head = ("ОТВЕТЫ. " if answers else "") + title
    size = fit_font(head, "DejaVu-Bold", 18, pw - 2 * margin)
    c.setFillColorRGB(0, 0, 0)
    c.setFont("DejaVu-Bold", size)
    c.drawCentredString(pw / 2, ph - 16 * mm, head)
    c.setFont("DejaVu", 10)
    if answers:
        c.drawCentredString(pw / 2, ph - 23 * mm,
                            "Правильный путь закрашен зелёным, цифры — порядок прохождения клеток")
    else:
        c.drawString(margin, ph - 23 * mm,
                     "Фамилия, имя: ______________________________     Класс: ________     Дата: __________")

    path_set, pedges = set(maze.path), maze.path_edges()
    cell_green, corr_green = (0.80, 0.94, 0.80), (0.45, 0.80, 0.45)
    lw, sh, rad = 1.6, 1.8 * mm, 4 * mm

    # ---- тени ----
    c.setFillColorRGB(0.15, 0.15, 0.15)
    for i in range(maze.n):
        x, y = cell_xy(i)
        c.roundRect(x + sh, y - sh, cw, ch, rad, fill=1, stroke=0)

    # ---- клетки ----
    c.setLineWidth(lw)
    c.setStrokeColorRGB(0, 0, 0)
    for i in range(maze.n):
        x, y = cell_xy(i)
        c.setFillColorRGB(*(cell_green if answers and i in path_set else (1, 1, 1)))
        c.roundRect(x, y, cw, ch, rad, fill=1, stroke=1)

    # ---- коридоры с ответами ----
    corr_h, corr_w, ov = min(ch * 0.42, 13 * mm), min(cw * 0.42, 22 * mm), lw * 0.75
    diag_w = min(gy * 0.55, ch * 0.26)     # ширина диагонального коридора
    case = 0.85 * mm                       # белая окантовка «верхней» диагонали
    din = min(3 * mm, min(cw, ch) * 0.12)

    def geometry(a, b):
        """Полигон, окантовка (только у диагоналей), края и место подписи."""
        xa, ya = cell_xy(a)
        xb, yb = cell_xy(b)
        if b == a + 1:                                   # горизонтальный
            x1, x2, cy = xa + cw, xb, ya + ch / 2
            poly = [(x1 - ov, cy - corr_h / 2), (x2 + ov, cy - corr_h / 2),
                    (x2 + ov, cy + corr_h / 2), (x1 - ov, cy + corr_h / 2)]
            lines = [((x1, cy + corr_h / 2), (x2, cy + corr_h / 2)),
                     ((x1, cy - corr_h / 2), (x2, cy - corr_h / 2))]
            return poly, None, lines, ((x1 + x2) / 2, cy, gx - 1.6 * mm,
                                       corr_h - 1.6 * mm, 0.0)
        if b == a + cols:                                # вертикальный
            cx, y1, y2 = xa + cw / 2, yb + ch, ya
            poly = [(cx - corr_w / 2, y1 - ov), (cx + corr_w / 2, y1 - ov),
                    (cx + corr_w / 2, y2 + ov), (cx - corr_w / 2, y2 + ov)]
            lines = [((cx - corr_w / 2, y1), (cx - corr_w / 2, y2)),
                     ((cx + corr_w / 2, y1), (cx + corr_w / 2, y2))]
            return poly, None, lines, (cx, (y1 + y2) / 2, corr_w - 1.6 * mm,
                                       gy - 1.6 * mm, 0.0)
        # диагональный: a — всегда верхняя клетка
        if xb > xa:                                      # «\»
            p1 = (xa + cw - din, ya + din)
            p2 = (xb + din, yb + ch - din)
        else:                                            # «/»
            p1 = (xa + din, ya + din)
            p2 = (xb + cw - din, yb + ch - din)
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        L = math.hypot(dx, dy) or 1.0
        ux, uy = dx / L, dy / L                          # вдоль коридора
        hx, hy = -uy * diag_w / 2, ux * diag_w / 2       # поперёк, полширины
        kx, ky = -uy * (diag_w / 2 + case), ux * (diag_w / 2 + case)
        poly = [(p1[0] + hx, p1[1] + hy), (p2[0] + hx, p2[1] + hy),
                (p2[0] - hx, p2[1] - hy), (p1[0] - hx, p1[1] - hy)]
        casing = [(p1[0] + kx, p1[1] + ky), (p2[0] + kx, p2[1] + ky),
                  (p2[0] - kx, p2[1] - ky), (p1[0] - kx, p1[1] - ky)]
        lines = [((p1[0] + hx, p1[1] + hy), (p2[0] + hx, p2[1] + hy)),
                 ((p1[0] - hx, p1[1] - hy), (p2[0] - hx, p2[1] - hy))]
        # подпись — в ближней к своей клетке части коридора, до перекрестка
        slot = min(10.5 * mm, 0.52 * L)
        ang = math.degrees(math.atan2(dy, dx))
        if ang > 90:                    # коридор обойдён справа налево —
            ang -= 180                  # разворачиваем текст, линия та же
        elif ang < -90:
            ang += 180
        lab = (p1[0] + ux * slot / 2, p1[1] + uy * slot / 2,
               slot - 1.2 * mm, diag_w - 1.5 * mm, ang)
        return poly, casing, lines, lab

    shapes = [(a, b) + geometry(a, b) for a, b in maze.edges]

    def fill_poly(poly, rgb):
        c.setFillColorRGB(*rgb)
        p = c.beginPath()
        p.moveTo(*poly[0])
        for pt in poly[1:]:
            p.lineTo(*pt)
        p.close()
        c.drawPath(p, fill=1, stroke=0)

    def stroke_edges(lines):
        c.setStrokeColorRGB(0, 0, 0)
        for (x1, y1), (x2, y2) in lines:
            c.line(x1, y1, x2, y2)

    def color_of(a, b):
        return corr_green if answers and (a, b) in pedges else (1, 1, 1)

    # --- проход 1: коридоры по сторонам ---
    for a, b, poly, casing, lines, lab in shapes:
        if casing is None:
            fill_poly(poly, color_of(a, b))
    for a, b, poly, casing, lines, lab in shapes:
        if casing is None:
            stroke_edges(lines)

    # --- проход 2: диагонали, нижние и верхние ---
    under, over = [], []
    for a, b, poly, casing, lines, lab in shapes:
        if casing is None:
            continue
        d1, d2 = maze._diags_of(maze.square_of((a, b)))
        (over if (a, b) == d1 else under).append((a, b, poly, casing, lines, lab))

    for a, b, poly, casing, lines, lab in under:
        fill_poly(poly, color_of(a, b))
        stroke_edges(lines)

    for a, b, poly, casing, lines, lab in over:
        fill_poly(casing, (1, 1, 1))     # окантовка стирает нижнюю диагональ
        fill_poly(poly, color_of(a, b))
        stroke_edges(lines)

    # --- проход 3: подписи поверх всего ---
    for a, b, poly, casing, lines, lab in shapes:
        lx, ly, lw, lh, ang = lab
        draw_tex_fit(c, fmt_tex(maze.label[(a, b)]), lx, ly, lw, lh, 11.0, ang)

    # ---- содержимое клеток ----
    for i in range(maze.n):
        x, y = cell_xy(i)
        if i == maze.finish:
            size = fit_font("ФИНИШ", "DejaVu-Bold", 20, cw - 4 * mm)
            c.setFillColorRGB(0, 0.45, 0)
            c.setFont("DejaVu-Bold", size)
            c.drawCentredString(x + cw / 2, y + ch / 2 - size * 0.35, "ФИНИШ")
            continue
        top_pad = 2 * mm
        if i == maze.start:
            c.setFillColorRGB(0.8, 0, 0)
            c.setFont("DejaVu-Bold", 9)
            c.drawString(x + 3 * mm, y + ch - 4.5 * mm, "СТАРТ")
            top_pad = 6 * mm
        if answers and i in path_set:
            r = 2.6 * mm
            bx, by = x + cw - r - 1.5 * mm, y + ch - r - 1.5 * mm
            c.setFillColorRGB(0.1, 0.5, 0.1)
            c.circle(bx, by, r, fill=1, stroke=0)
            c.setFillColorRGB(1, 1, 1)
            c.setFont("DejaVu-Bold", 7.5)
            c.drawCentredString(bx, by - 2.6, str(maze.path.index(i) + 1))
            top_pad = max(top_pad, 5.5 * mm)
        area_h = ch - top_pad - 1.5 * mm
        draw_tex_fit(c, maze.task[i].tex, x + cw / 2, y + 1.5 * mm + area_h / 2,
                     cw - 5 * mm, area_h - 1.5 * mm, 15.0)


    # ---- подвал ----
    c.setFillColorRGB(0.35, 0.35, 0.35)
    c.setFont("DejaVu", 8)
    c.drawCentredString(pw / 2, 7 * mm, "Реши пример в клетке → найди коридор со своим ответом → "
                                        "переходи в следующую клетку → дойди до ФИНИША")


def make_pdf(topic, grade, cols, rows, variants, title=None, with_answers=False):
    title = title or default_title(grade, topic)
    mazes = [create_maze(topic, grade, cols, rows) for _ in range(variants)]
    names = [title if variants == 1 else f"{title} · Вариант {k + 1}"
             for k in range(variants)]
    buf = io.BytesIO()
    c = pdf_canvas.Canvas(buf, pagesize=A4)
    c.setTitle(title)
    for maze, name in zip(mazes, names):              # сначала листы учеников
        draw_maze_page(c, maze, name, answers=False)
        c.showPage()
    if with_answers:                                  # потом листы ответов
        for maze, name in zip(mazes, names):
            draw_maze_page(c, maze, name, answers=True)
            c.showPage()
    c.save()
    buf.seek(0)
    return buf



# ======================================================================
# 7. САЙТ
# ======================================================================
app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "maze-secret-key")

HTML_PAGE = r"""
<!DOCTYPE html><html lang="ru"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Математические лабиринты — генератор PDF</title>
<style>
:root{
  --ink:#111;--paper:#fff;--yellow:#ffd400;--yellow-soft:#fff6c9;--muted:#5f5f5f;
  --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,"Courier New",monospace;
}
*{box-sizing:border-box}
body{
  margin:0;padding:0 20px 56px;background:var(--paper);color:var(--ink);
  font-family:"Helvetica Neue",Helvetica,Arial,"Segoe UI",sans-serif;font-size:16px;line-height:1.5;
  background-image:linear-gradient(to right,rgba(17,17,17,.045) 1px,transparent 1px),
                   linear-gradient(to bottom,rgba(17,17,17,.045) 1px,transparent 1px);
  background-size:28px 28px;background-position:-1px -1px;
  -webkit-font-smoothing:antialiased;
}
::selection{background:var(--yellow);color:var(--ink)}
.strip{height:12px;margin:0 -20px 44px;background:var(--yellow);border-bottom:2px solid var(--ink)}
.wrap{max-width:760px;margin:0 auto}

/* ---------- шапка ---------- */
.head{padding-bottom:26px;border-bottom:2px solid var(--ink)}
.kicker{margin:0 0 20px;font-family:var(--mono);font-size:11px;letter-spacing:.18em;
  text-transform:uppercase;color:var(--muted)}
h1{margin:0 0 18px;font-size:clamp(34px,7.2vw,54px);line-height:1.16;letter-spacing:-.03em;font-weight:800}
.mark{background:var(--yellow);padding:0 .1em}
.lede{margin:0;max-width:54ch;color:var(--muted);font-size:16px}

/* ---------- панель формы ---------- */
.panel{position:relative;margin:36px 0 0;padding:36px 24px 24px;background:var(--paper);
  border:2px solid var(--ink);box-shadow:8px 8px 0 var(--yellow)}
.panel__tab{position:absolute;top:-14px;left:20px;padding:2px 10px 3px;background:var(--yellow);
  border:2px solid var(--ink);font-family:var(--mono);font-size:11px;font-weight:700;
  letter-spacing:.14em;text-transform:uppercase}

.grid{display:grid;gap:16px 18px}
.grid--2{grid-template-columns:1fr 1fr}
.grid--3{grid-template-columns:1fr 1fr 1fr}
.field{display:flex;flex-direction:column;gap:7px;min-width:0}
label{font-size:11px;font-weight:700;letter-spacing:.12em;text-transform:uppercase}
.opt{font-weight:400;letter-spacing:.04em;text-transform:none;color:var(--muted)}

input[type=text],select{
  width:100%;padding:12px 14px;border:2px solid var(--ink);border-radius:0;background:var(--paper);
  color:var(--ink);font-family:inherit;font-size:15px;line-height:1.3;
  transition:box-shadow .12s ease;
}
select{
  appearance:none;-webkit-appearance:none;padding-right:40px;cursor:pointer;
  background-image:url("data:image/svg+xml;charset=utf-8,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='8'%3E%3Cpath d='M1 1l5 5 5-5' fill='none' stroke='%23111' stroke-width='2'/%3E%3C/svg%3E");
  background-repeat:no-repeat;background-position:right 14px center;
}
input[type=text]::placeholder{color:#9a9a9a}
input[type=text]:focus,select:focus{outline:none;box-shadow:4px 4px 0 var(--yellow)}

.readout{display:inline-block;margin:20px 0 22px;padding:4px 10px;background:var(--yellow-soft);
  border:2px solid var(--ink);font-family:var(--mono);font-size:12px;letter-spacing:.04em}

.check{display:flex;align-items:flex-start;gap:12px;margin:24px 0 0;padding:14px 16px;
  border:2px solid var(--ink);background:var(--paper);cursor:pointer;font-size:14px;line-height:1.35;
  transition:background .12s ease}
.check:has(input:checked){background:var(--yellow-soft)}
.check input{flex:none;width:20px;height:20px;margin:0;accent-color:var(--ink);cursor:pointer}

.btn{display:block;width:100%;margin-top:24px;padding:18px 20px;border:2px solid var(--ink);
  background:var(--ink);color:var(--paper);font-family:inherit;font-size:14px;font-weight:800;
  letter-spacing:.06em;text-transform:uppercase;cursor:pointer;box-shadow:6px 6px 0 var(--yellow);
  transition:background .12s ease,color .12s ease,box-shadow .12s ease,transform .12s ease}
.btn:hover{background:var(--yellow);color:var(--ink);box-shadow:6px 6px 0 var(--ink)}
.btn:active{transform:translate(6px,6px);box-shadow:none}
.btn:focus-visible{outline:3px solid var(--yellow);outline-offset:3px}

.alert{margin:28px 0 0;padding:14px 18px;background:var(--yellow);border:2px solid var(--ink);
  border-left:10px solid var(--ink);font-size:14px;font-weight:600}

.foot{display:flex;flex-wrap:wrap;justify-content:space-between;gap:8px 18px;margin-top:36px;
  padding-top:16px;border-top:2px solid var(--ink);font-family:var(--mono);font-size:11px;
  letter-spacing:.1em;text-transform:uppercase;color:var(--muted)}

@media(max-width:640px){
  .grid--2,.grid--3{grid-template-columns:1fr}
  .panel{padding:32px 16px 18px;box-shadow:6px 6px 0 var(--yellow)}
  .foot{flex-direction:column}
}
</style></head><body>
<div class="strip"></div>
<div class="wrap">

<header class="head">
  <p class="kicker">Генератор печатных листов · 5—8 класс</p>
  <h1>Математические<br><span class="mark">лабиринты</span></h1>
  <p class="lede">Примеры на обыкновенные и десятичные дроби. Ученик решает пример в клетке,
  ищет коридор со своим ответом и идёт дальше — до финиша. На выходе PDF для печати и лист ответов.</p>
</header>

{% with msgs = get_flashed_messages() %}{% for msg in msgs %}<div class="alert">{{ msg }}</div>{% endfor %}{% endwith %}

<form class="panel" action="{{ url_for('generate') }}" method="post">
  <span class="panel__tab">Параметры</span>

  <div class="grid grid--2">
    <div class="field"><label for="topic">Тема</label>
      <select name="topic" id="topic">{% for key, name in topics.items() %}<option value="{{ key }}">{{ name|capitalize }}</option>{% endfor %}</select></div>
    <div class="field"><label for="grade">Класс</label>
      <select name="grade" id="grade">{% for g in grades %}<option value="{{ g }}">{{ g }} класс</option>{% endfor %}</select></div>
  </div>

  <p class="readout" id="bankinfo"></p>

  <div class="grid grid--3">
    <div class="field"><label for="cols">Столбцы</label>
      <select name="cols" id="cols"><option value="3" selected>3</option><option value="4">4</option></select></div>
    <div class="field"><label for="rows">Строки</label>
      <select name="rows" id="rows">{% for r in [4,5,6,7] %}<option value="{{ r }}" {{ 'selected' if r == 6 }}>{{ r }}</option>{% endfor %}</select></div>
    <div class="field"><label for="variants">Вариантов</label>
      <select name="variants" id="variants">{% for v in [1,2,3,4] %}<option value="{{ v }}">{{ v }}</option>{% endfor %}</select></div>
  </div>

  <div class="field" style="margin-top:16px"><label for="title">Заголовок <span class="opt">необязательно</span></label>
    <input id="title" type="text" name="title" maxlength="80" placeholder="Лабиринт по дробям — 5 «Б»"></div>

  <label class="check"><input type="checkbox" name="answers" checked>
    <span>Добавить лист ответов: лабиринт с закрашенным путём</span></label>

  <button class="btn" type="submit">Создать лабиринт и скачать PDF</button>
</form>

<footer class="foot">
  <span>Математические лабиринты · 2026</span>
  <span>Задачи — из банка, ответы считает программа</span>
</footer>

</div>
<script>
const counts = {{ counts|tojson }};
const gradeEl = document.getElementById('grade');
const topicEl = document.getElementById('topic');
const infoEl  = document.getElementById('bankinfo');
function upd(){
  const k = gradeEl.value + '_' + topicEl.value;
  infoEl.textContent = 'Задач в банке: ' + (counts[k] || 0);
}
gradeEl.addEventListener('change', upd);
topicEl.addEventListener('change', upd);
upd();
</script>
</body></html>
"""


@app.route("/")
def index():
    counts = {f"{g}_{t}": len(get_pool(g, t)) for g in GRADES for t in TOPICS}
    return render_template_string(HTML_PAGE, grades=GRADES, topics=TOPICS, counts=counts)


@app.route("/generate", methods=["POST"])
def generate():
    try:
        topic = request.form["topic"]
        grade = int(request.form["grade"])
        cols = int(request.form.get("cols", 3))
        rows = int(request.form.get("rows", 6))
        variants = int(request.form.get("variants", 1))
        if topic not in TOPICS or grade not in GRADES or cols not in (3, 4) \
                or not 4 <= rows <= 7 or not 1 <= variants <= 4:
            raise ValueError
    except (KeyError, ValueError):
        flash("Неверные параметры формы.")
        return redirect(url_for("index"))

    title = request.form.get("title", "").strip()[:80] or default_title(grade, topic)
    with_answers = request.form.get("answers") == "on"
    try:
        pdf = make_pdf(topic, grade, cols, rows, variants, title, with_answers)
    except ValueError as e:
        flash(str(e))
        return redirect(url_for("index"))
    return send_file(pdf, as_attachment=True, mimetype="application/pdf",
                     download_name=f"labirint_{grade}kl_{topic}.pdf")


# ======================================================================
# 8. ПРОВЕРКА БАНКА И ПРОБНЫЙ PDF
# ======================================================================
def check_bank():
    """Печатает ошибки в ответах, нераспознанные записи и сложность банков."""
    for key, items in TASK_BANK.items():
        try:
            g, topic = key.split("_")
            int(g)
            assert topic in TOPICS
        except Exception:
            print(f"\nНепонятный ключ банка: {key}")
            continue
        good, seen, problems = [], set(), []
        for item in items:
            expr, given = _split_item(item)
            if expr in seen:
                problems.append(f"  [ПОВТОР]      {expr}")
                continue
            seen.add(expr)
            try:
                node, val = parse_task(expr)
            except (ValueError, ZeroDivisionError) as e:
                problems.append(f"  [НЕ РАЗОБРАН] {expr}   ({e})")
                continue
            if given is not None:
                try:
                    given_val = parse_task(given)[1]
                except Exception:
                    given_val = None
                if given_val != val:
                    problems.append(f"  [ОШИБКА]      {expr}   в банке: {given}   правильно: {show_value(val, topic)}")
            if not answer_ok(val, topic):
                problems.append(f"  [ПРОПУЩЕН]    {expr}   ответ {show_value(val, topic)} не годится для коридора")
                continue
            good.append(complexity(node))
        avg = sum(good) / len(good) if good else 0
        print(f"\n=== {key}: записей {len(items)}, годных {len(good)}, средняя сложность {avg:.1f}")
        print("\n".join(problems) if problems else "  проблем нет")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    if len(sys.argv) > 1 and sys.argv[1] == "check":
        check_bank()
        sys.exit()

    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        g = int(sys.argv[2]) if len(sys.argv) > 2 else 5
        t = sys.argv[3] if len(sys.argv) > 3 else "fraction"
        out = make_pdf(t, g, 3, 6, 1, f"Лабиринт: {TOPICS[t]}, {g} класс", True)
        name = f"demo_{g}_{t}.pdf"
        with open(name, "wb") as f:
            f.write(out.read())
        print(f"Готово: {name}")
        sys.exit()

    port = int(os.environ.get("PORT", 5000))
    print(f"Сайт: http://127.0.0.1:{port}   (остановить: Ctrl+C)")
    app.run(host="0.0.0.0", port=port, debug=os.environ.get("FLASK_DEBUG") == "1")
