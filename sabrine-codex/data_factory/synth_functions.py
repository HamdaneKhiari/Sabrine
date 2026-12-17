"""
synth_functions.py
Génère un corpus synthétique de fonctions Python SIMPLES, sans API, par gabarits,
et un benchmark synthétique plus large que les 15 problèmes de eval/benchmarks.py.

Chaque échantillon a le format attendu par training/dataloader.py (--structured_batches) :

    def nom(a: int, b: int) -> int:
        '''Return the sum of a and b.'''        <- PROMPT (masqué dans la loss ; en vrai : triple guillemets doubles)
    <thought>
    </thought>
    <code>
        return a + b                             <- ce que le modèle doit produire
    </code>

La signature typée et la ligne d'intention sont ce que Balagha fournira dans le ticket :
pas de fuite à l'inférence.

Garanties :
  - Chaque variante de corps de chaque famille est EXÉCUTÉE et comparée à une
    implémentation de référence sur des dizaines d'entrées (validate_families()).
  - Les tests du benchmark sont calculés par la référence, avec des sorties variées
    (un `return True` ne passe pas une tâche booléenne).
  - Noms de fonctions : chaque nom appartient à une seule famille. Une partie des
    noms (dont les 15 noms de l'ancien benchmark) est RÉSERVÉE à l'évaluation.
  - Familles "holdout" : jamais vues à l'entraînement (tier "unseen_op").

Tiers du benchmark :
  seen_op   : opération vue à l'entraînement, mais avec un nom jamais vu.
  unseen_op : opération jamais vue à l'entraînement.

Usage :
    python -m data_factory.synth_functions
    python -m data_factory.synth_functions --n_train 12000 --out_dir data/synth_functions \
        --bench_out eval/bench_synth.jsonl
    python -m data_factory.synth_functions --check      # valide les familles puis s'arrête
"""

import argparse
import copy
import glob
import hashlib
import json
import math
import os
import random
import re
import signal
from collections import Counter, defaultdict

# --------------------------------------------------------------------------
# Noms réservés à l'évaluation (les 15 problèmes historiques de benchmarks.py)
# --------------------------------------------------------------------------
RESERVED_NAMES = {
    "add", "subtract", "multiply", "is_even", "is_odd", "factorial",
    "max_of_two", "min_of_two", "abs_value", "square", "reverse_string",
    "string_length", "list_sum", "count_vowels", "fibonacci",
}

I, S, L, B, W, C = "int", "str", "list[int]", "bool", "list[str]", "chr"
ANNOT = {I: "int", S: "str", L: "list[int]", B: "bool", W: "list[str]", C: "str"}

ARG_POOLS = {
    I: ["a", "b", "c", "x", "y", "z", "n", "m", "p", "q", "num", "val", "number",
        "k", "first", "second", "amount", "size"],
    S: ["s", "text", "word", "string", "msg", "line", "name", "phrase", "sentence", "txt"],
    C: ["c", "ch", "letter", "char", "target", "symbol"],
    L: ["nums", "numbers", "values", "items", "data", "arr", "xs", "seq", "lst", "scores"],
    B: ["a", "b", "p", "q", "x", "y", "flag", "ok"],
    W: ["words", "names", "tokens", "labels", "terms", "parts"],
}

WORDS = ["", "a", "hello", "level", "Python", "banana", "racecar", "Hello World",
         "  spaced out  ", "abc", "AbC", "data", "noon", "test string", "rotor",
         "12345", "x", "Madam", "code", "SOS", "mississippi", "the quick fox"]
WORD_ITEMS = ["cat", "dog", "bird", "fish", "a", "hello", "ox", "tiger", "ant"]
CHARS = list("aeiotl xz")


# --------------------------------------------------------------------------
# Entrées aléatoires
# --------------------------------------------------------------------------
def gen_value(t, rng):
    if t == I:
        return rng.choice([0, 1, -1, 2]) if rng.random() < 0.35 else rng.randint(-20, 30)
    if t == S:
        return rng.choice(WORDS)
    if t == C:
        return rng.choice(CHARS)
    if t == L:
        return [rng.randint(-9, 9) for _ in range(rng.randint(0, 6))]
    if t == B:
        return rng.choice([True, False])
    if t == W:
        return [rng.choice(WORD_ITEMS) for _ in range(rng.randint(0, 4))]
    raise ValueError(t)


def gen_inputs(fam, rng):
    if fam["inputs"] is not None:
        return fam["inputs"](rng)
    return tuple(gen_value(t, rng) for t in fam["params"])


def _ints(lo, hi, n=1):
    return lambda r: tuple(r.randint(lo, hi) for _ in range(n))


def _list_and_member(r):
    xs = [r.randint(-9, 9) for _ in range(r.randint(0, 6))]
    v = r.choice(xs) if xs and r.random() < 0.6 else r.randint(-9, 9)
    return (xs, v)


def _three_ordered(r):
    lo = r.randint(-10, 5)
    hi = lo + r.randint(0, 15)
    return (r.randint(-20, 25), lo, hi)


def _leap_years(r):
    return (r.choice([1900, 2000, 2024, 2023, 2100, 1600, 1996, 2019, r.randint(1, 2100)]),)


# --------------------------------------------------------------------------
# Familles. Placeholders : @0 @1 @2 = arguments, @F = nom de la fonction.
# Les corps sont écrits SANS indentation de base (le rendu ajoute 4 espaces).
# --------------------------------------------------------------------------
FAMILIES = []


def fam(fid, params, ret, names, intents, bodies, ref, inputs=None, argsets=None, holdout=False):
    FAMILIES.append(dict(id=fid, params=tuple(params), ret=ret, names=list(names), intents=list(intents),
                         bodies=list(bodies), ref=ref, inputs=inputs, argsets=argsets, holdout=holdout))


# ---- Arithmétique à deux entiers ------------------------------------------
fam("add", (I, I), I,
    ["add", "add_numbers", "sum_two", "plus", "add_two", "total_of_two", "add_values", "sum_pair"],
    ["Return the sum of @0 and @1.", "Add @0 and @1 together.", "Compute @0 plus @1."],
    ["return @0 + @1", "return @1 + @0", "total = @0 + @1\nreturn total"],
    lambda a, b: a + b)
fam("subtract", (I, I), I,
    ["subtract", "sub", "minus", "subtract_numbers", "difference", "subtract_two", "take_away", "diff_of"],
    ["Return @0 minus @1.", "Subtract @1 from @0.", "Compute the difference @0 - @1."],
    ["return @0 - @1", "result = @0 - @1\nreturn result"],
    lambda a, b: a - b)
fam("multiply", (I, I), I,
    ["multiply", "mul", "times", "product_of_two", "multiply_numbers", "multiply_two", "mult", "scale_by"],
    ["Return the product of @0 and @1.", "Multiply @0 by @1.", "Compute @0 times @1."],
    ["return @0 * @1", "return @1 * @0", "result = @0 * @1\nreturn result"],
    lambda a, b: a * b)
fam("max_of_two", (I, I), I,
    ["max_of_two", "larger_of", "greater_of", "maximum", "max_two", "pick_max", "bigger", "larger_number"],
    ["Return the larger of @0 and @1.", "Return the greater of the two numbers @0 and @1."],
    ["if @0 > @1:\n    return @0\nreturn @1", "if @0 >= @1:\n    return @0\nelse:\n    return @1", "return max(@0, @1)"],
    lambda a, b: max(a, b))
fam("min_of_two", (I, I), I,
    ["min_of_two", "smaller_of", "lesser_of", "minimum", "min_two", "pick_min", "smaller", "smaller_number"],
    ["Return the smaller of @0 and @1.", "Return the lesser of the two numbers @0 and @1."],
    ["if @0 < @1:\n    return @0\nreturn @1", "if @0 <= @1:\n    return @0\nelse:\n    return @1", "return min(@0, @1)"],
    lambda a, b: min(a, b))
fam("abs_difference", (I, I), I,
    ["abs_difference", "distance", "gap_between", "absolute_difference", "abs_gap", "spread_of_two"],
    ["Return the absolute difference between @0 and @1.", "Return how far apart @0 and @1 are."],
    ["return abs(@0 - @1)", "if @0 > @1:\n    return @0 - @1\nreturn @1 - @0"],
    lambda a, b: abs(a - b))
fam("sum_of_squares", (I, I), I,
    ["sum_of_squares", "squares_sum", "square_sum", "add_squares", "sum_squares_two"],
    ["Return the sum of the squares of @0 and @1.", "Square @0 and @1, then add the results."],
    ["return @0 * @0 + @1 * @1", "return @0 ** 2 + @1 ** 2"],
    lambda a, b: a * a + b * b, holdout=True)
fam("floor_average", (I, I), I,
    ["floor_average", "average_floor", "mean_of_two_floor", "midpoint_floor", "average_rounded_down"],
    ["Return the average of @0 and @1, rounded down.", "Return the integer average of @0 and @1."],
    ["return (@0 + @1) // 2"],
    lambda a, b: (a + b) // 2)
fam("remainder", (I, I), I,
    ["remainder", "modulo", "mod_of", "rest_of_division", "remainder_of", "leftover"],
    ["Return the remainder of @0 divided by @1.", "Return @0 modulo @1."],
    ["return @0 % @1"],
    lambda a, b: a % b)
fam("floor_divide", (I, I), I,
    ["floor_divide", "integer_division", "int_div", "div_floor", "whole_division", "divide_down"],
    ["Return @0 divided by @1, rounded down to a whole number.", "Return the integer quotient of @0 and @1."],
    ["return @0 // @1"],
    lambda a, b: a // b)
fam("power", (I, I), I,
    ["power", "raise_to", "pow_int", "exponent_of", "to_the_power", "power_of"],
    ["Return @0 raised to the power @1.", "Compute @0 to the power of @1."],
    ["return @0 ** @1", "result = 1\nfor i in range(@1):\n    result *= @0\nreturn result"],
    lambda a, b: a ** b, inputs=lambda r: (r.randint(-4, 6), r.randint(0, 4)))
fam("is_divisible", (I, I), B,
    ["is_divisible", "divides", "is_multiple_of", "divisible_by", "check_divisible", "can_divide"],
    ["Return True if @0 is divisible by @1.", "Return True when @1 divides @0 exactly."],
    ["return @0 % @1 == 0", "if @0 % @1 == 0:\n    return True\nreturn False"],
    lambda a, b: a % b == 0)
fam("gcd", (I, I), I,
    ["gcd", "greatest_common_divisor", "gcd_of", "common_divisor", "highest_common_factor", "hcf"],
    ["Return the greatest common divisor of @0 and @1.", "Return the largest number that divides both @0 and @1."],
    ["while @1 != 0:\n    @0, @1 = @1, @0 % @1\nreturn @0",
     "best = 1\nfor i in range(1, min(@0, @1) + 1):\n    if @0 % i == 0 and @1 % i == 0:\n        best = i\nreturn best"],
    lambda a, b: math.gcd(a, b), inputs=_ints(1, 60, 2))

# ---- Un entier -------------------------------------------------------------
fam("abs_value", (I,), I,
    ["abs_value", "absolute", "magnitude", "my_abs", "absolute_value", "non_negative", "drop_sign"],
    ["Return the absolute value of @0.", "Return @0 without its sign."],
    ["if @0 < 0:\n    return -@0\nreturn @0", "return abs(@0)", "return @0 if @0 >= 0 else -@0"],
    lambda n: abs(n))
fam("square", (I,), I,
    ["square", "squared", "sq", "square_of", "square_number", "make_square"],
    ["Return @0 squared.", "Return @0 multiplied by itself."],
    ["return @0 * @0", "return @0 ** 2"],
    lambda n: n * n)
fam("cube", (I,), I,
    ["cube", "cubed", "cube_of", "cube_number", "make_cube"],
    ["Return @0 cubed.", "Return @0 multiplied by itself three times."],
    ["return @0 * @0 * @0", "return @0 ** 3"],
    lambda n: n ** 3)
fam("double", (I,), I,
    ["double", "twice", "times_two", "double_value", "make_double"],
    ["Return twice @0.", "Return @0 multiplied by two."],
    ["return @0 * 2", "return @0 + @0"],
    lambda n: n * 2)
fam("triple", (I,), I,
    ["triple", "thrice", "times_three", "triple_value", "make_triple"],
    ["Return three times @0.", "Return @0 multiplied by three."],
    ["return @0 * 3", "return @0 + @0 + @0"],
    lambda n: n * 3)
fam("negate", (I,), I,
    ["negate", "negative_of", "flip_sign", "opposite", "invert_sign"],
    ["Return the negation of @0.", "Return @0 with its sign flipped."],
    ["return -@0", "return 0 - @0"],
    lambda n: -n)
fam("increment", (I,), I,
    ["increment", "add_one", "plus_one", "successor", "next_number"],
    ["Return @0 plus one.", "Return the number after @0."],
    ["return @0 + 1", "return 1 + @0"],
    lambda n: n + 1)
fam("decrement", (I,), I,
    ["decrement", "minus_one", "predecessor", "sub_one", "previous_number"],
    ["Return @0 minus one.", "Return the number before @0."],
    ["return @0 - 1"],
    lambda n: n - 1)
fam("is_even", (I,), B,
    ["is_even", "even", "check_even", "is_divisible_by_two", "even_number", "has_even_value"],
    ["Return True if @0 is even, otherwise False.", "Check whether @0 is an even number."],
    ["return @0 % 2 == 0", "if @0 % 2 == 0:\n    return True\nreturn False"],
    lambda n: n % 2 == 0)
fam("is_odd", (I,), B,
    ["is_odd", "odd", "check_odd", "odd_number", "has_odd_value"],
    ["Return True if @0 is odd, otherwise False.", "Check whether @0 is an odd number."],
    ["return @0 % 2 == 1", "if @0 % 2 == 1:\n    return True\nreturn False"],
    lambda n: n % 2 == 1)
fam("is_positive", (I,), B,
    ["is_positive", "positive", "check_positive", "above_zero", "is_greater_than_zero"],
    ["Return True if @0 is greater than zero.", "Check whether @0 is positive."],
    ["return @0 > 0", "if @0 > 0:\n    return True\nreturn False"],
    lambda n: n > 0)
fam("is_negative", (I,), B,
    ["is_negative", "negative", "check_negative", "below_zero", "is_less_than_zero"],
    ["Return True if @0 is less than zero.", "Check whether @0 is negative."],
    ["return @0 < 0", "if @0 < 0:\n    return True\nreturn False"],
    lambda n: n < 0)
fam("is_zero", (I,), B,
    ["is_zero", "zero_check", "equals_zero", "is_null_value", "check_zero"],
    ["Return True if @0 is zero.", "Check whether @0 equals zero."],
    ["return @0 == 0"],
    lambda n: n == 0)
fam("sign", (I,), I,
    ["sign", "signum", "sign_of", "number_sign", "sign_value"],
    ["Return 1 if @0 is positive, -1 if it is negative, and 0 if it is zero."],
    ["if @0 > 0:\n    return 1\nif @0 < 0:\n    return -1\nreturn 0"],
    lambda n: (n > 0) - (n < 0))
fam("minutes_to_seconds", (I,), I,
    ["minutes_to_seconds", "to_seconds", "seconds_in_minutes", "convert_minutes_to_seconds"],
    ["Convert @0 minutes to seconds."], ["return @0 * 60"], lambda m: m * 60)
fam("hours_to_minutes", (I,), I,
    ["hours_to_minutes", "to_minutes", "minutes_in_hours", "convert_hours_to_minutes"],
    ["Convert @0 hours to minutes."], ["return @0 * 60"], lambda h: h * 60)
fam("days_to_hours", (I,), I,
    ["days_to_hours", "to_hours", "hours_in_days", "convert_days_to_hours"],
    ["Convert @0 days to hours."], ["return @0 * 24"], lambda d: d * 24)
fam("kilograms_to_grams", (I,), I,
    ["kilograms_to_grams", "to_grams", "grams_in_kilograms", "convert_kg_to_grams"],
    ["Convert @0 kilograms to grams."], ["return @0 * 1000"], lambda k: k * 1000)
fam("meters_to_centimeters", (I,), I,
    ["meters_to_centimeters", "to_centimeters", "centimeters_in_meters", "convert_meters_to_cm"],
    ["Convert @0 meters to centimeters."], ["return @0 * 100"], lambda m: m * 100)
fam("is_adult", (I,), B,
    ["is_adult", "can_vote", "is_of_age", "old_enough", "adult_check"],
    ["Return True if the age @0 is 18 or more.", "Check whether a person aged @0 is an adult."],
    ["return @0 >= 18", "if @0 >= 18:\n    return True\nreturn False"],
    lambda a: a >= 18, inputs=_ints(0, 60))
fam("pass_or_fail", (I,), S,
    ["pass_or_fail", "exam_result", "grade_status", "result_label", "score_status"],
    ["Return 'pass' if @0 is at least 50, otherwise 'fail'."],
    ["if @0 >= 50:\n    return 'pass'\nreturn 'fail'", "return 'pass' if @0 >= 50 else 'fail'"],
    lambda s: "pass" if s >= 50 else "fail", inputs=_ints(0, 100))
fam("parity_label", (I,), S,
    ["parity_label", "even_or_odd", "parity", "describe_parity", "number_parity"],
    ["Return 'even' if @0 is even, otherwise 'odd'."],
    ["if @0 % 2 == 0:\n    return 'even'\nreturn 'odd'", "return 'even' if @0 % 2 == 0 else 'odd'"],
    lambda n: "even" if n % 2 == 0 else "odd")

# ---- Trois entiers ----------------------------------------------------------
fam("clamp", (I, I, I), I,
    ["clamp", "clamp_value", "limit_to_range", "bound_value", "keep_within"],
    ["Return @0 limited to the range from @1 to @2.", "Return @1 if @0 is below it, @2 if @0 is above it, else @0."],
    ["if @0 < @1:\n    return @1\nif @0 > @2:\n    return @2\nreturn @0", "return max(@1, min(@0, @2))"],
    lambda v, lo, hi: max(lo, min(v, hi)), inputs=_three_ordered,
    argsets=[("value", "low", "high"), ("x", "lo", "hi"), ("n", "minimum", "maximum"), ("num", "floor", "ceiling")])
fam("in_range", (I, I, I), B,
    ["in_range", "is_between", "within_range", "inside_bounds", "is_within"],
    ["Return True if @0 is between @1 and @2 inclusive.", "Check whether @0 lies from @1 up to @2."],
    ["return @1 <= @0 <= @2", "if @0 < @1 or @0 > @2:\n    return False\nreturn True"],
    lambda v, lo, hi: lo <= v <= hi, inputs=_three_ordered,
    argsets=[("value", "low", "high"), ("x", "lo", "hi"), ("n", "minimum", "maximum"), ("num", "start", "stop")])
fam("max_of_three", (I, I, I), I,
    ["max_of_three", "largest_of_three", "biggest_of_three", "maximum_of_three", "top_of_three"],
    ["Return the largest of @0, @1 and @2."],
    ["return max(@0, @1, @2)", "best = @0\nif @1 > best:\n    best = @1\nif @2 > best:\n    best = @2\nreturn best"],
    lambda a, b, c: max(a, b, c))
fam("min_of_three", (I, I, I), I,
    ["min_of_three", "smallest_of_three", "lowest_of_three", "minimum_of_three", "bottom_of_three"],
    ["Return the smallest of @0, @1 and @2."],
    ["return min(@0, @1, @2)", "best = @0\nif @1 < best:\n    best = @1\nif @2 < best:\n    best = @2\nreturn best"],
    lambda a, b, c: min(a, b, c))

# ---- Boucles numériques -----------------------------------------------------
fam("factorial", (I,), I,
    ["factorial", "fact", "compute_factorial", "factorial_of", "n_factorial", "factorial_number"],
    ["Return the factorial of @0 (the product of all integers from 1 to @0; the factorial of 0 is 1).",
     "Compute @0 factorial."],
    ["result = 1\nfor i in range(2, @0 + 1):\n    result *= i\nreturn result",
     "if @0 <= 1:\n    return 1\nreturn @0 * @F(@0 - 1)",
     "result = 1\nwhile @0 > 1:\n    result *= @0\n    @0 -= 1\nreturn result"],
    lambda n: math.factorial(n), inputs=_ints(0, 8))
fam("fibonacci", (I,), I,
    ["fibonacci", "fib", "nth_fibonacci", "fibonacci_number", "fib_number", "fibonacci_of"],
    ["Return the @0-th Fibonacci number, where the sequence starts 0, 1, 1, 2, 3.",
     "Compute Fibonacci(@0) with Fibonacci(0) = 0 and Fibonacci(1) = 1."],
    ["prev, curr = 0, 1\nfor _ in range(@0):\n    prev, curr = curr, prev + curr\nreturn prev",
     "if @0 < 2:\n    return @0\nreturn @F(@0 - 1) + @F(@0 - 2)"],
    lambda n: [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144][n], inputs=_ints(0, 12))
fam("sum_to_n", (I,), I,
    ["sum_to_n", "sum_up_to", "triangular_number", "sum_of_first", "add_up_to"],
    ["Return the sum of the integers from 1 to @0.", "Add all integers from 1 up to @0."],
    ["return @0 * (@0 + 1) // 2", "total = 0\nfor i in range(1, @0 + 1):\n    total += i\nreturn total"],
    lambda n: n * (n + 1) // 2, inputs=_ints(0, 40))
fam("is_prime", (I,), B,
    ["is_prime", "prime_check", "check_prime", "is_prime_number", "prime"],
    ["Return True if @0 is a prime number, otherwise False.", "Check whether @0 is prime."],
    ["if @0 < 2:\n    return False\nfor i in range(2, @0):\n    if @0 % i == 0:\n        return False\nreturn True",
     "if @0 < 2:\n    return False\nfor i in range(2, int(@0 ** 0.5) + 1):\n    if @0 % i == 0:\n        return False\nreturn True"],
    lambda n: n > 1 and all(n % i for i in range(2, int(n ** 0.5) + 1)), inputs=_ints(0, 60))
fam("digit_sum", (I,), I,
    ["digit_sum", "sum_of_digits", "add_digits", "digits_total", "sum_digits"],
    ["Return the sum of the digits of the non-negative number @0.", "Add up all the digits of @0."],
    ["total = 0\nfor ch in str(@0):\n    total += int(ch)\nreturn total",
     "total = 0\nwhile @0 > 0:\n    total += @0 % 10\n    @0 //= 10\nreturn total"],
    lambda n: sum(int(c) for c in str(n)), inputs=lambda r: (r.choice([0, 7, 10, 99, r.randint(0, 9999)]),))
fam("count_digits", (I,), I,
    ["count_digits", "number_of_digits", "digit_count", "how_many_digits", "digits_in"],
    ["Return how many digits the non-negative number @0 has.", "Count the digits of @0."],
    ["return len(str(@0))"],
    lambda n: len(str(n)), inputs=lambda r: (r.choice([0, 7, 10, 99, r.randint(0, 99999)]),))
fam("reverse_number", (I,), I,
    ["reverse_number", "reverse_digits", "flip_digits", "digits_reversed", "mirror_number"],
    ["Return the digits of the non-negative number @0 in reverse order, as a number."],
    ["return int(str(@0)[::-1])", "rev = 0\nwhile @0 > 0:\n    rev = rev * 10 + @0 % 10\n    @0 //= 10\nreturn rev"],
    lambda n: int(str(n)[::-1]), inputs=lambda r: (r.choice([0, 5, 10, 120, r.randint(0, 99999)]),))
fam("count_evens_up_to", (I,), I,
    ["count_evens_up_to", "evens_up_to", "how_many_evens", "number_of_evens_to", "even_count_to"],
    ["Return how many even numbers there are from 1 to @0."],
    ["return @0 // 2", "count = 0\nfor i in range(1, @0 + 1):\n    if i % 2 == 0:\n        count += 1\nreturn count"],
    lambda n: n // 2, inputs=_ints(0, 40))
fam("is_power_of_two", (I,), B,
    ["is_power_of_two", "power_of_two_check", "check_power_of_two", "is_pow2"],
    ["Return True if @0 is a power of two (1, 2, 4, 8, ...)."],
    ["return @0 > 0 and @0 & (@0 - 1) == 0",
     "if @0 < 1:\n    return False\nwhile @0 % 2 == 0:\n    @0 //= 2\nreturn @0 == 1"],
    lambda n: n > 0 and n & (n - 1) == 0, inputs=_ints(0, 70), holdout=True)
fam("collatz_steps", (I,), I,
    ["collatz_steps", "steps_to_one", "collatz_length", "count_collatz"],
    ["Return how many Collatz steps (halve if even, else triple and add one) bring @0 down to 1."],
    ["steps = 0\nwhile @0 != 1:\n    if @0 % 2 == 0:\n        @0 //= 2\n    else:\n        @0 = 3 * @0 + 1\n    steps += 1\nreturn steps"],
    lambda n: _collatz(n), inputs=_ints(1, 40), holdout=True)


def _collatz(n):
    steps = 0
    while n != 1:
        n = n // 2 if n % 2 == 0 else 3 * n + 1
        steps += 1
    return steps


fam("fizzbuzz", (I,), S,
    ["fizzbuzz", "fizz_buzz", "fizzbuzz_word", "fizz_or_buzz"],
    ["Return 'FizzBuzz' if @0 is divisible by 3 and 5, 'Fizz' if by 3, 'Buzz' if by 5, otherwise @0 as a string."],
    ["if @0 % 15 == 0:\n    return 'FizzBuzz'\nif @0 % 3 == 0:\n    return 'Fizz'\nif @0 % 5 == 0:\n    return 'Buzz'\nreturn str(@0)"],
    lambda n: "FizzBuzz" if n % 15 == 0 else "Fizz" if n % 3 == 0 else "Buzz" if n % 5 == 0 else str(n),
    inputs=_ints(1, 45), holdout=True)
fam("is_leap_year", (I,), B,
    ["is_leap_year", "leap_year", "check_leap_year", "is_leap"],
    ["Return True if the year @0 is a leap year."],
    ["return @0 % 4 == 0 and (@0 % 100 != 0 or @0 % 400 == 0)"],
    lambda y: y % 4 == 0 and (y % 100 != 0 or y % 400 == 0), inputs=_leap_years, holdout=True)
fam("ticket_price", (I,), I,
    ["ticket_price", "price_for_age", "entry_fee", "admission_cost"],
    ["Return 0 if the age @0 is under 5, 5 if it is under 18, and 10 otherwise."],
    ["if @0 < 5:\n    return 0\nif @0 < 18:\n    return 5\nreturn 10"],
    lambda a: 0 if a < 5 else 5 if a < 18 else 10, inputs=_ints(0, 70), holdout=True)
fam("sign_label", (I,), S,
    ["sign_label", "describe_sign", "sign_word", "number_kind"],
    ["Return 'positive', 'negative' or 'zero' depending on the sign of @0."],
    ["if @0 > 0:\n    return 'positive'\nif @0 < 0:\n    return 'negative'\nreturn 'zero'"],
    lambda n: "positive" if n > 0 else "negative" if n < 0 else "zero", holdout=True)

# ---- Chaînes ----------------------------------------------------------------
fam("string_length", (S,), I,
    ["string_length", "length_of", "count_chars", "text_length", "str_len", "number_of_characters"],
    ["Return the number of characters in @0.", "Count how many characters @0 has."],
    ["return len(@0)", "count = 0\nfor ch in @0:\n    count += 1\nreturn count"],
    lambda s: len(s))
fam("reverse_string", (S,), S,
    ["reverse_string", "reverse_text", "flip_string", "backwards", "reversed_string", "string_reversed"],
    ["Return @0 reversed.", "Return the characters of @0 in reverse order."],
    ["return @0[::-1]", "out = ''\nfor ch in @0:\n    out = ch + out\nreturn out"],
    lambda s: s[::-1])
fam("to_upper", (S,), S,
    ["to_upper", "uppercase", "shout", "make_upper", "all_caps"],
    ["Return @0 in uppercase.", "Convert @0 to capital letters."],
    ["return @0.upper()"], lambda s: s.upper())
fam("to_lower", (S,), S,
    ["to_lower", "lowercase", "whisper", "make_lower", "all_small"],
    ["Return @0 in lowercase.", "Convert @0 to small letters."],
    ["return @0.lower()"], lambda s: s.lower())
fam("capitalize_first", (S,), S,
    ["capitalize_first", "capitalize_text", "title_start", "first_letter_upper", "capitalized"],
    ["Return @0 with the first letter in uppercase and the rest in lowercase."],
    ["return @0.capitalize()"], lambda s: s.capitalize())
fam("is_palindrome", (S,), B,
    ["is_palindrome", "palindrome_check", "reads_same_backwards", "check_palindrome", "is_mirror_text"],
    ["Return True if @0 reads the same forwards and backwards.", "Check whether @0 is a palindrome."],
    ["return @0 == @0[::-1]", "reversed_text = @0[::-1]\nreturn @0 == reversed_text"],
    lambda s: s == s[::-1])
fam("count_vowels", (S,), I,
    ["count_vowels", "number_of_vowels", "vowel_count", "how_many_vowels", "vowels_in"],
    ["Return the number of vowels (a, e, i, o, u) in @0.", "Count the vowels in @0, ignoring case."],
    ["return sum(1 for ch in @0.lower() if ch in 'aeiou')",
     "count = 0\nfor ch in @0.lower():\n    if ch in 'aeiou':\n        count += 1\nreturn count"],
    lambda s: sum(1 for c in s.lower() if c in "aeiou"))
fam("first_char", (S,), S,
    ["first_char", "first_letter", "initial_of", "head_char", "starting_character"],
    ["Return the first character of @0."], ["return @0[0]"], lambda s: s[0])
fam("last_char", (S,), S,
    ["last_char", "last_letter", "final_char", "tail_char", "ending_character"],
    ["Return the last character of @0."], ["return @0[-1]"], lambda s: s[-1])
fam("repeat_string", (S, I), S,
    ["repeat_string", "repeat_text", "string_times", "repeat_word", "duplicate_string"],
    ["Return @0 repeated @1 times."], ["return @0 * @1"], lambda s, n: s * n,
    inputs=lambda r: (r.choice(WORDS), r.randint(0, 4)))
fam("concat_strings", (S, S), S,
    ["concat_strings", "join_two", "glue", "combine_text", "append_text"],
    ["Return @0 followed by @1."], ["return @0 + @1", "return ''.join([@0, @1])"], lambda a, b: a + b)
fam("starts_with", (S, S), B,
    ["starts_with", "begins_with", "has_prefix", "check_prefix", "startswith_text"],
    ["Return True if @0 starts with @1."], ["return @0.startswith(@1)"], lambda s, p: s.startswith(p),
    inputs=lambda r: (r.choice(WORDS), r.choice(["", "a", "he", "ab", "Py", "x", "le"])))
fam("ends_with", (S, S), B,
    ["ends_with", "finishes_with", "has_suffix", "check_suffix", "endswith_text"],
    ["Return True if @0 ends with @1."], ["return @0.endswith(@1)"], lambda s, p: s.endswith(p),
    inputs=lambda r: (r.choice(WORDS), r.choice(["", "a", "lo", "ab", "on", "x", "el"])))
fam("contains_substring", (S, S), B,
    ["contains_substring", "has_substring", "text_contains", "includes_text", "find_in_text"],
    ["Return True if @1 appears inside @0."], ["return @1 in @0", "return @0.find(@1) != -1"],
    lambda s, p: p in s,
    inputs=lambda r: (r.choice(WORDS), r.choice(["", "a", "ell", "ab", "on", "x", "ss"])))
fam("count_char", (S, C), I,
    ["count_char", "char_count", "occurrences_of", "count_letter", "times_char_appears"],
    ["Return how many times the character @1 appears in @0."],
    ["return @0.count(@1)", "count = 0\nfor ch in @0:\n    if ch == @1:\n        count += 1\nreturn count"],
    lambda s, c: s.count(c))
fam("is_empty_string", (S,), B,
    ["is_empty_string", "is_blank_text", "no_characters", "empty_check", "has_no_text"],
    ["Return True if @0 has no characters."], ["return len(@0) == 0", "return @0 == ''"], lambda s: s == "")
fam("remove_spaces", (S,), S,
    ["remove_spaces", "strip_spaces", "drop_spaces", "no_spaces", "delete_spaces"],
    ["Return @0 with all spaces removed."],
    ["return @0.replace(' ', '')", "return ''.join(ch for ch in @0 if ch != ' ')"],
    lambda s: s.replace(" ", ""))
fam("word_count", (S,), I,
    ["word_count", "count_words", "number_of_words", "how_many_words", "words_in"],
    ["Return the number of words in @0, separated by spaces."], ["return len(@0.split())"],
    lambda s: len(s.split()))
fam("strip_text", (S,), S,
    ["strip_text", "trim", "trim_text", "remove_padding", "clean_edges"],
    ["Return @0 without leading and trailing spaces."], ["return @0.strip()"], lambda s: s.strip())
fam("count_uppercase", (S,), I,
    ["count_uppercase", "uppercase_count", "number_of_capitals", "how_many_capitals", "capitals_in"],
    ["Return the number of uppercase letters in @0."],
    ["return sum(1 for ch in @0 if ch.isupper())",
     "count = 0\nfor ch in @0:\n    if ch.isupper():\n        count += 1\nreturn count"],
    lambda s: sum(1 for c in s if c.isupper()))
fam("is_digit_string", (S,), B,
    ["is_digit_string", "only_digits", "is_numeric_text", "all_digits", "digits_only"],
    ["Return True if @0 is not empty and contains only digits."], ["return @0.isdigit()"], lambda s: s.isdigit())
fam("first_word", (S,), S,
    ["first_word", "head_word", "opening_word", "leading_word", "get_first_word"],
    ["Return the first word in @0, or an empty string if there are none."],
    ["pieces = @0.split()\nif not pieces:\n    return ''\nreturn pieces[0]"],
    lambda s: (s.split() or [""])[0])
fam("swap_case", (S,), S,
    ["swap_case", "invert_case", "flip_case", "toggle_case"],
    ["Return @0 with uppercase letters turned to lowercase and lowercase letters to uppercase."],
    ["return @0.swapcase()"], lambda s: s.swapcase(), holdout=True)
fam("join_words", (W,), S,
    ["join_words", "words_to_sentence", "sentence_from", "combine_words", "merge_words"],
    ["Return the words in @0 joined by a single space."], ["return ' '.join(@0)"], lambda w: " ".join(w))
fam("longest_word", (W,), S,
    ["longest_word", "longest_of", "biggest_word", "word_with_most_letters", "find_longest"],
    ["Return the longest word in @0, the first one if there is a tie, or '' if the list is empty."],
    ["return max(@0, key=len, default='')",
     "best = ''\nfor word in @0:\n    if len(word) > len(best):\n        best = word\nreturn best"],
    lambda w: max(w, key=len, default=""))
fam("lengths_of_words", (W,), L,
    ["lengths_of_words", "word_lengths", "length_of_each", "measure_words", "lengths_list"],
    ["Return a list with the length of each word in @0."], ["return [len(word) for word in @0]"],
    lambda w: [len(x) for x in w])

# ---- Listes d'entiers -------------------------------------------------------
fam("list_sum", (L,), I,
    ["list_sum", "sum_list", "total_of_list", "sum_numbers", "add_all", "sum_items"],
    ["Return the sum of the numbers in @0.", "Add up all the numbers in @0."],
    ["return sum(@0)", "total = 0\nfor item in @0:\n    total += item\nreturn total"],
    lambda l: sum(l))
fam("list_product", (L,), I,
    ["list_product", "product_of_list", "multiply_all", "product_numbers", "times_all"],
    ["Return the product of the numbers in @0; the product of an empty list is 1."],
    ["result = 1\nfor item in @0:\n    result *= item\nreturn result"],
    lambda l: math.prod(l))
fam("list_max", (L,), I,
    ["list_max", "largest_in", "max_of_list", "biggest_item", "highest_value"],
    ["Return the largest number in the non-empty list @0."],
    ["return max(@0)", "best = @0[0]\nfor item in @0:\n    if item > best:\n        best = item\nreturn best"],
    lambda l: max(l))
fam("list_min", (L,), I,
    ["list_min", "smallest_in", "min_of_list", "lowest_item", "least_value"],
    ["Return the smallest number in the non-empty list @0."],
    ["return min(@0)", "best = @0[0]\nfor item in @0:\n    if item < best:\n        best = item\nreturn best"],
    lambda l: min(l))
fam("list_length", (L,), I,
    ["list_length", "count_items", "size_of_list", "number_of_items", "items_in"],
    ["Return how many items are in @0."], ["return len(@0)"], lambda l: len(l))
fam("first_item", (L,), I,
    ["first_item", "head_of_list", "first_element", "list_head", "get_first"],
    ["Return the first item of the non-empty list @0."], ["return @0[0]"], lambda l: l[0])
fam("last_item", (L,), I,
    ["last_item", "tail_of_list", "last_element", "list_tail", "get_last"],
    ["Return the last item of the non-empty list @0."], ["return @0[-1]"], lambda l: l[-1])
fam("reverse_list", (L,), L,
    ["reverse_list", "list_reversed", "flip_list", "backwards_list", "reversed_items"],
    ["Return a new list with the items of @0 in reverse order."],
    ["return @0[::-1]", "return list(reversed(@0))"], lambda l: l[::-1])
fam("sort_list", (L,), L,
    ["sort_list", "sorted_ascending", "order_numbers", "ascending", "sort_numbers"],
    ["Return a new list with the items of @0 sorted in ascending order."],
    ["return sorted(@0)"], lambda l: sorted(l))
fam("sort_descending", (L,), L,
    ["sort_descending", "sorted_descending", "descending", "order_high_to_low", "sort_high_first"],
    ["Return a new list with the items of @0 sorted from largest to smallest."],
    ["return sorted(@0, reverse=True)"], lambda l: sorted(l, reverse=True))
fam("count_positive", (L,), I,
    ["count_positive", "positive_count", "how_many_positive", "number_of_positives", "positives_in"],
    ["Return how many numbers in @0 are greater than zero."],
    ["return sum(1 for item in @0 if item > 0)",
     "count = 0\nfor item in @0:\n    if item > 0:\n        count += 1\nreturn count"],
    lambda l: sum(1 for x in l if x > 0))
fam("count_even_items", (L,), I,
    ["count_even_items", "even_items_count", "how_many_evens_in", "number_of_even_items", "evens_in"],
    ["Return how many numbers in @0 are even."],
    ["return sum(1 for item in @0 if item % 2 == 0)",
     "count = 0\nfor item in @0:\n    if item % 2 == 0:\n        count += 1\nreturn count"],
    lambda l: sum(1 for x in l if x % 2 == 0))
fam("filter_even", (L,), L,
    ["filter_even", "keep_evens", "only_even", "even_items", "select_even"],
    ["Return a list with only the even numbers from @0."],
    ["return [item for item in @0 if item % 2 == 0]"], lambda l: [x for x in l if x % 2 == 0])
fam("filter_positive", (L,), L,
    ["filter_positive", "keep_positives", "only_positive", "positive_items", "select_positive"],
    ["Return a list with only the numbers from @0 that are greater than zero."],
    ["return [item for item in @0 if item > 0]"], lambda l: [x for x in l if x > 0])
fam("double_items", (L,), L,
    ["double_items", "double_each", "twice_each", "multiply_by_two", "doubled_list"],
    ["Return a list where every number in @0 is doubled."],
    ["return [item * 2 for item in @0]"], lambda l: [x * 2 for x in l])
fam("square_items", (L,), L,
    ["square_items", "square_each", "squares_of", "squared_list", "power_two_each"],
    ["Return a list with the square of every number in @0."],
    ["return [item * item for item in @0]"], lambda l: [x * x for x in l])
fam("contains_item", (L, I), B,
    ["contains_item", "has_item", "list_contains", "includes_number", "is_present"],
    ["Return True if @1 is in @0."], ["return @1 in @0"], lambda l, v: v in l, inputs=_list_and_member)
fam("count_item", (L, I), I,
    ["count_item", "occurrences_in_list", "how_many_times", "times_present", "frequency_of"],
    ["Return how many times @1 appears in @0."], ["return @0.count(@1)"], lambda l, v: l.count(v),
    inputs=_list_and_member)
fam("index_of", (L, I), I,
    ["index_of", "find_index", "position_of", "locate_item", "where_is"],
    ["Return the index of the first @1 in @0, or -1 if it is missing."],
    ["if @1 in @0:\n    return @0.index(@1)\nreturn -1",
     "for i in range(len(@0)):\n    if @0[i] == @1:\n        return i\nreturn -1"],
    lambda l, v: l.index(v) if v in l else -1, inputs=_list_and_member)
fam("unique_count", (L,), I,
    ["unique_count", "distinct_count", "number_of_unique", "count_distinct", "different_values"],
    ["Return the number of distinct values in @0."], ["return len(set(@0))"], lambda l: len(set(l)))
fam("is_sorted", (L,), B,
    ["is_sorted", "in_ascending_order", "check_sorted", "is_ordered", "already_sorted"],
    ["Return True if @0 is in ascending order."],
    ["return @0 == sorted(@0)",
     "for i in range(len(@0) - 1):\n    if @0[i] > @0[i + 1]:\n        return False\nreturn True"],
    lambda l: l == sorted(l))
fam("list_average_floor", (L,), I,
    ["list_average_floor", "average_of_list", "mean_floor", "average_rounded_down_of", "list_mean_floor"],
    ["Return the average of the numbers in @0, rounded down; return 0 for an empty list."],
    ["if not @0:\n    return 0\nreturn sum(@0) // len(@0)"],
    lambda l: sum(l) // len(l) if l else 0)
fam("sum_of_evens", (L,), I,
    ["sum_of_evens", "add_evens", "evens_total", "total_of_evens", "sum_even_numbers"],
    ["Return the sum of the even numbers in @0."],
    ["return sum(item for item in @0 if item % 2 == 0)",
     "total = 0\nfor item in @0:\n    if item % 2 == 0:\n        total += item\nreturn total"],
    lambda l: sum(x for x in l if x % 2 == 0))
fam("all_positive", (L,), B,
    ["all_positive", "every_positive", "all_above_zero", "no_non_positive", "check_all_positive"],
    ["Return True if every number in @0 is greater than zero."],
    ["return all(item > 0 for item in @0)",
     "for item in @0:\n    if item <= 0:\n        return False\nreturn True"],
    lambda l: all(x > 0 for x in l))
fam("any_negative", (L,), B,
    ["any_negative", "has_negative", "contains_negative", "some_below_zero", "check_any_negative"],
    ["Return True if at least one number in @0 is less than zero."],
    ["return any(item < 0 for item in @0)",
     "for item in @0:\n    if item < 0:\n        return True\nreturn False"],
    lambda l: any(x < 0 for x in l))
fam("add_to_each", (L, I), L,
    ["add_to_each", "shift_all", "increase_each", "offset_items", "plus_each"],
    ["Return a list with @1 added to every number in @0."],
    ["return [item + @1 for item in @0]"], lambda l, v: [x + v for x in l])
fam("take_first_n", (L, I), L,
    ["take_first_n", "first_n_items", "head_n", "leading_items", "slice_start"],
    ["Return the first @1 items of @0."], ["return @0[:@1]"], lambda l, n: l[:n],
    inputs=lambda r: ([r.randint(-9, 9) for _ in range(r.randint(0, 6))], r.randint(0, 5)))
fam("without_item", (L, I), L,
    ["without_item", "remove_all", "drop_value", "exclude_number", "filter_out"],
    ["Return a list with all occurrences of @1 removed from @0."],
    ["return [item for item in @0 if item != @1]"], lambda l, v: [x for x in l if x != v],
    inputs=_list_and_member)
fam("concat_lists", (L, L), L,
    ["concat_lists", "join_lists", "merge_lists", "append_lists", "lists_together"],
    ["Return the items of @0 followed by the items of @1."], ["return @0 + @1"], lambda a, b: a + b,
    argsets=[("first_list", "second_list"), ("left_items", "right_items"), ("xs", "ys"), ("a_items", "b_items")])
fam("second_largest", (L,), I,
    ["second_largest", "runner_up", "second_biggest", "next_to_largest"],
    ["Return the second largest distinct number in @0; the list has at least two distinct values."],
    ["uniq = sorted(set(@0))\nreturn uniq[-2]"],
    lambda l: sorted(set(l))[-2], holdout=True)
fam("range_of_list", (L,), I,
    ["range_of_list", "spread_of_list", "max_minus_min", "value_range", "list_range"],
    ["Return the difference between the largest and the smallest number in the non-empty list @0."],
    ["return max(@0) - min(@0)"], lambda l: max(l) - min(l), holdout=True)

# ---- Booléens ---------------------------------------------------------------
fam("logical_and", (B, B), B,
    ["logical_and", "both_true", "and_gate", "all_true_two", "and_of"],
    ["Return True if both @0 and @1 are True."], ["return @0 and @1", "if @0 and @1:\n    return True\nreturn False"],
    lambda a, b: a and b)
fam("logical_or", (B, B), B,
    ["logical_or", "either_true", "or_gate", "any_true_two", "or_of"],
    ["Return True if at least one of @0 and @1 is True."], ["return @0 or @1", "if @0 or @1:\n    return True\nreturn False"],
    lambda a, b: a or b)
fam("logical_not", (B,), B,
    ["logical_not", "opposite_bool", "not_gate", "negate_flag", "invert_flag"],
    ["Return the opposite of @0."], ["return not @0"], lambda a: not a)
fam("logical_xor", (B, B), B,
    ["logical_xor", "exactly_one_true", "xor_gate", "one_but_not_both", "xor_of"],
    ["Return True if exactly one of @0 and @1 is True."],
    ["return @0 != @1", "return (@0 or @1) and not (@0 and @1)"],
    lambda a, b: a != b, holdout=True)
fam("implies", (B, B), B,
    ["implies", "logical_implies", "if_then", "conditional_gate"],
    ["Return False only when @0 is True and @1 is False, otherwise True."],
    ["return not @0 or @1"], lambda a, b: (not a) or b, holdout=True)


# --------------------------------------------------------------------------
# Rendu
# --------------------------------------------------------------------------
_PLACEHOLDER = re.compile(r"@(\d|F)")
_IDENT = re.compile(r"[A-Za-z_]\w*")


def _hash_mod(s, m):
    return int(hashlib.sha1(s.encode()).hexdigest()[:8], 16) % m


def split_names(f):
    """(noms_train, noms_eval). Les noms réservés et ~1/4 des noms vont à l'évaluation."""
    if f["holdout"]:
        return [], list(f["names"])
    names = f["names"]
    ev = [n for n in names if n in RESERVED_NAMES]
    ev += [n for n in names if n not in RESERVED_NAMES and _hash_mod(n, 4) == 0]
    cap = max(1, len(names) // 2)
    ev = ev[:cap]
    if not ev:
        ev = [names[-1]]
    train = [n for n in names if n not in ev]
    return train, ev


def _body_identifiers(body_tpl):
    return set(_IDENT.findall(_PLACEHOLDER.sub("", body_tpl)))


def choose_args(f, body_tpl, name, rng):
    banned = _body_identifiers(body_tpl) | {name}
    if f["argsets"]:
        options = [a for a in f["argsets"] if not (set(a) & banned)]
        if not options:
            raise ValueError(f"{f['id']}: aucun argset compatible avec le corps")
        return list(rng.choice(options))
    used, args = set(), []
    for t in f["params"]:
        pool = [a for a in ARG_POOLS[t] if a not in banned and a not in used]
        if not pool:
            raise ValueError(f"{f['id']}: pool d'arguments vide pour {t}")
        a = rng.choice(pool)
        used.add(a)
        args.append(a)
    return args


def render(f, name, args, intent_tpl, body_tpl):
    def sub(t):
        return _PLACEHOLDER.sub(lambda m: name if m.group(1) == "F" else args[int(m.group(1))], t)

    params = ", ".join(f"{a}: {ANNOT[t]}" for a, t in zip(args, f["params"]))
    prompt = f'def {name}({params}) -> {ANNOT[f["ret"]]}:\n    """{sub(intent_tpl)}"""'
    body = "\n".join(("    " + ln) if ln else ln for ln in sub(body_tpl).split("\n"))
    return prompt, body


def format_sample(prompt, body):
    return f"{prompt}\n<thought>\n</thought>\n<code>\n{body}\n</code>"


class _Timeout(BaseException):
    pass


def _alarm(seconds):
    if not hasattr(signal, "SIGALRM"):
        return
    def handler(signum, frame):
        raise _Timeout()
    signal.signal(signal.SIGALRM, handler)
    signal.alarm(seconds)


def _alarm_off():
    if hasattr(signal, "SIGALRM"):
        signal.alarm(0)


def build_function(prompt, body, name):
    ns = {}
    exec(prompt + "\n" + body, ns)
    return ns[name]


def same_result(got, exp):
    return got == exp and type(got) is type(exp)


def run_checks(fn, tests):
    """Retourne True si fn passe tous les tests [(args, attendu)]."""
    for args, exp in tests:
        _alarm(2)
        try:
            got = fn(*copy.deepcopy(args))
        except _Timeout:
            return False
        except Exception:
            return False
        finally:
            _alarm_off()
        if not same_result(got, exp):
            return False
    return True


def valid_cases(f, rng, n):
    cases, seen = [], set()
    for _ in range(n * 6):
        args = gen_inputs(f, rng)
        key = json.dumps(args)
        if key in seen:
            continue
        seen.add(key)
        try:
            exp = f["ref"](*copy.deepcopy(args))
        except Exception:
            continue
        cases.append((list(args), exp))
        if len(cases) >= n:
            break
    return cases


def make_tests(f, rng, k=6):
    cands = valid_cases(f, rng, 40)
    if len(cands) < 2:
        raise ValueError(f"{f['id']}: trop peu d'entrées valides pour les tests")
    picked, classes = [], set()
    for args, exp in cands:
        key = json.dumps(exp)
        if key not in classes and len(classes) < k // 2 + 1:
            classes.add(key)
            picked.append((args, exp))
    for c in cands:
        if len(picked) >= k:
            break
        if c not in picked:
            picked.append(c)
    json.dumps(picked)  # garantit des types JSON simples
    return picked[:k]


def validate_families(verbose=False):
    errors = []
    owner = {}
    for f in FAMILIES:
        if len(f["names"]) < 4 and not f["holdout"]:
            errors.append(f"{f['id']}: au moins 4 noms requis")
        if f["holdout"] and len(f["names"]) < 2:
            errors.append(f"{f['id']}: holdout avec moins de 2 noms")
        for n in f["names"]:
            if n in owner:
                errors.append(f"nom '{n}' dans {owner[n]} et {f['id']}")
            owner[n] = f["id"]
        train, ev = split_names(f)
        if not f["holdout"] and (len(train) < 2 or not ev):
            errors.append(f"{f['id']}: découpage de noms invalide")
        rng = random.Random(hash_seed(f["id"]))
        cases = valid_cases(f, rng, 30)
        if len(cases) < 2:
            errors.append(f"{f['id']}: moins de 2 entrées valides")
            continue
        for body_tpl in f["bodies"]:
            for rep in range(3):
                name = rng.choice(f["names"])
                try:
                    args = choose_args(f, body_tpl, name, rng)
                    prompt, body = render(f, name, args, f["intents"][rep % len(f["intents"])], body_tpl)
                    fn = build_function(prompt, body, name)
                except Exception as e:
                    errors.append(f"{f['id']}: échec de rendu/exec ({e}) pour {body_tpl!r}")
                    break
                if not run_checks(fn, cases):
                    errors.append(f"{f['id']}: le corps {body_tpl!r} diffère de la référence ({prompt.splitlines()[0]})")
                    break
    if errors:
        raise SystemExit("Familles invalides :\n  " + "\n  ".join(errors))
    if verbose:
        print(f"[Synth] {len(FAMILIES)} familles validées par exécution "
              f"({sum(1 for f in FAMILIES if f['holdout'])} holdout, "
              f"{sum(len(f['bodies']) for f in FAMILIES)} variantes de corps).")


def hash_seed(s):
    return int(hashlib.sha1(s.encode()).hexdigest()[:8], 16)


# --------------------------------------------------------------------------
# Corpus d'entraînement
# --------------------------------------------------------------------------
def make_instance(f, rng, names):
    name = rng.choice(names)
    body_tpl = rng.choice(f["bodies"])
    intent_tpl = rng.choice(f["intents"])
    args = choose_args(f, body_tpl, name, rng)
    prompt, body = render(f, name, args, intent_tpl, body_tpl)
    return name, args, prompt, body


def build_corpus(n_total, val_fraction, rng):
    fams = [f for f in FAMILIES if not f["holdout"]]
    per_fam = math.ceil(n_total / len(fams))
    seen, samples = set(), []
    shortfall = {}
    for f in fams:
        train_names, _ = split_names(f)
        got, attempts = 0, 0
        while got < per_fam and attempts < per_fam * 40:
            attempts += 1
            name, args, prompt, body = make_instance(f, rng, train_names)
            text = format_sample(prompt, body)
            if text in seen:
                continue
            seen.add(text)
            samples.append(text)
            got += 1
        if got < per_fam:
            shortfall[f["id"]] = got
    rng.shuffle(samples)
    n_val = max(1, int(len(samples) * val_fraction))
    return samples[n_val:], samples[:n_val], shortfall


def write_shards(samples, out_dir, start_index, shard_size):
    names = []
    idx = start_index
    for i in range(0, len(samples), shard_size):
        name = f"shard_{idx:05d}.jsonl"
        with open(os.path.join(out_dir, name), "w", encoding="utf-8") as fh:
            for s in samples[i:i + shard_size]:
                fh.write(json.dumps({"content": s}, ensure_ascii=False) + "\n")
        names.append(name)
        idx += 1
    return names


# --------------------------------------------------------------------------
# Benchmark
# --------------------------------------------------------------------------
def make_distractors(f, name, args, tests, rng, k=3):
    """Corps d'autres familles de même signature (types), vérifiés faux sur les tests."""
    out = []
    others = [g for g in FAMILIES if g is not f and g["params"] == f["params"]]
    rng.shuffle(others)
    for g in others:
        body_tpl = g["bodies"][0]
        if set(args) & _body_identifiers(body_tpl):
            continue
        try:
            prompt, body = render(f, name, args, f["intents"][0], body_tpl)
            fn = build_function(prompt, body, name)
        except Exception:
            continue
        if run_checks(fn, tests):
            continue  # passe les tests : pas un faux corps
        out.append(body)
        if len(out) >= k:
            break
    return out


def build_bench(rng, n_seen=1, n_unseen=2):
    problems = []
    for f in FAMILIES:
        _, eval_names = split_names(f)
        reserved = [x for x in eval_names if x in RESERVED_NAMES]
        n = max(n_unseen if f["holdout"] else n_seen, len(reserved))  # tous les noms historiques y sont
        tier = "unseen_op" if f["holdout"] else "seen_op"
        used = set()
        for j in range(n):
            pool = [reserved[j]] if j < len(reserved) else ([x for x in eval_names if x not in used] or eval_names)
            name, args, prompt, body = make_instance(f, rng, pool)
            used.add(name)
            tests = make_tests(f, rng)
            fn = build_function(prompt, body, name)
            if not run_checks(fn, tests):
                raise SystemExit(f"{f['id']}: le corps de référence échoue à ses propres tests")
            problems.append({
                "name": name, "family": f["id"], "tier": tier,
                "prompt": prompt + "\n", "func": name,
                "tests": [[a, e] for a, e in tests],
                "correct_body": body,
                "wrong_bodies": make_distractors(f, name, args, tests, rng),
            })
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data/synth_functions")
    ap.add_argument("--n_train", type=int, default=12000, help="nombre total d'échantillons (train + val)")
    ap.add_argument("--val_fraction", type=float, default=0.05)
    ap.add_argument("--shard_size", type=int, default=200)
    ap.add_argument("--bench_out", default="eval/bench_synth.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", action="store_true", help="valide les familles puis s'arrête")
    ap.add_argument("--examples", type=int, default=3)
    args = ap.parse_args()

    validate_families(verbose=True)
    if args.check:
        return

    rng = random.Random(args.seed)
    train, val, shortfall = build_corpus(args.n_train, args.val_fraction, rng)

    os.makedirs(args.out_dir, exist_ok=True)
    for old in glob.glob(os.path.join(args.out_dir, "shard_*.jsonl")):
        os.remove(old)
    train_shards = write_shards(train, args.out_dir, 0, args.shard_size)
    val_shards = write_shards(val, args.out_dir, len(train_shards), args.shard_size)
    with open(os.path.join(args.out_dir, "split_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump({"generator": "synth_functions", "seed": args.seed, "train_samples": len(train),
                   "val_samples": len(val), "train_shards": train_shards, "val_shards": val_shards}, fh, indent=2)

    bench = build_bench(random.Random(args.seed + 1))
    os.makedirs(os.path.dirname(args.bench_out) or ".", exist_ok=True)
    with open(args.bench_out, "w", encoding="utf-8") as fh:
        for p in bench:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    tiers = Counter(p["tier"] for p in bench)
    with_distractors = sum(1 for p in bench if len(p["wrong_bodies"]) >= 2)
    lengths = [len(s) for s in train]
    print(f"[Synth] Corpus : {len(train)} train / {len(val)} val  ({len(train_shards)} + {len(val_shards)} shards dans {args.out_dir}/)")
    print(f"[Synth] Longueur (caractères) moy/max : {sum(lengths) / len(lengths):.0f} / {max(lengths)}")
    if shortfall:
        print(f"[Synth] {len(shortfall)} familles simples saturent (moins de variantes uniques que la cible) ; "
              f"minimum : {min(shortfall.values())} échantillons.")
    print(f"[Synth] Benchmark : {len(bench)} problèmes ({dict(tiers)}), "
          f"{with_distractors} avec >= 2 faux corps pour --likelihood -> {args.bench_out}")
    for s in train[:args.examples]:
        print("\n--- Exemple ---\n" + s)


if __name__ == "__main__":
    main()
