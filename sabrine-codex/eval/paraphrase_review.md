# Relecture des paraphrases (tier paraphrase)

Pour chaque famille : formulations d'ENTRAÎNEMENT, paraphrase INÉDITE, bon corps. À vérifier : même fonction, pas d'ambiguïté, pas d'indice sur le code.

| famille | formulations d'entraînement | paraphrase | bon corps (extrait) |
|---|---|---|---|
| add | Return the sum of @0 and @1. / Add @0 and @1 together. / Compute @0 plus @1. | Work out what @0 and @1 come to when summed. | `total = p + x ;     return total` |
| subtract | Return @0 minus @1. / Subtract @1 from @0. / Compute the difference @0 - @1. | How much is left when @1 is taken away from @0? | `result = m - a ;     return result` |
| multiply | Return the product of @0 and @1. / Multiply @0 by @1. / Compute @0 times @1. | What number results from multiplying @0 and @1? | `return val * b` |
| max_of_two | Return the larger of @0 and @1. / Return the greater of the two numbers @0 and @1. | Which of the two numbers, @0 or @1, is bigger? Give that number. | `if p > n: ;         return p ;     return n` |
| min_of_two | Return the smaller of @0 and @1. / Return the lesser of the two numbers @0 and @1. | Of @0 and @1, give back the one with the lower value. | `return min(q, c)` |
| abs_difference | Return the absolute difference between @0 and @1. / Return how far apart @0 and @1 are. | How many units separate @0 from @1 on the number line? | `if val > p: ;         return val - p ;     return p - val` |
| floor_average | Return the average of @0 and @1, rounded down. / Return the integer average of @0 and @1. | Find the mean of @0 and @1, rounding down to the nearest whole number. | `return (number + a) // 2` |
| remainder | Return the remainder of @0 divided by @1. / Return @0 modulo @1. | What is left over after dividing @0 by @1? | `return val % c` |
| floor_divide | Return @0 divided by @1, rounded down to a whole number. / Return the integer quotient of @0 and @1. | Divide @0 by @1 and round the quotient down to a whole number. | `return a // val` |
| power | Return @0 raised to the power @1. / Compute @0 to the power of @1. | Work out @0 to the exponent @1. | `result = 1 ;     for i in range(val): ;         result *= amount ;    ` |
| is_divisible | Return True if @0 is divisible by @1. / Return True when @1 divides @0 exactly. | Does @1 go into @0 with nothing left over? Answer True or False. | `return amount % size == 0` |
| gcd | Return the greatest common divisor of @0 and @1. / Return the largest number that divides both @0 and @1. | Find the biggest whole number that can divide @0 and @1 without a remainder. | `best = 1 ;     for i in range(1, min(m, p) + 1): ;         if m % i ==` |
| abs_value | Return the absolute value of @0. / Return @0 without its sign. | How far is @0 from zero? | `return q if q >= 0 else -q` |
| square | Return @0 squared. / Return @0 multiplied by itself. | What is @0 raised to the second power? | `return y * y` |
| cube | Return @0 cubed. / Return @0 multiplied by itself three times. | What is @0 raised to the third power? | `return y ** 3` |
| double | Return twice @0. / Return @0 multiplied by two. | Give the number you obtain by adding @0 to itself. | `return c + c` |
| triple | Return three times @0. / Return @0 multiplied by three. | Give a value that is three times as large as @0. | `return second + second + second` |
| negate | Return the negation of @0. / Return @0 with its sign flipped. | Give the number lying at the same distance from zero as @0 but on the other side. | `return -k` |
| increment | Return @0 plus one. / Return the number after @0. | Give the integer that comes right after @0. | `return 1 + x` |
| decrement | Return @0 minus one. / Return the number before @0. | Give the integer that comes right before @0. | `return k - 1` |
| is_even | Return True if @0 is even, otherwise False. / Check whether @0 is an even number. | True if @0 splits into two equal whole halves, False if it does not. | `if val % 2 == 0: ;         return True ;     return False` |
| is_odd | Return True if @0 is odd, otherwise False. / Check whether @0 is an odd number. | Answer True when @0 is not divisible by two, False when it is. | `if x % 2 == 1: ;         return True ;     return False` |
| is_positive | Return True if @0 is greater than zero. / Check whether @0 is positive. | Answer True when @0 lies above zero. | `if a > 0: ;         return True ;     return False` |
| is_negative | Return True if @0 is less than zero. / Check whether @0 is negative. | Answer True when @0 lies below zero. | `if m < 0: ;         return True ;     return False` |
| is_zero | Return True if @0 is zero. / Check whether @0 equals zero. | Answer True when @0 is exactly 0 and False for every other value. | `return number == 0` |
| sign | Return 1 if @0 is positive, -1 if it is negative, and 0 if it is zero. | Map @0 to -1, 0 or 1 according to whether it is below, at, or above zero. | `if q > 0: ;         return 1 ;     if q < 0: ;         return -1 ;    ` |
| minutes_to_seconds | Convert @0 minutes to seconds. | How many seconds are there in @0 minutes? | `return number * 60` |
| hours_to_minutes | Convert @0 hours to minutes. | How many minutes are there in @0 hours? | `return n * 60` |
| days_to_hours | Convert @0 days to hours. | How many hours are there in @0 days? | `return amount * 24` |
| kilograms_to_grams | Convert @0 kilograms to grams. | How many grams do @0 kilograms weigh? | `return b * 1000` |
| meters_to_centimeters | Convert @0 meters to centimeters. | How many centimeters are there in @0 meters? | `return z * 100` |
| is_adult | Return True if the age @0 is 18 or more. / Check whether a person aged @0 is an adult. | Answer True when someone aged @0 has reached adulthood at 18 years old. | `if k >= 18: ;         return True ;     return False` |
| pass_or_fail | Return 'pass' if @0 is at least 50, otherwise 'fail'. | Give 'pass' when the mark @0 reaches 50 and 'fail' when it falls short. | `return 'pass' if b >= 50 else 'fail'` |
| parity_label | Return 'even' if @0 is even, otherwise 'odd'. | State whether @0 is 'even' or 'odd'. | `if p % 2 == 0: ;         return 'even' ;     return 'odd'` |
| clamp | Return @0 limited to the range from @1 to @2. / Return @1 if @0 is below it, @2 if @0 is above it, else @0. | Keep @0 inside the interval from @1 to @2: if it is outside, give the nearest bound. | `if num < floor: ;         return floor ;     if num > ceiling: ;      ` |
| in_range | Return True if @0 is between @1 and @2 inclusive. / Check whether @0 lies from @1 up to @2. | Does @0 fall within the closed interval from @1 to @2? Answer True or False. | `if num < start or num > stop: ;         return False ;     return True` |
| max_of_three | Return the largest of @0, @1 and @2. | Out of @0, @1 and @2, give the greatest value. | `best = number ;     if num > best: ;         best = num ;     if q > b` |
| min_of_three | Return the smallest of @0, @1 and @2. | Out of @0, @1 and @2, give the lowest value. | `best = first ;     if n < best: ;         best = n ;     if x < best: ` |
| factorial | Return the factorial of @0 (the product of all integers from 1 to @0; the factorial of 0 is 1). / Compute @0 factorial. | The product of every whole number from 1 up to @0; when there is nothing to multiply the result is 1. | `if p <= 1: ;         return 1 ;     return p * factorial(p - 1)` |
| fibonacci | Return the @0-th Fibonacci number, where the sequence starts 0, 1, 1, 2, 3. / Compute Fibonacci(@0) with Fibonacci(0) = 0 and Fibonacci(1) = 1. | In the sequence where each term is the sum of the two before it, starting from 0 and 1, give the term at position @0, counting from 0. | `if size < 2: ;         return size ;     return fibonacci(size - 1) + ` |
| sum_to_n | Return the sum of the integers from 1 to @0. / Add all integers from 1 up to @0. | What is 1 + 2 + 3 and so on, up to @0? | `total = 0 ;     for i in range(1, c + 1): ;         total += i ;     r` |
| is_prime | Return True if @0 is a prime number, otherwise False. / Check whether @0 is prime. | Answer True when @0 has exactly two divisors, 1 and itself. | `if m < 2: ;         return False ;     for i in range(2, m): ;        ` |
| digit_sum | Return the sum of the digits of the non-negative number @0. / Add up all the digits of @0. | What do the individual digits of the non-negative number @0 add up to? | `total = 0 ;     while number > 0: ;         total += number % 10 ;    ` |
| count_digits | Return how many digits the non-negative number @0 has. / Count the digits of @0. | What is the number of figures needed to write the whole number @0, which is never negative? | `return len(str(b))` |
| reverse_number | Return the digits of the non-negative number @0 in reverse order, as a number. | Read the digits of the non-negative number @0 from right to left and give the resulting number. | `rev = 0 ;     while n > 0: ;         rev = rev * 10 + n % 10 ;        ` |
| count_evens_up_to | Return how many even numbers there are from 1 to @0. | How many even integers lie between 1 and @0, counting @0 itself when it qualifies? | `count = 0 ;     for i in range(1, y + 1): ;         if i % 2 == 0: ;  ` |
| string_length | Return the number of characters in @0. / Count how many characters @0 has. | How long is @0, counted in characters? | `count = 0 ;     for ch in phrase: ;         count += 1 ;     return co` |
| reverse_string | Return @0 reversed. / Return the characters of @0 in reverse order. | Write @0 back to front. | `out = '' ;     for ch in line: ;         out = ch + out ;     return o` |
| to_upper | Return @0 in uppercase. / Convert @0 to capital letters. | Turn every letter of @0 into a capital. | `return line.upper()` |
| to_lower | Return @0 in lowercase. / Convert @0 to small letters. | Turn every letter of @0 into a small letter. | `return name.lower()` |
| capitalize_first | Return @0 with the first letter in uppercase and the rest in lowercase. | Make @0 start with a capital letter while everything after it is lowercase. | `return sentence.capitalize()` |
| is_palindrome | Return True if @0 reads the same forwards and backwards. / Check whether @0 is a palindrome. | True if @0 is identical when read from the end to the start. | `return word == word[::-1]` |
| count_vowels | Return the number of vowels (a, e, i, o, u) in @0. / Count the vowels in @0, ignoring case. | How many of the letters a, e, i, o, u occur in @0, whatever their case? | `count = 0 ;     for ch in line.lower(): ;         if ch in 'aeiou': ; ` |
| first_char | Return the first character of @0. | Give the character at the very start of @0. | `return line[0]` |
| last_char | Return the last character of @0. | Give the character at the very end of @0. | `return text[-1]` |
| repeat_string | Return @0 repeated @1 times. | Write @0 out @1 times in a row, with nothing in between. | `return msg * num` |
| concat_strings | Return @0 followed by @1. | Stick @1 onto the end of @0. | `return ''.join([msg, s])` |
| starts_with | Return True if @0 starts with @1. | Does @0 begin with the text @1? Answer True or False. | `return sentence.startswith(line)` |
| ends_with | Return True if @0 ends with @1. | Does @0 finish with the text @1? Answer True or False. | `return msg.endswith(txt)` |
| contains_substring | Return True if @1 appears inside @0. | Is the text @1 found anywhere within @0? Answer True or False. | `return name.find(txt) != -1` |
| count_char | Return how many times the character @1 appears in @0. | Tally the occurrences of the single character @1 within @0. | `count = 0 ;     for ch in sentence: ;         if ch == target: ;      ` |
| is_empty_string | Return True if @0 has no characters. | Answer True when @0 is the empty string. | `return len(s) == 0` |
| remove_spaces | Return @0 with all spaces removed. | Delete every space character from @0. | `return string.replace(' ', '')` |
| word_count | Return the number of words in @0, separated by spaces. | How many space-separated words does @0 contain? | `return len(txt.split())` |
| strip_text | Return @0 without leading and trailing spaces. | Cut off any spaces at the start and at the end of @0. | `return line.strip()` |
| count_uppercase | Return the number of uppercase letters in @0. | How many capital letters appear in @0? | `return sum(1 for ch in line if ch.isupper())` |
| is_digit_string | Return True if @0 is not empty and contains only digits. | Answer True when @0 consists solely of digit characters and is not empty. | `return string.isdigit()` |
| first_word | Return the first word in @0, or an empty string if there are none. | Give the first space-separated word of @0, or an empty string when @0 has no words. | `pieces = phrase.split() ;     if not pieces: ;         return '' ;    ` |
| join_words | Return the words in @0 joined by a single space. | Glue the strings of @0 together into one sentence with single spaces between them. | `return ' '.join(tokens)` |
| longest_word | Return the longest word in @0, the first one if there is a tie, or '' if the list is empty. | Pick the word of @0 with the most letters, the earliest one on a tie, or an empty string for an empty list. | `best = '' ;     for word in terms: ;         if len(word) > len(best):` |
| lengths_of_words | Return a list with the length of each word in @0. | For each word in @0, record how many characters it has, keeping the order. | `return [len(word) for word in parts]` |
| list_sum | Return the sum of the numbers in @0. / Add up all the numbers in @0. | Total up all the values in @0. | `total = 0 ;     for item in values: ;         total += item ;     retu` |
| list_product | Return the product of the numbers in @0; the product of an empty list is 1. | The product of all the values in @0; an empty list gives 1. | `result = 1 ;     for item in numbers: ;         result *= item ;     r` |
| list_max | Return the largest number in the non-empty list @0. | @0 is a list with at least one element; give its greatest element. | `best = xs[0] ;     for item in xs: ;         if item > best: ;        ` |
| list_min | Return the smallest number in the non-empty list @0. | @0 is a list with at least one element; give its smallest element. | `return min(lst)` |
| list_length | Return how many items are in @0. | How many elements does @0 hold? | `return len(items)` |
| first_item | Return the first item of the non-empty list @0. | Give the element at the front of the non-empty list @0. | `return numbers[0]` |
| last_item | Return the last item of the non-empty list @0. | Give the element at the back of the non-empty list @0. | `return nums[-1]` |
| reverse_list | Return a new list with the items of @0 in reverse order. | Produce a copy of @0 with the order of its elements flipped. | `return list(reversed(nums))` |
| sort_list | Return a new list with the items of @0 sorted in ascending order. | Produce a copy of @0 arranged from the lowest value to the highest. | `return sorted(seq)` |
| sort_descending | Return a new list with the items of @0 sorted from largest to smallest. | Produce a copy of @0 arranged from the highest value to the lowest. | `return sorted(lst, reverse=True)` |
| count_positive | Return how many numbers in @0 are greater than zero. | How many of the values in @0 lie above zero? | `return sum(1 for item in numbers if item > 0)` |
| count_even_items | Return how many numbers in @0 are even. | How many of the values in @0 can be divided by two exactly? | `count = 0 ;     for item in data: ;         if item % 2 == 0: ;       ` |
| filter_even | Return a list with only the even numbers from @0. | Build a list from @0 that keeps just the values divisible by two. | `return [item for item in nums if item % 2 == 0]` |
| filter_positive | Return a list with only the numbers from @0 that are greater than zero. | Build a list from @0 that keeps just the values above zero. | `return [item for item in lst if item > 0]` |
| double_items | Return a list where every number in @0 is doubled. | Build a list in which each value of @0 has been multiplied by two. | `return [item * 2 for item in numbers]` |
| square_items | Return a list with the square of every number in @0. | Build a list in which each value of @0 has been multiplied by itself. | `return [item * item for item in xs]` |
| contains_item | Return True if @1 is in @0. | Answer True when the value @1 occurs somewhere in @0. | `return y in xs` |
| count_item | Return how many times @1 appears in @0. | Tally how often the value @1 occurs in @0. | `return items.count(number)` |
| index_of | Return the index of the first @1 in @0, or -1 if it is missing. | Give the position, counting from 0, at which @1 first occurs in @0, or -1 when it never does. | `for i in range(len(values)): ;         if values[i] == first: ;       ` |
| unique_count | Return the number of distinct values in @0. | How many different values does @0 contain, ignoring repeats? | `return len(set(xs))` |
| is_sorted | Return True if @0 is in ascending order. | Answer True when each element of @0 is at least as large as the one before it. | `for i in range(len(arr) - 1): ;         if arr[i] > arr[i + 1]: ;     ` |
| list_average_floor | Return the average of the numbers in @0, rounded down; return 0 for an empty list. | Find the mean of the values in @0, rounding down to a whole number; an empty list gives 0. | `if not numbers: ;         return 0 ;     return sum(numbers) // len(nu` |
| sum_of_evens | Return the sum of the even numbers in @0. | Total up only those values in @0 that are divisible by two. | `total = 0 ;     for item in lst: ;         if item % 2 == 0: ;        ` |
| all_positive | Return True if every number in @0 is greater than zero. | Answer True when no value in @0 is zero or below; an empty list counts as True. | `for item in lst: ;         if item <= 0: ;             return False ; ` |
| any_negative | Return True if at least one number in @0 is less than zero. | Answer True when @0 holds at least one value below zero. | `for item in data: ;         if item < 0: ;             return True ;  ` |
| add_to_each | Return a list with @1 added to every number in @0. | Build a list in which every value of @0 has had @1 added to it. | `return [item + number for item in lst]` |
| take_first_n | Return the first @1 items of @0. | Give the leading @1 elements of @0 as a list. | `return data[:c]` |
| without_item | Return a list with all occurrences of @1 removed from @0. | Build a list from @0 that leaves out every element equal to @1. | `return [item for item in nums if item != size]` |
| concat_lists | Return the items of @0 followed by the items of @1. | Build one list by placing @1 after @0. | `return left_items + right_items` |
| logical_and | Return True if both @0 and @1 are True. | Answer True when @0 and @1 are both True, and False in all other cases. | `return x and a` |
| logical_or | Return True if at least one of @0 and @1 is True. | Answer False only when @0 and @1 are both False. | `if x or y: ;         return True ;     return False` |
| logical_not | Return the opposite of @0. | Swap True and False: give True when @0 is False and False when it is True. | `return not y` |