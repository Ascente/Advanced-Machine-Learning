"""Score only the generated continuation, never the few-shot examples."""

from decimal import Decimal
import re

NUMBER = r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
FINAL = re.compile(rf"(?:^|\n)[ \t]*####[ \t]+({NUMBER})[ \t]*\Z")
FALLBACK = re.compile(rf"(?<![\w.,/])({NUMBER})(?!\w|[.,][0-9]|/)")


def strict_answer(text):
    match = FINAL.search(text.rstrip())
    if match and text.count("####") == 1:
        return match.group(1).replace(",", "")
    return None


def chat_answer(text):
    final = text.removesuffix("</s>").rpartition("</think>")[2].strip()
    if "</think>" in text and re.fullmatch(NUMBER, final):
        return final.replace(",", "")
    return None


def score_chat(text, gold):
    answer = chat_answer(text)
    valid = (text.startswith("<think>") and text.count("<think>") == 1
             and text.count("</think>") == 1 and text.endswith("</s>")
             and text.count("</s>") == 1
             and bool(text.removesuffix("</s>").partition("</think>")[2].strip()))
    correct = answer is not None and Decimal(answer) == Decimal(gold)
    flexible = answer
    if flexible is None:
        numbers = FALLBACK.findall(text)
        if numbers:
            flexible = numbers[-1].replace(",", "")
    return {
        "answer": answer, "answer_correct": correct, "format_valid": valid,
        "strict_answer": answer if valid else None, "strict_correct": valid and correct,
        "flexible_answer": flexible,
        "flexible_correct": flexible is not None and Decimal(flexible) == Decimal(gold),
    }


def score(text, gold):
    strict = strict_answer(text)
    flexible = strict
    if "####" not in text:
        numbers = FALLBACK.findall(text)
        if numbers:
            flexible = numbers[-1].replace(",", "")
    return {
        "strict_answer": strict,
        "flexible_answer": flexible,
        "format_valid": strict is not None,
        "strict_correct": strict is not None and Decimal(strict) == Decimal(gold),
        "flexible_correct": flexible is not None and Decimal(flexible) == Decimal(gold),
    }
