"""Shared Qwen response and identifier handling."""

import json
import re
from urllib.parse import urlparse

PLACEHOLDER = re.compile(r"\[\[KEEP\d+\]\]")
WORD_TOKEN = re.compile(r"\w+(?:[.,/-]+\w+)*", re.UNICODE)
NUMBER_TOKEN = re.compile(r"\d+(?:[.,]\d+)?[A-Za-z]{0,2}")


def validate_api_url(url):
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("OPENAI_BASE_URL must be an HTTPS URL without embedded credentials")
    return url


def parse_json_array(text, expected_ids):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        parts = text.split("\n", 1)
        if len(parts) != 2:
            raise ValueError("Invalid fenced JSON response.")
        text = parts[1].rsplit("```", 1)[0].strip()
    results = json.loads(text)
    if not isinstance(results, list):
        raise ValueError("Qwen response must be a JSON array.")
    indexed = {}
    for result in results:
        if not isinstance(result, dict):
            raise ValueError("Each Qwen result must be a JSON object.")
        identifier = result.get("id")
        if type(identifier) is not int or identifier in indexed:
            raise ValueError("Qwen returned an invalid or duplicate ID.")
        indexed[identifier] = result
    if set(indexed) != set(expected_ids):
        raise ValueError("Qwen returned missing or unexpected IDs; results were not assigned.")
    return indexed


def parse_results(text, expected_ids):
    indexed = parse_json_array(text, expected_ids)
    for identifier, result in indexed.items():
        if not all(isinstance(result.get(field), str) and result[field].strip()
                   for field in ("language", "translation")):
            raise ValueError(f"Qwen result {identifier} is missing language or translation.")
        if not isinstance(result.get("uncertain"), bool):
            raise ValueError(f"Qwen result {identifier} is missing a boolean uncertainty flag.")
    return indexed


def protect_identifiers(text):
    if PLACEHOLDER.search(text):
        raise ValueError("Source text contains a reserved placeholder.")
    replacements = {}

    def mask(value):
        marker = f"[[KEEP{len(replacements) + 1:04d}]]"
        replacements[marker] = value
        return marker

    def replace_token(match):
        token = match.group()
        if "_" in token or (any(c.isdigit() for c in token) and not any(c.islower() for c in token)):
            return mask(token)
        return NUMBER_TOKEN.sub(lambda number: mask(number.group()), token)

    return WORD_TOKEN.sub(replace_token, text), replacements


def restore_identifiers(text, replacements):
    found = PLACEHOLDER.findall(text)
    if len(found) != len(replacements) or set(found) != set(replacements):
        raise ValueError("Qwen changed, omitted, duplicated, or added a protected placeholder.")
    for marker, original in replacements.items():
        text = text.replace(marker, original)
    return text
