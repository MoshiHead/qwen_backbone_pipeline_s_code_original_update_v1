"""Single-user duplex demo: independent receive, floor, thinker and TTS work."""
from __future__ import annotations

import ast
import asyncio
import base64
import hashlib
import hmac
import io
import json
import logging
import math
import operator
import os
import re
import struct
import threading
import time
import wave
from collections import deque
from datetime import datetime
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import numpy as np
import aiohttp
from aiohttp import WSMsgType, web

from avatar_sink import AvatarSink

LOG = logging.getLogger(__name__)
RATE = 16000
ACCESS_COOKIE = '__Host-aiden_access'
LOGIN = '''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport"
content="width=device-width,initial-scale=1"><title>Aiden · private demo</title></head>
<body style="max-width:36rem;margin:3rem auto;padding:1rem;font:1rem system-ui">
<h1>Aiden · live demo</h1><form method="post" action="/access">
<label>Access code <input type="password" name="code" required autofocus></label>
<button>Open demo</button></form></body></html>'''
PLAYBACK_TAIL = .45
# First audio: the first spoken chunk is cut after about this many words (or at an
# earlier comma), in browser and avatar mode alike. TTS time scales with audio length,
# so a ~1.5 s lead-in plays while the rest of the sentence is synthesised. 0 = off.
LEAD_WORDS = int(os.environ.get('AIDEN_LEAD_WORDS', '6'))
# Browser mode: synthesised-but-unplayed clauses allowed before TTS waits for playback.
AHEAD_CLAUSES = int(os.environ.get('AIDEN_TTS_AHEAD', '3'))
# Thinker waits while TTS is busy and this many clauses are already queued for speech.
THINKER_YIELD = int(os.environ.get('AIDEN_THINKER_YIELD', '2'))
# Barge-in: overlap checks every FLOOR_STEP voiced samples (0.2 s), up to FLOOR_CHECKS;
# a transcript is read from TRANSCRIPT_FROM voiced samples (0.4 s) on.
FLOOR_STEP, FLOOR_CHECKS, TRANSCRIPT_FROM = 3200, 8, 6400
# A short interruption ("Wait." + pause) has under 0.4 s of voice, so the checks above
# never read it and Aiden stopped only at the 560 ms endpoint. During an overlap, a
# PAUSE_READ pause after >= PAUSE_MIN_VOICE of new voice reads the transcript early.
PAUSE_READ, PAUSE_MIN_VOICE = int(.25 * RATE), int(.11 * RATE)
ACK_WORD = r'(?:ok(?:ay)?|(?:m+\s*h+m+|m{2,})|uh\s*huh|yeah|yep|yup|right|sure|thanks|thank you|got it|I see)'
BACKCHANNEL = re.compile(rf'{ACK_WORD}(?:\s+{ACK_WORD})*', re.I)
STOP_REQUEST = re.compile(r'(?:stop|wait|hold on|one second|just a second)', re.I)
# Words that open a floor grab: "wait, ...", "no, Paris", "actually, ...", "sorry, ...".
INTERRUPT_LEAD = re.compile(r'^(?:wait|stop|hold on|hang on|sorry|excuse me|no|nope|actually|'
                            r'but|instead|let me|can you|could you|what about|how about)\b', re.I)
# A pause inside "Wait, actually, ‖ tell me about Rome" ends the turn at the 560 ms
# endpoint. A transcript made only of these words is held, not answered, and joined
# with the continuation; alone, it is dropped unless it is an answer ("no", "okay").
FILLER = frozenset('wait actually hold on hang sorry um umm uh uhh so well ok okay no nope hmm '
                   'hey excuse me just a second one oh and but stop like i mean'.split())
ANSWER_WORDS = frozenset('no nope ok okay yes'.split())
FRAGMENT_HOLD, FRAGMENT_MAX = 1.2, 4.0
FUNCTION_WORDS = frozenset(
    'a an the of to in on at by for from with and or but so as than that which who whose '
    'is are was were be been being am it its this these those there their his her my your '
    'our not no into onto about over under after before during if when while because '
    'very more most much quite really just also too such'.split())
BLOCK = re.compile(r'<tool_call>\s*<function=(\w+)>\s*(.*?)\s*</function>\s*</tool_call>', re.S)
PARAM = re.compile(r'<parameter=(\w+)>\s*(.*?)\s*</parameter>', re.S)
WEATHER = re.compile(r'\b(?:weather|forecast|temperature\s+(?:in|for)|chance of rain|will it rain)\b', re.I)
WEATHER_FOLLOWUP = re.compile(
    r'^\s*(?:and (?:in|for)|what about|how about|no[,.]?\s+|ok(?:ay)?[,.]?\s+but\s+)\b', re.I)
STORE_RETURNS = re.compile(
    r'\b(?:returns?|refunds?)\s+(?:policy|rules|window|period)|'
    r'\b(?:store|product|laptop)\s+returns?\b|\b(?:can|may|how (?:do|can)) I return\b|'
    r'\breturns?\s+for\s+(?:a |the )?(?:laptops?|products?|orders?)\b', re.I)
ARITHMETIC = re.compile(r'\b(?:calculate|compute)\b|\d\s*(?:[%+*/×÷−=-]|plus\b|minus\b|times\b)|'
                        r'\b(?:tip|total|percent)\b.*\d|\d.*\b(?:tip|total|percent)\b', re.I)
WEB_PREFIX = re.compile(r'^\s*(?:please\s+)?(?:/search\s+|(?:search|check) (?:the )?(?:web|internet)\b|'
                        r'search online\b|look up online\b|find online\b|google\b)\s*(?:for\s+)?', re.I)
SEARCH_VERB = re.compile(r'\b(?:search|look\s*up|find|check|google|browse)\b', re.I)
SEARCH_NOUN = re.compile(r'\b(?:web|net|internet|online)\b', re.I)
# A bare imperative search verb is already an explicit request: "search up the movie
# obsession", "search for X", "look up X", "google X". These used to need a web noun,
# and when the noun was missing no tool was offered, so the no-tool prompt made Aiden
# answer "I can't search". Missing the verb is far worse than an extra search.
SEARCH_IMPERATIVE = re.compile(
    r'^\s*(?:(?:ok(?:ay)?|now|hey|please|so|and|but|um+|uh+)[,.]?\s+)*'
    r'(?:search|look\s*up|google|browse|find\s+out)\b', re.I)
# ...but "search results", "search history" name a thing, they are not requests.
SEARCH_META = re.compile(r'^\s*(?:results?|history|bar|box|engine|settings?|terms?)\b', re.I)
SEARCH_FILLER = re.compile(r'^\s*(?:(?:up|around|for|about|on|at|of|the|a|an|'
                           r'web|net|internet|online|please)\s+)+', re.I)
# Leading conversational scaffolding stripped from a query before it reaches Tavily.
QUERY_LEAD = re.compile(
    r'^(?:(?:ok(?:ay)?|now|so|and|hey|please|um+|uh+|well)[,.]?\s+|'
    r'tell\s+me\s+(?:about|of|the)?\s*|what\s+about\s+|how\s+about\s+|'
    r'(?:do|can|could|would|will)\s+you\s+(?:tell|know|find)\s+|'
    r'i\s+(?:want|need)\s+to\s+know\s+(?:about\s+)?)+', re.I)
FRESH_EXTRA = re.compile(r'\b(?:stock|share)\s+prices?\b|\bstocks?\b|\bshare\s+prices?\b|'
                         r'\bexchange\s+rates?\b|\bworld\s+cup\b|\bprice\s+of\b|'
                         r'\belections?\b|\bbreaking\s+news\b|\bcurrent\s+(?:price|value)\b|'
                         r'\b(?:dow\s+jones|nasdaq|s&p\s*500)\b', re.I)
FRESH_INFO = re.compile(r'\b(?:latest (?:news|updates?|price|version)|current (?:price|exchange rate|weather)|'
                        r'(?:price|exchange rate|news) (?:now|today)|announced today)\b', re.I)
REFERENCE = re.compile(r'\b(?:it|that|this|there|its|their|the same|both)\b', re.I)
NO_WEB = re.compile(r"\b(?:(?:do not|don['’]t|no)\s+(?:new\s+)?(?:search|look up|use the web)|"
                    r'without (?:searching|looking it up))\b', re.I)

# ---- Live data -----------------------------------------------------------------------
# Regression: "What is the today's dollar rate in Bangladesh?" matched none of the fresh
# phrases above, so no tool was offered and the no-tool prompt ("speak as if you simply
# know") produced a confident, months-old rate. A question about something that changes
# by the hour or day (rates, prices, markets, scores, news, office holders) is searched.
CURRENCY = (r'(?:dollars?|usd|us\$|euros?|eur|pounds?(?:\s+sterling)?|gbp|yen|jpy|yuan|rmb|cny|'
            r'taka|bdt|rupees?|inr|pkr|lkr|npr|riyals?|sar|dirhams?|aed|ringgits?|myr|'
            r'francs?|chf|rubles?|roubles?|lira|krw|pesos?|baht|thb|dinars?|kwd|'
            r'cad|aud|sgd|hkd|bitcoins?|btc|ethereum|eth|usdt)')
AMOUNT = r'(?:an?|one|\d[\d,.]*)\s*'
# Always live, no time word needed: exchange rates, conversions, commodity/crypto prices,
# headlines, results of contests.
LIVE_ALWAYS = re.compile(
    rf'\b(?:(?:exchange|conversion|forex|currency)\s+rates?|{CURRENCY}\s+(?:exchange\s+)?rates?|'
    rf'rates?\s+(?:of|for)\s+(?:the\s+|one\s+)?{CURRENCY}|'
    rf'{AMOUNT}{CURRENCY}\s+(?:to|in|into|equals?)\s+{CURRENCY}|'
    rf'{CURRENCY}\s+(?:to|vs\.?|versus|against)\s+{CURRENCY}|'
    rf'(?:convert|conversion\s+of)\s+(?:{AMOUNT})?{CURRENCY}|'
    r'(?:bitcoin|btc|ethereum|crypto(?:currency)?|gold|silver|oil|crude|petrol|diesel|fuel|gas|'
    r'share|stock|market)\s+(?:prices?|rates?|values?)|'
    r'headlines?|breaking\s+news|who\s+(?:won|is\s+winning|is\s+leading)|'
    r'(?:live|final)\s+scores?|(?<!my )(?<!our )(?<!your )(?<!his )(?<!her )'
    r'scores?\s+(?:of|in|for)\s+(?:the|today|yesterday|last)|'
    r"what(?:['’]s|\s+is)\s+the\s+score)\b", re.I)
# A time word plus a changeable topic: "today's price", "current president", "news now".
LIVE_TIME = re.compile(
    r"\b(?:today(?:['’]s)?|tonight(?:['’]s)?|right\s+now|currently|current|live|at\s+the\s+moment|"
    r"this\s+(?:morning|afternoon|evening|week|month|year|season)(?:['’]s)?|yesterday(?:['’]s)?|"
    r"recent(?:ly)?|latest|newest|up[-\s]to[-\s]date|so\s+far|as\s+of|nowadays|these\s+days)\b|"
    r"\bnow\s*[?.!]*\s*$", re.I)
LIVE_TOPIC = re.compile(
    rf'\b(?:{CURRENCY}|rates?|prices?|costs?|value|worth|trading|quotes?|stocks?|shares?|markets?|'
    r'index|indices|crypto\w*|gold|silver|oil|petrol|fuel|inflation|interest|gdp|unemployment|'
    r'news|headlines?|updates?|events?|scores?|match(?:es)?|games?|results?|standings|'
    r'fixtures?|tournament|league|cup|winners?|champions?|election|elections|polls?|votes?|'
    r'president|prime\s+minister|minister|chancellor|king|queen|pope|ceo|leader|governor|mayor|'
    r'release|version|model|iphone|android|ios|windows|traffic|flights?|box\s+office|trending|'
    r'population|ranking|rankings|record|status|situation|happening)\b', re.I)
# "latest"/"newest"/"breaking" are live on their own: "what's the latest iPhone".
LIVE_STRONG = re.compile(r'\b(?:latest|newest|breaking|most\s+recent)\b', re.I)
# Answered from the prompt's own date, not the web.
DATE_QUESTION = re.compile(
    r"\b(?:what(?:['’]s|\s+is)\s+(?:the\s+|today['’]s\s+)?(?:date|day|time)\b|"
    r"what\s+(?:day|date|time)\s+is\s+it|what\s+year\s+is\s+it)", re.I)
# "And in India?", "What about the euro?" after a live question repeat the search.
LIVE_FOLLOWUP = re.compile(
    r"^\s*(?:(?:ok(?:ay)?|so|and|now|also)[,.]?\s+)*"
    r"(?:and|what\s+about|how\s+about|in|for|against|versus|vs\.?|same\s+for|now\s+for)\b", re.I)


def needs_live_data(text):
    """True for questions whose answer changes by the hour or day (rates, prices,
    markets, scores, news, current office holders). Weather keeps its own tool."""
    if not text or NO_WEB.search(text) or WEATHER.search(text) or DATE_QUESTION.search(text):
        return False
    if LIVE_ALWAYS.search(text) or LIVE_STRONG.search(text):
        return True
    return bool(LIVE_TIME.search(text) and LIVE_TOPIC.search(text))


def utterance_text(text):
    words = ' '.join(re.findall(r"[^\W_]+(?:['’][^\W_]+)?", text.lower()))
    return re.sub(r'\bo k\b', 'ok', words)


def is_backchannel(text):
    return BACKCHANNEL.fullmatch(utterance_text(text)) is not None


def confirms_interruption(text):
    """Require lexical evidence before turning a speculative YIELD into a stop."""
    normalized = utterance_text(text)
    if STOP_REQUEST.fullmatch(normalized):
        return True
    if not normalized or BACKCHANNEL.fullmatch(normalized):
        return False
    content = re.sub(rf'^(?:{ACK_WORD}\s+)+', '', normalized, flags=re.I)
    return len(content.split()) >= 2 and content.split()[-1] not in ('but', 'and', 'so')


def is_fragment(text):
    """Only floor-taking filler, no request yet: "Wait, actually," / "Um, so" / "Sorry,"."""
    words = utterance_text(text).split()
    return 0 < len(words) <= 5 and all(w in FILLER for w in words)


def should_interrupt(text, control=None):
    """Decide a barge-in from a partial transcript (plus prosody when available).

    The prosody head alone proved unreliable at onset, so a clear transcript may stop
    Aiden without a YIELD, but the bar rises when prosody says CONTINUE. Backchannels
    and incomplete fragments ("okay but") never stop him; echo is checked by the caller.
    """
    normalized = utterance_text(text)
    if not normalized or BACKCHANNEL.fullmatch(normalized):
        return False
    if STOP_REQUEST.fullmatch(normalized):
        return True
    if not confirms_interruption(text):
        return False
    content = re.sub(rf'^(?:{ACK_WORD}\s+)+', '', normalized, flags=re.I)
    words = len(content.split())
    if control == '<|yield|>' or INTERRUPT_LEAD.match(content):
        return True
    if control == '<|continue|>':
        return words >= 6
    if control is None:          # prosody not in yet: a little stricter than respond/hold
        return words >= 4
    return words >= 3


def lead_cut(text, max_words):
    """End of a short first chunk in a growing text, or 0 to wait for more.

    Prefers an early clause mark; otherwise cuts after `max_words` complete words,
    extended by up to three words so the chunk does not end on "the"/"for"/"was",
    which TTS would read with a falling, sentence-final pitch.
    """
    words = list(re.finditer(r'\S+(?=\s)', text))   # only words already followed by a space
    for m in words[:max_words]:
        if re.search(r'[A-Za-z][,;:.!?]["”’)]*$', m.group()):
            return m.end()
    if len(words) < max_words:
        return 0
    for j in range(max_words - 1, min(max_words + 3, len(words))):
        word = words[j].group().lower().strip('"“”‘’()')
        if word not in FUNCTION_WORDS and not word.endswith('ly'):   # "partly | cloudy"
            return words[j].end()
    return words[max_words - 1].end() if len(words) >= max_words + 3 else 0


def split_lead(text, max_words=8):
    """Short first clause: TTS cost scales with audio length, so a ~1 s lead-in
    gets the avatar moving while the rest of the sentence synthesises."""
    words = text.split()
    if len(words) <= max_words:
        return text, ''
    cut = text.find(',')
    if 0 < cut < len(text) - 1 and len(text[:cut].split()) <= max_words:
        return text[:cut + 1].strip(), text[cut + 1:].strip()
    return ' '.join(words[:max_words]), ' '.join(words[max_words:])


def clean_query(text, limit=256):
    """Strip spoken scaffolding so the search box gets the topic, not the sentence."""
    query = text.strip(' .,:?!')
    for _ in range(4):
        stripped = QUERY_LEAD.sub('', query, count=1).strip(' .,:?!')
        if stripped == query:
            break
        query = stripped
    return query[:limit].strip()


def requested_search(text, history=()):
    """Return a query for explicit searches and narrowly recognized fresh facts.

    Deliberately tolerant about phrasing: people say "Now, we'll search the web
    for X", "search the net for X", "look up X online", "search up X". Missing the
    verb phrase is worse than an extra search, because the fallback prompt then
    refuses the request outright.
    """
    if NO_WEB.search(text):
        return None
    verb = SEARCH_VERB.search(text)
    if verb and SEARCH_NOUN.search(text[verb.end():]):
        tail = text[verb.end():]
        m = re.search(r'\bfor\b\s*(.+)', tail, re.I)
        query = m.group(1) if m else SEARCH_NOUN.sub(' ', tail)
        query = query.strip(' .,:?!')
        if not query:
            query = next((x['content'] for x in reversed(history)
                          if x['role'] == 'user'), '')
        return query[:256].strip() or None
    bare = SEARCH_IMPERATIVE.match(text)
    if bare:
        rest = text[bare.end():].strip(' .,:?!')
        if rest and not SEARCH_META.match(rest):
            query = SEARCH_FILLER.sub('', rest).strip(' .,:?!')
            if query:
                return clean_query(query)
    previous = next((m['content'] for m in reversed(history) if m['role'] == 'user'), '')
    if FRESH_EXTRA.search(text) or FRESH_INFO.search(text) or needs_live_data(text):
        # "Now tell me about stocks." is a request for current facts but carries no
        # URL-shaped query, so it still needs the pronoun/topic resolution below.
        query = clean_query(text)
    elif (previous and len(text.split()) <= 8 and not WEATHER.search(text)
          and (LIVE_FOLLOWUP.match(text) or REFERENCE.search(text))
          and needs_live_data(previous)):
        # "And in India?" right after "today's dollar rate in Bangladesh": same live
        # question, new detail. Without this the follow-up was answered from memory.
        return f'{clean_query(text)} — topic: {live_head(clean_query(previous))[:115]}'[:256].strip()
    else:
        match = WEB_PREFIX.match(text)
        if not match:
            return None
        query = clean_query(text[match.end():].strip(' :?.'))
    if REFERENCE.search(query) and len(query.split()) <= 8:
        # Use only the immediately preceding user topic, never the whole history.
        topic = next((m['content'] for m in reversed(history) if m['role'] == 'user'), '')
        if topic and not WEB_PREFIX.fullmatch(topic):
            query = f'{query} — topic: {clean_query(topic)[:115]}'
    return query[:256].strip() or None



LIVE_QUERY_LEAD = re.compile(
    r"^(?:(?:what|how\s+much|how\s+many)(?:['’]s|\s+is|\s+are|\s+was|"
    r"\s+were|\s+does|\s+do)?\s+(?:the\s+|a\s+|an\s+)?|(?:can|could)\s+you\s+(?:tell\s+me|check|"
    r"find)\s+(?:the\s+)?|tell\s+me\s+(?:the\s+)?|give\s+me\s+(?:the\s+)?|i\s+want\s+(?:the\s+)?)+", re.I)
LIVE_QUERY_TIME = re.compile(r"\b(?:today(?:['’]s)?|right\s+now|currently|at\s+the\s+moment|now)\b\s*", re.I)


def live_head(text):
    """A live question without its scaffolding: "What is the today's dollar rate in
    Bangladesh?" -> "dollar rate in Bangladesh"."""
    original = text.strip(' .,:?!')
    head = LIVE_QUERY_TIME.sub('', LIVE_QUERY_LEAD.sub('', original)).strip(' .,:?!')
    return re.sub(r'^(?:the|a|an)\s+', '', head, flags=re.I) or original


def live_query(query, today):
    """Search-engine form of a live question: no scaffolding and an explicit date, so
    a stale page from an earlier year does not rank first. "What is the today's dollar
    rate in Bangladesh" -> "dollar rate in Bangladesh 5 December 2026".
    """
    head, sep, topic = query.partition(' — topic: ')
    return f'{live_head(head)}{sep}{topic} {today.day} {today:%B %Y}'[:256].strip()


def tools_for_turn(tools, text, history=()):
    """Offer only native tools relevant to the latest utterance."""
    if requested_search(text, history):
        web = [t for t in tools if t['function']['name'] == 'web_search']
        if web:
            return web
    wanted = set()
    previous = next((m['content'] for m in reversed(history) if m['role'] == 'user'), '')
    if WEATHER.search(text) or (WEATHER.search(previous) and WEATHER_FOLLOWUP.match(text)
                                and len(text.split()) <= 7 and not STORE_RETURNS.search(text)
                                and not ARITHMETIC.search(text)):
        wanted.add('get_weather')
    if STORE_RETURNS.search(text):
        wanted.add('search_local_docs')
    if ARITHMETIC.search(text):
        wanted.add('calculate')
    return [t for t in tools if t['function']['name'] in wanted]


class PublicSpeech:
    """Never send markup or reasoning to TTS, even across token boundaries."""

    def __init__(self, lead_words=0):
        self.offset = 0
        self.lead_words = lead_words

    @staticmethod
    def public(raw):
        raw = re.sub(r'^\s*<think>.*?</think>\s*', '', raw, flags=re.S)
        return raw.split('<', 1)[0]

    @staticmethod
    def in_tool(raw):
        return raw.rfind('<tool_call>') > raw.rfind('</tool_call>')

    def feed(self, raw, final=False):
        text = self.public(raw)
        out = []
        while rest := text[self.offset:]:
            # Wait for following whitespace so decimal points do not split numbers.
            boundary = re.search(r'[.!?](?=\s)|[,;](?=\s)', rest)
            end = boundary.end() if boundary and boundary.end() >= 18 else 0
            if not end:
                phrase = re.search(r'[.!?](?=\s)', rest[18:])
                end = 18 + phrase.end() if phrase else 0
            if not end and len(rest) > 75:
                end = rest.rfind(' ', 24, 76)
            if self.offset == 0 and self.lead_words and not final:
                # First chunk only: start speaking on a short lead-in, not a full clause.
                lead = lead_cut(rest, self.lead_words)
                if lead and (end <= 0 or lead < end):
                    end = lead
            if end <= 0 and (final or text != raw and '<tool_call>' in raw):
                end = len(rest)
            if end <= 0:
                break
            if rest[:end].strip():
                out.append(rest[:end].strip())
            self.offset += end
        return out


def tool_calls(raw, tools):
    schema = {t['function']['name']: t['function']['parameters'] for t in tools}
    tail = re.sub(r'^\s*<think>.*?</think>\s*', '', raw, flags=re.S)
    if '<' not in tail:
        return []
    tail = tail[tail.index('<'):].strip()
    calls = []
    while tail:
        match = BLOCK.match(tail)
        if not match:
            raise ValueError('Incomplete or invalid tool block; nothing executed')
        name, body = match.groups()
        args = {}
        while body:
            arg = PARAM.match(body)
            if not arg or arg[1] in args or not 0 < len(arg[2].strip()) <= 256 or '<' in arg[2]:
                raise ValueError('Invalid tool arguments; nothing executed')
            args[arg[1]] = arg[2].strip()
            body = body[arg.end():].strip()
        spec = schema.get(name, {})
        if name == 'get_weather' and 'date' in spec.get('properties', {}):
            args.setdefault('date', 'today')
        if not spec or not set(spec.get('required', ())) <= args.keys() <= spec['properties'].keys():
            raise ValueError('Unknown tool or invalid arguments; nothing executed')
        calls.append({'type': 'function', 'function': {'name': name, 'arguments': args}})
        if len(calls) > 4:
            raise ValueError('Too many calls; nothing executed')
        tail = tail[match.end():].strip()
    return calls


def demo_tool(call):
    name, args = call['function']['name'], call['function']['arguments']
    if name == 'get_weather':
        k = hashlib.sha256(args['city'].lower().encode()).digest()[0]
        return {'status': 'ok', 'mock': True, **args, 'condition': 'partly cloudy',
                'temperature_c': 10 + k % 15, 'precipitation_chance_percent': 20 + k % 20,
                'wind_kph': 8 + k % 12}
    if name == 'search_local_docs':
        if not STORE_RETURNS.search(args['query']):
            return {'status': 'no_match', 'mock': True,
                    'message': 'No matching store-return document.'}
        return {'status': 'ok', 'mock': True, **args,
                'policy': 'Returns are accepted within 30 days with the original receipt.'}
    if name == 'calculate':
        ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
               ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow}

        def number(node, depth=0):
            if depth > 12:
                raise ValueError('expression too deep')
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                v = float(node.value)
            elif isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
                v = number(node.operand, depth + 1) * (-1 if isinstance(node.op, ast.USub) else 1)
            elif isinstance(node, ast.BinOp) and type(node.op) in ops:
                x, y = number(node.left, depth + 1), number(node.right, depth + 1)
                if isinstance(node.op, ast.Pow) and (abs(y) > 10 or x < 0 and not y.is_integer()):
                    raise ValueError('power out of range')
                v = ops[type(node.op)](x, y)
            else:
                raise ValueError('not arithmetic')
            if not math.isfinite(v) or abs(v) > 1e15:
                raise ValueError('number out of range')
            return v

        try:
            expr = args['expression'].replace('×', '*').replace('÷', '/')
            result = number(ast.parse(expr, mode='eval').body)
            return {'status': 'ok', 'expression': args['expression'], 'result': result}
        except (ValueError, SyntaxError, ArithmeticError):
            return {'status': 'error', 'message': 'Unsupported arithmetic expression.'}
    return {'status': 'error', 'message': 'Tool not available in this demo.'}


def audio_payload(pcm, op):
    f = io.BytesIO()
    with wave.open(f, 'wb') as w:
        w.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
        w.writeframes(pcm)
    return {'op': op, 'wav_b64': base64.b64encode(f.getvalue()).decode()}


@dataclass
class Prompt:
    events: list
    history: list = field(default_factory=list)
    played: str = ''
    tools_ctx: list = field(default_factory=list)
    available_tools: list | None = None


@dataclass
class Reply:
    epoch: int
    text: str
    cancelled: threading.Event = field(default_factory=threading.Event)
    speech: asyncio.Queue = field(default_factory=asyncio.Queue)
    chunks: dict = field(default_factory=dict)
    heard: dict = field(default_factory=dict)
    playing: set = field(default_factory=set)
    playback: asyncio.Event = field(default_factory=asyncio.Event)
    messages: list = field(default_factory=list)
    holding: bool = False
    generated: bool = False
    task: asyncio.Task | None = None

    @property
    def played(self):
        return ' '.join(self.heard[k] for k in sorted(self.heard))


@dataclass
class MicTurn:
    onset_at: float
    overlap: Reply | None
    prosody_control: str | None = None
    checks: int = 0
    floor_job: asyncio.Task | None = None
    prosody_job: asyncio.Task | None = None
    read_voiced: int = 0    # voiced samples covered by the last transcript read


class Connection:
    def __init__(self, demo, ws):
        self.demo, self.ws = demo, ws
        self.history = deque(maxlen=6)
        self.epoch, self.reply = 0, None
        self.pre = deque(maxlen=6)
        self.pcm, self.quiet, self.voiced = bytearray(), 0, 0
        self.mic: MicTurn | None = None
        self.recent_playback: tuple[float, Reply] | None = None
        self.input_jobs = set()
        self.input_clear = asyncio.Event()
        self.input_clear.set()
        self.end_lock = asyncio.Lock()
        self.send_lock = asyncio.Lock()
        self.asr_revision = 0
        self.finishing = set()
        self.fragment = None   # held "Wait, actually," awaiting the rest of the sentence

    async def send(self, kind, **payload):
        if not self.ws.closed:
            async with self.send_lock:
                await self.ws.send_json({'type': kind, **payload})

    async def send_raw(self, data: bytes):
        if not self.ws.closed:
            async with self.send_lock:
                await self.ws.send_bytes(data)

    def spawn(self, coro):
        async def observe():
            try:
                await coro
            except asyncio.CancelledError:
                raise
            except Exception:
                LOG.exception('Live demo task failed')
                await self.send('error', message='A live worker failed. Check the server log.')
        task = asyncio.create_task(observe())
        self.finishing.add(task)
        task.add_done_callback(self.finishing.discard)
        return task

    async def cancel(self, reason):
        r = self.reply
        if not r:
            return
        if r.playing:
            self.recent_playback = (time.monotonic(), r)
        r.cancelled.set()
        if r.task:
            r.task.cancel()
        self.history.append([{'role': 'user', 'content': r.text.replace('<', '‹').replace('>', '›')}] +
                            ([{'role': 'assistant', 'content': r.played}] if r.played else []))
        self.reply = None
        await self.send('cancel', epoch=r.epoch, reason=reason)
        await self.send('state', state='listening')

    async def begin(self, text, words=(), *, reason='new request'):
        await self.cancel(reason)
        self.epoch += 1
        r = self.reply = Reply(self.epoch, text)
        await self.send('state', state='thinking', epoch=r.epoch)
        events = [{'text': w['w'], 'vec': w.get('vec_b64')} for w in words]
        r.task = self.spawn(self.generate(r, events or [{'text': text}]))

    def history_messages(self):
        return [m for turn in self.history for m in turn]

    async def generate(self, r, events):
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue()

        def emit(kind, **payload):
            loop.call_soon_threadsafe(queue.put_nowait, (kind, payload))

        audio = self.spawn(self.speak(r))
        public = []
        seen = set()
        history = self.history_messages()
        available = tools_for_turn(self.demo.brain.tools, r.text, history)
        try:
            search_query = requested_search(r.text, history)
            if search_query and (needs_live_data(r.text) or needs_live_data(search_query)):
                search_query = live_query(search_query, datetime.now().astimezone().date())
            if search_query and any(t['function']['name'] == 'web_search' for t in available):
                print(f'[search {r.epoch}] query={search_query!r}', flush=True)
                call = {'type': 'function', 'function': {'name': 'web_search',
                                                         'arguments': {'query': search_query}}}
                ack = 'I’ll check the web.'
                public.append(ack)
                r.speech.put_nowait(ack)
                results = await self.resolve_tools(r, [call])
                if results is None:
                    return
                available = []  # summarize the result; never start a second search here
                if results[0]['status'] != 'ok':
                    notice = 'I couldn’t verify that with web search right now.'
                    public.append(notice)
                    r.speech.put_nowait(notice)
                    await self.complete(r, audio, public)
                    return
            tts = getattr(self.demo, 'tts', None)

            def pause():
                # Read from the thinker thread: two plain attribute/len reads, no await.
                return bool(getattr(tts, 'busy', False)) and r.speech.qsize() >= THINKER_YIELD

            for attempt in range(3):
                prompt = Prompt(events, history, tools_ctx=list(r.messages), available_tools=available)

                async def inference():
                    try:
                        return await asyncio.to_thread(self.demo.brain.turn, prompt, emit, r.cancelled,
                                                       pause if THINKER_YIELD > 0 else None)
                    finally:
                        queue.put_nowait((None, {}))

                task = asyncio.create_task(inference())
                try:
                    while True:
                        kind, payload = await queue.get()
                        if kind is None:
                            break
                        if kind == 'sentence':
                            text = payload['text']
                            # The thinker already cuts a LEAD_WORDS lead-in; this catches a
                            # long first clause (lead disabled, or avatar's historic 8-word cut).
                            # It used to run only with an avatar, so browser mode synthesised
                            # a whole first clause before any audio could play.
                            if not public and (LEAD_WORDS or self.demo.avatar):
                                head, tail = split_lead(text, LEAD_WORDS + 3 if LEAD_WORDS else 8)
                                if tail:
                                    r.speech.put_nowait(head)
                                    r.speech.put_nowait(tail)
                                    public.append(text)
                                    continue
                            public.append(text)
                            r.speech.put_nowait(text)
                        else:
                            await self.send(kind, epoch=r.epoch, **payload)
                    raw = await task
                    print(f'[turn {r.epoch}] inference done chars={len(raw)}', flush=True)
                finally:
                    if not task.done():
                        task.cancel()
                try:
                    calls = tool_calls(raw, available)
                except ValueError as exc:
                    await self.send('error', message=str(exc))
                    message = 'I couldn’t complete that lookup. Could you rephrase the request?'
                    public.append(message)
                    r.speech.put_nowait(message)
                    break
                if not calls:
                    break
                keys = [json.dumps(c, sort_keys=True) for c in calls]
                if attempt == 2 or len(set(keys)) != len(keys) or seen.intersection(keys):
                    await self.send('error', message='Repeated tool call suppressed.')
                    break
                seen.update(keys)
                if await self.resolve_tools(r, calls) is None:
                    return
                if any(c['function']['name'] == 'get_weather' for c in calls):
                    notice = 'This is a demo forecast, not live weather.'
                    public.append(notice)
                    r.speech.put_nowait(notice)
            print(f'[turn {r.epoch}] complete', flush=True)
            await self.complete(r, audio, public)
        finally:
            audio.cancel()

    async def resolve_tools(self, r, calls):
        r.holding = True
        await self.send('state', state='hold', epoch=r.epoch)
        for call in calls:
            f = call['function']
            await self.send('tool', stage='pending', name=f['name'], args=f['arguments'], epoch=r.epoch)

        async def run(call):
            f = call['function']
            if f['name'] == 'web_search' and self.demo.web_search:
                return await self.demo.web_search(f['arguments']['query'])
            await asyncio.sleep(self.demo.tool_delay)
            return demo_tool(call)

        results = await asyncio.gather(*(run(c) for c in calls))
        # If user audio is being resolved, do not let an old result race it.
        await self.input_clear.wait()
        if self.reply is not r:
            return None
        r.messages.append({'role': 'assistant', 'content': r.played if not r.messages else '',
                           'tool_calls': calls})
        for call, result in zip(calls, results):
            name = call['function']['name']
            r.messages.append({'role': 'tool', 'content': json.dumps(result, ensure_ascii=False)})
            await self.send('tool', stage='ready', name=name, result=result, epoch=r.epoch)
        r.holding = False
        await self.send('state', state='thinking', epoch=r.epoch)
        return results

    async def complete(self, r, audio, public):
        print(f'[complete {r.epoch}] sentinel, awaiting audio', flush=True)
        r.speech.put_nowait(None)
        await audio
        print(f'[complete {r.epoch}] audio done sentences={len(r.chunks)} heard={len(r.heard)}', flush=True)
        if self.reply is r:
            r.generated = True
            await self.send('reply', text=' '.join(public), epoch=r.epoch)
            # The avatar keeps emitting frames after the text is done; the UI must
            # not wait for the frame clock to accept input again.
            await self.send('state', state='listening')
            await self.finish(r)

    async def speak(self, r):
        done = False
        while not done:
            while not self.demo.avatar and len(r.chunks) - len(r.heard) >= max(2, AHEAD_CLAUSES):
                # The avatar's own PCM return stream is the pacing clock in avatar
                # mode; only the browser-audio path needs this client-ack gate.
                r.playback.clear()
                try:
                    await asyncio.wait_for(r.playback.wait(), 10)
                except asyncio.TimeoutError:
                    # A client that never acknowledges (headless test, flaky tab)
                    # must degrade, not kill the turn: assume the oldest clause played.
                    for seq in sorted(r.chunks):
                        if seq not in r.heard:
                            r.heard[seq] = r.chunks[seq]
                            break
                    r.playback.set()
            # Serial synthesis is measurably faster than the model's list path
            # (4.6 s vs 2.3 s for the first sentence), so one clause at a time.
            batch = []
            item = await r.speech.get()
            if item is None:
                done = True
            else:
                batch.append(item)
            if not batch:
                break
            # Two clauses per synthesis call: the TTS model runs at ~1x real time
            # per sentence, so batching is what lets it feed ahead of playback.
            result = await self.demo.tts.call({'op': 'tts', 'texts': batch})
            if self.reply is not r:
                return
            audios = result.get('audios') or [{
                'audio_b64': result['audio_b64'], 'dur': result.get('dur')}]
            for text, audio in zip(batch, audios):
                seq = len(r.chunks) + 1
                r.chunks[seq] = text
                if self.demo.avatar:
                    await self.demo.avatar.speak_wav(audio['audio_b64'], r.epoch, seq)
                else:
                    await self.send('audio', epoch=r.epoch, seq=seq, text=text,
                                    b64=audio['audio_b64'], ms=result.get('ms'),
                                    dur=audio.get('dur'), rtf=result.get('rtf'))
            print(f'[speak {r.epoch}] batch={len(batch)} tts={result.get("ms")}ms '
                  f'rtf={result.get("rtf")} words={sum(len(t.split()) for t in batch)}', flush=True)
        if self.demo.avatar:
            await self.demo.avatar.end_reply()
            print(f'[speak {r.epoch}] end_reply done', flush=True)

    async def mark_played(self, seq):
        r = self.reply
        if r and seq in r.chunks and seq not in r.heard:
            r.heard[seq] = r.chunks[seq]
            r.playback.set()
            await self.finish(r)

    async def finish(self, r):
        if self.reply is r and r.generated and len(r.chunks) == len(r.heard):
            turn = [{'role': 'user', 'content': r.text.replace('<', '‹').replace('>', '›')}]
            # The final played transcript already contains the audible preamble.
            turn.extend({**m, 'content': ''} if m.get('tool_calls') else m for m in r.messages)
            if r.played:
                turn.append({'role': 'assistant', 'content': r.played})
            self.history.append(turn)
            self.reply = None
            await self.send('state', state='listening')

    def overlap_at(self, now):
        r = self.reply
        # Keep the context during synthesis gaps and between queued audio chunks.
        if r and (r.holding or r.chunks):
            return r
        if self.recent_playback and now - self.recent_playback[0] <= PLAYBACK_TAIL:
            return self.recent_playback[1]
        return None

    def pcm_frame(self, pcm):
        if not 0 < len(pcm) <= 8192 or len(pcm) % 2:
            return
        x = np.frombuffer(pcm, dtype='<i2').astype(np.float32)
        voiced = np.sqrt(np.mean(x * x)) > 360
        if not self.pcm and not voiced:
            self.pre.append(pcm)
            return
        if not self.pcm:
            self.pcm.extend(b''.join(self.pre))
            self.pre.clear()
            at = time.monotonic()
            self.mic = MicTurn(at, self.overlap_at(at))
            self.input_clear.clear()
        mic = self.mic
        assert mic is not None
        self.pcm.extend(pcm)
        self.voiced += len(x) if voiced else 0
        self.quiet = 0 if voiced else self.quiet + len(x)
        # Overlap checks every 0.2 s of voiced speech (previously only two, at 0.2 s and
        # 0.6 s, and the second could stop Aiden only if prosody said YIELD at that
        # instant; otherwise the stop waited for the 560 ms endpoint plus full ASR).
        if (voiced and mic.overlap and self.reply is mic.overlap and mic.checks < FLOOR_CHECKS
                and self.voiced >= FLOOR_STEP * (mic.checks + 1)
                and (not mic.floor_job or mic.floor_job.done())):
            mic.checks += 1
            pcm = bytes(self.pcm)
            read = self.voiced >= TRANSCRIPT_FROM
            # Prosody keeps the trained 0.8 s onset window; the transcript gets up to 3 s.
            if read:
                mic.read_voiced = self.voiced
            mic.floor_job = self.spawn(self.floor(mic, pcm[-25600:], read,
                                                  pcm[-96000:] if read else None))
        elif (not voiced and mic.overlap and self.reply is mic.overlap
              and self.quiet >= PAUSE_READ and self.voiced >= PAUSE_MIN_VOICE
              and self.voiced - mic.read_voiced >= PAUSE_MIN_VOICE
              and (not mic.floor_job or mic.floor_job.done())):
            # Pause after new speech: read it now instead of at the endpoint. The
            # endpoint transcribes the same audio ~0.3 s later anyway, so this adds no
            # new way to stop Aiden; it only stops him sooner.
            mic.read_voiced = self.voiced
            pcm = bytes(self.pcm)
            mic.floor_job = self.spawn(self.floor(mic, pcm[-25600:], True, pcm[-96000:]))
        if self.quiet >= int(.56 * RATE) or len(self.pcm) >= 28 * RATE:
            self.endpoint()

    async def floor(self, mic, pcm, confirmed, text_pcm=None):
        """Overlap check: a prosody decision and (if `confirmed`) a partial transcript.

        Prosody runs as its own task (one at a time) and never holds up the transcript:
        a slow thinker decision (GPU lock, kernel compile) used to block every later
        check, so a clear "Wait, ..." waited for the 560 ms endpoint. The transcript
        decision uses the latest prosody result available. Echo never stops Aiden.
        """
        r = mic.overlap
        if not r or self.mic is not mic or self.reply is not r:
            return
        if not mic.prosody_job or mic.prosody_job.done():
            mic.prosody_job = self.spawn(self.prosody(mic, r, pcm))
        if not confirmed:
            return
        t0 = time.monotonic()
        res = await self.demo.input.call(audio_payload(text_pcm or pcm, 'partial'))
        text = res.get('text', '')
        if self.mic is not mic or self.reply is not r:
            return
        stop = bool(text) and should_interrupt(text, mic.prosody_control) \
            and not self._looks_like_echo(text, r)
        print(f'[floor {r.epoch}] partial={text!r} prosody={mic.prosody_control} '
              f'asr={(time.monotonic() - t0) * 1000:.0f}ms '
              f'onset+{(time.monotonic() - mic.onset_at) * 1000:.0f}ms stop={stop}', flush=True)
        await self.send('probe', epoch=r.epoch, text=text, prosody=mic.prosody_control,
                        asr_ms=round((time.monotonic() - t0) * 1000),
                        ms=round((time.monotonic() - mic.onset_at) * 1000), stop=stop)
        if stop:
            await self.send('floor', control='<|yield|>', source='confirmed interruption',
                            text=text, prosody_control=mic.prosody_control,
                            epoch=r.epoch, ms=round((time.monotonic()-mic.onset_at)*1000))
            await self.cancel('voice interruption')

    async def prosody(self, mic, r, pcm):
        """Onset prosody -> thinker floor decision; reported as a provisional event."""
        t0 = time.monotonic()
        v = (await self.demo.input.call(audio_payload(pcm, 'onset')))['vec']
        if not v or self.mic is not mic or self.reply is not r:
            return
        ctrl, _ = await asyncio.to_thread(self.demo.brain.decide,
                                          Prompt([{'vec': v}], played=r.played))
        print(f'[floor {r.epoch}] prosody={ctrl} {(time.monotonic() - t0) * 1000:.0f}ms', flush=True)
        if self.mic is not mic or self.reply is not r or ctrl == mic.prosody_control:
            return
        mic.prosody_control = ctrl
        await self.send('floor', control=ctrl, source='prosody', provisional=True,
                        epoch=r.epoch, ms=round((time.monotonic()-mic.onset_at)*1000))

    def endpoint(self):
        pcm, mic, voice = bytes(self.pcm), self.mic, self.voiced
        self.pcm.clear()
        self.voiced = self.quiet = 0
        self.mic = None
        if mic is not None and voice >= .11 * RATE:
            task = self.spawn(self.transcribe(pcm, mic, self.asr_revision))
            self.input_jobs.add(task)
            task.add_done_callback(self.input_done)
        else:
            self.input_done(None)

    def input_done(self, task):
        self.input_jobs.discard(task)
        if not self.pcm and not self.input_jobs:
            self.input_clear.set()

    @staticmethod
    def _looks_like_echo(text, r):
        """Ignore the mic hearing Aiden: words already in his own output.

        Speaker bleed arrives as one or two half-recognised words, so a short
        transcript must be entirely his, while a longer one only needs half. The
        flat 0.6 threshold let a two-word echo become a "voice interruption".
        """
        words = re.findall(r"[a-z0-9']+", text.lower())
        if not words:
            return False
        own = set(re.findall(r"[a-z0-9']+", ' '.join(r.chunks.values()).lower()))
        if not own:
            return False
        hit = sum(1 for w in words if w in own)
        if len(words) <= 2:
            return hit == len(words)
        return hit / len(words) >= 0.5

    async def transcribe(self, pcm, mic, revision):
        async with self.end_lock:
            if revision != self.asr_revision:
                return
            res = await self.demo.input.call(audio_payload(pcm, 'asr'))
            text = res['text'].strip()
            if not text or revision != self.asr_revision:
                return
            overlap = mic.overlap
            if overlap and self._looks_like_echo(text, overlap):
                await self.send('floor', control='<|continue|>', source='echo of own speech',
                                text=text, epoch=overlap.epoch)
                return
            if overlap and is_backchannel(text):
                await self.send('floor', control='<|continue|>', source='acknowledgment only',
                                epoch=overlap.epoch, prosody_control=mic.prosody_control,
                                ms=round((time.monotonic()-mic.onset_at)*1000), asr_ms=res.get('ms'))
                return
            words = res.get('words') or []
            held, self.fragment = self.fragment, None
            if held and time.monotonic() - held['t'] <= FRAGMENT_MAX:
                text, words = f"{held['text']} {text}", held['words'] + words
            if is_fragment(text):
                if overlap and self.reply is overlap:
                    await self.cancel('voice interruption')   # "wait," still stops him at once
                frag = self.fragment = {'text': text, 'words': words, 't': time.monotonic()}
                await self.send('floor', control='<|wait|>', source='holding for the rest', text=text)
                self.spawn(self.flush_fragment(frag))
                return
            if overlap and STOP_REQUEST.fullmatch(utterance_text(text)):
                if self.reply is overlap:
                    await self.cancel('voice stop request')
                return
            if overlap and self.reply is overlap:
                await self.send('floor', control='<|yield|>', source='finalized spoken request',
                                epoch=overlap.epoch, prosody_control=mic.prosody_control,
                                ms=round((time.monotonic()-mic.onset_at)*1000))
            await self.send('user', text=text, asr_ms=res.get('ms'))
            await self.begin(text, words,
                             reason='voice interruption' if overlap else 'new request')

    async def flush_fragment(self, frag):
        """No continuation followed a held fragment: drop "wait", answer "no"/"okay"."""
        await asyncio.sleep(FRAGMENT_HOLD)
        if self.fragment is not frag or self.mic is not None or self.input_jobs:
            return   # consumed, or the user is still talking (that transcript will join it)
        self.fragment = None
        if ANSWER_WORDS.intersection(utterance_text(frag['text']).split()):
            await self.send('user', text=frag['text'])
            await self.begin(frag['text'], frag['words'])

    async def message(self, data):
        kind = data.get('type')
        r = self.reply
        if kind in ('stop', 'text'):
            self.fragment = None
            self.asr_revision += 1
            self.pcm.clear()
            self.mic = None
            self.pre.clear()
            self.voiced = self.quiet = 0
            self.input_done(None)
        if kind == 'stop':
            await self.cancel('Stop button')
        elif kind == 'text' and isinstance(data.get('text'), str):
            text = data['text'][:1500].strip()
            if text:
                await self.begin(text)
        elif kind in ('playing', 'played') and r and data.get('epoch') == r.epoch:
            seq = data.get('seq')
            if type(seq) is int and seq in r.chunks:
                if kind == 'playing':
                    r.playing.add(seq)
                    if self.mic and not self.mic.overlap:
                        self.mic.overlap = r
                elif seq not in r.heard:
                    r.playing.discard(seq)
                    r.heard[seq] = r.chunks[seq]
                    self.recent_playback = (time.monotonic(), r)
                    r.playback.set()
                    await self.finish(r)


class Demo:
    def __init__(self, page, ckpt, tool_delay, *, public_origin=None, access_code=None,
                 web_search=None, avatar_origin=None):
        self.page, self.ckpt, self.tool_delay = page, ckpt, tool_delay
        self.connection = None
        self.public_origin = public_origin
        self.access_code = access_code
        self.web_search = web_search
        self.session_key = (hmac.new(access_code.encode(), b'aiden-demo-cookie-v1', 'sha256').hexdigest()
                            if access_code else None)
        self.avatar = (AvatarSink(avatar_origin, self._avatar_relay, self._avatar_played)
                       if avatar_origin else None)

    async def _avatar_relay(self, packet, epoch):
        conn = self.connection
        if conn is None:
            return
        try:
            await conn.send_raw(struct.pack('<4sI', b'ADAV', epoch) + packet)
        except Exception as exc:
            LOG.warning('avatar relay stopped: %r', exc)

    async def _avatar_played(self, seq):
        conn = self.connection
        if conn:
            await conn.mark_played(seq)

    def authorized(self, request):
        return self.session_key is None or hmac.compare_digest(
            request.cookies.get(ACCESS_COOKIE, '').encode(), self.session_key.encode())

    def valid_origin(self, request):
        origin = request.headers.get('Origin')
        if self.public_origin:
            return origin == self.public_origin
        return not origin or urlsplit(origin).netloc == request.host

    async def health(self, _request):
        ready = all(not w.reader.done() for w in (self.input, self.tts))
        payload = {'ready': ready}
        if not self.public_origin:
            payload.update(ckpt=self.ckpt, warm_ms=self.brain.warm_ms)
        return web.json_response(payload, status=200 if ready else 503)

    async def index(self, request):
        return web.Response(text=self.page if self.authorized(request) else LOGIN,
                            content_type='text/html', headers={'Cache-Control': 'no-store'})

    async def access(self, request):
        if not self.access_code or not self.valid_origin(request):
            raise web.HTTPForbidden()
        data = await request.post()
        code = data.get('code')
        if not isinstance(code, str) or not hmac.compare_digest(
                code.strip().encode(), self.access_code.encode()):
            return web.Response(text=LOGIN.replace('</form>', '</form><p>Incorrect access code.</p>'),
                                status=403, content_type='text/html',
                                headers={'Cache-Control': 'no-store'})
        response = web.HTTPSeeOther('/', headers={'Cache-Control': 'no-store'})
        response.set_cookie(ACCESS_COOKIE, self.session_key, secure=True, httponly=True,
                            samesite='Strict', path='/')
        return response

    async def ws(self, request):
        if not self.authorized(request) or not self.valid_origin(request):
            raise web.HTTPForbidden()
        if self.connection:
            raise web.HTTPServiceUnavailable(text='Aiden already has an active demo session.')
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=16384)
        conn = self.connection = Connection(self, ws)
        try:
            await ws.prepare(request)
            await conn.send('state', state='listening')
            # Build facts for the page's debug panel (no paths or keys).
            brain = getattr(self, 'brain', None)
            await conn.send('hello', brain=dict(getattr(brain, 'info', {}) or {},
                                                warm_ms=getattr(brain, 'warm_ms', None)),
                            tts=dict(getattr(getattr(self, 'tts', None), 'info', {}) or {}),
                            asr=dict(getattr(getattr(self, 'input', None), 'info', {}) or {}),
                            avatar=bool(self.avatar), web_search=bool(self.web_search),
                            config={'lead_words': LEAD_WORDS, 'tts_ahead': AHEAD_CLAUSES,
                                    'thinker_yield': THINKER_YIELD})
            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    conn.pcm_frame(msg.data)
                elif msg.type == WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                    except ValueError:
                        continue
                    if isinstance(data, dict):
                        await conn.message(data)
        finally:
            if self.avatar:
                await self.avatar.cancel()
            if conn.reply:
                conn.reply.cancelled.set()
            pending = list(conn.finishing)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            self.connection = None
        return ws
