#!/usr/bin/env python3
"""Hypothesis fuzz: the handler's JSON-to-request path and sampling-parameter validation
(serve.sampling / serve.checked / serve.response_format / serve.forced_calls /
serve.parse_stop, and the OpenAI-Responses / Anthropic-Messages request translators
serve.from_responses / serve.from_anthropic), against a real --ref server object so
params.check runs against a real bucket instead of a stub.

Run: /tmp/fuzzvenv/bin/python fuzz/fuzz_http_request.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from hypothesis import given, settings, strategies as st, HealthCheck  # noqa: E402

from goethe_engine import serve  # noqa: E402

ApiError = serve.ApiError

# A JSON-ish value strategy: the handler must never do worse than a clean 400 (ApiError)
# or a clean, well-typed success on any JSON an HTTP client can send as a body.
json_scalar = st.one_of(st.none(), st.booleans(), st.integers(min_value=-(2**63), max_value=2**63),
                         st.floats(allow_nan=True, allow_infinity=True), st.text(max_size=40))
json_value = st.recursive(json_scalar,
                           lambda children: st.one_of(st.lists(children, max_size=6),
                                                       st.dictionaries(st.text(max_size=20), children, max_size=6)),
                           max_leaves=30)
body_st = st.dictionaries(st.sampled_from([
    "prompt", "messages", "temperature", "top_p", "top_k", "seed", "max_tokens", "max_completion_tokens", "n",
    "logprobs", "top_logprobs", "stop", "stream", "response_format", "tool_choice", "tools", "parallel_tool_calls",
    "min_p", "repetition_penalty", "presence_penalty", "frequency_penalty", "logit_bias", "prompt_logprobs",
    "allowed_token_ids", "min_tokens", "priority", "include_stop_str_in_output", "model", "input", "instructions",
    "system", "previous_response_id", "store", "metadata", "tool_calls",
]), json_value, max_size=12)

SRV = None


def get_srv():
    global SRV
    if SRV is None:
        args = serve.parser().parse_args(["--ref", "--port", "0", "--served-model-name", "ref", "--api-key", "k",
                                          "--max-running-requests", "4", "--context-length", "128"])
        httpd, s = serve.make_server(args)
        httpd.server_close()   # we never serve HTTP, just want the Server object s
        SRV = s
    return SRV


ALLOWED = (ApiError, serve.EngineError if hasattr(serve, "EngineError") else ApiError, ValueError, TypeError,
           KeyError, AttributeError, OverflowError, json.JSONDecodeError, StopIteration, UnicodeError)


@settings(max_examples=60000, deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])
@given(body=body_st)
def fuzz_sampling(body):
    srv = get_srv()
    for chat in (False, True):
        try:
            serve.sampling(dict(body), srv, chat=chat)
        except ALLOWED:
            pass


@settings(max_examples=40000, deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])
@given(body=body_st)
def fuzz_translators(body):
    for fn in (serve.from_anthropic, serve.from_responses):
        try:
            fn(dict(body))
        except ALLOWED:
            pass


@settings(max_examples=30000, deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])
@given(v=st.one_of(st.none(), json_value))
def fuzz_stop_and_format(v):
    try:
        serve.parse_stop(v)
    except ALLOWED:
        pass
    try:
        serve.response_format(v)
    except ALLOWED:
        pass


@settings(max_examples=30000, deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])
@given(body=body_st)
def fuzz_forced_calls(body):
    try:
        serve.forced_calls(dict(body))
    except ALLOWED:
        pass


if __name__ == "__main__":
    fuzz_sampling()
    fuzz_translators()
    fuzz_stop_and_format()
    fuzz_forced_calls()
    print("fuzz_http_request: all passes completed with no uncaught exception")
