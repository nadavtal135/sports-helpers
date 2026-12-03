"""Gateway calls are retried on passing failures (5xx, 429, dropped connection) but not on a
timeout, which may already have been billed. No network: a fake client raises the errors."""

import httpx
import openai
import pytest

from basketball.src.providers import gateway as bb_gateway
from running.src.providers import gateway as run_gateway

REQUEST = httpx.Request("POST", "https://example.invalid/v1/chat/completions")


def status(code):
    return openai.APIStatusError("error", response=httpx.Response(code, request=REQUEST), body=None)


class FakeClient:
    def __init__(self, failures):
        self.failures, self.calls = list(failures), 0
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        return "reply"


@pytest.fixture(params=[run_gateway, bb_gateway], ids=["running", "basketball"])
def provider(request, monkeypatch):
    module = request.param
    waits = []
    monkeypatch.setattr(module.time, "sleep", waits.append)
    p = module.GatewayProvider("test-key", base_url="https://example.invalid/v1", timeout=5)
    p.waits = waits
    return p


@pytest.mark.parametrize("failure", [status(502), status(503), status(429),
                                     openai.APIConnectionError(request=REQUEST)])
def test_passing_failures_are_retried(provider, failure):
    provider._client = FakeClient([failure, failure])
    assert provider._create(model="m") == "reply"
    assert provider._client.calls == 3 and len(provider.waits) == 2


def test_rate_limits_wait_longer(provider):
    provider._client = FakeClient([status(429)])
    provider._create(model="m")
    assert provider.waits == [10]


@pytest.mark.parametrize("failure", [status(400), status(401), status(404),
                                     openai.APITimeoutError(request=REQUEST)])
def test_other_failures_are_not_retried(provider, failure):
    provider._client = FakeClient([failure])
    with pytest.raises(type(failure)):
        provider._create(model="m")
    assert provider._client.calls == 1 and provider.waits == []


def test_gives_up_after_four_attempts(provider):
    provider._client = FakeClient([status(502)] * 5)
    with pytest.raises(openai.APIStatusError):
        provider._create(model="m")
    assert provider._client.calls == 4
