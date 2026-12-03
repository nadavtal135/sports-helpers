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


# ── a failed long job resumes: pieces received before the failure are cached ──

def test_failed_long_job_resumes_where_it_stopped(tmp_path):
    import dataclasses

    from running import pipeline, sample, settings
    from running.src.cache import Cache
    from running.src.providers.fixture import FixtureProvider

    class Flaky(FixtureProvider):
        def __init__(self, fail_at=None):
            super().__init__()
            self.calls, self.fail_at = [], fail_at

        def pose(self, video, **kw):
            self.calls.append(kw["ctx"]["source_offset"])
            if len(self.calls) == self.fail_at:
                raise openai.APIConnectionError(request=REQUEST)
            return super().pose(video, **kw)

    clip = sample.make_sample(tmp_path / "run.mp4")
    s = dataclasses.replace(settings.Settings(), pose_chunk_seconds=4.0)
    cache = Cache(tmp_path / "cache")
    first = Flaky(fail_at=2)
    with pytest.raises(openai.APIConnectionError):
        pipeline.run(clip, tmp_path / "a", settings=s, gateway=settings.Gateway(), provider=first, cache=cache)
    again = Flaky()
    r = pipeline.run(clip, tmp_path / "b", settings=s, gateway=settings.Gateway(), provider=again, cache=cache)
    assert first.calls[0] not in again.calls                    # the piece received before is reused
    assert again.calls[0] == first.calls[1]                     # it continues with the failed piece
    assert r["summary"]["cadence_spm"]


def test_failure_messages_say_a_retry_continues():
    from webapp.worker import _friendly
    assert "Try again continues from there" in _friendly(openai.APIConnectionError(request=REQUEST))
    assert "Try again continues from there" in _friendly(status(502))
    assert "rejected the API key" in _friendly(openai.AuthenticationError(
        "bad key", response=httpx.Response(401, request=REQUEST), body=None))
