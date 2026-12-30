"""Offline unit tests for `bugmemory.github_client` using `httpx.MockTransport`."""

import time
from typing import Any

import httpx
import pytest

from bugmemory.github_client import (
    GitHubAPIError,
    GitHubClient,
    RateLimitError,
    _parse_next_link,
)


def _issue_payload(
    issue_id: int,
    number: int,
    *,
    comments: int = 0,
    is_pr: bool = False,
) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": issue_id,
        "number": number,
        "title": f"Issue {number}",
        "body": f"Body for issue {number}",
        "state": "closed",
        "labels": [{"name": "bug"}],
        "user": {"login": "alice"},
        "created_at": "2026-01-01T10:00:00Z",
        "updated_at": "2026-01-02T10:00:00Z",
        "closed_at": "2026-01-02T10:00:00Z",
        "html_url": f"https://github.com/tiangolo/sqlmodel/issues/{number}",
        "comments": comments,
    }
    if is_pr:
        data["pull_request"] = {"url": "https://api.github.com/repos/x/y/pulls/1"}
    return data


def _comment_payload(comment_id: int, issue_number: int) -> dict[str, Any]:
    return {
        "id": comment_id,
        "user": {"login": "bob"},
        "body": f"Comment {comment_id}",
        "created_at": "2026-01-01T11:00:00Z",
        "updated_at": "2026-01-01T11:00:00Z",
        "html_url": f"https://github.com/tiangolo/sqlmodel/issues/{issue_number}#issuecomment-{comment_id}",
    }


def test_parse_next_link() -> None:
    header = (
        '<https://api.github.com/repos/a/b/issues?page=2>; rel="next", '
        '<https://api.github.com/repos/a/b/issues?page=5>; rel="last"'
    )
    assert _parse_next_link(header) == "https://api.github.com/repos/a/b/issues?page=2"
    assert _parse_next_link('<https://api.github.com/repos/a/b/issues?page=1>; rel="prev"') is None
    assert _parse_next_link(None) is None


async def test_fetch_closed_issues_paginates_skips_prs_and_fetches_comments() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        page = request.url.params.get("page", "1")

        if path == "/repos/tiangolo/sqlmodel/issues":
            if page == "1":
                return httpx.Response(
                    200,
                    json=[
                        _issue_payload(1, 10, comments=1),
                        _issue_payload(2, 11, is_pr=True),
                    ],
                    headers={
                        "Link": '<https://api.github.com/repos/tiangolo/sqlmodel/issues?page=2>; rel="next"'
                    },
                )
            return httpx.Response(
                200,
                json=[_issue_payload(3, 12, comments=0)],
            )

        if path == "/repos/tiangolo/sqlmodel/issues/10/comments":
            if page == "1":
                return httpx.Response(
                    200,
                    json=[_comment_payload(1001, 10)],
                    headers={
                        "Link": '<https://api.github.com/repos/tiangolo/sqlmodel/issues/10/comments?page=2>; rel="next"'
                    },
                )
            return httpx.Response(200, json=[_comment_payload(1002, 10)])

        return httpx.Response(404)

    async with GitHubClient(transport=httpx.MockTransport(handler)) as client:
        issues, prs_skipped = await client.fetch_closed_issues("tiangolo/sqlmodel", limit=5)

    assert prs_skipped == 1
    assert [i.number for i in issues] == [10, 12]
    assert [c.id for c in issues[0].comments] == [1001, 1002]
    assert issues[1].comments == []


async def test_retries_on_timeout_then_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    sleep_calls: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)

    monkeypatch.setattr("bugmemory.github_client.asyncio.sleep", fake_sleep)

    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(200, json=[_issue_payload(1, 10)])

    async with GitHubClient(
        max_retries=2,
        transport=httpx.MockTransport(handler),
    ) as client:
        issues, _ = await client.fetch_closed_issues("tiangolo/sqlmodel", limit=5)

    assert len(issues) == 1
    assert attempts == 2
    assert sleep_calls == [1.0]


async def test_handles_429_rate_limit_by_sleeping_and_retrying(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleep_calls: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)

    monkeypatch.setattr("bugmemory.github_client.asyncio.sleep", fake_sleep)

    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "2"})
        return httpx.Response(200, json=[_issue_payload(1, 10)])

    async with GitHubClient(
        max_retries=2,
        max_rate_limit_wait_seconds=10.0,
        transport=httpx.MockTransport(handler),
    ) as client:
        issues, _ = await client.fetch_closed_issues("tiangolo/sqlmodel", limit=5)

    assert len(issues) == 1
    assert sleep_calls == [2.0]


async def test_raises_rate_limit_error_on_403_when_reset_exceeds_cap() -> None:
    future_reset = str(int(time.time()) + 3600)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": future_reset},
            json={"message": "API rate limit exceeded"},
        )

    async with GitHubClient(
        max_rate_limit_wait_seconds=5.0,
        transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(RateLimitError, match="403"):
            await client.fetch_closed_issues("tiangolo/sqlmodel", limit=5)


async def test_fails_fast_on_404() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(404, json={"message": "Not Found"})

    async with GitHubClient(
        max_retries=3,
        transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(GitHubAPIError, match="404"):
            await client.fetch_closed_issues("missing/repo", limit=5)

    assert calls == 1


async def test_follows_301_redirect_for_moved_repo() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/repos/tiangolo/sqlmodel/issues":
            return httpx.Response(
                301,
                headers={"Location": "https://api.github.com/repos/fastapi/sqlmodel/issues"},
                json={"message": "Moved Permanently"},
            )
        if request.url.path == "/repos/fastapi/sqlmodel/issues":
            return httpx.Response(200, json=[_issue_payload(7, 77)])
        return httpx.Response(404)

    async with GitHubClient(transport=httpx.MockTransport(handler)) as client:
        issues, prs_skipped = await client.fetch_closed_issues("tiangolo/sqlmodel", limit=5)

    assert prs_skipped == 0
    assert [i.number for i in issues] == [77]


async def test_raises_clear_error_on_non_list_json_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": "Moved Permanently"})

    async with GitHubClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(GitHubAPIError, match=r"200.*Moved Permanently"):
            await client.fetch_closed_issues("tiangolo/sqlmodel", limit=5)
