"""Async GitHub REST API client for fetching closed issues and comments."""

import asyncio
from datetime import datetime, timezone
import re
import time
from typing import Any

import httpx

from bugmemory.schemas import Comment, Issue

_NEXT_LINK_RE = re.compile(r'<([^>]+)>;\s*rel="next"')


class GitHubAPIError(Exception):
    """Raised when the GitHub API returns an unrecoverable error or times out."""


class RateLimitError(GitHubAPIError):
    """Raised when GitHub API rate limits cannot be waited out within policy."""


def _parse_next_link(link_header: str | None) -> str | None:
    """Extract the `rel="next"` URL from a GitHub `Link` header, if present."""
    if not link_header:
        return None
    match = _NEXT_LINK_RE.search(link_header)
    return match.group(1) if match else None


def _is_rate_limit_response(response: httpx.Response) -> bool:
    """Return True if a response represents a GitHub primary or secondary rate limit."""
    if response.status_code == 429:
        return True
    if response.status_code == 403:
        remaining = response.headers.get("x-ratelimit-remaining")
        if remaining == "0" or "retry-after" in response.headers:
            return True
    return False


def _compute_rate_limit_wait(response: httpx.Response) -> tuple[float, str]:
    """Compute wait duration in seconds and a human-readable reset description."""
    retry_after = response.headers.get("retry-after")
    if retry_after is not None:
        try:
            wait_seconds = max(0.0, float(retry_after))
            return wait_seconds, f"retry-after={wait_seconds:.1f}s"
        except ValueError:
            pass

    reset_header = response.headers.get("x-ratelimit-reset")
    if reset_header is not None:
        try:
            reset_epoch = float(reset_header)
            wait_seconds = max(0.0, reset_epoch - time.time())
            reset_iso = datetime.fromtimestamp(reset_epoch, tz=timezone.utc).isoformat()
            return wait_seconds, f"resets at {reset_iso}"
        except ValueError:
            pass

    return 0.0, "reset time unknown"


class GitHubClient:
    """Async context manager wrapping `httpx.AsyncClient` for GitHub issue ingestion."""

    def __init__(
        self,
        *,
        token: str | None = None,
        api_base: str = "https://api.github.com",
        timeout_seconds: float = 15.0,
        max_retries: int = 3,
        max_rate_limit_wait_seconds: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_base = api_base.rstrip("/")
        self._max_retries = max_retries
        self._max_rate_limit_wait_seconds = max_rate_limit_wait_seconds

        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "bugmemory-ai/0.1",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"

        self._client = httpx.AsyncClient(
            headers=headers,
            timeout=httpx.Timeout(timeout_seconds),
            follow_redirects=True,
            transport=transport,
        )

    async def __aenter__(self) -> "GitHubClient":
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying HTTP connection pool."""
        await self._client.aclose()

    async def _get_with_retry(
        self,
        url: str,
        params: dict[str, str | int] | None = None,
    ) -> httpx.Response:
        """Execute a GET request with timeout, 5xx, and 403/429 rate-limit handling."""
        attempt = 0
        while True:
            try:
                response = await self._client.get(url, params=params)
            except httpx.TimeoutException as exc:
                if attempt >= self._max_retries:
                    raise GitHubAPIError(
                        f"Timed out requesting {url} after {attempt + 1} attempts"
                    ) from exc
                await asyncio.sleep(min(2.0**attempt, 8.0))
                attempt += 1
                continue
            except httpx.RequestError as exc:
                raise GitHubAPIError(f"Network error requesting {url}: {exc}") from exc

            if _is_rate_limit_response(response):
                wait_seconds, reset_desc = _compute_rate_limit_wait(response)
                if (
                    attempt >= self._max_retries
                    or wait_seconds > self._max_rate_limit_wait_seconds
                ):
                    raise RateLimitError(
                        f"GitHub rate limit hit (HTTP {response.status_code}) on {url}; "
                        f"{reset_desc}"
                    )
                await asyncio.sleep(wait_seconds)
                attempt += 1
                continue

            if 500 <= response.status_code < 600:
                if attempt >= self._max_retries:
                    raise GitHubAPIError(
                        f"GitHub server error HTTP {response.status_code} on {url} "
                        f"after {attempt + 1} attempts"
                    )
                await asyncio.sleep(min(2.0**attempt, 8.0))
                attempt += 1
                continue

            if response.status_code >= 400:
                raise GitHubAPIError(
                    f"GitHub API error HTTP {response.status_code} on {url}: "
                    f"{response.text[:300]}"
                )

            return response

    @staticmethod
    def _expect_json_list(response: httpx.Response, url: str) -> list[dict[str, Any]]:
        """Validate that a GitHub API list endpoint returned a JSON array."""
        try:
            payload: Any = response.json()
        except ValueError as exc:
            raise GitHubAPIError(
                f"Invalid JSON (HTTP {response.status_code}) from {url}: "
                f"{response.text[:300]}"
            ) from exc

        if not isinstance(payload, list):
            detail = (
                payload.get("message", str(payload))
                if isinstance(payload, dict)
                else str(payload)
            )
            raise GitHubAPIError(
                f"Expected a JSON list from {url} (HTTP {response.status_code}), "
                f"got {type(payload).__name__}: {str(detail)[:300]}"
            )
        return payload

    async def fetch_issue_comments(self, repo: str, issue_number: int, issue_id: int) -> list[Comment]:
        """Fetch all paginated comments for a single issue."""
        url: str | None = f"{self._api_base}/repos/{repo}/issues/{issue_number}/comments"
        params: dict[str, str | int] | None = {"per_page": 100}
        comments: list[Comment] = []

        while url is not None:
            response = await self._get_with_retry(url, params=params)
            payload = self._expect_json_list(response, url)
            comments.extend(
                Comment.from_github_payload(item, issue_id=issue_id) for item in payload
            )
            url = _parse_next_link(response.headers.get("link"))
            # Subsequent `Link` URLs already include query parameters.
            params = None

        return comments

    async def fetch_closed_issues(
        self,
        repo: str,
        limit: int = 50,
    ) -> tuple[list[Issue], int]:
        """Fetch up to `limit` closed non-PR issues and their comments from `repo`.

        Returns:
            A tuple of `(issues, prs_skipped)`.
        """
        if limit <= 0:
            return [], 0

        url: str | None = f"{self._api_base}/repos/{repo}/issues"
        params: dict[str, str | int] | None = {
            "state": "closed",
            "per_page": min(100, max(limit, 30)),
            "sort": "updated",
            "direction": "desc",
        }

        issues: list[Issue] = []
        prs_skipped = 0

        while url is not None and len(issues) < limit:
            response = await self._get_with_retry(url, params=params)
            payload = self._expect_json_list(response, url)

            for item in payload:
                # GitHub's /issues endpoint returns pull requests with this key set.
                if "pull_request" in item:
                    prs_skipped += 1
                    continue

                issue = Issue.from_github_payload(item, repo=repo)
                if issue.comments_count > 0:
                    issue.comments = await self.fetch_issue_comments(
                        repo=repo,
                        issue_number=issue.number,
                        issue_id=issue.id,
                    )
                issues.append(issue)

                if len(issues) >= limit:
                    break

            url = _parse_next_link(response.headers.get("link"))
            params = None

        return issues, prs_skipped
