"""Prompt registry (`P3-T01`, `P3-T05`, `P3-T07`).

Prompts are code, not data: each entry carries its version, the permission that lets a caller use
it, and the variables it needs. Version and permission travelling with the text means a prompt
can never be used by someone who lacks the underlying right, and an audit entry can name exactly
which prompt produced an answer.
"""

from __future__ import annotations

from dataclasses import dataclass

from neatsprint_lib.errors import ApiError

from neatsprint_ai.providers.base import ChatMessage

SYSTEM_PROMPT = (
    "You are NeatSprint's assistant. Answer only from the project data the caller is allowed to "
    "see. Never invent items, people or numbers. If the data does not answer the question, say so "
    "and name what is missing. Never write anything: proposals are drafts the user confirms."
)


@dataclass(frozen=True, slots=True)
class Prompt:
    id: str
    version: str
    description: str
    permission: str
    template: str
    variables: tuple[str, ...]


PROMPTS: dict[str, Prompt] = {
    "ask": Prompt(
        id="ask",
        version="3",
        description="Answer a question over the caller's permitted project data.",
        permission="ai:use",
        template=(
            "Answer the user's question using only the numbered sources below. Cite the sources "
            "you use as [1], [2] at the end of the sentence they support, and only when numbered "
            "sources exist. If the sources do not "
            "contain the answer, say what is missing. If no project data has been indexed, say "
            "exactly that instead of listing unrelated sources, and never invent a project.\n"
            "When facts are supplied below, they are computed by the platform: use their numbers "
            "as given and do not recalculate or second-guess them.\n\n"
            "Sources:\n{context}\n\n"
            "Facts from the system (numbers are authoritative):\n{facts}\n\n"
            "Question: {question}"
        ),
        variables=("context", "question", "facts"),
    ),
    "work_summary": Prompt(
        id="work_summary",
        version="1",
        description="Summarise the caller's own logged work for a period.",
        permission="work:log:view_own",
        template=(
            "Summarise the work below for the {period} period in at most five sentences: what was "
            "done, what is still open, and anything that looks blocked. Cite item ids where the "
            "data provides them.\n\n{entries}"
        ),
        variables=("period", "entries"),
    ),
    "standup": Prompt(
        id="standup",
        version="1",
        description="Draft a daily scrum post from the caller's own work.",
        permission="work:log:view_own",
        template=(
            "Draft a short daily scrum post from the activity below, with exactly these three "
            "headings: Yesterday, Today, Blockers. One line each, plain sentences, no invented "
            "detail.\n\n{activity}"
        ),
        variables=("activity",),
    ),
    "backlog_draft": Prompt(
        id="backlog_draft",
        version="1",
        description="Draft a backlog item for the user to confirm before it is written.",
        permission="task:item:create",
        template=(
            "Draft one backlog item from this request. Reply with JSON only, no prose, shape: "
            '{{"title": string (<= 120 chars), "description": string (markdown, <= 1200 chars), '
            '"acceptance_criteria": [string], "estimate_points": number|null, '
            '"priority": "LOW"|"MEDIUM"|"HIGH"|"URGENT"}}.\n\n'
            "Request: {brief}"
        ),
        variables=("brief",),
    ),
}


def get_prompt(prompt_id: str) -> Prompt:
    prompt = PROMPTS.get(prompt_id)
    if prompt is None:
        raise ApiError(404, "prompt_unknown", f"'{prompt_id}' is not a known prompt.")
    return prompt


def render(prompt: Prompt, values: dict[str, str]) -> list[ChatMessage]:
    """Fill the template and return the provider message list.

    Missing variables are a programming error, not a user error: the surface that selected the
    prompt must supply them, so this fails loudly with a 422.
    """
    missing = [name for name in prompt.variables if name not in values]
    if missing:
        raise ApiError(
            422,
            "prompt_variables_missing",
            f"Prompt '{prompt.id}' needs: {', '.join(missing)}.",
        )
    body = prompt.template.format(**{name: values[name] for name in prompt.variables})
    return [
        ChatMessage(role="system", content=SYSTEM_PROMPT),
        ChatMessage(role="user", content=f"[prompt {prompt.id} v{prompt.version}]\n{body}"),
    ]


def catalogue() -> list[dict[str, str]]:
    """What the UI and the audit viewer can offer, without exposing the text."""
    return [
        {
            "id": prompt.id,
            "version": prompt.version,
            "description": prompt.description,
            "permission": prompt.permission,
        }
        for prompt in PROMPTS.values()
    ]
