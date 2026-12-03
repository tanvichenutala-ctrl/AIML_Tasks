import pytest
from pydantic import ValidationError

from ai_lab.ticket import SupportTicket


def test_valid_ticket_normalizes_fields() -> None:
    ticket = SupportTicket(
        ticket_id="INC-101",
        email="Learner@Example.com",
        priority=3,
        tags=[" Laptop ", "URGENT", ""],
    )
    assert ticket.email == "learner@example.com"
    assert ticket.tags == ["laptop", "urgent"]


def test_priority_must_be_between_one_and_five() -> None:
    with pytest.raises(ValidationError):
        SupportTicket(
            ticket_id="INC-102",
            email="learner@example.com",
            priority=6,
        )


def test_email_requires_at_separator() -> None:
    with pytest.raises(ValidationError):
        SupportTicket(
            ticket_id="INC-103",
            email="invalid",
            priority=2,
        )


def test_ticket_id_minimum_length() -> None:
    with pytest.raises(ValidationError):
        SupportTicket(ticket_id="X", email="a@b", priority=1)


def test_default_tags_are_independent() -> None:
    first = SupportTicket(ticket_id="INC-104", email="a@b", priority=1)
    second = SupportTicket(ticket_id="INC-105", email="b@c", priority=1)
    first.tags.append("first")
    assert second.tags == []


def test_model_serializes_to_json() -> None:
    ticket = SupportTicket(ticket_id="INC-106", email="a@b", priority=1)
    assert '"ticket_id":"INC-106"' in ticket.model_dump_json()


def test_tags_are_lowercased_and_trimmed() -> None:
    ticket = SupportTicket(
        ticket_id="INC-107", email="a@b", priority=1, tags=["  VPN  "]
    )
    assert ticket.tags == ["vpn"]


def test_whitespace_only_tag_is_removed() -> None:
    ticket = SupportTicket(
        ticket_id="INC-108", email="a@b", priority=1, tags=["   "]
    )
    assert ticket.tags == []
