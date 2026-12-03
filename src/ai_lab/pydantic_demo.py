from pydantic import ValidationError

from ai_lab.ticket import SupportTicket


def main() -> None:
    good = {
        "ticket_id": "INC-101",
        "email": "Learner@example.com",
        "priority": 3,
        "tags": [" Laptop ", "URGENT", ""],
    }
    ticket = SupportTicket.model_validate(good)
    print("VALID TICKET")
    print(ticket.model_dump_json(indent=2))

    bad = {
        "ticket_id": "X",
        "email": "not-an-email",
        "priority": 8,
    }
    try:
        SupportTicket.model_validate(bad)
    except ValidationError as exc:
        print("\nEXPECTED VALIDATION ERRORS")
        print(exc)


if __name__ == "__main__":
    main()
