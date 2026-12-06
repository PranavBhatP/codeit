def word_count(text: str) -> int:
    cleaned = " ".join(text.strip().lower().split())
    return len(cleaned.split()) if cleaned else 0


def slugify(text: str) -> str:
    cleaned = " ".join(text.strip().lower().split())
    return cleaned.replace(" ", "-")


def same_phrase(a: str, b: str) -> bool:
    left = " ".join(a.strip().lower().split())
    right = " ".join(b.strip().lower().split())
    return left == right
