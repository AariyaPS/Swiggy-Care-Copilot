
import re

NO_POLICY_MESSAGE = "No policy found for this question."


def mock_llm(prompt):
    """
    Deterministic mock language model.
    Uses only the first retrieved policy section.
    """

    context_match = re.search(
        r"RETRIEVED_CONTEXT_START\s*(.*?)\s*RETRIEVED_CONTEXT_END",
        prompt,
        flags=re.DOTALL
    )

    if not context_match:
        return NO_POLICY_MESSAGE

    context = context_match.group(1).strip()

    if not context:
        return NO_POLICY_MESSAGE

    first_section = re.search(
        r"\[(P\d+)\]\s*(.*?)(?=\n\[(?:P\d+)\]|\Z)",
        context,
        flags=re.DOTALL
    )

    if not first_section:
        return NO_POLICY_MESSAGE

    policy_id = first_section.group(1)
    policy_text = first_section.group(2).strip()

    if not policy_text:
        return NO_POLICY_MESSAGE

    # Remove the Markdown policy heading, if present.
    policy_text = re.sub(
        r"^##\s*P\d+\s*-\s*",
        "",
        policy_text
    )

    policy_text = re.sub(r"\s+", " ", policy_text).strip()

    words = policy_text.split()
    answer_text = " ".join(words[:75])

    return f"{answer_text} [{policy_id}]"
