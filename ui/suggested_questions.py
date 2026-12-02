import re
import streamlit as st

from langchain_text_splitters import RecursiveCharacterTextSplitter

from core.qa import generate_with_fallback

QUESTIONS_CHUNK_SIZE = 10000
QUESTIONS_CHUNK_OVERLAP = 300
MAX_QUESTION_SECTIONS = 3
QUESTIONS_PER_SECTION = 3
MAX_QUESTION_WORDS = 15


def _get_document_sections(pages: list[dict]) -> list[str]:
    """Split the complete PDF text into manageable sections."""

    page_texts = [
        f"[Page {page['page']}]\n{page['text'].strip()}"
        for page in pages
        if page.get("text", "").strip()
    ]

    if not page_texts:
        raise ValueError("The PDF contains no extractable text.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=QUESTIONS_CHUNK_SIZE,
        chunk_overlap=QUESTIONS_CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )

    return splitter.split_text("\n\n".join(page_texts))


def _select_representative_sections(
    sections: list[str],
    max_sections: int = MAX_QUESTION_SECTIONS,
) -> list[str]:
    """Select up to 3 evenly spaced sections from the document."""

    if not sections:
        return []

    if len(sections) <= max_sections:
        return sections

    if max_sections == 1:
        return [sections[len(sections) // 2]]

    indexes = [
        round(index * (len(sections) - 1) / (max_sections - 1))
        for index in range(max_sections)
    ]

    return [sections[index] for index in indexes]


def _parse_questions(response: str) -> list[str]:
    """Keep only actual, unique question lines."""

    questions = []
    seen = set()

    for line in response.splitlines():
        line = line.strip()

        if not line:
            continue

        line = re.sub(
            r"^(?:[-•*]|\d+[.)])\s*",
            "",
            line,
        ).strip()

        if not line.endswith("?"):
            continue

        normalized = line.casefold()

        if normalized not in seen:
            seen.add(normalized)
            questions.append(line)

    return questions


def _generate_section_questions(section: str) -> list[str]:
    """Generate short candidate questions from one PDF section."""

    prompt = f"""
Generate exactly 3 short and useful questions from this PDF section.

Requirements:
- Use ONLY information in this section.
- Questions must be specific and answerable from the section.
- Keep each question simple, direct, and preferably 8-12 words.
- Do not exceed 15 words per question.
- Avoid long, compound, or multi-part questions.
- Cover important facts or ideas.
- Avoid repetitive questions.
- Do not answer the questions.
- Return one question per line.
- Every question must end with a question mark (?).
- Do not add headings, introductions or explanations.

PDF SECTION:

{section}
""".strip()

    result = generate_with_fallback(prompt)
    response = result.get("answer", "")

    if not isinstance(response, str) or not response.strip():
        raise ValueError("Question generation returned an empty response.")

    questions = _parse_questions(response)

    if not questions:
        raise ValueError("No valid questions were generated for a PDF section.")

    return questions[:QUESTIONS_PER_SECTION]


def _select_final_questions(candidate_questions: list[str]) -> list[str]:
    """Select exactly 3 concise and diverse questions."""

    if len(candidate_questions) < 3:
        raise ValueError("Not enough candidate questions were generated.")

    candidates_text = "\n".join(f"- {question}" for question in candidate_questions)

    prompt = f"""
Select exactly 3 of the most useful and diverse questions
from the candidate questions below.

Requirements:
- Select only questions from the candidate list.
- Do not invent new questions.
- Do not rewrite, expand, or lengthen the selected questions.
- Prefer short, simple, and direct questions.
- Avoid repetitive or overlapping questions.
- Prefer questions covering different important parts of the PDF.
- Return one question per line.
- Every question must end with a question mark (?).
- Do not add numbering, headings or explanations.

CANDIDATE QUESTIONS:

{candidates_text}
""".strip()

    result = generate_with_fallback(prompt)
    response = result.get("answer", "")

    if not isinstance(response, str) or not response.strip():
        raise ValueError("Final question selection returned an empty response.")

    selected_questions = _parse_questions(response)

    # Keep only questions that exactly match the candidate list.
    candidate_lookup = {
        question.casefold(): question for question in candidate_questions
    }

    valid_questions = []
    seen = set()

    for question in selected_questions:
        normalized = question.casefold()

        if normalized in candidate_lookup and normalized not in seen:
            seen.add(normalized)
            valid_questions.append(candidate_lookup[normalized])

        if len(valid_questions) == 3:
            break

    # If the model changes wording or returns fewer valid questions,
    # fill the remaining slots using the original candidates.
    if len(valid_questions) < 3:
        for question in candidate_questions:
            normalized = question.casefold()

            if normalized not in seen:
                seen.add(normalized)
                valid_questions.append(question)

            if len(valid_questions) == 3:
                break

    return valid_questions[:3]


def generate_suggested_questions(pages: list[dict]) -> list[str]:
    """Generate 3 short questions from representative PDF sections."""

    if not pages:
        raise ValueError("No PDF content is available.")

    sections = _get_document_sections(pages)

    selected_sections = _select_representative_sections(
        sections,
        MAX_QUESTION_SECTIONS,
    )

    candidate_questions = []

    for section in selected_sections:
        questions = _generate_section_questions(section)
        candidate_questions.extend(questions)

    if len(candidate_questions) < 3:
        raise ValueError("Not enough candidate questions were generated.")

    return _select_final_questions(candidate_questions)


def render_suggested_questions(pages: list[dict], file_hash: str):
    """Generate, cache and return suggested questions."""

    questions_key = f"suggested_questions_{file_hash}"

    if questions_key not in st.session_state:
        st.session_state[questions_key] = None

    if st.session_state[questions_key] is None:
        try:
            with st.spinner("Generating suggested questions..."):
                questions = generate_suggested_questions(pages)

            st.session_state[questions_key] = questions

        except Exception as error:
            # Cache failure too, preventing repeated API calls on reruns.
            st.session_state[questions_key] = []
            st.warning(f"Could not generate suggested questions: {error}")

    return st.session_state[questions_key]
