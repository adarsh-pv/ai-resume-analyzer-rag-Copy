"""Development-only mock AI clients implementing ingestion, analyzer, and chat protocols.

These deterministic implementations allow testing FastAPI, PostgreSQL/pgvector, and React
without OpenAI API credits. Mock embeddings use lexical token hashing and do NOT validate
real semantic retrieval quality.
"""

from collections.abc import Sequence
import hashlib
import math
import re

from app.models.enums import MessageRole
from app.schemas.analysis import (
    ATSReview,
    ImprovementSuggestion,
    LLMResumeEvaluation,
    ResumeOverview,
    RubricBreakdown,
    RubricCriterion,
    SkillCategory,
    SkillsAnalysis,
    StrengthItem,
)
from app.services.llm_utils import (
    JOB_DESCRIPTION_EVAL_MAX_CHARS,
    RESUME_EVAL_MAX_CHARS,
    prepare_untrusted_text,
)

MOCK_ANALYZER_MODEL_NAME = "mock-ai-resume-evaluator"
MOCK_EMBEDDING_MODEL_NAME = "mock-lexical-hash"

_TOKEN_RE = re.compile(r"[a-z0-9_+#.-]+")
_YEARS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:\+\s*)?(?:years?|yrs?)\b", re.IGNORECASE)
_METRIC_RE = re.compile(r"(?:\b\d+(?:\.\d+)?%|\$\d[\d,]*|\b\d+(?:\.\d+)?x\b|\b\d+\s*(?:ms|sec|s|users|requests|pdfs)\b)", re.IGNORECASE)
_EXCERPT_RE = re.compile(
    r"(\[Excerpt \d+[^\]]*\])\s*<untrusted_document_content[^>]*>\s*(.*?)\s*</untrusted_document_content>",
    re.DOTALL,
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_URL_RE = re.compile(
    r"(?:https?://\S+|www\.\S+|\b(?:linkedin|github|gitlab)\.com/\S+)",
    re.IGNORECASE,
)
_PHONE_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\+?\d[\d\s().-]{6,}\d)(?!\d)")
_CONTACT_LABEL_RE = re.compile(
    r"\b(?:email|e-mail|phone|mobile|tel|linkedin|github|portfolio|address)\s*:",
    re.IGNORECASE,
)
_ROLE_OR_EXPERIENCE_HINT_RE = re.compile(
    r"\b(?:engineer|developer|architect|analyst|manager|lead|consultant|intern|"
    r"assistant|specialist|accountant|director|built|developed|designed|implemented|"
    r"managed|led|created|maintained|experience|years?|yrs?)\b",
    re.IGNORECASE,
)

_SECTION_ALIASES: dict[str, str] = {
    "projects": "projects",
    "project": "projects",
    "key projects": "projects",
    "personal projects": "projects",
    "academic projects": "projects",
    "selected projects": "projects",
    "experience": "experience",
    "work experience": "experience",
    "professional experience": "experience",
    "employment": "experience",
    "employment history": "experience",
    "work history": "experience",
    "career history": "experience",
    "summary": "summary",
    "professional summary": "summary",
    "profile": "summary",
    "career summary": "summary",
    "objective": "summary",
    "career objective": "summary",
    "about": "summary",
    "about me": "summary",
    "skills": "skills",
    "technical skills": "skills",
    "key skills": "skills",
    "core competencies": "skills",
    "core competencies / key skills": "skills",
    "skills & competencies": "skills",
    "education": "education",
    "academic background": "education",
    "educational qualification": "education",
    "educational qualifications": "education",
    "certifications": "other",
    "certificates": "other",
    "licenses & certifications": "other",
    "achievements": "other",
    "awards": "other",
    "publications": "other",
    "languages": "other",
    "interests": "other",
    "hobbies": "other",
    "volunteering": "other",
    "references": "other",
}


def _clean_item_line(line: str) -> str:
    stripped = line.strip().lstrip("•◦▪▫–—-*").strip()
    return " ".join(stripped.split())


def _parse_section_line(line: str) -> tuple[str | None, str | None]:
    """Identify a recognized resume section heading and any inline trailing content."""
    cleaned = re.sub(r"^[#*\s]+", "", line.strip())
    cleaned = re.sub(r"[*\s]+$", "", cleaned)
    if not cleaned:
        return None, None

    if ":" in cleaned:
        prefix, remainder = cleaned.split(":", 1)
        normalized_prefix = " ".join(prefix.lower().split())
        section_key = _SECTION_ALIASES.get(normalized_prefix)
        if section_key is not None:
            return section_key, remainder.strip() or None

    normalized = " ".join(cleaned.rstrip(":").lower().split())
    section_key = _SECTION_ALIASES.get(normalized)
    if section_key is not None:
        return section_key, None
    return None, None


def _split_resume_sections(lines: Sequence[str]) -> tuple[dict[str, list[str]], bool]:
    """Group resume lines under recognized section keys without retaining heading lines."""
    sections: dict[str, list[str]] = {}
    current_section: str | None = None
    saw_recognized_heading = False

    for raw_line in lines:
        section_key, inline_content = _parse_section_line(raw_line)
        if section_key is not None:
            saw_recognized_heading = True
            current_section = section_key
            if inline_content:
                sections.setdefault(current_section, []).append(inline_content)
            continue

        target = current_section or "_preamble"
        sections.setdefault(target, []).append(raw_line)

    return sections, saw_recognized_heading


def _is_phone_like(text: str) -> bool:
    for match in _PHONE_CANDIDATE_RE.finditer(text):
        candidate = match.group(0)
        digit_count = sum(ch.isdigit() for ch in candidate)
        # Distinguish genuine 8+ digit phone numbers from date ranges like "2024 - 2025"
        if digit_count >= 9 or (candidate.startswith("+") and digit_count >= 8):
            return True
    return False


def _is_contact_line(line: str) -> bool:
    if (
        _EMAIL_RE.search(line)
        or _URL_RE.search(line)
        or _CONTACT_LABEL_RE.search(line)
        or _is_phone_like(line)
    ):
        return True
    return False


def _looks_like_name_or_header_line(line: str) -> bool:
    cleaned = _clean_item_line(line)
    if not cleaned:
        return True
    if _ROLE_OR_EXPERIENCE_HINT_RE.search(cleaned):
        return False
    words = cleaned.split()
    has_digits = any(ch.isdigit() for ch in cleaned)
    # Typical standalone name / city line (e.g. "ANAGHA EV" or "Bangalore, India")
    return len(words) <= 4 and not has_digits and "." not in cleaned


def _extract_projects(sections: dict[str, list[str]]) -> list[str]:
    """Extract clean non-empty lines inside the PROJECTS section, or [] if missing."""
    project_lines = sections.get("projects", [])
    extracted: list[str] = []
    for raw_line in project_lines:
        if _is_contact_line(raw_line):
            continue
        cleaned = _clean_item_line(raw_line)
        if cleaned:
            extracted.append(cleaned)
        if len(extracted) >= 6:
            break
    return extracted


def _extract_experience_highlights(
    lines: Sequence[str],
    sections: dict[str, list[str]],
    *,
    has_recognized_headings: bool,
) -> list[str]:
    """Extract employer, role, date, and achievement highlights while skipping contact headers."""
    explicit_experience = sections.get("experience", [])
    if explicit_experience:
        highlights: list[str] = []
        for raw_line in explicit_experience:
            if _is_contact_line(raw_line):
                continue
            cleaned = _clean_item_line(raw_line)
            if cleaned:
                highlights.append(cleaned)
            if len(highlights) >= 6:
                break
        return highlights

    # Fallback when no explicit EXPERIENCE section exists:
    # inspect SUMMARY/PROFILE (if structured) or non-header lines (if unstructured),
    # keeping only lines with real role/experience/action content.
    fallback_candidates = (
        sections.get("summary", [])
        if has_recognized_headings
        else [
            line
            for idx, line in enumerate(lines)
            if not (idx < 3 and _looks_like_name_or_header_line(line))
        ]
    )
    highlights = []
    for raw_line in fallback_candidates:
        if _is_contact_line(raw_line):
            continue
        cleaned = _clean_item_line(raw_line)
        if cleaned and _ROLE_OR_EXPERIENCE_HINT_RE.search(cleaned):
            highlights.append(cleaned)
        if len(highlights) >= 6:
            break
    return highlights

_SKILL_CATALOG: dict[str, list[str]] = {
    "Languages": ["Python", "TypeScript", "JavaScript", "SQL", "Java", "Go", "C++"],
    "Backend & Frameworks": ["FastAPI", "Django", "Flask", "React", "Node.js", "Next.js"],
    "Databases & Vector": ["PostgreSQL", "pgvector", "Redis", "MongoDB", "MySQL", "SQLAlchemy"],
    "AI & Retrieval": ["LangChain", "OpenAI", "RAG", "Embeddings", "PyTorch", "Scikit-learn"],
    "Cloud & DevOps": ["Docker", "Kubernetes", "AWS", "GCP", "Git", "CI/CD", "Linux"],
}


def _find_matching_skills(text: str) -> dict[str, list[str]]:
    lowered = text.lower()
    found: dict[str, list[str]] = {}
    for category, candidates in _SKILL_CATALOG.items():
        matched: list[str] = []
        for skill in candidates:
            token = skill.lower()
            pattern = rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])"
            if re.search(pattern, lowered):
                matched.append(skill)
        if matched:
            found[category] = matched
    return found


def _extract_experience_years(text: str) -> float | None:
    matches = [float(val) for val in _YEARS_RE.findall(text)]
    if not matches:
        return None
    best = max(matches)
    return best if best <= 60 else None


class MockEmbeddingClient:
    """Deterministic lexical-hash embedding provider for dev/DB plumbing tests only.

    Note: Hash vectors only reflect exact token overlap and do NOT capture semantic meaning.
    """

    def __init__(self, dimensions: int = 1536) -> None:
        self._dimensions = dimensions

    @property
    def model_name(self) -> str:
        """Identifier distinguishing mock hash vectors from real semantic embeddings."""
        return MOCK_EMBEDDING_MODEL_NAME

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate unit-normalized deterministic vectors of the configured dimension."""
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dimensions
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec

        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "big") % self._dimensions
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]


class MockResumeEvaluatorClient:
    """Heuristic mock resume evaluator clearly tagged as [MOCK_AI]."""

    @property
    def model_name(self) -> str:
        return MOCK_ANALYZER_MODEL_NAME

    @property
    def max_resume_chars(self) -> int:
        return RESUME_EVAL_MAX_CHARS

    @property
    def max_job_description_chars(self) -> int:
        return JOB_DESCRIPTION_EVAL_MAX_CHARS

    def evaluate(
        self,
        *,
        resume_text: str,
        job_description_text: str | None = None,
    ) -> LLMResumeEvaluation:
        """Build a deterministic [MOCK_AI] rubric evaluation from extracted resume text."""
        resume_text, _, _, _ = prepare_untrusted_text(
            resume_text,
            max_chars=self.max_resume_chars,
        )
        if job_description_text is not None:
            job_description_text, _, _, _ = prepare_untrusted_text(
                job_description_text,
                max_chars=self.max_job_description_chars,
            )
        lines = [line.strip() for line in resume_text.splitlines() if line.strip()]
        sections, has_recognized_headings = _split_resume_sections(lines)
        extracted_projects = _extract_projects(sections)
        extracted_experience = _extract_experience_highlights(
            lines,
            sections,
            has_recognized_headings=has_recognized_headings,
        )
        word_count = len(resume_text.split())
        matched_skills = _find_matching_skills(resume_text)
        flat_skills = [skill for skills in matched_skills.values() for skill in skills]
        metrics_found = _METRIC_RE.findall(resume_text)
        exp_years = _extract_experience_years(resume_text)

        missing_role_skills: list[str] = []
        if job_description_text:
            jd_skills = _find_matching_skills(job_description_text)
            resume_set = {s.lower() for s in flat_skills}
            missing_role_skills = [
                skill
                for skills in jd_skills.values()
                for skill in skills
                if skill.lower() not in resume_set
            ]

        has_experience = any(k in resume_text.lower() for k in ("experience", "engineer", "developer"))
        has_education = any(k in resume_text.lower() for k in ("education", "b.tech", "bachelor", "master", "university", "degree"))
        has_projects = any(k in resume_text.lower() for k in ("project", "built", "developed", "implemented"))

        clarity_score = 16 if word_count >= 80 else 12
        structure_score = 16 if len(lines) >= 6 else 12
        tech_score = min(19, 10 + len(flat_skills))
        metrics_score = min(18, 11 + len(metrics_found) * 2)
        completeness_score = 11 + (3 if has_experience else 0) + (3 if has_education else 0) + (3 if has_projects else 0)

        categories = [
            SkillCategory(category=cat, skills=skills)
            for cat, skills in matched_skills.items()
        ] or [SkillCategory(category="General", skills=["Communication", "Problem Solving"])]

        improvements: list[ImprovementSuggestion] = []
        if len(metrics_found) < 2:
            improvements.append(
                ImprovementSuggestion(
                    area="Measurable achievements",
                    issue="[MOCK_AI] Few quantified impact metrics were detected in the resume text.",
                    suggestion="Add concrete numbers (latency %, users served, throughput, or cost savings) to project and role bullets.",
                    original_excerpt=lines[1] if len(lines) > 1 else (lines[0] if lines else ""),
                    rewritten_example="Built FastAPI + pgvector document service handling 500+ PDFs/day with <250ms p95 search latency.",
                )
            )
        if missing_role_skills:
            improvements.append(
                ImprovementSuggestion(
                    area="Target role keywords",
                    issue=f"[MOCK_AI] Target job description mentions skills not spotted in resume: {', '.join(missing_role_skills[:5])}.",
                    suggestion="Include truthful experience or projects demonstrating these skills if applicable.",
                )
            )
        if not has_projects:
            improvements.append(
                ImprovementSuggestion(
                    area="Projects section",
                    issue="[MOCK_AI] No dedicated project section keywords were detected.",
                    suggestion="Add a concise Projects section highlighting architecture choices and measurable results.",
                )
            )
        if not improvements:
            improvements.append(
                ImprovementSuggestion(
                    area="Bullet precision",
                    issue="[MOCK_AI] Sample review check: verify each bullet opens with a strong action verb and outcome.",
                    suggestion="Keep top 3 bullets per role focused on engineering impact.",
                )
            )

        strengths = [
            StrengthItem(
                title="[MOCK_AI] Technical stack visibility",
                detail=f"Detected {len(flat_skills)} technical keywords across {len(categories)} category group(s).",
                evidence=", ".join(flat_skills[:6]) if flat_skills else "Resume text extracted cleanly.",
            )
        ]
        if metrics_found:
            strengths.append(
                StrengthItem(
                    title="[MOCK_AI] Quantified outcomes present",
                    detail="Resume includes measurable numbers or scale indicators.",
                    evidence=", ".join(metrics_found[:4]),
                )
            )

        return LLMResumeEvaluation(
            rubric_breakdown=RubricBreakdown(
                clarity=RubricCriterion(
                    score=clarity_score,
                    explanation="[MOCK_AI] Heuristic estimate from extracted word count and line structure.",
                    evidence=lines[:1],
                ),
                structure=RubricCriterion(
                    score=structure_score,
                    explanation=f"[MOCK_AI] Observed {len(lines)} non-empty lines across the resume.",
                    evidence=[],
                ),
                technical_relevance=RubricCriterion(
                    score=tech_score,
                    explanation=f"[MOCK_AI] Matched {len(flat_skills)} catalog technical keywords.",
                    evidence=flat_skills[:5],
                ),
                measurable_achievements=RubricCriterion(
                    score=metrics_score,
                    explanation=f"[MOCK_AI] Detected {len(metrics_found)} numeric metric pattern(s).",
                    evidence=metrics_found[:3],
                ),
                completeness=RubricCriterion(
                    score=completeness_score,
                    explanation="[MOCK_AI] Checked presence of experience, education, and project indicators.",
                    evidence=[],
                ),
            ),
            experience_years=exp_years,
            overview=ResumeOverview(
                summary=(
                    f"[MOCK_AI] Development mock evaluation of extracted resume text "
                    f"({word_count} words, {len(flat_skills)} catalog skills matched). "
                    f"Enable real OpenAI credits and set MOCK_AI=false for genuine LLM analysis."
                ),
                experience_highlights=extracted_experience,
                education=[line for line in lines if any(w in line.lower() for w in ("university", "b.tech", "bachelor", "master", "college", "degree"))][:3]
                or ["[MOCK_AI] Check education section formatting."],
                projects=extracted_projects,
                skills_summary=f"[MOCK_AI] Matched skills: {', '.join(flat_skills) if flat_skills else 'none from mock catalog'}.",
            ),
            skills_analysis=SkillsAnalysis(
                categories=categories,
                missing_role_skills=missing_role_skills,
            ),
            strengths=strengths,
            improvement_suggestions=improvements,
            ats_review=ATSReview(
                formatting_checks=[
                    "[MOCK_AI] Text extraction succeeded cleanly, indicating machine-readable text.",
                    "[MOCK_AI] Keep standard section headings (Experience, Skills, Projects, Education).",
                ],
                keyword_suggestions=missing_role_skills[:6] or ["FastAPI", "PostgreSQL", "REST APIs"],
                readability_notes=(
                    "[MOCK_AI] Simulated ATS readability check only. "
                    "Switch MOCK_AI=false with an OpenAI API key for real LLM feedback."
                ),
            ),
        )


class MockChatResponderClient:
    """Deterministic RAG responder quoting retrieved pgvector excerpts with a [MOCK_AI] label."""

    def generate_answer(
        self,
        *,
        system_prompt: str,
        history: Sequence[tuple[MessageRole, str]],
        user_prompt: str,
    ) -> str:
        """Format a grounded [MOCK_AI] reply from the retrieved chunk excerpts in user_prompt."""
        del system_prompt  # Unused in deterministic mock responder
        excerpts = _EXCERPT_RE.findall(user_prompt)
        turn_note = f" (history turns: {len(history)})" if history else ""

        if not excerpts:
            return (
                "[MOCK_AI] No document excerpts were supplied in the prompt. "
                "Note: MOCK_AI uses lexical hash embeddings, not real semantic retrieval."
            )

        bullets = []
        for header, body in excerpts[:3]:
            compact = " ".join(body.split())
            if len(compact) > 220:
                compact = compact[:217].rstrip() + "..."
            bullets.append(f"- {header}: {compact}")

        return (
            f"[MOCK_AI] Simulated RAG response{turn_note} from retrieved document chunks:\n"
            + "\n".join(bullets)
            + "\n\nNote: Mock lexical-hash vectors test PostgreSQL/pgvector plumbing only "
            "and do not validate real semantic retrieval quality."
        )
