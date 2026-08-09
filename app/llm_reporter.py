from pathlib import Path

from llama_index.llms.ollama import Ollama

from .config import settings


REPORT_PROMPT = """Ты анализируешь структурированное представление научной статьи
или технического документа в формате Markdown.

Составь краткий аналитический отчет на русском языке в 1–2 абзаца.

Сфокусируйся на:
- основной цели документа или исследования;
- ключевых выводах, результатах и метриках;
- наиболее важных технических деталях.

Пиши только связный текст отчета. Не добавляй вводные фразы вроде
«Вот ваш отчет» или «Конечно, я помогу».

Документ:
---
{document}
---
"""


def create_llm(model_name: str | None = None) -> Ollama:
    return Ollama(
        model=model_name or settings.ollama_model,
        base_url=settings.ollama_host,
        temperature=0.1,
        request_timeout=360.0,
    )


def generate_report(markdown_text: str, model_name: str | None = None) -> str:
    """Generate a short report using a local Ollama model."""
    llm = create_llm(model_name)
    response = llm.complete(REPORT_PROMPT.format(document=markdown_text))
    return response.text.strip()


def generate_report_from_file(
    markdown_path: str | Path,
    report_dir: str | Path,
    model_name: str | None = None,
) -> Path:
    markdown_path = Path(markdown_path)
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    markdown = markdown_path.read_text(encoding="utf-8")
    report = generate_report(markdown, model_name=model_name)

    output_path = report_dir / f"{markdown_path.stem}_report.txt"
    output_path.write_text(report, encoding="utf-8")
    return output_path
