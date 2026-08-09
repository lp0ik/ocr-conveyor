import json
import shutil
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
from docling.document_converter import DocumentConverter, PdfFormatOption, ImageFormatOption
from docling_core.types.doc import ImageRefMode

from .preprocess import is_raster_image, preprocess_image


SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg"}


def create_converter() -> DocumentConverter:
    """Create the Docling converter used by the OCR pipeline."""
    options = PdfPipelineOptions()
    options.do_ocr = True
    options.do_formula_enrichment = True
    options.generate_picture_images = True

    # The original implementation used RapidOcrOptions.
    options.ocr_options = RapidOcrOptions()

    format_options = {
        InputFormat.PDF: PdfFormatOption(pipeline_options=options),
        InputFormat.IMAGE: ImageFormatOption(pipeline_options=options),
    }

    return DocumentConverter(format_options=format_options)


def process_document(
    file_path: str | Path,
    output_dir: str | Path,
    converter: DocumentConverter | None = None,
) -> tuple[str, dict]:
    """
    Convert a PDF/image into Markdown and structured JSON.

    Images are stored in a separate <stem>_assets directory and referenced
    from Markdown using relative paths.
    """
    source = Path(file_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    if source.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {source.suffix}")

    converter = converter or create_converter()

    temporary_file = None
    target = str(source)

    try:
        if is_raster_image(source):
            temporary_file = preprocess_image(str(source))
            target = temporary_file

        result = converter.convert(target)
        document = result.document

        assets_dir = output / f"{source.stem}_assets"
        assets_dir.mkdir(parents=True, exist_ok=True)

        markdown_path = output / f"{source.stem}.md"

        document.save_as_markdown(
            filename=markdown_path,
            image_mode=ImageRefMode.REFERENCED,
            artifacts_dir=assets_dir,
        )

        document_dict = document.export_to_dict()
        json_path = output / f"{source.stem}.json"

        with json_path.open("w", encoding="utf-8") as file:
            json.dump(document_dict, file, ensure_ascii=False, indent=2)

        markdown = markdown_path.read_text(encoding="utf-8")
        return markdown, document_dict

    finally:
        if temporary_file:
            Path(temporary_file).unlink(missing_ok=True)


def process_directory(
    input_dir: str | Path,
    output_dir: str | Path,
) -> list[Path]:
    """Process all supported documents in a directory."""
    input_path = Path(input_dir)
    converter = create_converter()
    processed = []

    for source in sorted(input_path.iterdir()):
        if not source.is_file() or source.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        process_document(source, output_dir, converter=converter)
        processed.append(source)

    return processed
