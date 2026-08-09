import argparse
from pathlib import Path

from .document_pipeline import process_directory, process_document
from .llm_reporter import generate_report_from_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Scientific document OCR + local Ollama report pipeline"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    process = subparsers.add_parser("process", help="OCR and structure documents")
    process.add_argument("input", type=Path)
    process.add_argument("--output", type=Path, default=Path("data/output"))

    report = subparsers.add_parser("report", help="Generate reports from Markdown")
    report.add_argument("input", type=Path)
    report.add_argument("--output", type=Path, default=None)
    report.add_argument("--model", default=None)

    run = subparsers.add_parser("run", help="OCR documents and generate reports")
    run.add_argument("input", type=Path)
    run.add_argument("--output", type=Path, default=Path("data/output"))
    run.add_argument("--model", default=None)

    return parser


def main() -> None:
    args = build_parser().parse_args()

    if args.command == "process":
        if args.input.is_file():
            process_document(args.input, args.output)
            print(f"Processed: {args.input}")
        else:
            files = process_directory(args.input, args.output)
            print(f"Processed documents: {len(files)}")

    elif args.command == "report":
        output_dir = args.output or args.input / "reports"

        markdown_files = (
            [args.input]
            if args.input.is_file()
            else sorted(args.input.glob("*.md"))
        )

        for markdown in markdown_files:
            report = generate_report_from_file(
                markdown, output_dir, model_name=args.model
            )
            print(f"Report: {report}")

    elif args.command == "run":
        if args.input.is_file():
            process_document(args.input, args.output)
        else:
            process_directory(args.input, args.output)

        report_dir = args.output / "reports"
        markdown_files = sorted(args.output.glob("*.md"))

        for markdown in markdown_files:
            report = generate_report_from_file(
                markdown, report_dir, model_name=args.model
            )
            print(f"Report: {report}")


if __name__ == "__main__":
    main()
