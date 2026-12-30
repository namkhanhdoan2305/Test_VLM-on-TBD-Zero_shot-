import argparse
import json
from pathlib import Path
from typing import Sequence

from src.eval.audit import export_error_cases_csv, render_summary_markdown
from src.eval.metrics_tbd import evaluate_predictions


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def run_score(
    items_path: Path,
    preds_paths: list[Path],
    out_dir: Path,
    n_boot: int = 1000,
    include_dev: bool = False,
    seed: int = 42,
) -> dict[str, dict]:
    items = read_jsonl(items_path)
    exclude_dev = not include_dev
    out_dir.mkdir(parents=True, exist_ok=True)
    results_by_tag: dict[str, dict] = {}
    for pred_path in preds_paths:
        tag = pred_path.stem
        preds = read_jsonl(pred_path)
        results_by_tag[tag] = evaluate_predictions(
            items,
            preds,
            exclude_dev=exclude_dev,
            n_boot=n_boot,
            seed=seed,
        )
        export_error_cases_csv(
            items,
            preds,
            out_dir / f"error_cases_{tag}.csv",
            exclude_dev=exclude_dev,
        )
    summary_md = render_summary_markdown(results_by_tag)
    (out_dir / "summary_tables.md").write_text(summary_md, encoding="utf-8")
    return results_by_tag


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate TBD VLM benchmark predictions across 3 splits."
    )
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--preds", type=Path, nargs="+", required=True)
    parser.add_argument("--out_dir", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--n_boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include_dev", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    results_by_tag = run_score(
        items_path=args.items,
        preds_paths=args.preds,
        out_dir=args.out_dir,
        n_boot=args.n_boot,
        include_dev=args.include_dev,
        seed=args.seed,
    )
    print(render_summary_markdown(results_by_tag))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
