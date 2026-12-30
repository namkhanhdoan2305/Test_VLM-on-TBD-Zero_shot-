import ast
import io
import tokenize
import unittest
from pathlib import Path


class TestNoCommentsOrDocstrings(unittest.TestCase):
    def test_zero_comments_and_docstrings_in_all_py_files(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        py_files = sorted(
            p
            for p in repo_root.rglob("*.py")
            if ".git" not in p.parts and ".venv" not in p.parts
        )
        self.assertGreater(len(py_files), 0)
        violations: list[str] = []
        for path in py_files:
            source = path.read_text(encoding="utf-8")
            rel = path.relative_to(repo_root)
            for tok in tokenize.generate_tokens(io.StringIO(source).readline):
                if tok.type == tokenize.COMMENT:
                    violations.append(f"{rel}:{tok.start[0]} comment: {tok.string}")
            tree = ast.parse(source, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(
                    node,
                    (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef),
                ):
                    if node.body:
                        first = node.body[0]
                        if (
                            isinstance(first, ast.Expr)
                            and isinstance(first.value, ast.Constant)
                            and isinstance(first.value.value, str)
                        ):
                            violations.append(
                                f"{rel}:{first.lineno} docstring in {type(node).__name__}"
                            )
        self.assertEqual(violations, [], msg="\n".join(violations))


if __name__ == "__main__":
    unittest.main()
