import ast
import unittest
from pathlib import Path


class StandaloneImportTests(unittest.TestCase):
    def test_engine_has_no_comfyui_imports(self):
        engine_root = Path(__file__).resolve().parents[1] / "engine"
        forbidden = {"comfy", "folder_paths"}
        violations = []
        for source in engine_root.rglob("*.py"):
            tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [item.name.split(".")[0] for item in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module.split(".")[0]]
                for name in names:
                    if name in forbidden:
                        violations.append(f"{source.relative_to(engine_root)}:{node.lineno}: {name}")
        self.assertEqual(violations, [], "Standalone engine imported ComfyUI modules: " + "; ".join(violations))


if __name__ == "__main__":
    unittest.main()
