"""Find what a dependency bump breaks in prime-rl by comparing the Python sources of two versions.

    uv run --no-project python -I skills/bump-deps/check_bump.py <package> <old> <new> [--src DIR ...]

`old` and `new` are each a wheel or a directory that holds the package (e.g. `.venv/lib/python3.12/site-packages`).

1. Removed names: identifiers in the old sources and not in the new ones that a prime-rl file mentioning the package
   uses, and imports that no longer resolve. A name that moved off one class but still exists on another is missed.
2. Patched targets: every function prime-rl replaces (`X.attr = f`, `setattr(X, "attr", f)`) or overrides in a
   subclass, with the parameters of the old target, the new target and the replacement.
"""

import argparse
import ast
import copy
import os
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = [REPO / "src/prime_rl", REPO / "packages/prime-rl-configs/src/prime_rl"]
IDENTIFIER = re.compile(r"[A-Za-z_]\w*")
FUNCTION = (ast.FunctionDef, ast.AsyncFunctionDef)


def read_sources(path: Path, package: str) -> dict[str, str]:
    """File path -> source of each Python file of `package`."""
    if path.is_dir():
        files = {p.relative_to(path).as_posix(): p.read_text() for p in (path / package).rglob("*.py")}
    else:
        with zipfile.ZipFile(path) as wheel:
            names = [n for n in wheel.namelist() if n.startswith(f"{package}/") and n.endswith(".py")]
            files = {name: wheel.read(name).decode() for name in names}
    if not files:
        raise SystemExit(f"{path} holds no Python sources of {package}")
    return files


def nested_statements(body: list[ast.stmt]):
    """The statements of a scope, including those in its if/try/with/for blocks, in source order."""
    for stmt in body:
        yield stmt
        if isinstance(stmt, (*FUNCTION, ast.ClassDef)):
            continue
        for block in ("body", "handlers", "orelse", "finalbody"):
            for child in getattr(stmt, block, []):
                yield from nested_statements(child.body if isinstance(child, ast.ExceptHandler) else [child])


def import_bindings(stmt: ast.stmt, module: str, is_package: bool) -> dict[str, str]:
    """Local name -> dotted path bound by an import statement in `module`."""
    if isinstance(stmt, ast.Import):
        return {a.asname or a.name.split(".")[0]: a.name if a.asname else a.name.split(".")[0] for a in stmt.names}
    if isinstance(stmt, ast.ImportFrom):
        base = stmt.module or ""
        if stmt.level:
            parts = module.split(".")
            parent = parts[: len(parts) - stmt.level + is_package]
            base = ".".join([*parent, *([stmt.module] if stmt.module else [])])
        return {a.asname or a.name: f"{base}.{a.name}" for a in stmt.names}
    return {}


def dotted(node: ast.AST) -> str | None:
    """`a.b.c` as a string, also for a subscripted `a.b.c[T]`."""
    if isinstance(node, ast.Subscript):
        return dotted(node.value)
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute) and (base := dotted(node.value)):
        return f"{base}.{node.attr}"
    return None


class Package:
    """Resolves dotted paths in a package's sources, through re-exports and base classes."""

    def __init__(self, files: dict[str, str]):
        self.sources: dict[str, str] = {}
        self.packages: set[str] = set()
        for file, text in files.items():
            module = file.removesuffix(".py").removesuffix("/__init__").replace("/", ".")
            self.sources[module] = text
            if file.endswith("/__init__.py"):
                self.packages.add(module)
        self.scopes: dict[str, dict[str, ast.AST | str]] = {}

    def scope(self, module: str) -> dict[str, ast.AST | str]:
        if module not in self.scopes:
            names: dict[str, ast.AST | str] = {}
            for stmt in nested_statements(ast.parse(self.sources[module]).body):
                names.update(import_bindings(stmt, module, module in self.packages))
                names.update(definitions(stmt))
            self.scopes[module] = names
        return self.scopes[module]

    def identifiers(self) -> set[str]:
        names = {part for module in self.sources for part in module.split(".")}
        for text in self.sources.values():
            names.update(identifiers(ast.parse(text)))
        return names

    def definitions(self) -> set[str]:
        """Names the package defines: modules, functions, classes, parameters, module or class attributes, and
        names that a module imports, which others can reach as its attributes."""
        names = {part for module in self.sources for part in module.split(".")}
        for text in self.sources.values():
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, (*FUNCTION, ast.ClassDef)):
                    names.add(node.name)
                elif isinstance(node, ast.arg):
                    names.add(node.arg)
                elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
                    names.add(node.attr)
            for stmt in nested_statements(tree.body):
                names.update(definitions(stmt))
                names.update(import_bindings(stmt, "", False))
                if isinstance(stmt, ast.ClassDef):
                    for member in nested_statements(stmt.body):
                        names.update(definitions(member))
        return names

    def resolve(self, path: str, depth: int = 0) -> tuple[ast.AST | str | None, str]:
        """The definition at `path` and the module that holds it; a module resolves to its name, a miss to None."""
        if path in self.sources:
            return path, path
        base, _, name = path.rpartition(".")
        if not base or depth > 20:
            return None, ""
        owner, module = self.resolve(base, depth + 1)
        if isinstance(owner, str):
            found = self.scope(module).get(name)
            return self.resolve(found, depth + 1) if isinstance(found, str) else self.follow(found, module, depth)
        if isinstance(owner, ast.ClassDef):
            for stmt in nested_statements(owner.body):
                if name in (members := definitions(stmt)):
                    return members[name], module
            for parent in owner.bases:
                found = self.resolve(f"{self.absolute(dotted(parent) or '', module)}.{name}", depth + 1)
                if found[0] is not None:
                    return found
        return None, ""

    def absolute(self, path: str, module: str) -> str:
        """The full path of an expression `a.b` in `module`."""
        head, _, rest = path.partition(".")
        target = self.scope(module).get(head)
        return ".".join(filter(None, [target if isinstance(target, str) else f"{module}.{head}", rest]))

    def follow(self, found: ast.AST | None, module: str, depth: int) -> tuple[ast.AST | str | None, str]:
        """The target of an alias `Name = other.Name`; any other definition as it is."""
        if isinstance(found, ast.Assign) and (path := dotted(found.value)):
            target = self.resolve(self.absolute(path, module), depth + 1)
            if target[0] is not None:
                return target
        return found, module


def definitions(stmt: ast.stmt) -> dict[str, ast.AST]:
    """Names a statement defines, apart from imports."""
    if isinstance(stmt, (*FUNCTION, ast.ClassDef)):
        return {stmt.name: stmt}
    targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target] if isinstance(stmt, ast.AnnAssign) else []
    return {
        node.id: stmt
        for target in targets
        for node in ast.walk(target)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }


def identifiers(tree: ast.AST) -> dict[str, int]:
    """Every identifier in `tree`, also inside string constants (`getattr(x, "name")`), with its first line."""
    found: dict[str, int] = {}
    for node in ast.walk(tree):
        names: list[str] = []
        for field in ("id", "attr", "arg", "name", "asname", "module"):
            if isinstance(value := getattr(node, field, None), str):
                names += value.split(".")
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and IDENTIFIER.fullmatch(node.value):
            names.append(node.value)
        for name in names:
            found.setdefault(name, getattr(node, "lineno", 0))
    return found


def defined_names(tree: ast.AST) -> set[str]:
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, (*FUNCTION, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store) and dotted(node.value) == "self":
            names.add(node.attr)
    return names


@dataclass
class Patch:
    where: str
    target: str
    """Dotted path in the package"""
    replacement: ast.AST | None
    override: bool = False
    """A method of a prime-rl subclass rather than an assignment"""


class PatchFinder:
    """Collects a file's imports from the package, its assignments to attributes of the package's modules and classes
    (following local aliases), and the methods of its subclasses of the package's classes."""

    def __init__(self, package: str, file: str, module: str, trees: dict[str, ast.Module]):
        self.package, self.file, self.module, self.trees = package, file, module, trees
        self.scopes: list[dict[str, list]] = []
        self.patches: list[Patch] = []
        self.imports: dict[str, int] = {}

    def values(self, node: ast.AST) -> list:
        """What an expression may be: dotted paths, function definitions or string constants."""
        if isinstance(node, ast.Constant):
            return [node.value]
        if isinstance(node, ast.Name):
            return next((scope[node.id] for scope in reversed(self.scopes) if node.id in scope), [])
        if isinstance(node, ast.Attribute):
            return [f"{base}.{node.attr}" for base in self.values(node.value) if isinstance(base, str)]
        if isinstance(node, ast.Subscript):
            return self.values(node.value)
        if isinstance(node, (ast.Tuple, ast.List)):
            return [value for item in node.elts for value in self.values(item)]
        if isinstance(node, ast.Call) and node.args:
            name = dotted(node.func) or ""
            if name == "getattr" and len(node.args) > 1:
                return [f"{b}.{a}" for b in self.values(node.args[0]) for a in self.values(node.args[1])]
            if name in ("staticmethod", "classmethod", "property"):
                return self.values(node.args[0])
        return []

    def record(self, node: ast.stmt, target: str, value: ast.AST) -> None:
        if not target.startswith(f"{self.package}.") or target.rpartition(".")[2].startswith("_prime"):
            return
        name = target.rpartition(".")[2]
        candidates = self.values(value)
        # A loop over names pairs each name with the function of the same name.
        paired = [c for c in candidates if isinstance(c, str) and c.rpartition(".")[2] == name]
        replacement = next(iter(paired or candidates), None)
        if isinstance(replacement, str):
            module, _, function = replacement.rpartition(".")
            tree = self.trees.get(module)
            replacement = (
                next((s for s in tree.body if isinstance(s, FUNCTION) and s.name == function), None) if tree else None
            )
        self.patches.append(Patch(f"{self.file}:{node.lineno}", target, replacement))

    def package_bases(self, cls: ast.ClassDef) -> list[str]:
        """The imported bases of a class, also through base classes in the same file."""
        bases = []
        for value in [value for node in cls.bases for value in self.values(node)]:
            if isinstance(value, ast.ClassDef) and value is not cls:
                bases += self.package_bases(value)
            elif isinstance(value, str):
                bases.append(value)
        return bases

    def record_overrides(self, cls: ast.ClassDef) -> None:
        for base in self.package_bases(cls):
            if base.startswith(f"{self.package}."):
                for method in cls.body:
                    if isinstance(method, FUNCTION):
                        where = f"{self.file}:{method.lineno}"
                        self.patches.append(Patch(where, f"{base}.{method.name}", method, override=True))

    def visit_scope(self, node: ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None:
        scope: dict[str, list] = {}
        self.scopes.append(scope)
        for stmt in nested_statements(node.body):
            bindings = import_bindings(stmt, self.module, False)
            scope.update({name: [path] for name, path in bindings.items()})
            for path in [a.name for a in stmt.names] if isinstance(stmt, ast.Import) else bindings.values():
                if path.split(".")[0] == self.package:
                    self.imports.setdefault(path, stmt.lineno)
            if isinstance(stmt, (*FUNCTION, ast.ClassDef)):
                scope[stmt.name] = [stmt]
                if isinstance(stmt, ast.ClassDef):
                    self.record_overrides(stmt)
            elif isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Name):
                scope[stmt.target.id] = self.values(stmt.iter)
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        scope[target.id] = self.values(stmt.value)
                    elif isinstance(target, ast.Attribute):
                        for path in self.values(target):
                            self.record(stmt, path, stmt.value)
            elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                call = stmt.value
                if dotted(call.func) == "setattr" and len(call.args) == 3:
                    for base in self.values(call.args[0]):
                        for name in self.values(call.args[1]):
                            if isinstance(base, str) and isinstance(name, str):
                                self.record(stmt, f"{base}.{name}", call.args[2])
        for stmt in nested_statements(node.body):
            if isinstance(stmt, (*FUNCTION, ast.ClassDef)):
                self.visit_scope(stmt)
        self.scopes.pop()


def parameters(function: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """The parameter list without annotations."""
    args = copy.deepcopy(function.args)
    for node in ast.walk(args):
        if isinstance(node, ast.arg):
            node.annotation = None
    return f"({ast.unparse(args)})"


def code(function: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """The whole function except its docstring, so that a docstring edit is no change."""
    body = function.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    parts = [*function.decorator_list, function.args, function.returns or ast.Pass(), *body]
    return type(function).__name__ + "".join(ast.dump(node) for node in parts)


def section(title: str, lines: list[str]) -> None:
    print(f"\n## {title}: {len(lines)}")
    for line in lines:
        print(line)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("package", help="import name, e.g. vllm")
    parser.add_argument("old", type=Path, help="wheel or site-packages directory")
    parser.add_argument("new", type=Path, help="wheel or site-packages directory")
    parser.add_argument("--src", type=Path, nargs="+", default=SRC, help="prime_rl package directories to check")
    args = parser.parse_args()

    old, new = Package(read_sources(args.old, args.package)), Package(read_sources(args.new, args.package))

    files: dict[str, tuple[str, ast.Module]] = {}
    users = []
    for root in args.src:
        for path in sorted(root.resolve().rglob("*.py")):
            module = ".".join(path.relative_to(root.resolve().parent).with_suffix("").parts)
            text = path.read_text()
            files[module] = (os.path.relpath(path), ast.parse(text))
            if args.package in text.lower():
                users.append(module)
    trees = {module: tree for module, (_, tree) in files.items()}
    own = {name for tree in trees.values() for name in defined_names(tree)}

    gone = old.definitions() - new.identifiers()
    audit, removed, shadowed, imports, patches = [], [], [], [], []
    for module in users:
        file, tree = files[module]
        for name, line in sorted(identifiers(tree).items(), key=lambda item: item[1]):
            if name in gone:
                (shadowed if name in own else removed).append(f"{file}:{line}  {name}")
        finder = PatchFinder(args.package, file, module, trees)
        finder.visit_scope(tree)
        patches += finder.patches
        if finder.imports or finder.patches:
            audit.append(file)
        for path, line in finder.imports.items():
            if old.resolve(path)[0] is not None and new.resolve(path)[0] is None:
                imports.append(f"{file}:{line}  {path}")

    missing, unknown, fixed, forwarding, rewritten = [], [], [], [], []
    for patch in patches:
        before, after = old.resolve(patch.target)[0], new.resolve(patch.target)[0]
        entry = f"{patch.where}  {patch.target}"
        if after is None:
            if before is not None:
                missing.append(entry)
            elif not patch.override:
                unknown.append(entry)
        elif isinstance(before, FUNCTION) and isinstance(after, FUNCTION):
            if parameters(before) != parameters(after):
                entry += f"\n    old  {parameters(before)}\n    new  {parameters(after)}"
                if isinstance(patch.replacement, FUNCTION):
                    entry += f"\n    ours {parameters(patch.replacement)}"
                    forwards = patch.replacement.args.vararg and patch.replacement.args.kwarg
                    (forwarding if forwards else fixed).append(entry)
                else:
                    fixed.append(entry)
            elif code(before) != code(after):
                rewritten.append(entry)

    section(f"Files that import or patch {args.package}", audit)
    section("Removed names prime-rl uses", removed)
    section("Removed names prime-rl uses and also defines (often a false alarm)", shadowed)
    section("Imports that no longer resolve", imports)
    section("Patched or overridden targets that are gone", missing)
    section(
        "Patched or overridden targets in neither version (nothing upstream calls them unless our code does)", unknown
    )
    section("Patched or overridden targets with changed parameters, replacement has a fixed parameter list", fixed)
    section(
        "Patched or overridden targets with changed parameters, replacement forwards *args and **kwargs", forwarding
    )
    section("Patched or overridden targets with the same parameters and a changed body", rewritten)


if __name__ == "__main__":
    main()
