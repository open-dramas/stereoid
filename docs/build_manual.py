#!/usr/bin/env python
"""Build the Stereoid HTML user manual.

The manual consists of the Markdown guide pages in this directory, rendered
to HTML, and one reference page per function or method that is reachable from
the forward-model and inversion entry points. Reachability is determined by a
static call-graph walk over the ``stereoid`` source tree, so no package
imports (and no data) are needed.

Usage
-----
    python docs/build_manual.py

Output is written next to this script: ``index.html``, one ``.html`` file per
guide page, ``api/`` for the function reference, and ``assets/``.
"""

import ast
import html
import os
import re
import shutil
import warnings
from collections import defaultdict, deque

DOCS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(DOCS_DIR)
PKG = "stereoid"
API_DIR = os.path.join(DOCS_DIR, "api")
ASSET_DIR = os.path.join(DOCS_DIR, "assets")

# Workflow entry points: (key, title, root symbols)
WORKFLOWS = [
    ("fwd", "Forward model", [
        "stereoid.cli:run_harmony_fwd",
        "stereoid.oceans.run_scenario:run_stereoid_fwd",
    ]),
    ("inv", "Inversion", [
        "stereoid.cli:run_harmony_inv",
        "stereoid.oceans.run_scenario:run_inversion",
    ]),
]

# Guide pages in navigation order: (markdown file, nav title)
GUIDE_PAGES = [
    ("index.md", "Home"),
    ("running.md", "Running Stereoid"),
    ("forward-model.md", "Forward Model"),
    ("inversion.md", "Inversion"),
    ("configuration.md", "Configuration"),
    ("function-reference.md", "Function Reference"),
]

# Directories whose modules are not part of the operational code paths.
SKIP_DIRS = {"Deprecated", "__pycache__"}


# --------------------------------------------------------------------------
# Source model
# --------------------------------------------------------------------------

class Symbol:
    """A function, method or class defined in the stereoid package."""

    def __init__(self, module, qualname, node, kind, cls=None):
        self.module = module
        self.qualname = qualname
        self.node = node
        self.kind = kind  # "function", "method" or "class"
        self.cls = cls
        self.calls = set()
        self.called_by = set()
        self.workflows = set()
        self.path = {}  # workflow key -> shortest call path from a root

    @property
    def id(self):
        return f"{self.module.name}:{self.qualname}"

    @property
    def name(self):
        return self.qualname.split(".")[-1]

    @property
    def page(self):
        return f"{self.module.name}.{self.qualname}.html"

    @property
    def docstring(self):
        doc = ast.get_docstring(self.node)
        if not doc and self.kind == "class":
            # Classes are often documented on their constructor instead.
            init = self.module.classes[self.name].get("__init__")
            doc = ast.get_docstring(init.node) if init else None
        elif not doc and self.kind == "method" and self.name == "__init__":
            doc = ast.get_docstring(self.cls.node)
        return doc

    @property
    def summary(self):
        doc = self.docstring
        if not doc:
            return ""
        para = doc.strip().split("\n\n")[0]
        return " ".join(line.strip() for line in para.splitlines())


class Module:
    def __init__(self, name, path):
        self.name = name
        self.path = path
        self.relpath = os.path.relpath(path, REPO_DIR)
        with open(path, encoding="utf-8") as f:
            self.source = f.read()
        self.lines = self.source.splitlines()
        self.tree = ast.parse(self.source, filename=path)
        self.is_package = os.path.basename(path) == "__init__.py"
        self.imports = {}  # local name -> ("module", modname) | ("symbol", modname, name)
        self.defs = {}  # top-level name -> Symbol
        self.classes = {}  # class name -> {method name: Symbol}


def discover_modules():
    modules = {}
    root = os.path.join(REPO_DIR, PKG)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in filenames:
            if not fn.endswith(".py"):
                continue
            path = os.path.join(dirpath, fn)
            rel = os.path.relpath(path, REPO_DIR)[:-3].split(os.sep)
            if rel[-1] == "__init__":
                rel = rel[:-1]
            name = ".".join(rel)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SyntaxWarning)
                    modules[name] = Module(name, path)
            except SyntaxError:
                pass  # modules that do not parse are not on any workflow path
    return modules


def _resolve_relative(module, level, target):
    parts = module.name.split(".")
    if not module.is_package:
        parts = parts[:-1]
    if level > 1:
        parts = parts[: len(parts) - (level - 1)]
    base = ".".join(parts)
    return f"{base}.{target}" if target else base


def collect_imports(module, nodes, table):
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    table[alias.asname] = ("module", alias.name)
                else:
                    top = alias.name.split(".")[0]
                    table[top] = ("module", top)
        elif isinstance(node, ast.ImportFrom):
            src = node.module or ""
            if node.level:
                src = _resolve_relative(module, node.level, node.module)
            for alias in node.names:
                if alias.name == "*":
                    continue
                table[alias.asname or alias.name] = ("from", src, alias.name)


def index_module(module):
    collect_imports(module, ast.walk(module.tree), module.imports)
    for node in module.tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            module.defs[node.name] = Symbol(module, node.name, node, "function")
        elif isinstance(node, ast.ClassDef):
            sym = Symbol(module, node.name, node, "class")
            module.defs[node.name] = sym
            methods = {}
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    methods[item.name] = Symbol(
                        module, f"{node.name}.{item.name}", item, "method", cls=sym
                    )
            module.classes[node.name] = methods


class Resolver:
    def __init__(self, modules):
        self.modules = modules

    def symbol(self, modname, name, depth=0):
        """Resolve ``name`` looked up in module ``modname`` to a Symbol,
        a module name (str), or None."""
        if depth > 10:
            return None
        mod = self.modules.get(modname)
        if mod is None:
            return None
        if name in mod.defs:
            return mod.defs[name]
        sub = f"{modname}.{name}"
        if sub in self.modules:
            return sub
        imp = mod.imports.get(name)
        if imp:
            return self.binding(imp, depth + 1)
        return None

    def binding(self, imp, depth=0):
        if imp[0] == "module":
            return imp[1] if imp[1] in self.modules else None
        _, src, name = imp
        if f"{src}.{name}" in self.modules:
            return f"{src}.{name}"
        return self.symbol(src, name, depth)

    def attribute(self, target, attr):
        if isinstance(target, str):
            return self.symbol(target, attr)
        if isinstance(target, Symbol) and target.kind == "class":
            return target.module.classes[target.name].get(attr)
        return None

    def expr(self, module, node, local_imports):
        if isinstance(node, ast.Name):
            if node.id in local_imports:
                return self.binding(local_imports[node.id])
            return self.symbol(module.name, node.id)
        if isinstance(node, ast.Attribute):
            base = self.expr(module, node.value, local_imports)
            if base is None:
                return None
            return self.attribute(base, node.attr)
        return None


def _class_bases(resolver, cls):
    out = []
    for base in cls.node.bases:
        res = resolver.expr(cls.module, base, {})
        if isinstance(res, Symbol) and res.kind == "class":
            out.append(res)
    return out


def method_lookup(resolver, cls, name, seen=None):
    seen = seen or set()
    if cls.id in seen:
        return None
    seen.add(cls.id)
    meth = cls.module.classes[cls.name].get(name)
    if meth:
        return meth
    for base in _class_bases(resolver, cls):
        found = method_lookup(resolver, base, name, seen)
        if found:
            return found
    return None


def analyse_calls(resolver, sym):
    """Fill ``sym.calls`` with resolved stereoid symbols; return the
    attribute names of calls on objects that could not be resolved."""
    module = sym.module
    local_imports = {}
    collect_imports(module, ast.walk(sym.node), local_imports)
    unresolved = set()
    body = sym.node.body if sym.kind != "class" else []

    for stmt in body:
        for node in ast.walk(stmt):
            if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(
                node.ctx, ast.Load
            ):
                target = resolver.expr(module, node, local_imports)
                if isinstance(target, Symbol):
                    sym.calls.add(target)
                    if target.kind == "class":
                        init = method_lookup(resolver, target, "__init__")
                        if init:
                            sym.calls.add(init)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                func = node.func
                if (
                    isinstance(func.value, ast.Name)
                    and func.value.id in ("self", "cls")
                    and sym.cls is not None
                ):
                    meth = method_lookup(resolver, sym.cls, func.attr)
                    if meth:
                        sym.calls.add(meth)
                        continue
                if resolver.expr(module, func, local_imports) is None:
                    unresolved.add(func.attr)
    sym.calls.discard(sym)
    return unresolved


def build_graph(modules):
    resolver = Resolver(modules)
    for mod in modules.values():
        index_module(mod)

    all_syms = {}
    for mod in modules.values():
        for sym in mod.defs.values():
            all_syms[sym.id] = sym
        for methods in mod.classes.values():
            for sym in methods.values():
                all_syms[sym.id] = sym

    unresolved = {}
    for sym in all_syms.values():
        unresolved[sym.id] = analyse_calls(resolver, sym)

    # Methods of each class, so that calls on instances (``obj.method()``)
    # can be attributed once the class is known to be in use.
    class_methods = {
        sym.id: modules[sym.module.name].classes[sym.name]
        for sym in all_syms.values()
        if sym.kind == "class"
    }

    for key, _, roots in WORKFLOWS:
        reached = {}
        queue = deque()
        for r in roots:
            reached[r] = [r]
            queue.append(r)
        changed = True
        while changed:
            changed = False
            while queue:
                sid = queue.popleft()
                sym = all_syms[sid]
                callees = set(sym.calls)
                if sym.kind == "method":
                    callees.add(sym.cls)
                for callee in callees:
                    if callee.id not in reached:
                        reached[callee.id] = reached[sid] + [callee.id]
                        queue.append(callee.id)
            # Instance-method calls: attribute name matched against the
            # methods of classes already in use, when unambiguous.
            used_classes = [s for s in reached if all_syms[s].kind == "class"]
            for sid in list(reached):
                for attr in unresolved[sid]:
                    cands = [
                        class_methods[c][attr]
                        for c in used_classes
                        if attr in class_methods[c]
                    ]
                    if len(cands) == 1:
                        cand = cands[0]
                        all_syms[sid].calls.add(cand)
                        if cand.id not in reached:
                            reached[cand.id] = reached[sid] + [cand.id]
                            queue.append(cand.id)
                            changed = True
        for sid, path in reached.items():
            all_syms[sid].workflows.add(key)
            all_syms[sid].path[key] = path

    used = {sid: s for sid, s in all_syms.items() if s.workflows}
    for sym in used.values():
        sym.calls = {c for c in sym.calls if c.id in used}
        for c in sym.calls:
            c.called_by.add(sym)
    return used


# --------------------------------------------------------------------------
# Rendering helpers
# --------------------------------------------------------------------------

esc = html.escape


def inline_md(text, linker=None):
    """Render inline Markdown: code spans, links, bold and emphasis."""
    out = []
    pos = 0
    pattern = re.compile(r"`([^`]+)`|\[([^\]]+)\]\(([^)]+)\)")
    for m in pattern.finditer(text):
        out.append(_emph(esc(text[pos:m.start()])))
        if m.group(1) is not None:
            code = m.group(1)
            href = linker(code) if linker else None
            span = f"<code>{esc(code)}</code>"
            out.append(f'<a class="sym" href="{href}">{span}</a>' if href else span)
        else:
            label = inline_md(m.group(2))
            out.append(f'<a href="{esc(m.group(3), quote=True)}">{label}</a>')
        pos = m.end()
    out.append(_emph(esc(text[pos:])))
    return "".join(out)


def _emph(text):
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", text)
    return text


def slugify(text):
    text = re.sub(r"<[^>]+>", "", text).lower()
    text = re.sub(r"[^\w\s-]", "", text)
    return re.sub(r"[\s]+", "-", text).strip("-")


def markdown_to_html(md, linker=None, link_fixer=None):
    """Minimal Markdown renderer covering the constructs used in docs/."""
    lines = md.splitlines()
    out = []
    i = 0
    headings = []

    def fix(href):
        return link_fixer(href) if link_fixer else href

    def il(text):
        rendered = inline_md(text, linker)
        return re.sub(
            r'href="([^"]+)"', lambda m: f'href="{esc(fix(html.unescape(m.group(1))), quote=True)}"', rendered
        )

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue
        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            i += 1
            code = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            i += 1
            cls = f' class="lang-{esc(lang)}"' if lang else ""
            out.append(f"<pre><code{cls}>{esc(chr(10).join(code))}</code></pre>")
            continue
        m = re.match(r"(#{1,6})\s+(.*)", stripped)
        if m:
            level = len(m.group(1))
            text = il(m.group(2))
            slug = slugify(m.group(2))
            headings.append((level, slug, re.sub(r"<[^>]+>", "", text)))
            out.append(f'<h{level} id="{slug}">{text}</h{level}>')
            i += 1
            continue
        if stripped.startswith("|") and i + 1 < len(lines) and re.match(
            r"^\|?\s*:?-+", lines[i + 1].strip()
        ):
            def cells(row):
                return [c.strip() for c in row.strip().strip("|").split("|")]
            head = cells(line)
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(cells(lines[i]))
                i += 1
            t = ["<table><thead><tr>"]
            t += [f"<th>{il(c)}</th>" for c in head]
            t.append("</tr></thead><tbody>")
            for r in rows:
                t.append("<tr>" + "".join(f"<td>{il(c)}</td>" for c in r) + "</tr>")
            t.append("</tbody></table>")
            out.append("".join(t))
            continue
        list_m = re.match(r"(\s*)([-*]|\d+\.)\s+(.*)", line)
        if list_m:
            ordered = list_m.group(2)[0].isdigit()
            tag = "ol" if ordered else "ul"
            items = []
            while i < len(lines):
                lm = re.match(r"(\s*)([-*]|\d+\.)\s+(.*)", lines[i])
                if lm:
                    items.append(lm.group(3))
                elif lines[i].strip() and lines[i].startswith(" ") and items:
                    items[-1] += " " + lines[i].strip()
                else:
                    break
                i += 1
            out.append(f"<{tag}>" + "".join(f"<li>{il(t)}</li>" for t in items) + f"</{tag}>")
            continue
        para = [stripped]
        i += 1
        while i < len(lines) and lines[i].strip() and not re.match(
            r"\s*(#{1,6}\s|```|[-*]\s|\d+\.\s|\|)", lines[i]
        ):
            para.append(lines[i].strip())
            i += 1
        out.append(f"<p>{il(' '.join(para))}</p>")
    return "\n".join(out), headings


# --------------------------------------------------------------------------
# Docstring rendering (numpydoc-style, with a plain-text fallback)
# --------------------------------------------------------------------------

SECTION_NAMES = {
    "parameters", "returns", "yields", "raises", "attributes", "notes",
    "examples", "references", "see also", "warnings", "other parameters",
    "methods", "keyword arguments", "kwargs", "args", "arguments", "outputs",
    "inputs", "return",
}
FIELD_SECTIONS = {
    "parameters", "returns", "yields", "raises", "attributes",
    "other parameters", "keyword arguments", "kwargs", "args", "arguments",
    "outputs", "inputs", "return",
}


def split_sections(doc):
    lines = doc.splitlines()
    sections = [("", [])]
    i = 0
    while i < len(lines):
        line = lines[i]
        title = line.strip().rstrip(":").strip()
        nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
        prev = lines[i - 1].strip() if i > 0 else ""
        is_rule = lambda s: len(s) >= 3 and set(s) <= {"-", "="}
        if title.lower() in SECTION_NAMES and (
            is_rule(nxt) or line.strip().endswith(":") or is_rule(prev)
        ):
            sections.append((title, []))
            i += 2 if is_rule(nxt) else 1
            continue
        if is_rule(line.strip()) and title.lower() not in SECTION_NAMES and (
            i + 1 < len(lines) and lines[i + 1].strip().rstrip(":").lower() in SECTION_NAMES
        ):
            i += 1  # a rule above a section title (e.g. "-----\nParameters:")
            continue
        sections[-1][1].append(line)
        i += 1
    return [(t, l) for t, l in sections if t or any(x.strip() for x in l)]


def render_text_block(lines, linker):
    """Paragraphs, preserving indented/literal blocks."""
    text = "\n".join(lines).strip("\n")
    if not text.strip():
        return ""
    out = []
    for block in re.split(r"\n\s*\n", text):
        blines = block.splitlines()
        if block.lstrip().startswith(">>>") or all(
            l.startswith(("    ", "\t")) for l in blines if l.strip()
        ) and len(blines) > 1:
            out.append(f"<pre>{esc(_dedent(blines))}</pre>")
        elif all(re.match(r"\s*([-*]|\d+[.)])\s+", l) for l in blines if l.strip()):
            items = [re.sub(r"\s*([-*]|\d+[.)])\s+", "", l, count=1) for l in blines if l.strip()]
            out.append("<ul>" + "".join(f"<li>{rst_inline(x, linker)}</li>" for x in items) + "</ul>")
        elif re.search(r"\$|\\[a-zA-Z]+|^\s*\S+\s*=", block, re.M) and len(blines) > 1:
            out.append(f"<pre>{esc(_dedent(blines))}</pre>")
        else:
            out.append(f"<p>{rst_inline(' '.join(l.strip() for l in blines), linker)}</p>")
    return "\n".join(out)


def _dedent(lines):
    ind = min((len(l) - len(l.lstrip()) for l in lines if l.strip()), default=0)
    return "\n".join(l[ind:] for l in lines)


def rst_inline(text, linker):
    text = re.sub(r"``([^`]+)``", r"`\1`", text)
    text = re.sub(r":\w+:`~?([^`]+)`", r"`\1`", text)
    return inline_md(text, linker)


def _split_trailing_prose(lines, base):
    """Separate a narrative paragraph that follows the field entries.

    Many docstrings end a Returns section with free text after a blank line;
    such a block has no ``name : type`` head and is not indented below it.
    """
    for i, line in enumerate(lines):
        if i == 0 or lines[i - 1].strip() or not line.strip():
            continue
        if len(line) - len(line.lstrip()) > base:
            continue
        head = line.strip()
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        nxt_top = nxt.strip() and len(nxt) - len(nxt.lstrip()) <= base
        wordy = len(head.split()) > 5 and " : " not in head
        if " : " not in head and (nxt_top or wordy or head.endswith(".")):
            return lines[:i], lines[i:]
    return lines, []


def render_fields(lines, linker):
    """Render ``name : type`` entries with indented descriptions."""
    entries = []
    base = min((len(l) - len(l.lstrip()) for l in lines if l.strip()), default=0)
    lines, prose = _split_trailing_prose(lines, base)
    tail = render_text_block(prose, linker) if prose else ""
    for line in lines:
        if not line.strip():
            if entries:
                entries[-1][2].append("")
            continue
        indent = len(line) - len(line.lstrip())
        if indent <= base:
            head = line.strip()
            google = re.match(r"^(\*{0,2}\w+)\s*\(([^)]*)\)\s*:\s*(.*)$", head)
            if google:
                name, typ, rest = google.groups()
                entries.append([name, typ, [rest] if rest else []])
            elif " : " in head or head.endswith(" :"):
                name, _, typ = head.partition(" :")
                entries.append([name.strip(), typ.strip(), []])
            elif re.match(r"^[\w*,\s\[\]().]+:\s", head) and not entries or (
                re.match(r"^\*{0,2}\w+(,\s*\w+)*\s*:", head)
            ):
                name, _, rest = head.partition(":")
                entries.append([name.strip(), "", [rest.strip()] if rest.strip() else []])
            elif entries and not entries[-1][2] and not entries[-1][1]:
                entries[-1][2].append(head)
            else:
                entries.append([head, "", []])
        else:
            if not entries:
                entries.append(["", "", []])
            entries[-1][2].append(line.strip())
    if not entries:
        return tail
    out = ['<dl class="fields">']
    for name, typ, desc in entries:
        typ_html = f' <span class="type">{rst_inline(typ, linker)}</span>' if typ else ""
        name_html = f'<span class="pname">{esc(name)}</span>' if name else ""
        out.append(f"<dt>{name_html}{typ_html}</dt>")
        body = render_text_block(desc, linker) if any(d.strip() for d in desc) else ""
        out.append(f"<dd>{body}</dd>")
    out.append("</dl>")
    if tail:
        out.append(tail)
    return "\n".join(out)


def rst_fields_to_numpy(doc):
    """Rewrite reST ``:param x:`` / ``:return:`` fields as numpydoc sections."""
    params, returns, rest = [], [], []
    target = rest
    for line in doc.splitlines():
        m = re.match(r"\s*:param\s+(?:(\S+)\s+)?(\w+):\s*(.*)", line)
        r = re.match(r"\s*:returns?:\s*(.*)", line)
        if m:
            typ, name, desc = m.groups()
            params.append(f"{name} : {typ}" if typ else name)
            target = params
            if desc:
                params.append(f"    {desc}")
        elif r:
            target = returns
            if r.group(1):
                returns.append(r.group(1))
        elif target is not rest and line.strip():
            target.append(f"    {line.strip()}")
        else:
            target = rest
            rest.append(line)
    if not params and not returns:
        return doc
    out = rest[:]
    if params:
        out += ["", "Parameters", "----------"] + params
    if returns:
        out += ["", "Returns", "-------"] + returns
    return "\n".join(out)


def render_docstring(doc, linker):
    if not doc:
        return '<p class="missing">No docstring is available for this function.</p>'
    doc = rst_fields_to_numpy(doc)
    out = []
    for title, lines in split_sections(doc):
        if title:
            out.append(f'<h3 class="doc-section">{esc(title.title())}</h3>')
            if title.lower() in FIELD_SECTIONS:
                out.append(render_fields(lines, linker))
                continue
        out.append(render_text_block(lines, linker))
    return "\n".join(out)


def signature(sym):
    node = sym.node
    if sym.kind == "class":
        init = sym.module.classes[sym.name].get("__init__")
        node = init.node if init else None
        if node is None:
            return f"class {sym.qualname}()"
    a = node.args
    parts = []
    posargs = a.posonlyargs + a.args
    defaults = [None] * (len(posargs) - len(a.defaults)) + list(a.defaults)
    for idx, (arg, dflt) in enumerate(zip(posargs, defaults)):
        if sym.kind == "class" and idx == 0 and arg.arg == "self":
            continue
        parts.append(_arg(arg, dflt))
        if a.posonlyargs and idx == len(a.posonlyargs) - 1:
            parts.append("/")
    if a.vararg:
        parts.append("*" + _arg(a.vararg, None))
    elif a.kwonlyargs:
        parts.append("*")
    for arg, dflt in zip(a.kwonlyargs, a.kw_defaults):
        parts.append(_arg(arg, dflt))
    if a.kwarg:
        parts.append("**" + _arg(a.kwarg, None))
    ret = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    prefix = "class " if sym.kind == "class" else "def "
    return f"{prefix}{sym.qualname}({', '.join(parts)}){ret}"


def _arg(arg, default):
    s = arg.arg
    if arg.annotation is not None:
        s += f": {ast.unparse(arg.annotation)}"
        if default is not None:
            s += f" = {ast.unparse(default)}"
    elif default is not None:
        s += f"={ast.unparse(default)}"
    return s


# --------------------------------------------------------------------------
# Page templates
# --------------------------------------------------------------------------

def page(title, body, rel, nav_active="", toc=None, wide=False):
    nav = []
    for md, label in GUIDE_PAGES:
        href = rel + md.replace(".md", ".html")
        cls = ' class="active"' if md == nav_active else ""
        nav.append(f'<li><a{cls} href="{href}">{esc(label)}</a></li>')
    api_cls = ' class="active"' if nav_active == "api" else ""
    nav.append(f'<li><a{api_cls} href="{rel}api/index.html">API pages</a></li>')
    toc_html = ""
    if toc:
        items = "".join(
            f'<li class="lvl{lvl}"><a href="#{slug}">{esc(text)}</a></li>'
            for lvl, slug, text in toc if lvl in (2, 3)
        )
        if items:
            toc_html = f'<nav class="toc"><p class="toc-title">On this page</p><ul>{items}</ul></nav>'
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)} · Stereoid Manual</title>
<link rel="stylesheet" href="{rel}assets/manual.css">
<script>try{{var t=localStorage.getItem('stereoid-theme');if(t)document.documentElement.dataset.theme=t;}}catch(e){{}}</script>
</head>
<body>
<header class="topbar">
  <button class="menu-btn" aria-label="Toggle navigation" onclick="document.body.classList.toggle('nav-open')">&#9776;</button>
  <a class="brand" href="{rel}index.html">Stereoid <span>User Manual</span></a>
  <div class="search">
    <input id="search" type="search" placeholder="Search functions…" autocomplete="off" data-root="{rel}">
    <ul id="search-results" hidden></ul>
  </div>
  <button class="theme-btn" aria-label="Toggle dark mode" onclick="toggleTheme()">&#9680;</button>
</header>
<div class="layout{' wide' if wide else ''}">
<aside class="sidebar"><nav><ul>{''.join(nav)}</ul></nav></aside>
<main class="content">
{body}
</main>
{toc_html}
</div>
<script src="{rel}assets/search-index.js"></script>
<script src="{rel}assets/manual.js"></script>
</body>
</html>
"""


def tags_html(sym):
    out = []
    for key, title, _ in WORKFLOWS:
        if key in sym.workflows:
            out.append(f'<span class="tag tag-{key}">{esc(title)}</span>')
    return "".join(out)


def sym_link(sym, rel="", label=None, code=True):
    text = esc(label or sym.qualname)
    if code:
        text = f"<code>{text}</code>"
    return f'<a href="{rel}{sym.page}">{text}</a>'


def render_symbol_page(sym, used, linker, by_id):
    rel_src = os.path.relpath(sym.module.path, API_DIR)
    lineno = sym.node.lineno
    end = getattr(sym.node, "end_lineno", lineno)
    kind_label = {"function": "function", "method": "method", "class": "class"}[sym.kind]

    crumbs = [f'<a href="index.html">API</a>', f'<a href="index.html#{esc(sym.module.name)}">{esc(sym.module.name)}</a>']
    if sym.cls is not None and sym.cls.id in used:
        crumbs.append(sym_link(sym.cls, code=False))
    body = [f'<p class="crumbs">{" / ".join(crumbs)}</p>']
    body.append(f'<h1><span class="kind">{kind_label}</span> {esc(sym.qualname)}</h1>')
    body.append(f'<div class="tags">{tags_html(sym)}</div>')
    body.append(f'<pre class="signature"><code>{esc(signature(sym))}</code></pre>')
    body.append(
        f'<p class="source-loc">Defined in <a href="{esc(rel_src)}#L{lineno}"><code>{esc(sym.module.relpath)}</code></a>, line {lineno}</p>'
    )
    body.append('<section class="docstring">')
    body.append(render_docstring(sym.docstring, linker))
    body.append("</section>")

    if sym.kind == "class":
        methods = sym.module.classes[sym.name]
        rows = []
        for mname, m in methods.items():
            if m.id in used:
                link = sym_link(m, label=mname)
                rows.append(f"<tr><td>{link}</td><td>{inline_md(m.summary, linker)}</td></tr>")
        if rows:
            body.append('<h2 id="methods">Methods used in these workflows</h2>')
            body.append("<table class=\"api-table\"><tbody>" + "".join(rows) + "</tbody></table>")

    # Call paths from the workflow roots
    paths = []
    for key, title, _ in WORKFLOWS:
        if key in sym.path and len(sym.path[key]) > 1:
            chain = " → ".join(sym_link(by_id[s], label=by_id[s].name) for s in sym.path[key])
            paths.append(f"<li><strong>{esc(title)}:</strong> {chain}</li>")
    if paths:
        body.append('<h2 id="call-path">Call path</h2>')
        body.append('<p class="note">Shortest route from the workflow entry point to this function.</p>')
        body.append("<ul class=\"paths\">" + "".join(paths) + "</ul>")

    def listing(items):
        items = sorted(items, key=lambda s: (s.module.name, s.qualname))
        return "<ul class=\"rel\">" + "".join(
            f"<li>{sym_link(s, label=f'{s.module.name}.{s.qualname}')}<span class=\"sum\">{inline_md(s.summary, linker)}</span></li>"
            for s in items
        ) + "</ul>"

    calls = [c for c in sym.calls if c.kind != "class" or True]
    if calls:
        body.append('<h2 id="calls">Calls</h2>')
        body.append(listing(calls))
    if sym.called_by:
        body.append('<h2 id="called-by">Called by</h2>')
        body.append(listing(sym.called_by))

    src = "\n".join(sym.module.lines[lineno - 1 - len(sym.node.decorator_list): end])
    body.append(f'<details class="source"><summary>Show source</summary><pre><code>{esc(src)}</code></pre></details>')

    toc = [(2, "call-path", "Call path")] if paths else []
    if sym.kind == "class":
        toc.insert(0, (2, "methods", "Methods"))
    if calls:
        toc.append((2, "calls", "Calls"))
    if sym.called_by:
        toc.append((2, "called-by", "Called by"))
    return page(sym.qualname, "\n".join(body), "../", nav_active="api", toc=toc)


def render_api_index(used, linker):
    by_mod = defaultdict(list)
    for s in used.values():
        if s.kind == "method" and s.name.startswith("__") and s.name != "__init__":
            continue
        by_mod[s.module.name].append(s)
    counts = {k: sum(k in s.workflows for s in used.values()) for k, _, _ in WORKFLOWS}
    body = ["<h1>API pages</h1>"]
    body.append(
        "<p>Every function, class and method reachable from the forward-model and inversion entry points has its own page, "
        "generated from its docstring. Workflow tags show which path uses each entry.</p>"
    )
    roots = []
    for key, title, rs in WORKFLOWS:
        links = ", ".join(sym_link(used[r], label=used[r].name) for r in rs if r in used)
        roots.append(f"<li><span class=\"tag tag-{key}\">{esc(title)}</span> {counts[key]} entries, starting at {links}</li>")
    body.append("<ul class=\"roots\">" + "".join(roots) + "</ul>")
    filt = ['<div class="filter" role="group" aria-label="Filter by workflow">',
            '<button class="on" data-filter="all">All</button>']
    for key, title, _ in WORKFLOWS:
        filt.append(f'<button data-filter="{key}">{esc(title)}</button>')
    filt.append("</div>")
    body.append("".join(filt))
    toc = []
    for modname in sorted(by_mod):
        syms = sorted(by_mod[modname], key=lambda s: (s.node.lineno))
        toc.append((2, modname, modname))
        body.append(f'<section class="module" id="{esc(modname)}"><h2>{esc(modname)}</h2>')
        body.append("<table class=\"api-table\"><tbody>")
        for s in syms:
            wf = " ".join(sorted(s.workflows))
            kind = {"class": "class", "method": "method", "function": ""}[s.kind]
            kind_html = f'<span class="kind">{kind}</span> ' if kind else ""
            missing = "" if s.docstring else ' <span class="nodoc" title="No docstring">no docstring</span>'
            body.append(
                f'<tr data-wf="{wf}"><td class="name">{kind_html}{sym_link(s)}</td>'
                f'<td>{inline_md(s.summary, linker)}{missing}</td><td class="tags">{tags_html(s)}</td></tr>'
            )
        body.append("</tbody></table></section>")
    return page("API pages", "\n".join(body), "../", nav_active="api", toc=toc)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def make_linker(used, rel):
    by_short = defaultdict(list)
    by_full = {}
    for s in used.values():
        by_short[s.name].append(s)
        by_short[s.qualname].append(s)
        by_full[f"{s.module.name}.{s.qualname}"] = s

    def linker(code):
        name = code.strip().rstrip("()")
        if name in by_full:
            return rel + by_full[name].page
        cands = {s.id: s for s in by_short.get(name, []) if s.kind != "method" or "." in name}
        if len(cands) == 1:
            return rel + next(iter(cands.values())).page
        tail = name.split(".")[-1]
        if "." in name:
            cands = {s.id: s for s in by_short.get(tail, []) if f"{s.module.name}.{s.qualname}".endswith(name)}
            if len(cands) == 1:
                return rel + next(iter(cands.values())).page
        return None
    return linker


def fix_guide_link(href):
    if href.startswith(("http://", "https://", "#", "mailto:")):
        return href
    path, _, frag = href.partition("#")
    if path.endswith(".md") and os.path.exists(os.path.join(DOCS_DIR, path)):
        path = path[:-3] + ".html"
    return path + ("#" + frag if frag else "")


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def main():
    modules = discover_modules()
    used = build_graph(modules)
    by_id = used

    if os.path.isdir(API_DIR):
        shutil.rmtree(API_DIR)
    os.makedirs(API_DIR)
    os.makedirs(ASSET_DIR, exist_ok=True)

    api_linker = make_linker(used, "")
    for sym in used.values():
        write(os.path.join(API_DIR, sym.page), render_symbol_page(sym, used, api_linker, by_id))
    write(os.path.join(API_DIR, "index.html"), render_api_index(used, api_linker))

    guide_linker = make_linker(used, "api/")
    for md, label in GUIDE_PAGES:
        src = os.path.join(DOCS_DIR, md)
        if not os.path.exists(src):
            continue
        with open(src, encoding="utf-8") as f:
            body, headings = markdown_to_html(f.read(), guide_linker, fix_guide_link)
        if md == "index.md":
            body += _home_extra(used)
        write(os.path.join(DOCS_DIR, md.replace(".md", ".html")),
              page(label, body, "", nav_active=md, toc=headings))

    # Search index
    entries = [
        {"n": s.qualname, "m": s.module.name, "p": "api/" + s.page,
         "s": s.summary[:140], "w": sorted(s.workflows)}
        for s in sorted(used.values(), key=lambda s: s.qualname.lower())
    ]
    import json
    write(os.path.join(ASSET_DIR, "search-index.js"),
          "window.STEREOID_INDEX = " + json.dumps(entries, separators=(",", ":")) + ";\n")
    with open(os.path.join(DOCS_DIR, "manual_assets", "manual.css"), encoding="utf-8") as f:
        write(os.path.join(ASSET_DIR, "manual.css"), f.read())
    with open(os.path.join(DOCS_DIR, "manual_assets", "manual.js"), encoding="utf-8") as f:
        write(os.path.join(ASSET_DIR, "manual.js"), f.read())

    missing = sorted(f"{s.module.name}.{s.qualname}" for s in used.values() if not s.docstring
                     and not (s.kind == "method" and s.name.startswith("__")))
    print(f"Wrote {len(used)} API pages to {os.path.relpath(API_DIR, REPO_DIR)}/")
    for key, title, _ in WORKFLOWS:
        print(f"  {title}: {sum(key in s.workflows for s in used.values())} entries")
    if missing:
        print(f"{len(missing)} entries have no docstring:")
        for m in missing:
            print(f"  - {m}")


def _home_extra(used):
    """Entry-point cards appended to the home page."""
    cards = []
    for key, title, roots in WORKFLOWS:
        n = sum(key in s.workflows for s in used.values())
        root = used.get(roots[-1])
        if root is None:
            continue
        cards.append(
            f'<a class="card card-{key}" href="api/{root.page}"><span class="card-title">{esc(title)}</span>'
            f'<code>{esc(root.name)}</code><span class="card-meta">{n} documented functions</span></a>'
        )
    return ('<h2 id="browse-the-api">Browse the API</h2><div class="cards">' + "".join(cards) +
            '<a class="card" href="api/index.html"><span class="card-title">All API pages</span>'
            '<code>api/index.html</code><span class="card-meta">grouped by module</span></a></div>')


if __name__ == "__main__":
    main()
