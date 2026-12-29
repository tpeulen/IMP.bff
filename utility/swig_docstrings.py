#!/usr/bin/env python3
"""Docstrings of the Python module from the comments of the C++ headers.

SWIG writes one docstring per wrapped name. With ``%feature("autodoc")`` it is
the signature, and with ``-doxygen`` the comment of the header, but not both.
The signature has the names of the arguments, their types and defaults, so it
has to stay. The comment says what the function computes, in which units, and
what it returns.

This script makes the package's ``__init__.py`` with both. It runs SWIG a
second time with ``-doxygen``, takes the docstrings of that run, and puts each
one behind the signature that the build's own run wrote:

    get_av_from_pdb(std::string const & pdb_path, ...) -> ProbeAccessibleVolume

    An accessible volume from a PDB file and an attachment atom.
    ...
    :param grid_resolution: voxel spacing, A

SWIG's translation of a comment reads a backslash inside a formula
(``\\f$ \\kappa^2 \\f$``) as a Doxygen command and drops text around it. The
second run therefore reads a copy of the headers in which every formula is one
plain word; the word is turned back into ``:math:`` afterwards.

A build must never fail because of a docstring. ``build`` catches every error,
says what went wrong and writes the module as SWIG made it.

Usage (standalone/CMakeLists.txt calls ``build``)::

    swig_docstrings.py build --plain IMP_bff.py --out __init__.py \\
        --work <dir> --include <build>/include --swig <swig> \\
        [--swig-lib <dir>] -- <the arguments of the build's own SWIG run>
    swig_docstrings.py merge --plain IMP_bff.py --doxygen <second run>.py --out __init__.py
    swig_docstrings.py encode <include dir> <copy>

Only the standard library is used.
"""

import argparse
import ast
import binascii
import inspect
import os
import re
import shutil
import subprocess
import sys

_INLINE = "BFFIM"
_DISPLAY = "BFFDM"
_END = "Z"

_FORMULA_INLINE = re.compile(r"\\f\$(.+?)\\f\$", re.S)
_FORMULA_DISPLAY = re.compile(r"\\f\[(.+?)\\f\]", re.S)
_WORD = re.compile("(%s|%s)((?:[0-9a-f]{2})+)%s" % (_INLINE, _DISPLAY, _END))


def _word(kind, latex):
    return kind + binascii.hexlify(latex.encode("utf-8")).decode("ascii") + _END


def encode_formulas(text):
    """Replace every Doxygen formula of ``text`` by one plain word.

    Returns the new text and the number of formulas.
    """
    text, n_display = _FORMULA_DISPLAY.subn(lambda m: _word(_DISPLAY, m.group(1)), text)
    text, n_inline = _FORMULA_INLINE.subn(lambda m: _word(_INLINE, m.group(1)), text)
    return text, n_display + n_inline


def _latex(hexed):
    latex = binascii.unhexlify(hexed).decode("utf-8")
    # a formula that runs over several comment lines is one line of LaTeX
    return " ".join(latex.split())


def decode_formulas(text):
    """Turn the words of `encode_formulas` back, as reStructuredText math."""

    def back(m):
        latex = _latex(m.group(2))
        if m.group(1) == _DISPLAY:
            return "\n\n.. math::\n\n    " + latex + "\n\n"
        return ":math:`" + latex + "`"

    return _WORD.sub(back, text)


def encode_headers(src, dst):
    """Copy the include directory ``src`` to ``dst`` with the formulas encoded.

    Returns the number of formulas.
    """
    count = 0
    for root, _dirs, files in os.walk(src):
        for name in files:
            path = os.path.join(root, name)
            copy = os.path.join(dst, os.path.relpath(path, src))
            os.makedirs(os.path.dirname(copy), exist_ok=True)
            with open(path, "rb") as f:
                data = f.read()
            if name.endswith((".h", ".hpp")):
                text, n = encode_formulas(data.decode("utf-8", "surrogateescape"))
                count += n
                data = text.encode("utf-8", "surrogateescape")
            with open(copy, "wb") as f:
                f.write(data)
    return count


_REFERENCE = re.compile(r"(?<![\w`#])#(?:IMP::bff::)?(?:internal::)?([A-Za-z_]\w*(?:::\w+)*)")
_DIRECTION = re.compile(r"^(\s*:type [^:]+:.*?), (?:in|out|in,out|inout)(, optional)?\s*$", re.M)
_EMPTY_PARAM = re.compile(r"^\s*:param [^:]+:[ \t]*\n(?=\s*(?::|$))", re.M)
_BLANKS = re.compile(r"\n[ \t]*\n(?:[ \t]*\n)+")
_FIELD = r":(?:rtype|return|raises|type [^:\n]+|param [^:\n]+):"
_FIELD_IN_LINE = re.compile(r"(?<=\S)[ \t]+(?=" + _FIELD + r"(?:\s|$))")
_FIELD_LINE = re.compile(r"\s*" + _FIELD)
_STD_VECTOR = re.compile(r"std::vector< ([^<>,]+?),std::allocator< \1 > >")


def _dedent_after_first_line(doc):
    """Remove the indentation that the lines after the first one share.

    A comment starts behind ``//!`` or ``/*!`` and goes on indented, so the
    first line says nothing about the margin of the others.
    """
    lines = doc.split("\n")
    rest = [line for line in lines[1:] if line.strip()]
    if not rest:
        return doc
    margin = min(len(line) - len(line.lstrip()) for line in rest)
    return "\n".join([lines[0].strip()] + [line[margin:] if line.strip() else "" for line in lines[1:]])


def tidy(doc):
    """The docstring of the Doxygen run as it is shown to a Python user."""
    doc = _dedent_after_first_line(doc.strip())
    doc = decode_formulas(doc)
    # "#get_av" and "#IMP::bff::get_av" are Doxygen links to a name
    doc = _REFERENCE.sub(lambda m: "``" + m.group(1).replace("::", ".") + "``", doc)
    doc = doc.replace("IMP::bff::", "")
    doc = simplify_types(doc)
    # "float, in, optional": the direction of an argument is noise in Python
    doc = _DIRECTION.sub(lambda m: m.group(1) + (m.group(2) or ""), doc)
    # arguments that only exist in C++ (a numpy output view) have no text
    doc = _EMPTY_PARAM.sub("", doc + "\n")
    # "//! Brief. \return x" on one line: the field starts its own line
    doc = _FIELD_IN_LINE.sub("\n", doc)
    # one empty line between the text and the list of arguments
    lines = doc.split("\n")
    for i, line in enumerate(lines):
        if _FIELD_LINE.match(line):
            if i and lines[i - 1].strip():
                lines.insert(i, "")
            break
    doc = "\n".join(lines)
    doc = _BLANKS.sub("\n\n", doc)
    return doc.strip()


def simplify_types(text):
    """``std::vector< double,std::allocator< double > >`` is ``std::vector<double>``."""
    previous = None
    while previous != text:
        previous = text
        text = _STD_VECTOR.sub(lambda m: "std::vector<" + m.group(1).strip() + ">", text)
    return text


def _docstring_nodes(tree):
    """Map (qualified name, occurrence) to (definition, docstring node or None)."""
    found = {}
    seen = {}

    def visit(body, prefix):
        for node in body:
            if not isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                continue
            name = prefix + node.name
            seen[name] = seen.get(name, 0) + 1
            first = node.body[0] if node.body else None
            is_doc = (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            )
            found[(name, seen[name])] = (node, first if is_doc else None)
            if isinstance(node, ast.ClassDef):
                visit(node.body, name + ".")

    visit(tree.body, "")
    return found


def _literal(text, indent):
    """``text`` as a raw triple-quoted literal whose lines start at ``indent``."""
    text = text.replace('"""', "'''")
    pad = " " * indent
    lines = [(pad + line) if line.strip() else "" for line in text.split("\n")]
    return 'r"""\n' + "\n".join(lines) + "\n" + pad + '"""'


def combine(signature, description):
    """The docstring of one name from SWIG's two versions of it.

    ``signature`` is what the build's own run wrote, ``description`` what the
    run with ``-doxygen`` wrote. Returns None if there is nothing to add.
    """
    signature = inspect.cleandoc(signature)
    description = inspect.cleandoc(description)
    if not description or description == signature:
        return None
    description = tidy(description)
    if not description:
        return None
    if signature.startswith("Proxy of C++") or not signature:
        return description
    return simplify_types(signature) + "\n\n" + description


def merge_sources(plain, doxygen):
    """Put the descriptions of ``doxygen`` behind the signatures of ``plain``.

    Both are the source text of a SWIG shadow module of the same interface.
    Returns the new source and the number of docstrings that changed.
    """
    plain_nodes = _docstring_nodes(ast.parse(plain))
    doxygen_nodes = _docstring_nodes(ast.parse(doxygen))
    # ast counts columns in bytes of UTF-8
    lines = plain.encode("utf-8").split(b"\n")
    edits = []
    for key, (_node, doc) in plain_nodes.items():
        other = doxygen_nodes.get(key)
        if doc is None or other is None or other[1] is None:
            continue
        text = combine(doc.value.value, other[1].value.value)
        if text is None:
            continue
        edits.append((doc.lineno, doc.col_offset, doc.end_lineno, doc.end_col_offset, text))
    # from the end, so that the line numbers of the edits before stay valid
    for lineno, col, end_lineno, end_col, text in sorted(edits, reverse=True):
        head = lines[lineno - 1][:col]
        tail = lines[end_lineno - 1][end_col:]
        new = head + _literal(text, col).encode("utf-8") + tail
        lines[lineno - 1:end_lineno] = new.split(b"\n")
    merged = b"\n".join(lines).decode("utf-8")
    compile(merged, "<merged shadow module>", "exec")
    return merged, len(edits)


def _swig_second_run(args, work, include, swig, swig_lib):
    """Run SWIG with ``-doxygen`` on the encoded headers; return the shadow module's path."""
    encoded = os.path.join(work, "include")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    encode_headers(include, encoded)
    same = os.path.normcase(os.path.abspath(include))
    command = [swig, "-doxygen", "-w511"]
    skip = False
    entry = None
    for i, arg in enumerate(args):
        if skip:
            skip = False
            continue
        if arg in ("-outdir", "-o", "-interface"):
            # -interface is kept below; the two outputs go to the work directory
            if arg == "-interface":
                command += [arg, args[i + 1]]
            skip = True
            continue
        if arg.startswith("-I") and os.path.normcase(os.path.abspath(arg[2:])) == same:
            command.append("-I" + encoded)
            continue
        command.append(arg)
        entry = arg
    command = command[:-1] + ["-outdir", work, "-o", os.path.join(work, "wrap.cxx"), entry]
    env = dict(os.environ)
    if swig_lib:
        env["SWIG_LIB"] = swig_lib
    done = subprocess.run(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          universal_newlines=True)
    # of the second run only what concerns the comments is of interest
    for line in done.stdout.splitlines():
        if re.search(r"Warning 56\d", line):
            print(line.replace(encoded, include))
    if done.returncode != 0:
        raise RuntimeError("SWIG with -doxygen failed:\n" + done.stdout[-2000:])
    modules = [f for f in os.listdir(work) if f.endswith(".py")]
    if len(modules) != 1:
        raise RuntimeError("expected one shadow module in %s, found %s" % (work, modules))
    return os.path.join(work, modules[0])


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def _write(path, text):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("build", help="second SWIG run and merge; never fails")
    p.add_argument("--plain", required=True, help="shadow module of the build's own SWIG run")
    p.add_argument("--out", required=True, help="module to write")
    p.add_argument("--work", required=True, help="directory for the second run; it is emptied")
    p.add_argument("--include", required=True, help="include directory whose headers are encoded")
    p.add_argument("--swig", required=True)
    p.add_argument("--swig-lib", default="")
    p.add_argument("swig_args", nargs=argparse.REMAINDER)
    p = sub.add_parser("merge", help="merge two shadow modules")
    p.add_argument("--plain", required=True)
    p.add_argument("--doxygen", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("encode", help="copy an include directory with the formulas encoded")
    p.add_argument("src")
    p.add_argument("dst")
    args = parser.parse_args(argv)

    if args.command == "encode":
        print("%d formulas encoded" % encode_headers(args.src, args.dst))
        return 0
    if args.command == "merge":
        merged, n = merge_sources(_read(args.plain), _read(args.doxygen))
        _write(args.out, merged)
        print("%d docstrings with the text of the headers" % n)
        return 0

    plain = _read(args.plain)
    try:
        swig_args = [a for a in args.swig_args if a != "--"]
        second = _swig_second_run(swig_args, args.work, args.include, args.swig, args.swig_lib)
        merged, n = merge_sources(plain, _read(second))
        print("swig_docstrings: %d docstrings with the text of the headers" % n)
        # the wrapper of the second run is as large as the build's own
        shutil.rmtree(args.work, ignore_errors=True)
    except Exception as error:  # noqa: BLE001 - see the module docstring
        print("swig_docstrings: WARNING: the docstrings stay signatures only: %s" % error,
              file=sys.stderr)
        merged = plain
    _write(args.out, merged)
    return 0


if __name__ == "__main__":
    sys.exit(main())
