"""
Sphinx extension embedding PDF files in HTML pages.

Files referenced from ``.. raw:: html`` blocks are invisible to Sphinx, so
they are never copied to the output. The ``pdf-embed`` directive registers
the PDF as a downloadable file instead: like for the ``:download:`` role,
Sphinx warns if the file cannot be read, copies it to ``_downloads/`` and
writes a URL relative to each page. The embedded PDF therefore keeps working
when the HTML directory is moved, extracted from an archive or hosted.

A download link is written below the embedded PDF for browsers that cannot
display it. The ``title`` option names the PDF for assistive technologies
and in the link text; it defaults to the file name.

The path is relative to the current document, or to the source directory
when it starts with ``/``::

    .. pdf-embed:: ../../figures/plotting_graphviz_tree.pdf
        :title: Graphviz tree plot
"""

import posixpath
import urllib.parse

# Sphinx and docutils are documentation build dependencies
# (docs/requirements.txt) that the Pylint CI job does not install.
# pylint: disable=import-error
from docutils import nodes
from docutils.parsers.rst import directives
from sphinx import addnodes
from sphinx.util.docutils import SphinxDirective

# pylint: enable=import-error


class pdf_embed(addnodes.download_reference):
    """
    Download reference rendered as an ``<embed>`` element.

    Being a ``download_reference``, it is resolved, checked and copied
    by Sphinx's download file collector.
    """


class PdfEmbed(SphinxDirective):
    required_arguments = 1
    final_argument_whitespace = True
    option_spec = {
        "title": directives.unchanged_required,
        "class": directives.class_option,
    }

    def run(self):
        target = directives.uri(self.arguments[0])
        node = pdf_embed(
            reftarget=target,
            title=self.options.get("title", posixpath.basename(target)),
            classes=["pdf-embed"] + self.options.get("class", []),
        )
        self.set_source_info(node)
        return [node]


def visit_pdf_embed_html(translator, node):
    # Without "filename" or "refuri", the file could not be read and
    # Sphinx has already emitted a "download file not readable" warning.
    if "refuri" in node:
        src = node["refuri"]
    elif "filename" in node:
        src = posixpath.join(
            translator.builder.dlpath, urllib.parse.quote(node["filename"])
        )
    else:
        raise nodes.SkipNode
    translator.body.append(
        translator.starttag(
            node,
            "embed",
            "\n",
            empty=True,
            src=src,
            type="application/pdf",
            title=node["title"],
        )
    )
    href = translator.attval(src)
    translator.body.append(
        '<p class="pdf-embed-download">'
        f'<a class="reference download internal" download="" href="{href}">'
        f'Download PDF: {translator.encode(node["title"])}</a></p>\n'
    )
    raise nodes.SkipNode


def setup(app):
    app.add_node(pdf_embed, html=(visit_pdf_embed_html, None))
    app.add_directive("pdf-embed", PdfEmbed)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
