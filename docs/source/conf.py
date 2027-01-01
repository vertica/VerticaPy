# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

# Created by: Umar Farooq Ghumman

# Loading verticapy by default
# # All RST files will have the following at the top:
rst_prolog = """
.. ipython:: python
    :suppress:

    import verticapy
    verticapy.set_option("plotting_lib","matplotlib") 

.. raw:: html

    <div class="loader-container" id="loaderContainer">
    <img src="_static/loader.gif" alt="Loading..." class="gif-loader">
    </div>
    <div id="content" style="display:none;">
    <!-- Your page content goes here -->
    </div>

    <script>
    window.addEventListener("load", function() {
        var loader = document.getElementById("loaderContainer");
        var content = document.getElementById("content");

        // Hide the loader and show the content after the page has loaded
        loader.style.display = "none";
        content.style.display = "block";
    });
    </script>

    <script>
    var previousOption = document.getElementById("filter-select").value;

    function switchVersion(selectedVersion) {
        var currentURL = window.location.href;
        
        var newURL = currentURL.replace(previousOption, selectedVersion);
        
        window.location.href = newURL;
        
        // Update the previousOption with the new selected version
        previousOption = selectedVersion;
    }
    </script>
    <div id="main">
    <button class="openbtn" onclick="openNav()">Feedback</button>  
    </div>
    <script src="https://code.jquery.com/jquery-3.6.0.min.js"></script>

    <div id="mySidebar" class="feedback_sidebar">
        <a href="javascript:void(0)" class="closebtn" onclick="closeNav()">×</a>
        <div id="feedback-form">
            <form method='post' enctype='multipart/form-data' id='gform_50' action='https://vertica.com/python/thank-you.php'>
                <div class='gform_body'>
                    <ul id='gform_fields_50' class='gform_fields top_label form_sublabel_below description_below'>
                        <li class='feedback_title'>
                            Feedback
                        </li>
                        <li id='field_50_1'
                            class='gfield gfield_contains_required field_sublabel_below field_description_below gfield_visibility_visible'>
                            <label class='gfield_label'>Was this page helpful?<span class='gfield_required'>*</span></label>
                            <div class='ginput_container ginput_container_radio'>
                                <ul class='gfield_radio' id='input_50_1'>
                                    <li class='gchoice_50_1_0'><input name='input_1' type='radio' value='yes' id='choice_50_1_0' tabindex='100'/><label for='choice_50_1_0'
                                                                                                                id='label_50_1_0'>Yes</label>
                                    </li>
                                    <li class='gchoice_50_1_1'><input name='input_1' type='radio' value='no' id='choice_50_1_1'
                                                                    tabindex='101'/><label for='choice_50_1_1' id='label_50_1_1'>No</label>
                                    </li>
                                </ul>
                            </div>
                        </li>
                        <li id='field_50_2' class='gfield field_sublabel_below field_description_below gfield_visibility_visible'>
                            <label class='gfield_label'>Do you have any additional feedback?</label>
                            <div class='ginput_container ginput_container_radio'>
                                <ul class='gfield_radio' id='input_50_2'>
                                    <li class='gchoice_50_2_0'><input name='input_2' type='radio' value='yes' id='choice_50_2_0'
                                                                    tabindex='102'/><label for='choice_50_2_0' id='label_50_2_0'>Yes</label>
                                    </li>
                                    <li class='gchoice_50_2_1'><input name='input_2' type='radio' value='no' id='choice_50_2_1' tabindex='103'/><label for='choice_50_2_1'
                                                                                                                id='label_50_2_1'>No</label>
                                    </li>
                                </ul>
                            </div>
                        </li>
                        <li id='field_50_3'
                            class='gfield field_sublabel_below field_description_below hidden_label gfield_visibility_visible' style="display:none;">
                            <label class='gfield_label' for='input_50_3'>Additional Feedback</label>
                            <div class='ginput_container ginput_container_textarea'><textarea name='input_3' id='input_50_3'
                                                                                            class='textarea medium' tabindex='104'
                                                                                            maxlength='600'
                                                                                            placeholder='Feedback, comments, etc.'
                                                                                            aria-invalid="false" rows='10'
                                                                                            cols='50'></textarea></div>
                        </li>
                    </ul>
                </div>
                <div class='gform_footer top_label'><input type='submit' id='gform_submit_button_50' disabled class='gform_button button'
                                                        value='Submit' tabindex='105'
                                                        onclick='if(window["gf_submitting_50"]){return false;}  window["gf_submitting_50"]=true;  '
                                                        onkeypress='if( event.keyCode == 13 ){ if(window["gf_submitting_50"]){return false;} window["gf_submitting_50"]=true;  jQuery("#gform_50").trigger("submit",[true]); }'/>
                    <input type='hidden' class='gform_hidden' name='is_submit_50' value='1'/>
                    <input type='hidden' class='gform_hidden' name='gform_submit' value='50'/>

                    <input type='hidden' class='gform_hidden' name='gform_unique_id' value=''/>
                    <input type='hidden' class='gform_hidden' name='state_50'
                        value='WyJbXSIsIjEzNjNmNTlmM2QzNWRlZjNlNTk2NGE5ODc2M2U2YWFjIl0='/>
                    <input type='hidden' class='gform_hidden' name='gform_target_page_number_50' id='gform_target_page_number_50'
                        value='0'/>
                    <input type='hidden' class='gform_hidden' name='gform_source_page_number_50' id='gform_source_page_number_50'
                        value='1'/>
                    <input type='hidden' name='gform_field_values' value=''/>

                </div>
            </form>
        </div>
    </div>

    <script>
    function openNav() {
    document.getElementById("mySidebar").style.width = "250px";
    document.getElementById("main").style.marginLeft = "250px";
    }

    function closeNav() {
    document.getElementById("mySidebar").style.width = "0";
    document.getElementById("main").style.marginLeft= "0";
    }
    </script>

    <script type='text/javascript'>
        (function ($) {
            // Enable/disable submit button
            $('#choice_50_1_0, #choice_50_1_1').on('change', function () {
                $('#feedback-form .gform_button').prop('disabled', !$(this).val());
            });

            // Show/hide additional comments
            $('#choice_50_2_0, #choice_50_2_1').on('change', function () {
                if ($(this).val() === 'yes') {
                    $('#field_50_3').slideDown('fast');
                } else {
                    $('#field_50_3').slideUp('fast');
                }
            });

            $('#gform_50').on('submit', function(e) {
                e.preventDefault();
                var $form = $(this);

                $form.css({
                    'opacity': .5,
                    'cursor': 'progress',
                });

                $.ajax({
                    type: "post",
                    dataType: "json",
                    url: 'https://www.vertica.com/wp-admin/admin-ajax.php',
                    data: {
                        action: 'python_feedback',
                        formData: $(this).serializeArray(),
                    },
                    success: function (response) {
                        if (response.is_valid) {
                            $form.html(response.confirmation_message);
                        } else {
                            console.log('something went wrong');
                        }

                        console.log( response );
                        $form.css({
                            'opacity': 1,
                            'cursor': 'default',
                        });
                    }
                });
            });
        })(jQuery);
    </script>
    
    
"""


import os
import re
import sys
from datetime import date

sys.path.insert(0, os.path.abspath(".."))
# Local Sphinx extensions
sys.path.insert(0, os.path.abspath("_ext"))


project = "VerticaPy"
copyright = f"2023-{date.today().year} Vertica or its affiliates. All rights reserved."
author = "Vertica"
release = "1.1.x"
# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "IPython.sphinxext.ipython_directive",
    "IPython.sphinxext.ipython_console_highlighting",
    "nbsphinx",
    "sphinx_inline_tabs",
    "sphinx_design",
    "sphinx_copybutton",
    "sphinx.ext.graphviz",
    "pdf_embed",
]

templates_path = ["_templates"]

exclude_patterns = []

import verticapy  # isort:skip

# version = '%s r%s' % (pandas.__version__, svn_version())
version = str(verticapy.__version__)

autosummary_generate = True


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output


html_theme = "furo"  #'pydata_sphinx_theme'

html_static_path = ["_static"]


html_logo = "_static/vertica-rocket.png"


# Theme Options for Furo theme

html_theme_options = {
    "footer_icons": [
        {
            "name": "Privacy Policy",
            "url": "https://www.rocketsoftware.com/en-us/legal/privacy-policy",
            "html": "Privacy Policy",
            "class": "bottom_buttons",
        },
        {
            "name": "Cookie Notice",
            "url": "https://www.rocketsoftware.com/en-us/legal/cookie-notice",
            "html": "Cookie Notice",
            "class": "bottom_buttons",
        },
    ],
    "announcement": f"""<div class='centered-content'>
                            
                        </div>



                    <div class="main-header-container">

                        <div class="very-top-container">

                            <a class="header-brand" href="__VERTICAPY_HOME__" aria-label="VerticaPy home">
                            
                                <span class="header-brand-logo" aria-hidden="true"></span>
                                <span>VerticaPy</span>
                            </a>

                            <div class="top-dropdown">
                                <button class="dropdown-btn">&#9776;</button>
                                <div class="dropdown-content">
                                    <a class="top-button" href="./getting_started/index.html" id="sitenav-solutions">Getting Started</a>
                                    <a class="top-button" href="./about/index.html" id="sitenav-solutions">About Us</a>
                                    <a class="top-button" href="./reference/index.html" id="sitenav-solutions">API Reference</a>
                                    <a class="top-button" href="./examples/index.html" id="sitenav-solutions">Examples</a>
                                </div>
                            </div>
                            <div class="search-top-dropdown">
                                <button class="search-dropdown-btn">
                                    <svg width="30" height="30" viewBox="0 0 100 100" xmlns="http://www.w3.org/2000/svg" fill="none" stroke="#000000" stroke-width="10">
                                    <!-- Handle -->
                                    <line x1="60" y1="60" x2="85" y2="85"></line>
                                    <!-- Glass -->
                                    <circle cx="35" cy="35" r="30"></circle>
                                    </svg>
                                </button>
                                <div class="search-dropdown-content">
                                    <form class="sidebar-search-container_top-2" method="get" action="search.html" role="search">
                                    <input class="sidebar-search" placeholder="Search" name="q" aria-label="Search">
                                    <input type="hidden" name="check_keywords" value="yes">
                                    <input type="hidden" name="area" value="default">
                                    </form>
                                </div>
                            </div>
                            <div class="right-top-container">
                                <div class='top_search'>
                                    <form class='sidebar-search-container sidebar-search-container_top' method='get' action='search.html' role='search'>
                                        <input class='sidebar-search' placeholder='Search' name='q' aria-label='Search'>
                                        <input type='hidden' name='check_keywords' value='yes'>
                                        <input type='hidden' name='area' value='default'>
                                    </form>
                                </div>
                                <div class="form-group">
                                    <select class="form-control" id="filter-select" name="filter-select" onchange="switchVersion(this.value)">
                                        <option value="1.1.x" selected>1.1.x</option>
                                        <option value="1.0.x">1.0.x</option>
                                    </select>
                                </div>
                                <div class="color-theme-container">
                                    <button class="theme-toggle">
                                        <div class="visually-hidden">Toggle Light / Dark / Auto color theme</div>
                                        <svg class="theme-icon-when-auto-light"><use href="#svg-sun-with-moon"></use></svg>
                                        <svg class="theme-icon-when-dark"><use href="#svg-moon"></use></svg>
                                        <svg class="theme-icon-when-light"><use href="#svg-sun"></use></svg>
                                    </button>
                                </div>
                            </div>
                            
                        </div>
                        <div class="top-bottom-container">

                            <div class="top-button-container">
                                <a class="top-button" href="./index.html" id="sitenav-solutions">Home</a>
                                <a class="top-button" href="./about/index.html" id="sitenav-solutions">About Us</a>
                                <a class="top-button" href="./reference/index.html" id="sitenav-solutions">API Reference</a>
                                <a class="top-button" href="./examples/index.html" id="sitenav-solutions">Examples</a>
                            </div>

                            <div class="right-content">
                                <button class="github-button" onclick="window.open('https://github.com/vertica/VerticaPy', '_blank')">
                                    <span class="button-text">View on GitHub</span>
                                    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 496 512" width="20px" height="20px" fill="white">

                                        <path d="M165.9 397.4c0 2-2.3 3.6-5.2 3.6-3.3.3-5.6-1.3-5.6-3.6 0-2 2.3-3.6 5.2-3.6 3-.3 5.6 1.3 5.6 3.6zm-31.1-4.5c-.7 2 1.3 4.3 4.3 4.9 2.6 1 5.6 0 6.2-2s-1.3-4.3-4.3-5.2c-2.6-.7-5.5.3-6.2 2.3zm44.2-1.7c-2.9.7-4.9 2.6-4.6 4.9.3 2 2.9 3.3 5.9 2.6 2.9-.7 4.9-2.6 4.6-4.6-.3-1.9-3-3.2-5.9-2.9zM244.8 8C106.1 8 0 113.3 0 252c0 110.9 69.8 205.8 169.5 239.2 12.8 2.3 17.3-5.6 17.3-12.1 0-6.2-.3-40.4-.3-61.4 0 0-70 15-84.7-29.8 0 0-11.4-29.1-27.8-36.6 0 0-22.9-15.7 1.6-15.4 0 0 24.9 2 38.6 25.8 21.9 38.6 58.6 27.5 72.9 20.9 2.3-16 8.8-27.1 16-33.7-55.9-6.2-112.3-14.3-112.3-110.5 0-27.5 7.6-41.3 23.6-58.9-2.6-6.5-11.1-33.3 2.6-67.9 20.9-6.5 69 27 69 27 20-5.6 41.5-8.5 62.8-8.5s42.8 2.9 62.8 8.5c0 0 48.1-33.6 69-27 13.7 34.7 5.2 61.4 2.6 67.9 16 17.7 25.8 31.5 25.8 58.9 0 96.5-58.9 104.2-114.8 110.5 9.2 7.9 17 22.9 17 46.4 0 33.7-.3 75.4-.3 83.6 0 6.5 4.6 14.4 17.3 12.1C428.2 457.8 496 362.9 496 252 496 113.3 383.5 8 244.8 8zM97.2 352.9c-1.3 1-1 3.3.7 5.2 1.6 1.6 3.9 2.3 5.2 1 1.3-1 1-3.3-.7-5.2-1.6-1.6-3.9-2.3-5.2-1zm-10.8-8.1c-.7 1.3.3 2.9 2.3 3.9 1.6 1 3.6.7 4.3-.7.7-1.3-.3-2.9-2.3-3.9-2-.6-3.6-.3-4.3.7zm32.4 35.6c-1.6 1.3-1 4.3 1.3 6.2 2.3 2.3 5.2 2.6 6.5 1 1.3-1.3.7-4.3-1.3-6.2-2.2-2.3-5.2-2.6-6.5-1zm-11.4-14.7c-1.6 1-1.6 3.6 0 5.9 1.6 2.3 4.3 3.3 5.6 2.3 1.6-1.3 1.6-3.9 0-6.2-1.4-2.3-4-3.3-5.6-2z"></path></svg>
                                </button>
                            </div>
                    </div>
                </div>""",
    "light_css_variables": {
        "color-announcement-background": "white",
        "color-announcement-text": "#101c2f",
    },
}

html_favicon = "_static/vp_logo.png"
# Customization
html_css_files = [
    "css/custom_styling.css",
    "css/rocket_branding.css",
    "css/pdf_embed.css",
    "https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap",
    "https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/fontawesome.min.css",
    "https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/solid.min.css",
    "https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/brands.min.css",
    "https://cdnjs.cloudflare.com/ajax/libs/font-awesome/4.7.0/css/font-awesome.min.css",
]
html_js_files = ["js/highcharts_offline.js"]


# -- Redirects for pages moved by the documentation restructuring ------------
# Pages used to live directly under the HTML root (e.g. ``connection.html``).
# For every row of ``redirects.csv`` a small HTML page is written at the old
# location so that existing links and bookmarks keep working.

REDIRECT_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="verticapy-redirect" content="{url}">
<title>VerticaPy</title>
<script>window.location.replace("{url}" + window.location.search + window.location.hash);</script>
<meta http-equiv="refresh" content="0; url={url}">
</head>
<body>
<p>This page has moved to <a href="{url}">{url}</a>.</p>
</body>
</html>
"""


def write_redirects(app, exception):
    if exception is not None or app.builder.name != "html":
        return
    import csv
    import logging

    logger = logging.getLogger("sphinx.redirects")
    with open(os.path.join(app.srcdir, "redirects.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            old_page = os.path.join(app.outdir, row["old_page"] + ".html")
            new_url = row["new_page"] + ".html"
            # Never overwrite a real page; redirects from a previous build are
            # recognised by their marker and rewritten.
            if os.path.exists(old_page):
                with open(old_page, encoding="utf-8") as existing:
                    if "verticapy-redirect" not in existing.read():
                        logger.warning(
                            "Redirect not written, page exists: %s", old_page
                        )
                        continue
            if not os.path.exists(os.path.join(app.outdir, new_url)):
                logger.warning("Redirect target does not exist: %s", new_url)
            with open(old_page, "w", encoding="utf-8") as out:
                out.write(REDIRECT_TEMPLATE.format(url=new_url))


# -- Embedded figure clean-up -------------------------------------------------
# Figures are embedded with ``.. raw:: html`` from files produced by Plotly's
# ``write_html`` and VerticaPy's Highcharts ``htmlcontent``. Each pattern
# below only matches the markup these libraries generate.
#
# * Recent Plotly versions emit ``<style>html, body {height: 100%;}</style>``
#   in the document head and ``height:100%`` on the wrapper ``<div>``. Once
#   embedded in a page, the first rule clamps the whole page to the viewport
#   height and the second makes Plotly's autosize grow figures inside tabs,
#   so the following content overlaps the figure.
# * code.highcharts.com rejects script requests without a ``Referer`` header,
#   which is the case when the HTML documentation is opened from disk
#   (``file://``), so Highcharts figures stay on "Loading....". jsDelivr
#   serves the same Highcharts 6 files from the official npm package. Only
#   version 6 library and module scripts are rewritten; other versions,
#   unversioned URLs and map data are left unchanged. Both CDNs still require
#   internet access; without it, ``_static/js/highcharts_offline.js``
#   replaces "Loading...." with a message.

_PLOTLY_HEAD_STYLE = re.compile(
    r'(<head>\s*<meta charset="utf-8"\s*/?>\s*)'
    r"<style>html, body \{height: 100%;\}</style>"
)
_PLOTLY_WRAPPER_HEIGHT = re.compile(
    r'(<div style=")height:100%; (width:[^"]*">\s*'
    r"<script[^>]*>\s*window\.PlotlyConfig)"
)
_HIGHCHARTS_SCRIPT_SRC = re.compile(
    r'(<script\b[^>]*?\ssrc=")https?://code\.highcharts\.com/(?:maps/)?6/'
    r'(?=(?:highcharts(?:-more|-3d)?|highmaps|modules/[a-z0-9-]+)\.js(?:[?#][^"]*)?")'
)


def clean_embedded_figures(app, pagename, templatename, context, doctree):
    body = context.get("body")
    if not body:
        return
    body = _PLOTLY_HEAD_STYLE.sub(r"\1", body)
    body = _PLOTLY_WRAPPER_HEIGHT.sub(r"\1\2", body)
    body = _HIGHCHARTS_SCRIPT_SRC.sub(
        r"\1https://cdn.jsdelivr.net/npm/highcharts@6/", body
    )
    context["body"] = body


def setup(app):
    app.connect("html-page-context", clean_embedded_figures)
    app.connect("build-finished", write_redirects)
