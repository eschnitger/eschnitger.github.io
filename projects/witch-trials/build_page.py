"""Fill template.html with data/data.json. Writes two versions:

witch-trials.html  one self-contained page
_embed.html        the same page as a fragment, included by index.qmd on the website
"""
import re
from pathlib import Path

H = Path(__file__).resolve().parent
SCOPE = "main.content .witch"


def scope(css):
    """Prefix every selector so the page's styles stay off the rest of the site."""
    css = css.replace(":root{", "&{").replace("main{", "&{")
    css = re.sub(r"(?m)^\*\{.*\}$|^body\{.*\}$|^h1\{.*\}$", "", css)

    def one(m):
        sels = [s.strip() for s in m.group(2).split(",")]
        return m.group(1) + ",".join(SCOPE if s == "&" else f"{SCOPE} {s}" for s in sels) + "{"
    return re.sub(r"((?:^|[{}])\s*)([^{}@]+)\{", lambda m: one(m), css)


def embed(page):
    css = re.search(r"<style>(.*?)</style>", page, re.S).group(1)
    media = css.index("@media")
    small = re.fullmatch(r"@media\((.*?)\)\{(.*)\}\s*", css[media:], re.S)
    css = scope(css[:media]) + f"\n@media({small[1]}){{{scope(small[2])}}}"
    css += f"\n{SCOPE}{{max-width:1040px;margin:0;padding:0;font-size:16px;line-height:1.55}}{SCOPE} *{{box-sizing:border-box}}"
    css += f"\n{SCOPE} h2{{border:0;padding:0;margin:0}}{SCOPE} header .dek{{margin-top:0}}"
    body = re.search(r"<main>(.*?)</main>", page, re.S).group(1)
    body = re.sub(r"<h1>.*?</h1>\n", "", body)      # the site prints the title
    script = re.search(r"<script>(.*?)</script>", page, re.S).group(1)
    return (f"<style>{css}</style>\n<div class=\"witch\">{body}<div id=\"tip\"></div></div>\n"
            f"<script>(()=>{{{script}}})();</script>\n")


page = (H / "template.html").read_text().replace("/*DATA*/", (H / "data/data.json").read_text())
(H / "witch-trials.html").write_text(page)
(H / "_embed.html").write_text(embed(page))
print("wrote witch-trials.html and _embed.html")
