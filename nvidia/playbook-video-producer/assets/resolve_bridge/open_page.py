"""open_page.py - switch DaVinci Resolve to a page (media|cut|edit|fusion|color|fairlight|deliver).

The API can switch PAGES but not open a specific Inspector panel, so this gets the user to the page
where a tool lives (e.g. Edit, where the Inspector Smart Reframe controls are).

  <x64py> resolve_bridge/open_page.py edit          # or import open_page; open_page.open_page("edit")

ONE BODY, TWO BACKENDS (ADR-041).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

PAGES = ("media", "cut", "edit", "fusion", "color", "fairlight", "deliver")

OPEN_PAGE_BODY = """
page = str(args.get("page") or "edit").lower()
ok = resolve.OpenPage(page)
result = {"ok": bool(ok), "page": page, "current": resolve.GetCurrentPage()}
"""


def open_page(page="edit", timeout=60.0):
    """Switch Resolve to `page` on whichever backend VP_RESOLVE_BACKEND selects. Returns a dict."""
    import resolve_op
    try:
        return resolve_op.run(OPEN_PAGE_BODY, {"page": page}, timeout=timeout)
    except resolve_op.OpError as e:
        return {"error": str(e), "page": page}


if __name__ == "__main__":
    pg = (sys.argv[1] if len(sys.argv) > 1 else "edit").lower()
    r = open_page(pg)
    print(("OK " if r.get("ok") else "FAIL ") + pg + (" - " + r["error"] if r.get("error") else ""))
