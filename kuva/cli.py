"""Command line: `kuva serve` opens the app; `kuva crawl` crawls without it."""

from __future__ import annotations

import argparse
import asyncio
import webbrowser
from pathlib import Path

from .config import default_data_dir


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="kuva", description="Personal reverse image search")
    p.add_argument("--data", type=Path, default=default_data_dir(), help="data folder (default: ~/kuva-data)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="start the search page")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--no-browser", action="store_true")

    c = sub.add_parser("crawl", help="crawl start addresses into the index")
    c.add_argument("seeds", nargs="+")
    c.add_argument("--max-pages", type=int, default=5000)
    c.add_argument("--hours", type=float, default=None)
    c.add_argument("--depth", type=int, default=3)
    c.add_argument("--other-sites", action="store_true", help="follow links to other websites")
    c.add_argument("--max-disk-mb", type=float, default=None)
    c.add_argument("--wayback", action="store_true", help="also crawl Internet Archive copies of the sites")
    c.add_argument("--wayback-from", default=None, help="archive date range start, YYYY-MM-DD")
    c.add_argument("--wayback-to", default=None, help="archive date range end, YYYY-MM-DD")

    args = p.parse_args(argv)

    from .app import Kuva

    kuva = Kuva(args.data)
    if args.cmd == "serve":
        import uvicorn

        from .app import create_app

        url = f"http://127.0.0.1:{args.port}"
        print(f"Kuva is running at {url}  (data: {args.data})")
        if not args.no_browser:
            webbrowser.open(url)
        uvicorn.run(create_app(kuva), host="127.0.0.1", port=args.port, log_level="warning")
    else:
        from .crawler import CrawlJob

        seeds = [x if x.startswith(("http://", "https://")) else "https://" + x for x in args.seeds]
        job = CrawlJob(seeds=seeds, max_pages=args.max_pages, max_hours=args.hours, max_depth=args.depth,
                       follow_other_sites=args.other_sites, max_disk_mb=args.max_disk_mb,
                       use_wayback=args.wayback or bool(args.wayback_from or args.wayback_to),
                       wayback_from=args.wayback_from, wayback_to=args.wayback_to)

        async def run():
            task = asyncio.create_task(kuva.crawler.run(job))
            while not task.done():
                st = kuva.crawler.status
                print(f"\rpages {st.pages} (archived {st.archived_pages})  images {st.images}  errors {st.errors}",
                      end="", flush=True)
                await asyncio.sleep(2)
            st = task.result()
            print(f"\nDone: {st.stop_reason}. {st.pages} pages, {st.images} images added.")

        try:
            asyncio.run(run())
        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    main()
