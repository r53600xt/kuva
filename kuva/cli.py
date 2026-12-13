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

    h = sub.add_parser("hunt", help="hunt the web for an image (or words), choosing start points automatically")
    h.add_argument("image", nargs="?", help="image file to look for")
    h.add_argument("--words", default=None, help="describe what to look for (when there is no image)")
    h.add_argument("--keyword", default=None)
    h.add_argument("--words-blend", action="store_true",
                   help="blend words with the picture instead of requiring the picture to show them")
    h.add_argument("--image-weight", type=float, default=80,
                   help="with both an image and --words: 100 = only the picture counts, 0 = only the words")
    h.add_argument("--from", dest="date_from", default=None, help="posted online from, YYYY-MM-DD")
    h.add_argument("--to", dest="date_to", default=None, help="posted online to, YYYY-MM-DD")
    h.add_argument("--start", nargs="*", default=[], help="start addresses (default: choose automatically)")
    h.add_argument("--hours", type=float, default=None)
    h.add_argument("--max-results", type=int, default=None)
    h.add_argument("--max-disk-mb", type=float, default=None)
    h.add_argument("--max-pages", type=int, default=20000)
    h.add_argument("--depth", type=int, default=3)
    h.add_argument("--other-sites", action="store_true")
    h.add_argument("--wayback", action="store_true", help="also crawl archived copies for the date range")

    args = p.parse_args(argv)

    if args.cmd == "serve":
        import socket

        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", args.port)) == 0:
                print(f"Another Kuva (or another program) is already using http://127.0.0.1:{args.port}.")
                print("Close every other Kuva window, or restart the computer, then run start.bat again.")
                raise SystemExit(1)

    from .app import Kuva

    kuva = Kuva(args.data)
    if args.cmd == "serve":
        import threading

        import uvicorn

        from . import __version__
        from .app import create_app

        url = f"http://127.0.0.1:{args.port}"
        print(f"Kuva {__version__} is running at {url}")
        print(f"Program folder: {Path(__file__).resolve().parent.parent}")
        print(f"Data folder:    {args.data}")
        if not args.no_browser:
            # Open the browser only once the server is up, so it never shows an old copy.
            # The version in the address makes the browser load the page afresh after an update.
            threading.Timer(1.5, webbrowser.open, args=(f"{url}/?v={__version__}",)).start()
        uvicorn.run(create_app(kuva), host="127.0.0.1", port=args.port, log_level="warning")
    elif args.cmd == "hunt":
        asyncio.run(_hunt(kuva, args))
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


async def _hunt(kuva, args) -> None:
    from PIL import Image

    from .crawler import CrawlJob, Target
    from .seeds import find_start_points
    from .match import fingerprint

    if not args.image and not args.words:
        raise SystemExit("Give an image file or --words.")
    image = Image.open(args.image) if args.image else None
    fp = text_vector = None
    if image is not None:
        image.load()
        image = image.convert("RGB")
        fp = fingerprint(kuva.embedder, image)
    gate = None
    if args.words:
        text_vector = kuva.embedder.embed_text(args.words)
        if not args.words_blend:
            from .words import WordGate
            gate = WordGate(kuva.embedder, args.words)
    seeds = [x if x.startswith(("http://", "https://")) else "https://" + x for x in args.start]
    info = None
    direct, dates, sources = [], {}, {}
    if not seeds:
        print("Finding start points…")
        sp = await find_start_points(embedder=kuva.embedder, settings=kuva.settings, image=image,
                                     words=args.words, keyword=args.keyword,
                                     date_from=args.date_from, date_to=args.date_to)
        if sp.description:
            print("Kuva sees:", ", ".join(sp.description))
        for note in sp.notes:
            print(note)
        print("Start points:", ", ".join(f"{v} from {k}" for k, v in sp.counts().items()) or "none")
        if not sp.urls and not sp.direct:
            raise SystemExit("No start points found; give some with --start.")
        seeds = sp.urls
        direct, dates, sources = sp.direct, sp.dates, dict(sp.reasons)
        info = {"description": sp.description, "counts": sp.counts(), "notes": sp.notes}
    s = kuva.settings
    job = CrawlJob(seeds=seeds, max_pages=args.max_pages, max_hours=args.hours, max_depth=args.depth,
                   follow_other_sites=args.other_sites, max_results=args.max_results,
                   max_disk_mb=args.max_disk_mb, start_info=info,
                   target=Target(fp=fp, vector=fp.clip if fp else None, phash=fp.phash if fp else None,
                                 text_vector=text_vector, gate=gate,
                                 image_weight=args.image_weight / 100, threshold=s.similarity_threshold,
                                 exact_distance=s.exact_hash_distance),
                   use_wayback=args.wayback, wayback_from=args.date_from, wayback_to=args.date_to,
                   date_from=args.date_from, date_to=args.date_to,
                   direct=direct, known_dates=dates, seed_sources=sources)
    task = asyncio.create_task(kuva.crawler.run(job))
    try:
        while not task.done():
            st = kuva.crawler.status
            print(f"\rpages {st.pages}  images {st.images}  matches {st.matches}", end="", flush=True)
            await asyncio.sleep(2)
    except asyncio.CancelledError:
        kuva.crawler.cancel()
        await task
    st = task.result()
    print(f"\nDone: {st.stop_reason}. {st.matches} matches. Open `kuva serve` and search with the same image to see them.")


if __name__ == "__main__":
    main()
