# Kuva

A personal reverse image search engine. Kuva crawls websites politely (overnight if
you like), fingerprints every image it finds with CLIP, and lets you search the
collection by image or by words, filtered by when an image was posted online.

Everything runs on your own PC. Results show as a thumbnail grid that links to the
full image and the page it came from.

## What works so far

- **Crawl** start addresses you give it, following links as deep as you allow,
  staying on those sites or wandering to other sites.
- **Polite by default:** obeys robots.txt (including Crawl-delay), waits between
  requests to the same site, never logs in or tries to get around blocks.
- **Fingerprints:** CLIP for "looks similar" and a perceptual hash for "the same
  picture, maybe resized or recompressed". Exact copies are labelled *same image*.
- **Dates:** each image gets the date its page says it was published (article
  metadata, JSON-LD, `<time>`); otherwise the server's Last-Modified date, shown
  as approximate.
- **Search** by image or by words, plus a keyword filter, a posted-online date range,
  and the number of results you want.
- **Hunt:** after a search, start a crawl that keeps the matches for that image and
  steers toward the sites that produce them. Each crawl can stop after a number of
  matches, a disk limit (MB), a time limit or a page limit.
- **Settings page:** shared index size limit (least recently used images are removed
  first when it is exceeded), similarity threshold, crawl politeness and more.

- **Internet Archive (stage 2):** tick *Also crawl Internet Archive copies* and pick
  a date range. Kuva lists the archived pages of your start sites from that period,
  fetches them and their images from the archive, and dates each image by its capture
  date (shown as *archived*), or by the page's own date when that is earlier. Images
  that have vanished from the live web can still be found this way. The archive only
  allows about 13 requests a minute, so this part is slow: roughly 6,000 pages and
  images per night. If the archive asks Kuva to slow down, it pauses for about 5 minutes.
- Any site that answers "too many requests" is paused automatically.

- **Automatic start points (stage 3):** leave the start addresses empty after a search
  and Kuva picks them itself. It describes your image with CLIP (shown as *Kuva sees:
  …*), then asks Google Lens for pages that already show similar images, Google Images
  for pages matching the description, your keyword and date range, and Wikimedia Commons
  for freely licensed photos. Google Lens and Google Images need a free
  [SerpApi](https://serpapi.com) key in Settings (250 searches a month; one hunt uses
  about 3). Without a key only Wikimedia Commons is used. The crawler then favours the
  sites that produce matches. Archive crawling covers the first 10 sites found.

## Setup on Windows

1. Install **Python 3.11 or 3.12** from [python.org](https://www.python.org/downloads/)
   and tick "Add python.exe to PATH" during install.
2. Open **PowerShell** in the folder where you cloned this repository and create a
   virtual environment:

   ```powershell
   py -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

3. Install PyTorch with CUDA support for your RTX card. Use the install command that
   [pytorch.org's Get Started page](https://pytorch.org/get-started/locally/) gives
   you for *Windows, Pip, Python, CUDA*. It looks like:

   ```powershell
   pip install torch --index-url https://download.pytorch.org/whl/cu126
   ```

4. Install Kuva with CLIP:

   ```powershell
   pip install -e ".[clip]"
   ```

   The first start downloads the CLIP model (about 1.7 GB) once.

5. Start it:

   ```powershell
   kuva serve
   ```

   Your browser opens at `http://127.0.0.1:8765`. Data (index and thumbnails) is kept
   in `C:\Users\<you>\kuva-data`; use `kuva --data D:\kuva-data serve` to put it on
   another drive.

You can also crawl from the command line without the app:

```powershell
kuva crawl https://example.com/gallery --hours 8 --depth 4 --max-disk-mb 5000
kuva crawl example.com --wayback-from 2010-01-01 --wayback-to 2014-12-31 --hours 8
kuva hunt C:\Pictures\boat.jpg --from 2012-01-01 --to 2016-12-31 --hours 8 --max-results 300
```

## Using it

1. **Crawl tab:** paste start addresses, set limits, press *Start crawl*. Leave it
   running; the numbers update live.
2. **Search tab:** choose or drop an image (or type a description), optionally a
   keyword and a date range, and press *Search*.
3. Press *Hunt for more on the web…* to go back to the Crawl tab with "hunt for my last
   search image" ticked. Leave the start addresses empty to let Kuva choose, set your
   limits, and start. Matches appear under the crawl stats as they are found.

## Development

```bash
pip install -e ".[dev]"
pytest
```

Tests use a small built-in fingerprint instead of CLIP and a fake website, so they
run without a GPU or network.
