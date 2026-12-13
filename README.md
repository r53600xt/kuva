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
- **Fingerprints:** CLIP for what a picture shows (and for matching words),
  DINOv2 for how it looks, and two perceptual hashes (tried on several crops and
  mirrored) for "the same picture, cropped, resized, recoloured or recompressed".
  Copies are labelled *same picture*. Images indexed before version 0.5 get the
  DINOv2 fingerprint in the background from their thumbnails the first time the new
  version starts; the top bar shows how many are left.
- **Words as a requirement:** with "Pictures must show what I typed" (on by
  default), typing *car* keeps only pictures where CLIP sees a car among the few
  main things in view, judged from the picture itself, not the page text. Your
  search picture then ranks those at full strength. Hunts keep only such pictures.
  Untick it to blend words and picture with the slider instead.
- **Crop:** drag a box on your search picture to search for only that part. Hunts
  use the same box.
- **Matching test:** with a picture chosen, *Test matching with this picture* makes
  10 edited copies (smaller, compressed, cropped, mirrored, black and white,
  rotated, captioned, inside a screenshot) and shows which ones Kuva still
  recognises, and how close anything already in the index comes. It tells you
  whether the matching or the finding is the weak part.
- **Hunt report:** after a hunt, the Crawl tab shows the closest pictures it saw
  (even below the match level) and which start source led to them.
- **Crawl date window:** set "Only pages posted from/to" on the Crawl tab (a hunt
  copies the dates from your search). Pictures on pages dated outside the window
  are skipped, sites whose domain was registered after it (checked through RDAP)
  are skipped, and a site whose dated pages are all newer is dropped. Pages with
  no date are kept unless you untick "Keep pages with no known date".
- **Best-first hunting:** links on pages whose pictures came close are followed
  first, and a site with 40 pages and nothing close is dropped as a dead end.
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
- **Wayback calendar links:** paste the address of a Wayback Machine calendar as a start
  address, such as `web.archive.org/web/*/example.com/gallery` or one opened at a year
  (`web.archive.org/web/2009*/example.com`). The calendar itself is built by JavaScript,
  so Kuva asks the archive's CDX API for that page's captures (one a day at most) within
  your dates and the calendar's year, picks *Archived copies of each start page* (12 by
  default) spread evenly across them, and fetches each in its raw form. Links inside a
  copy are followed inside the archive, to the same site's pages from about the same
  time (the archive serves the nearest capture); pictures are dated by their capture.
  `web.archive.org/web/*/example.com/*` takes the first copy of every archived address
  on the site instead, and a single snapshot link (`web.archive.org/web/20090314092653/…`)
  works too. With *Also crawl Internet Archive copies*, each ordinary start page gets the
  same spread of copies.
- Any site that answers "too many requests" is paused automatically.

- **Automatic start points:** leave the start addresses empty after a search and Kuva
  picks them itself. It describes your image with CLIP (shown as *Kuva sees: …*), then
  asks these sources where similar pictures are, using the description, your keyword
  and your date range:

  | Source | Key | What it adds |
  | --- | --- | --- |
  | Openverse | none | Openly licensed images from Flickr, Wikimedia, museums and more |
  | Wikimedia Commons | none | Freely licensed photos |
  | Internet Archive | none | Image collections, limited to your date range |
  | Marginalia | none (shared key; a personal one is free by email) | Small independent websites |
  | Brave Search | [api-dashboard.search.brave.com](https://api-dashboard.search.brave.com) | Web and image results; $5 free credit a month, about 1,000 searches; card needed |
  | Mojeek | [mojeek.com/services/search/web-search-api](https://www.mojeek.com/services/search/web-search-api/) | Independent web index; free credit, then about £2 per 1,000 searches |
  | Flickr public feed | none | The newest public Flickr photos with matching tags (20 per tag) |
  | Flickr search | [flickr.com/services/apps/create](https://www.flickr.com/services/apps/create/) | Photo search by upload date; needs Flickr Pro |
  | Tumblr | [tumblr.com/oauth/apps](https://www.tumblr.com/oauth/apps) (free; use the "OAuth Consumer Key") | Posts by tag and date, then the RSS feeds of the blogs that posted them |
  | Naver Blog | NAVER API HUB on [Naver Cloud Platform](https://www.ncloud.com) (search is free for now; Client ID + Secret) | Korean blog posts by words and date, then the RSS feeds of those blogs |
  | YouTube | YouTube Data API v3 key from [Google Cloud](https://console.cloud.google.com) (free; 100 searches a day) | Video thumbnails with upload date and title; clicking one opens the video |
  | Daum (Kakao) | [Kakao Developers](https://developers.kakao.com): create an app, then App › Platform Keys › REST API key (free; 30,000 searches a day per kind) | Korean pictures with their pages, plus Tistory, Naver and Daum café posts, all by words and date |
  | SerpApi | [serpapi.com](https://serpapi.com) | Google Lens (finds the same picture) and Google Images; 250 searches a month free |

  Keys go in Settings. A source that fails is skipped and named on the Crawl tab. Kuva
  never scrapes Google or other search engines directly.

  Flickr's robots.txt forbids crawling its pages, so Kuva never crawls flickr.com: it
  takes Flickr photos only from the official API, the public feed and Openverse, and
  links to their pages. Tumblr blogs can be crawled: give `name.tumblr.com` or
  `tumblr.com/name` as a start address and Kuva also reads the blog's RSS feed, which
  lists posts with their pictures and dates. Naver blogs work the same way: give
  `blog.naver.com/id` and Kuva reads `rss.blog.naver.com/id.xml` and the blog's mobile
  pages (`m.blog.naver.com`), which hold the pictures directly. Like every site, Naver's
  robots.txt decides what Kuva may fetch. Tistory blogs are plain HTML: give
  `name.tistory.com` and Kuva also reads `name.tistory.com/rss` for posts with dates.
  Pictures on Kakao's image servers (`blog.kakaocdn.net`, `daumcdn.net`) are fetched in
  full size, even with "follow links to other websites" off, because they are the blog's own
  pictures.

  YouTube comes only through its official API: Kuva never crawls YouTube's pages, and its
  robots.txt forbids the channel feeds. One YouTube search stops at about 500 videos, so
  Kuva splits each hunt's search into date slices across your dates; slices that fill up
  are searched deeper, in other sort orders, and in the extra languages and countries from
  Settings. Channels whose videos came close are read in full (50 videos per unit of the
  10,000 daily units), and channel addresses (`youtube.com/@name`, `youtube.com/channel/UC…`)
  work as start addresses. Settings shows how much of today's YouTube allowance is used.

  To get a YouTube key: open console.cloud.google.com and sign in with a Google account;
  create a project; in *APIs & Services › Library* find **YouTube Data API v3** and press
  *Enable*; then in *APIs & Services › Credentials* choose *Create credentials › API key* and
  paste the key into Kuva's Settings. Archive crawling covers the
  first 10 sites found.

## Setup on Windows

1. Install Python from [python.org](https://www.python.org/downloads/) and tick
   "Add python.exe to PATH" on the first install screen. Any version from 3.11 up works.
2. Download this repository (green *Code* button, then *Download ZIP*) and unzip it.
3. Double-click **start.bat** in the unzipped folder.

The first run sets everything up (about 3 GB, 5 to 15 minutes), including the
graphics-card version of PyTorch. After that, double-clicking start.bat opens Kuva in
your browser at `http://127.0.0.1:8765` within seconds. Close the black window to stop
it. If setup stops with an error, run start.bat again and it continues where it stopped.

Data (index, thumbnails and settings) is kept in `C:\Users\<you>\kuva-data`, outside
the program folder, so updates never touch it.

## Updating

Double-click **update.bat**, then start.bat. The update downloads the latest version
of the `main` branch and copies it over the program folder, leaving the installed
environment (`.venv`) and your data alone; start.bat then installs anything new the
update needs. While the repository is private, the first update asks once for a
read-only GitHub token (the window explains how to make one) and keeps it in
`kuva-data\github-token.txt`. To follow another branch, put its name in a file
called `branch.txt` next to update.bat.

<details><summary>Manual setup instead of start.bat</summary>

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -e ".[clip]"
.venv\Scripts\python -m kuva serve
```

Use `.venv\Scripts\python -m kuva --data D:\kuva-data serve` to keep the data on another drive.
</details>

You can also crawl from the command line without the app:

```powershell
.venv\Scripts\python -m kuva crawl https://example.com/gallery --hours 8 --depth 4 --max-disk-mb 5000
.venv\Scripts\python -m kuva crawl example.com --wayback-from 2010-01-01 --wayback-to 2014-12-31 --hours 8
.venv\Scripts\python -m kuva hunt C:\Pictures\boat.jpg --from 2012-01-01 --to 2016-12-31 --hours 8 --max-results 300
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
