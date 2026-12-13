from bs4 import BeautifulSoup

from kuva.dates import page_published_date, parse_date, wayback_timestamp_date
from kuva.extract import parse_page


def test_parse_date_formats():
    assert parse_date("2016-03-04T10:00:00Z") == "2016-03-04"
    assert parse_date("Wed, 21 Oct 2015 07:28:00 GMT") == "2015-10-21"
    assert parse_date("20120101") == "2012-01-01"
    assert parse_date("not a date") is None
    assert wayback_timestamp_date("20150314092653") == "2015-03-14"


def test_page_date_sources():
    meta = '<meta property="article:published_time" content="2014-05-06T00:00:00+00:00">'
    assert page_published_date(BeautifulSoup(meta, "lxml")) == "2014-05-06"
    ld = '<script type="application/ld+json">{"@graph":[{"datePublished":"2011-02-03"}]}</script>'
    assert page_published_date(BeautifulSoup(ld, "lxml")) == "2011-02-03"
    t = '<time datetime="2019-12-31">Dec 31</time>'
    assert page_published_date(BeautifulSoup(t, "lxml")) == "2019-12-31"
    assert page_published_date(BeautifulSoup("<p>hi</p>", "lxml")) is None


def test_parse_page_images_and_links():
    html = """<html><head><title>Boats</title></head><body>
      <img src="/a.jpg" alt="red boat">
      <img srcset="/s.jpg 320w, /l.jpg 1200w" src="/s.jpg">
      <img data-src="lazy.png">
      <img src="data:image/png;base64,xx">
      <a href="/page2#top">next</a> <a href="mailto:x@y">mail</a>
      <a href="/full.jpeg">full size</a> <a href="/doc.pdf">pdf</a>
    </body></html>"""
    p = parse_page(html, "https://ex.com/dir/")
    urls = [i.url for i in p.images]
    assert urls == ["https://ex.com/a.jpg", "https://ex.com/l.jpg", "https://ex.com/dir/lazy.png",
                    "https://ex.com/full.jpeg"]
    assert p.images[0].alt == "red boat"
    assert p.links == ["https://ex.com/page2"]
    assert p.title == "Boats"
