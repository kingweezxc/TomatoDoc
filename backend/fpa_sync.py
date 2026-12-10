"""
TomatoDoc FPA sync: keeps the list of FPA-registered pesticide products
for tomato up to date automatically.

There is no public DA or FPA API, so this module reads the Fertilizer and
Pesticide Authority (FPA) website:

1. The "Registered Products" page, to find the newest Excel file of
   registered pesticide products (FPA replaces it every month or so).
2. That Excel file: only products whose crop list includes TOMATO and
   whose registration has not expired are kept, grouped by the TomatoDoc
   disease they target.
3. The "Banned and Restricted Pesticides" page: any tomato product whose
   active ingredient is banned is dropped as a safety check.

The result is saved to backend/data/fpa_tomato_products.json. If FPA is
unreachable or the file format changes, the last good copy is kept.

Run by hand:      python3 backend/fpa_sync.py
In the app:       app.py refreshes it in the background when it is older
                  than REFRESH_DAYS.

Be polite to the government server: this runs at most once every few days.
"""

from datetime import date, datetime, timezone
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen
import json
import re
import sys

REGISTERED_PAGE = "https://fpa.da.gov.ph/resources/reports/registered-products/"
BANNED_PAGE = "https://fpa.da.gov.ph/resources/reports/list-of-banned-and-restricted-pesticides/"

DATA_DIR = Path(__file__).resolve().parent / "data"
OUTPUT = DATA_DIR / "fpa_tomato_products.json"
REFRESH_DAYS = 7
TIMEOUT = 60
USER_AGENT = ("TomatoDoc/1.0 (student capstone project; weekly check of "
              "public FPA registered-product list)")

# Which wording in FPA's "pests / diseases" column belongs to which
# TomatoDoc class (regular expressions, matched on upper-case text).
# Keys match the frontend disease keys. Written from the actual FPA list
# (e.g. "EARLY AND LATE BLIGHT", "LATE/EARLY BLIGHT", "CERCOSPORA LEAFMOLD").
DISEASE_KEYWORDS = {
    # [^,;]* lets "EARLY AND LATE BLIGHT" count for both blights without
    # jumping across a comma into another pest name.
    "early_blight":   [r"\bEARLY\b[^,;]*\bBLIGHT", r"ALTERNARIA"],
    "late_blight":    [r"\bLATE\b[^,;]*\bBLIGHT", r"PHYTOPHTHORA"],
    "bacterial_spot": [r"BACTERIAL\s*(LEAF\s*)?SPOT", r"XANTHOMONAS"],
    "leaf_mold":      [r"LEAF\s*MOU?LD", r"FULVIA", r"CLADOSPORIUM", r"PASSALORA"],
    "septoria":       [r"SEPTORIA"],
    "target_spot":    [r"TARGET\s*SPOT", r"CORYNESPORA"],
    "spider_mites":   [r"\bMITES?\b", r"TETRANYCHUS", r"ACARI"],
    # TYLCV has no cure; products against its whitefly carrier are listed.
    "curl":           [r"WHITE\s*FL(Y|IES)", r"BEMISIA"],
    # Tomato mosaic virus: no pesticide controls it, so nothing is matched.
}

# Column headers in FPA files vary slightly; match by keyword. Keywords are
# tried IN ORDER, so the most specific one wins. Checked against the real
# FPA header (Oct 2026): NAME OF COMPANY | ACTIVE INGREDIENT | PRODUCT NAME |
# CONCENTRATION | FORMULATION TYPE | USE/S | TOXICITY CATEGORY |
# REGISTRATION NO. | EXPIRY DATE | MODE OF ENTRY | CROPS |
# PESTS / WEEDS / DISEASES | RECOMMENDED RATE | MRL | PHI | RE-ENTRY PERIOD
COLUMN_KEYWORDS = {
    "company":    ["NAME OF COMPANY", "COMPANY", "REGISTRANT"],
    "product":    ["PRODUCT NAME", "BRAND NAME", "TRADE NAME"],
    "active":     ["ACTIVE INGREDIENT", "COMMON NAME"],
    "crops":      ["CROPS", "CROP"],
    "pests":      ["PESTS / WEEDS / DISEASES", "PESTS", "PEST", "DISEASE", "TARGET"],
    "use":        ["USE/S", "USES", "USE"],          # not "FORMULATION TYPE"
    "expiry":     ["EXPIRY DATE", "EXPIR", "VALIDITY"],
    "remarks":    ["REMARK", "REGISTRATION TYPE", "STATUS"],
    "reg_no":     ["REGISTRATION NO", "REG. NO", "REG NO", "REGISTRATION NUMBER"],
}

# Fields that FPA may leave blank on a product's 2nd, 3rd... crop row
# (merged cells); they are copied down from the row above.
FILL_DOWN = ("company", "active", "product", "use", "expiry", "reg_no", "remarks")


# ------------------------------------------------------------------
# Small helpers
# ------------------------------------------------------------------
def fetch(url):
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=TIMEOUT) as response:
        return response.read()


class LinkAndTableParser(HTMLParser):
    """Collects every <a href> and every table cell's text."""

    def __init__(self):
        super().__init__()
        self.links = []          # (href, text)
        self.rows = []           # list of [cell texts]
        self._href = None
        self._link_text = []
        self._row = None
        self._cell = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "a" and attrs.get("href"):
            self._href, self._link_text = attrs["href"], []
        elif tag == "tr":
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []

    def handle_endtag(self, tag):
        if tag == "a" and self._href:
            self.links.append((self._href, " ".join(self._link_text).strip()))
            self._href = None
        elif tag in ("td", "th") and self._cell is not None:
            self._row.append(" ".join(" ".join(self._cell).split()))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if any(self._row):
                self.rows.append(self._row)
            self._row = None

    def handle_data(self, data):
        if self._href is not None:
            self._link_text.append(data.strip())
        if self._cell is not None:
            self._cell.append(data.strip())


def parse_html(raw):
    parser = LinkAndTableParser()
    parser.feed(raw.decode("utf-8", errors="replace"))
    return parser


def parse_date(value):
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = " ".join(str(value).replace(",", " , ").split()).replace(" , ", ", ")
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%d-%b-%y", "%d-%b-%Y", "%m/%d/%Y",
                "%Y-%m-%d", "%d %B %Y", "%B %d %Y"):
        try:
            return datetime.strptime(text.strip(), fmt).date()
        except ValueError:
            continue
    match = re.search(r"([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})", text)
    if match:
        try:
            return datetime.strptime(" ".join(match.groups()), "%B %d %Y").date()
        except ValueError:
            pass
    return None


def as_of_from_filename(url):
    match = re.search(r"As-of-([A-Za-z]+)-(\d{1,2})-(\d{4})", url, re.IGNORECASE)
    if not match:
        return None
    try:
        return datetime.strptime(" ".join(match.groups()), "%B %d %Y").date().isoformat()
    except ValueError:
        return None


def is_trusted(url):
    host = urlparse(url).netloc.lower()
    return host.endswith("fpa.da.gov.ph") or host.endswith("fpa-gov.ph")


# ------------------------------------------------------------------
# 1. Find the newest pesticide Excel file on the Registered Products page
# ------------------------------------------------------------------
def find_pesticide_excel(page_html):
    parser = parse_html(page_html)
    candidates = []
    for href, _text in parser.links:
        url = urljoin(REGISTERED_PAGE, href)
        name = url.upper()
        if not name.endswith(".XLSX"):
            continue
        if "FERTILIZER" in name or "DRONE" in name:
            continue
        if "REGISTERED" in name or "PESTICIDE" in name:
            candidates.append(url)
    if not candidates:
        raise RuntimeError("No pesticide Excel link found on the FPA page; "
                           "the page layout may have changed.")
    # Prefer the file with the latest "As of" date in its name.
    candidates.sort(key=lambda u: as_of_from_filename(u) or "", reverse=True)
    url = candidates[0]
    if not is_trusted(url):
        raise RuntimeError(f"Refusing to download from an unexpected host: {url}")
    return url


# ------------------------------------------------------------------
# 2. Read the Excel file and keep tomato products
# ------------------------------------------------------------------
def map_columns(header_cells):
    upper = [" ".join(str(c or "").upper().split()) for c in header_cells]
    mapping = {}
    for field, words in COLUMN_KEYWORDS.items():
        found = None
        for word in words:                      # most specific keyword first
            for index, cell in enumerate(upper):
                if index not in mapping.values() and word in cell:
                    found = index
                    break
            if found is not None:
                break
        if found is not None:
            mapping[field] = found
    return mapping


def is_header_row(cells):
    """A real header has short cells such as 'PRODUCT NAME' and 'CROPS'.
    A data row that merely mentions the words 'product' and 'crops' inside
    a long sentence (FPA row 372 does) must NOT be taken as a header."""
    short = [" ".join(str(c).upper().split()) for c in cells
             if c is not None and len(str(c)) <= 40]
    has_product = any(c.startswith("PRODUCT NAME") or c in ("BRAND NAME", "TRADE NAME")
                      for c in short)
    has_crops = any(c in ("CROP", "CROPS", "CROP/S", "TARGET CROP/S") for c in short)
    return has_product and has_crops


def read_products(excel_bytes):
    from openpyxl import load_workbook  # pip install openpyxl

    workbook = load_workbook(BytesIO(excel_bytes), read_only=True, data_only=True)
    products = []
    for sheet in workbook.worksheets:
        mapping = None
        previous = {}
        for row in sheet.iter_rows(values_only=True):
            cells = list(row)
            if is_header_row(cells):
                mapping = map_columns(cells)   # repeated headers are fine
                previous = {}
                continue
            if not mapping or "product" not in mapping or "crops" not in mapping:
                continue

            def get(field):
                index = mapping.get(field)
                if index is None or index >= len(cells):
                    return ""
                value = cells[index]
                return value if isinstance(value, (date, datetime)) else \
                    " ".join(str(value or "").split())

            record = {key: get(key) for key in COLUMN_KEYWORDS}
            if not record["crops"] and not record["product"]:
                continue                       # empty or title row
            if not record["product"] and previous:
                # Continuation row of the product above (merged cells).
                for key in FILL_DOWN:
                    if not record[key]:
                        record[key] = previous.get(key, "")
            if not record["product"]:
                continue
            previous = record
            products.append(record)
    if not products:
        raise RuntimeError("The FPA Excel file had no readable product rows; "
                           "its format may have changed.")
    return products


def classify(pests_text):
    text = " ".join(str(pests_text).upper().split())
    return [key for key, patterns in DISEASE_KEYWORDS.items()
            if any(re.search(pattern, text) for pattern in patterns)]


# ------------------------------------------------------------------
# 3. Banned and restricted active ingredients
# ------------------------------------------------------------------
def read_banned(page_html):
    parser = parse_html(page_html)
    banned = []
    for row in parser.rows:
        name = row[0].strip() if row else ""
        if not name or "NAME OF CHEMICAL" in name.upper():
            continue
        banned.append({"name": name, "details": row[1] if len(row) > 1 else ""})
    return banned


def is_banned(product, banned_names):
    active = str(product.get("active", "")).upper()
    if not active:
        return False
    return any(name and name in active for name in banned_names)


# ------------------------------------------------------------------
# Main sync
# ------------------------------------------------------------------
def build(today=None):
    today = today or date.today()

    excel_url = find_pesticide_excel(fetch(REGISTERED_PAGE))
    all_products = read_products(fetch(excel_url))

    try:
        banned = read_banned(fetch(BANNED_PAGE))
    except Exception as error:  # banned list is a safety extra, not required
        print(f"Warning: could not read banned list: {error}", file=sys.stderr)
        banned = []
    banned_names = [b["name"].upper().split("(")[0].strip() for b in banned]

    by_disease = {key: {} for key in DISEASE_KEYWORDS}
    tomato_products = set()
    for product in all_products:
        if "TOMATO" not in str(product["crops"]).upper():
            continue
        expiry = parse_date(product["expiry"])
        if expiry and expiry < today:
            continue
        if is_banned(product, banned_names):
            continue
        identity = (product["product"].upper(), product["company"].upper())
        tomato_products.add(identity)
        for key in classify(str(product["pests"])):
            existing = by_disease[key].get(identity)
            if existing:
                # Same product on another tomato row: merge the pest text.
                if product["pests"] and product["pests"].upper() not in existing["pests"].upper():
                    existing["pests"] += "; " + product["pests"]
                continue
            by_disease[key][identity] = {
                "product": product["product"],
                "company": product["company"],
                "active_ingredient": product["active"],
                "use": product["use"],
                "pests": product["pests"],
                "expiry": expiry.isoformat() if expiry else str(product["expiry"]),
                "registration": product["reg_no"] or product["remarks"],
            }

    by_disease = {
        key: sorted(entries.values(), key=lambda e: e["product"].upper())
        for key, entries in by_disease.items()
    }
    tomato_total = len(tomato_products)

    return {
        "source": "Fertilizer and Pesticide Authority (FPA), Department of Agriculture",
        "source_page": REGISTERED_PAGE,
        "source_file": excel_url,
        "list_as_of": as_of_from_filename(excel_url),
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tomato_products_total": tomato_total,
        "banned_checked": len(banned),
        "products_by_disease": by_disease,
    }


def load_cached():
    try:
        return json.loads(OUTPUT.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def is_stale(cached):
    if not cached or "fetched_at" not in cached:
        return True
    fetched = datetime.fromisoformat(cached["fetched_at"])
    return (datetime.now(timezone.utc) - fetched).days >= REFRESH_DAYS


def sync():
    """Fetch and save. On any failure the previous file is left untouched."""
    data = build()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    temp = OUTPUT.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(OUTPUT)
    return data


if __name__ == "__main__":
    try:
        result = sync()
    except Exception as error:
        print(f"FPA sync failed, previous data kept: {error}", file=sys.stderr)
        sys.exit(1)
    print(f"FPA list as of {result['list_as_of']} ({result['source_file']})")
    print(f"Active tomato products: {result['tomato_products_total']}")
    for key, items in result["products_by_disease"].items():
        print(f"  {key}: {len(items)}")
    print(f"Saved: {OUTPUT}")