"""Drive -> mp4 (ffmpeg) -> Hugging Face kwa vyanzo vinne:
  absalom, movies, ngwele  : kazi zinatoka Cloudflare (convert-api, D1) na matokeo yanarudishwa huko
  netswahili               : inasoma netswahili.com moja kwa moja (sitemap -> posts -> Drive), HF ndiyo ukweli;
                             posts zenye mp4 zinatumwa kwa tr-admin /n2/import-rows (Zilizotafsiriwa za n2)
Video hazipiti Supabase wala Cloudflare: Drive -> runner ya GitHub -> Hugging Face.
Uploads: mp4 zinakusanywa na kupakiwa kwa commit MOJA ya faili hadi PUSH_EVERY (30) au FLUSH_GB (8GB), badala ya commit kwa kila faili.
Env: CF_API, ADMIN_KEY, HF_TOKEN | BATCH=3 SOURCES=absalom,movies,ngwele,netswahili PUSH_EVERY=30 FLUSH_GB=8 FLUSH_MIN=40
     NETS_SINCE_DAYS=14 (0 = zote) REPO_LIMIT_GB=7000 REPO_FULL_PCT=85 NEXT_REPOS=akaunti2/movie-file:HF_TOKEN_2  (repo zinatoka kwenye tr-admin /repos)"""
import glob, html as htmllib, json, os, re, shutil, subprocess, sys, tempfile, time, urllib.parse, uuid
from datetime import date, timedelta
import requests
from huggingface_hub import CommitOperationAdd, HfApi

CF_API = os.environ.get("CF_API", "").rstrip("/")
ADMIN_KEY = os.environ.get("ADMIN_KEY", "")
HF_TOKEN = os.environ.get("HF_TOKEN", "")
BATCH = int(os.environ.get("BATCH", "3"))
BATCHES = {k: int(os.environ.get("BATCH_" + k.upper(), BATCH)) for k in ("absalom", "movies", "ngwele", "netswahili")}
MAX_RUN_MIN = int(os.environ.get("MAX_RUN_MIN", "300"))  # usianze kazi mpya baada ya dakika hizi (job ya GitHub ina kikomo cha saa 6)
DEADLINE = time.time() + MAX_RUN_MIN * 60


PUSH_EVERY = int(os.environ.get("PUSH_EVERY", "30"))    # faili ngapi kwa commit moja ya Hugging Face
FLUSH_GB = float(os.environ.get("FLUSH_GB", "8"))       # pakia mapema ikifika ukubwa huu (diski ya runner ni ndogo)
FLUSH_MIN = float(os.environ.get("FLUSH_MIN", "40"))    # au faili ya kwanza ikikaa dakika hizi (kulinda dhidi ya kupoteza)
STAGE = tempfile.mkdtemp(prefix="stage_")
REPORT_FAILS = 0


def out_of_time():
    return time.time() > DEADLINE
SOURCES = [s.strip() for s in os.environ.get("SOURCES", "absalom,movies,ngwele,netswahili").split(",") if s.strip()]
SINCE_DAYS = int(os.environ.get("NETS_SINCE_DAYS", "14"))
REPO_LIMIT_GB = float(os.environ.get("REPO_LIMIT_GB", "7000"))  # kikomo cha akaunti ya HF (GB); 7TB kwa akaunti yako
REPO_FULL_PCT = float(os.environ.get("REPO_FULL_PCT", "85"))    # ikifika asilimia hii, hamia repo ya akaunti inayofuata (NEXT_REPOS)
REPOS = []  # inajazwa na load_repos() kutoka tr-admin (ya zamani kwanza, ya mwisho = inayopokea video mpya)
REPO_ENTRIES = []
NEXT_REPOS = [x.strip() for x in os.environ.get("NEXT_REPOS", "").split(",") if x.strip()]  # akiba: "akaunti2/movie-file:HF_TOKEN_2,..."
SHARD = int(os.environ.get("SHARD", "0"))    # nakala ya job hii (0..SHARDS-1)
SHARDS = int(os.environ.get("SHARDS", "1"))  # idadi ya nakala zinazoendeshwa pamoja
api = HfApi(token=HF_TOKEN or None)  # akaunti ya kwanza (HF_TOKEN)
_APIS = {}


def token_for(entry):
    """Token ya akaunti ya repo hii: kutoka secret iliyotajwa kwenye token_env (tupu = HF_TOKEN)."""
    return os.environ.get((entry or {}).get("token_env") or "HF_TOKEN", "")


def api_for(repo):
    e = next((x for x in REPO_ENTRIES if x["repo"] == repo), None)
    tok = token_for(e)
    if tok not in _APIS:
        _APIS[tok] = HfApi(token=tok or None)
    return _APIS[tok]


def preflight():
    """Kagua mipangilio kabla ya kupakua chochote (inazuia kupoteza muda na data kwa mipangilio mibaya)."""
    p = []
    if not HF_TOKEN:
        p.append("HF_TOKEN haijawekwa (GitHub secret HF_TOKEN)")
    if not CF_API.startswith("http"):
        p.append("CF_API haijawekwa au si URL kamili (secret CF_API = https://tr-admin.jaynes-max.workers.dev)")
    if not ADMIN_KEY:
        p.append("ADMIN_KEY haijawekwa (GitHub secret ADMIN_KEY)")
    for tool in ("ffmpeg", "ffprobe", "gdown"):
        if not shutil.which(tool):
            p.append(f"zana ya '{tool}' haipo (workflow lazima iisakinishe)")
    if p:
        print("MIPANGILIO MIBAYA:\n - " + "\n - ".join(p), file=sys.stderr)
        sys.exit(2)
UA = {"User-Agent": "JaynesMaxTV-converter/1.0"}  # Cloudflare inakataa UA za chaguo-msingi za Python (403 / 1010)


def cf(method, path, **kw):
    r = requests.request(method, CF_API + path, headers={"x-admin-key": ADMIN_KEY, **UA}, timeout=120, **kw)
    r.raise_for_status()
    return r.json()


def load_repos():
    global REPOS, REPO_ENTRIES
    d = cf("GET", "/repos")
    REPOS, REPO_ENTRIES = d["repos"], d.get("entries") or [{"repo": r, "token_env": None} for r in d["repos"]]
    return REPOS


UPLOAD_REPO = None   # repo ya kuandika kwa run hii (kawaida ya mwisho; ikikataa, ya awali yenye ruhusa)
BAD_REPOS = set()    # repo zilizokataa kuandika (401/403) kwenye run hii
AUTH_FAIL = False
AUTH_RE = re.compile(r"401|403|forbidden|unauthori[sz]ed|not authorized|permission", re.I)


def active_repo():
    return UPLOAD_REPO or REPOS[-1]


def check_write(repo):
    """Jaribu ruhusa ya kuandika kwenye repo kwa commit ya faili dogo ile ile (mara ya pili haileti commit mpya)."""
    try:
        api_for(repo).create_commit(repo_id=repo, repo_type="dataset",
                                    operations=[CommitOperationAdd(path_in_repo=".convert-check", path_or_fileobj=b"ok\n")],
                                    commit_message="convert: write check")
        return True, ""
    except Exception as e:  # noqa
        msg = str(e)
        if AUTH_RE.search(msg):
            return False, msg[:160]
        return True, ""  # kosa lingine (mtandao n.k.): usizuie kazi


def pick_writable():
    """Chagua repo ya kuandika: ya mwisho kwanza; ikikataa (403), jaribu ya awali. Inarudisha True kama imepatikana."""
    global UPLOAD_REPO
    cands = [REPOS[-1]] if os.environ.get("ALLOW_FALLBACK", "1") == "0" else list(reversed(REPOS))  # ALLOW_FALLBACK=0: usitumie repo za zamani
    for r in cands:
        if r in BAD_REPOS:
            continue
        ok, why = check_write(r)
        if ok:
            if r != REPOS[-1]:
                print(f"[repo] ONYO: {REPOS[-1]} haikubali kuandika; natumia {r} kwa run hii", file=sys.stderr)
            UPLOAD_REPO = r
            return True
        BAD_REPOS.add(r)
        print(f"[repo] {r}: HAIRUHUSIWI kuandika ({why})", file=sys.stderr)
    return False


def account_used(repo):
    """Matumizi ya akaunti nzima (GB): jumla ya datasets zote za mmiliki; kama haiwezekani, ukubwa wa repo hii."""
    owner = repo.split("/", 1)[0]
    a = api_for(repo)
    try:
        used = sum((getattr(d, "used_storage", None) or 0) for d in a.list_datasets(author=owner, expand=["usedStorage"]))
        if used > 0:
            return used, "akaunti"
    except Exception as e:  # noqa
        print(f"[repo] jumla ya akaunti haipatikani ({str(e)[:80]}), natumia ukubwa wa repo")
    info = a.dataset_info(repo, expand=["usedStorage"])
    return getattr(info, "used_storage", None), "repo"


def ensure_capacity():
    """Akaunti ya repo inayotumika ikikaribia kujaa, hamia repo inayofuata kwenye NEXT_REPOS (akaunti nyingine) na uisajili."""
    repo = active_repo()
    try:
        used, scope = account_used(repo)
    except Exception as e:  # noqa
        print(f"[repo] siwezi kusoma ukubwa wa {repo}: {str(e)[:120]}")
        return
    if used is None:
        print(f"[repo] ukubwa wa {repo} haujulikani")
        return
    pct = used / (REPO_LIMIT_GB * 1000 ** 3) * 100  # GB/TB za desimali, kama Hugging Face inavyoonyesha
    print(f"[repo] {repo}: {used / 1000 ** 3:.0f} GB ({scope}) = {pct:.1f}% ya {REPO_LIMIT_GB:.0f} GB")
    if pct < REPO_FULL_PCT:
        return
    for item in NEXT_REPOS:
        name, _, tok = item.partition(":")
        if name in REPOS:
            continue
        if tok and not os.environ.get(tok):
            print(f"[repo] {name}: secret '{tok}' haijawekwa, naruka")
            continue
        tmp = {"repo": name, "token_env": tok or None}
        REPO_ENTRIES.append(tmp)
        try:
            api_for(name).create_repo(name, repo_type="dataset", private=False, exist_ok=True)
        except Exception as e:  # noqa
            REPO_ENTRIES.remove(tmp)
            print(f"[repo] siwezi kutengeneza/kufikia {name}: {str(e)[:120]}")
            continue
        cf("POST", "/repos", json={"repo": name, "token_env": tok})
        load_repos()
        globals()["UPLOAD_REPO"] = None
        print(f"[repo] REPO MPYA: {name} (akaunti nyingine) sasa inapokea video mpya")
        return
    print("[repo] akaunti ya sasa imekaribia kujaa lakini NEXT_REPOS haina repo mpya (weka kwenye variable NEXT_REPOS)")


def find_repo(path):
    """Repo ya kwanza (ya zamani kwanza) yenye faili hili, au None."""
    for r in REPOS:
        if exists(r, path):
            return r
    return None


def exists(repo, path):
    try:
        r = requests.head(f"https://huggingface.co/datasets/{repo}/resolve/main/{path}", allow_redirects=True, timeout=30)
        return r.status_code == 200
    except Exception:
        return False


def probe(path):
    out = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
                                   "stream=codec_type,codec_name:format=duration", "-of", "json", path])
    return json.loads(out)


def make_mp4(src, dst):
    info = probe(src)
    codecs = {s["codec_type"]: s["codec_name"] for s in info["streams"]}
    dur = float(info["format"].get("duration") or 0)
    if "video" not in codecs or dur < 30:
        raise RuntimeError("faili_si_video_halali")
    if codecs["video"] == "h264" and codecs.get("audio") in (None, "aac"):
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-c", "copy", "-movflags", "+faststart", dst]
    else:
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-c:v", "libx264", "-preset", "veryfast",
               "-crf", "23", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", dst]
    subprocess.check_call(cmd)
    out_dur = float(probe(dst)["format"].get("duration") or 0)
    if abs(out_dur - dur) > 5:
        raise RuntimeError("urefu_haulingani")
    return out_dur


def download(drive_id, tmp):
    r = subprocess.run(["gdown", f"https://drive.google.com/uc?id={drive_id}", "-O", tmp + "/"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        msg = (r.stderr or r.stdout or "").strip()
        low = msg.lower()
        if "too many users" in low or "quota" in low:
            why = "drive_quota: faili limetazamwa/kupakuliwa mara nyingi sana, jaribu baadaye"
        elif "permission" in low or "access denied" in low or "cannot retrieve the public link" in low:
            why = "drive_private: faili si la umma (ruhusa)"
        elif "not found" in low or "404" in low:
            why = "drive_not_found: faili halipo"
        else:
            why = "gdown: " + (msg.splitlines()[-1] if msg else f"exit {r.returncode}")
        raise RuntimeError(why[:190])
    files = [f for f in glob.glob(tmp + "/*") if os.path.isfile(f)]
    if not files:
        raise RuntimeError("drive_haikupakuliwa")
    return files[0]


# jina la mp4 la netswahili = kanuni ile ile ya movie-public (slug ya jina la asili la faili la Drive)
def clean_title(n):
    i = n.rfind(".")
    b = n[:i] if (i > 0 and re.search(r"[^.]", n[:i])) else n
    b = re.sub(r"(https?://)?www\.\S+", " ", b, flags=re.I)
    b = re.sub(r"[^\w\s\-.()]", " ", b)
    b = re.sub(r"\s+", " ", b)
    b = re.sub(r"^[ .\-_]+|[ .\-_]+$", "", b)
    return (b or "video")[:80]


def mp4_name(n):
    return (re.sub(r"[^A-Za-z0-9]+", "-", clean_title(n)).strip("-").lower() or "video") + ".mp4"


def stage_file(drive_id):
    """Pakua kutoka Drive, hakiki na tengeneza mp4 kwenye STAGE. Inarudisha (njia, ukubwa, sekunde)."""
    tmp = tempfile.mkdtemp()
    try:
        src = download(drive_id, tmp)
        dst = os.path.join(STAGE, uuid.uuid4().hex + ".mp4")
        dur = make_mp4(src, dst)
        return dst, os.path.getsize(dst), int(dur)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


class Batch:
    """Mkusanyiko wa mp4 zinazosubiri kupakiwa kwa commit moja."""

    def __init__(self):
        self.items, self.bytes, self.since = [], 0, None
        self.commits, self.files, self.errors = 0, 0, 0

    def add(self, local, path, size, dur, on_ok, on_fail):
        self.items.append({"local": local, "path": path, "size": size, "dur": dur, "ok": on_ok, "fail": on_fail})
        self.bytes += size
        self.since = self.since or time.time()

    def due(self):
        return (len(self.items) >= PUSH_EVERY or self.bytes >= FLUSH_GB * 1024 ** 3
                or (self.items and time.time() - self.since > FLUSH_MIN * 60))

    def flush(self):
        global REPORT_FAILS
        if not self.items:
            return
        items, self.items, self.bytes, self.since = self.items, [], 0, None
        try:
            ensure_capacity()  # akaunti ikikaribia kujaa, hamia repo inayofuata kabla ya commit hii
        except Exception as e:  # noqa
            print("[repo] ensure_capacity imeshindwa:", str(e)[:100])
        global AUTH_FAIL
        ops = [CommitOperationAdd(path_in_repo=i["path"], path_or_fileobj=i["local"]) for i in items]
        err, repo = None, active_repo()
        while True:
            repo = active_repo()
            err = None
            for attempt in range(4):
                try:
                    api_for(repo).create_commit(repo_id=repo, repo_type="dataset", operations=ops,
                                                commit_message=f"convert: {len(ops)} files")
                    break
                except Exception as e:  # noqa
                    err = e
                    if AUTH_RE.search(str(e)) or attempt == 3 or not re.search(r"429|rate|timed? ?out|5\d\d|connection", str(e), re.I):
                        break
                    print(f"  commit imekataliwa ({str(e)[:80]}), nasubiri {60 * (attempt + 1)}s...")
                    time.sleep(60 * (attempt + 1))
            if err is not None and AUTH_RE.search(str(err)):
                BAD_REPOS.add(repo)
                print(f"[repo] {repo}: commit imekataliwa kwa ruhusa ({str(err)[:120]})", file=sys.stderr)
                if pick_writable():
                    continue  # jaribu tena faili zilezile kwenye repo nyingine yenye ruhusa
                AUTH_FAIL = True  # hakuna repo yenye ruhusa
            break
        if AUTH_FAIL and err is not None:
            # Tatizo la ruhusa si kosa la kazi: usiongeze majaribio, acha kazi zibaki pending kwa run ijayo
            for i in items:
                try:
                    os.remove(i["local"])
                except OSError:
                    pass
            self.errors += 1
            print(f"COMMIT IMESHINDWA KWA RUHUSA ({len(items)} faili): kazi zinabaki pending. Angalia tokens za Hugging Face.", file=sys.stderr)
            return
        for i in items:
            try:
                (i["fail"]("hf_commit: " + str(err)[:150]) if err else i["ok"](repo))
            except Exception as e:  # noqa
                REPORT_FAILS += 1
                print("RIPOTI IMESHINDWA", i["path"], e, file=sys.stderr)
            try:
                os.remove(i["local"])
            except OSError:
                pass
        if err:
            self.errors += 1
            print(f"COMMIT IMESHINDWA ({len(items)} faili, {repo}): {str(err)[:200]}", file=sys.stderr)
        else:
            self.commits += 1
            self.files += len(items)
            print(f"[hf] commit {self.commits}: faili {len(items)} -> {repo}")


BATCHER = Batch()


def report(rep):
    """Tuma ripoti kwa tr-admin; ikishindwa, hesabu (run itaonyesha nyekundu) lakini endelea."""
    global REPORT_FAILS
    try:
        cf("POST", "/report", json=rep)
    except Exception as e:  # noqa
        REPORT_FAILS += 1
        print("RIPOTI IMESHINDWA", rep.get("source"), rep.get("hf_path"), e, file=sys.stderr)


def run_cloudflare(source):
    """Inachukua kazi kwa vipande vya 20 (kikomo cha tr-admin) hadi idadi ya BATCH ya chanzo hiki itimie.
    Kila kazi: dai (stage) -> pakua+hakiki -> weka kwenye BATCHER -> commit ya pamoja -> ripoti ok."""
    target, seen, count = BATCHES[source], set(), 0
    stats = {"imekusanywa": 0, "ipo_tayari": 0, "imeshindwa": 0}
    try:
        while count < target and not out_of_time() and not AUTH_FAIL:
            fresh = [j for j in cf("GET", f"/jobs?source={source}&limit=20&shard={SHARD}&of={SHARDS}").get("jobs", [])
                     if (j.get("id") if j.get("id") is not None else j.get("key")) not in seen]
            if not fresh:
                break  # hakuna kazi mpya (zilizobaki zimeshindwa mara hii na zitajaribiwa run ijayo)
            fresh = fresh[: target - count]
            print(f"[{source}] kazi: {len(fresh)} (jumla hadi sasa {count}/{target})")
            for j in fresh:
                if out_of_time() or AUTH_FAIL:
                    print(f"[{source}] naacha ({'tatizo la ruhusa ya HF' if AUTH_FAIL else 'muda umeisha'}), zilizobaki zinasubiri run ijayo")
                    return
                seen.add(j.get("id") if j.get("id") is not None else j.get("key"))
                count += 1
                base = {"source": source, "id": j.get("id"), "key": j.get("key"), "hf_path": j["hf_path"]}
                found = find_repo(j["hf_path"])
                if found:  # tayari ipo HF (repo yoyote), usipakue tena
                    stats["ipo_tayari"] += 1
                    report({**base, "ok": True, "repo": found})
                    continue
                try:
                    report({**base, "stage": True})  # dai kazi ili nakala nyingine zisiichukue
                    local, size, dur = stage_file(j["drive_id"])
                except Exception as e:  # noqa
                    stats["imeshindwa"] += 1
                    print("FAIL", source, j["hf_path"], e, file=sys.stderr)
                    report({**base, "ok": False, "error": str(e)[:200]})
                    continue
                stats["imekusanywa"] += 1
                print("MP4 ", source, j["hf_path"], f"({size / 1024 ** 2:.0f} MB)")
                BATCHER.add(local, j["hf_path"], size, dur,
                            on_ok=lambda repo, b=base, sz=size, d=dur: report({**b, "ok": True, "repo": repo, "size_bytes": sz, "duration_sec": d}),
                            on_fail=lambda msg, b=base: report({**b, "ok": False, "error": msg}))
                if BATCHER.due():
                    BATCHER.flush()
    finally:
        print(f"[{source}] muhtasari: {stats}")


# ---------- netswahili.com (port ya movie-public) ----------
SITE = "https://netswahili.com"
NUA = {"User-Agent": "Mozilla/5.0 (compatible; JaynesTV-Sync/1.0)", "Accept-Language": "sw,en;q=0.8"}
DRIVE_DL = "https://drive.usercontent.google.com/download"
DRIVE_UA = "Mozilla/5.0 (Linux; Android 13) AppleWebKit/537.36 Chrome/124.0 Mobile"
PAGE = 10
NAMES = {}  # drive_id -> jina la faili (mafanikio tu)


def decode(t):
    return htmllib.unescape(t)


def strip(t):
    return re.sub(r"\s+", " ", decode(re.sub(r"<[^>]*>", " ", t))).strip()


def get_text(url, data=None, headers=None, tries=3):
    err = None
    for i in range(tries):
        try:
            r = requests.request("POST" if data is not None else "GET", url, data=data,
                                 headers={**NUA, **(headers or {})}, timeout=25)
            r.raise_for_status()
            return r.text
        except Exception as e:  # noqa
            err = e
            time.sleep(0.4 * (i + 1))
    raise RuntimeError(f"fetch failed: {url} — {err}")


def drive_id_of(u):
    m = re.search(r"drive\.google\.com/(?:file/d/|open\?(?:[^#]*&)?id=|uc\?(?:[^#]*&)?id=)([\w-]{10,})", u, re.I)
    return m.group(1) if m else None


def parse_eps(html):
    html = re.sub(r"&#0?39;|&apos;", "'", html)
    out = []
    for m in re.finditer(r"startDownload\(\s*'([^']*)'\s*,\s*'([^']*)'\s*\)", html):
        if not m.group(1).strip():
            continue
        url = decode(m.group(1).strip())
        out.append({"label": decode(m.group(2).strip()), "drive_url": url, "drive_id": drive_id_of(url), "mp4_url": None})
    return out


def sitemap():
    out, seen = [], set()
    for m in re.finditer(r"<url>\s*<loc>([^<]+)</loc>(?:\s*<lastmod>([^<]*)</lastmod>)?", get_text(SITE + "/sitemap.php"), re.I):
        url = decode(m.group(1).strip())
        pm = re.search(r"/post/([^/?#]+)", url)
        if not pm or url in seen:
            continue
        seen.add(url)
        out.append({"slug": urllib.parse.unquote(pm.group(1)), "url": url, "lastmod": (m.group(2) or "").strip() or None})
    return out


def fetch_post(e):
    html = get_text(e["url"])
    h1 = re.search(r"<h1[^>]*>([\s\S]*?)</h1>", html, re.I)
    pslug = re.search(r'id="slug"[^>]*value="([^"]*)"', html, re.I)
    img = re.search(r'class="details-image"[\s\S]*?<img[^>]+src="([^"]+)"', html, re.I)
    total = re.search(r'class="count"[^>]*>\s*(\d+)\s*Total', html, re.I)
    eps = parse_eps(html)
    key = lambda x: x["label"] + "|" + x["drive_url"]  # noqa
    seen = {key(x) for x in eps}
    declared = int(total.group(1)) if total else None
    for p in range(1, 61):
        if not (len(eps) >= PAGE or (declared or 0) > len(eps)):
            break
        more = get_text(SITE + "/data/fetch_episode.php",
                        data={"starting": str(p * PAGE), "slug": decode(pslug.group(1)) if pslug else e["slug"]},
                        headers={"Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
                                 "X-Requested-With": "XMLHttpRequest", "Referer": e["url"], "Origin": SITE})
        fresh = [x for x in parse_eps(more) if key(x) not in seen] if more.strip() else []
        if not fresh:
            break
        seen.update(key(x) for x in fresh)
        eps += fresh
        time.sleep(0.15)
    return {"slug": e["slug"], "url": e["url"], "lastmod": e["lastmod"], "title": strip(h1.group(1)) if h1 else e["slug"],
            "poster": decode(img.group(1)) if img else None, "episodes": eps}


def disp_name(cd):
    s = re.search(r"filename\*=UTF-8''([^;]+)", cd, re.I)
    m = re.search(r'filename="?([^";]+)"?', cd, re.I)
    if s:
        return urllib.parse.unquote(s.group(1)).strip('"')
    if m:
        try:
            return m.group(1).encode("latin-1").decode("utf-8")
        except Exception:  # noqa
            return m.group(1)
    return None


def drive_name(i):
    if i in NAMES:
        return NAMES[i]
    try:
        r = requests.get(DRIVE_DL, params={"id": i, "export": "download", "confirm": "t"},
                         headers={"User-Agent": DRIVE_UA, "Range": "bytes=0-0"}, stream=True, timeout=30)
        n = disp_name(r.headers.get("content-disposition", ""))
        r.close()
        if n:
            NAMES[i] = n
        return n
    except Exception:  # noqa
        return None


def hf_url(repo, path):
    return f"https://huggingface.co/datasets/{repo}/resolve/main/{urllib.parse.quote(path)}"


def run_netswahili():
    entries = sitemap()
    if SINCE_DAYS:
        cutoff = (date.today() - timedelta(days=SINCE_DAYS)).isoformat()
        entries = [e for e in entries if not e["lastmod"] or e["lastmod"][:10] >= cutoff]
    print(f"[netswahili] posts za kuchunguza: {len(entries)}")
    todo, posts, reasons = [], [], {"no_drive_id": 0, "drive_unavailable": 0}
    for e in entries:
        try:
            post = fetch_post(e)
        except Exception as ex:  # noqa
            print("FAIL post", e["slug"], ex, file=sys.stderr)
            continue
        for ep in post["episodes"]:
            if not ep["drive_id"]:
                reasons["no_drive_id"] += 1
                continue
            name = drive_name(ep["drive_id"])
            if not name:
                reasons["drive_unavailable"] += 1
                continue
            path = "videos/" + mp4_name(name)
            found = find_repo(path)
            if found:
                ep["mp4_url"] = hf_url(found, path)
            else:
                todo.append((post, ep, path))
        posts.append(post)
    print(f"[netswahili] bado hazijageuzwa: {len(todo)} | zimeshindwa Drive/hazina kiungo: {reasons}")
    for post, ep, path in todo[:BATCHES["netswahili"]]:
        if out_of_time():
            print("[netswahili] muda umeisha, zilizobaki zinasubiri run ijayo")
            break
        try:
            local, size, dur = stage_file(ep["drive_id"])
        except Exception as ex:  # noqa
            print("FAIL netswahili", post["slug"], ep["drive_id"], ex, file=sys.stderr)
            continue
        print("MP4 ", "netswahili", path, f"({size / 1024 ** 2:.0f} MB)")
        BATCHER.add(local, path, size, dur,
                    on_ok=lambda repo, e=ep, p=path: e.__setitem__("mp4_url", hf_url(repo, p)),
                    on_fail=lambda msg, sl=post["slug"], p=path: print("FAIL netswahili", sl, p, msg, file=sys.stderr))
        if BATCHER.due():
            BATCHER.flush()
    NETS_POSTS.extend(posts)


def send_netswahili():
    """Baada ya commit ya mwisho: tuma posts zenye mp4 kwa n2 (Zilizotafsiriwa)."""
    send = [{"slug": p["slug"], "title": p["title"], "poster": p["poster"],
             "episodes": [{"label": x["label"], "mp4_url": x["mp4_url"]} for x in p["episodes"]]}
            for p in NETS_POSTS if any(x["mp4_url"] for x in p["episodes"])]
    for i in range(0, len(send), 20):
        res = cf("POST", "/n2/import-rows", json={"posts": send[i:i + 20]})
        print("[netswahili] n2:", {k: res.get(k) for k in ("added", "updated", "skipped_no_mp4")})


NETS_POSTS = []


if __name__ == "__main__":
    print(f"nakala {SHARD + 1}/{SHARDS}")
    preflight()
    load_repos()
    print(f"[repo] zinazotumika: {REPOS} (mpya zinaenda: {active_repo()})")
    need = next((e for e in REPO_ENTRIES if e["repo"] == active_repo()), {})
    if not token_for(need):
        print(f"MIPANGILIO MIBAYA: token ya repo {active_repo()} haipo (secret '{need.get('token_env') or 'HF_TOKEN'}' kwenye workflow)", file=sys.stderr)
        sys.exit(2)
    ensure_capacity()
    if not pick_writable():
        print("MIPANGILIO MIBAYA: hakuna repo yenye ruhusa ya kuandika. Hakikisha token ya akaunti ya repo (HF_TOKEN_2 n.k.) ni ya 'Write' au ina ruhusa ya kuandika kwenye repo hiyo.", file=sys.stderr)
        sys.exit(2)
    print(f"[repo] video zitapakiwa: {active_repo()}")
    failed = False
    try:
        for s in SOURCES:
            if AUTH_FAIL:
                break
            if s == "netswahili" and SHARD != 0:
                continue  # netswahili inaendeshwa na nakala ya kwanza tu (haigawanyiki kwa id)
            try:
                run_netswahili() if s == "netswahili" else run_cloudflare(s)
            except Exception as e:  # noqa
                failed = True
                print(f"[{s}] imeshindwa: {e}", file=sys.stderr)
    finally:
        try:
            BATCHER.flush()  # pakia kilichobaki kila wakati (hata kukiwa na kosa au muda umeisha)
        except Exception as e:  # noqa
            failed = True
            print("flush ya mwisho imeshindwa:", e, file=sys.stderr)
    if NETS_POSTS:
        try:
            send_netswahili()
        except Exception as e:  # noqa
            failed = True
            print("[netswahili] n2 imeshindwa:", e, file=sys.stderr)
    print(f"muhtasari: commits {BATCHER.commits}, faili {BATCHER.files}, ripoti zilizoshindwa {REPORT_FAILS}")
    shutil.rmtree(STAGE, ignore_errors=True)
    sys.exit(1 if (failed or REPORT_FAILS or BATCHER.errors or AUTH_FAIL) else 0)
